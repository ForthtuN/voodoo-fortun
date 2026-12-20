//! The host's command allocators, shared by the lists a thread records one
//! after another in a frame.
//!
//! D3D12's rules: an allocator backs any number of lists, but only one of
//! them may be recording at a time; it may be reset only once the card
//! runs no list recorded from it; a list may be reset onto any allocator of
//! its type once it is closed, its earlier submission still running or
//! not. Its memory grows with what is recorded and is reused, not given
//! back, at its reset.
//!
//! Under Wine, vkd3d-proton retains command buffers across resets. RADV
//! can keep each buffer's peak allocation in VRAM. Over a long session,
//! heavy lists eventually grow every allocator in the pool. Release an
//! idle allocator after [`RETIRE_AFTER_WINE`] resets to return that memory,
//! at most once per frame. Native Windows keeps allocators indefinitely.
//! `LARP_ALLOCATOR_RESETS` overrides either default, with zero disabling
//! retirement.
//!
//! So an allocator is taken by a thread for the frame (`crate::queue`'s
//! presents) it is taken in, and every list that thread opens in that frame
//! records from it while no other list is recording from it (a second list
//! the thread has open at the same time takes a second allocator). Each
//! list opened on it holds a [`Lease`] until its recording is done with:
//! the list is opened again (its submission has finished by then), given
//! back once its flight has landed, or dropped. When the frame has moved on
//! and every lease is back, the allocator is reset and kept for the next
//! thread that needs one. The lists the card may still run hold their
//! leases, and only those: that is what keeps an allocator from being reset
//! under them, whichever thread recorded, submitted or landed them.
//!
//! A [`Carrier`] is an open list that several threads record into one after
//! another. D3D12 asks for one writer at a time, not for one thread, so it
//! owns its list and lease together and goes from thread to thread as a
//! value. Its allocator comes from the frame's allocators for carriers,
//! which belong to no thread: one that is parked or ends keeps none of them
//! from being reset.
//!
//! A host list that takes several title recordings (`crate::host::carriers_on`)
//! is such a carrier with a holder of its own: `crate::host::HostList` keeps
//! the list and sends it in the host's flights, so it takes only the lease
//! ([`open_carried`]) and holds it as [`Recorded`] would, until its flight has
//! landed.
//!
//! A carrier's list belongs to its queue's [`Landing`] from before it is sent
//! until that queue's fence says the card is done with it. Where nothing ever
//! says so (the sending failed halfway, the device is gone, the landing is
//! dropped early) the list and its allocator are never reset or released:
//! memory lost, but none the card may still read.

use std::cell::RefCell;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;

/// The kinds of allocator: direct lists, copy queue lists, and compute queue lists.
pub(crate) const DIRECT: usize = 0;
pub(crate) const COPY: usize = 1;
pub(crate) const COMPUTE: usize = 2;
const KINDS: [D3D12_COMMAND_LIST_TYPE; 3] = [
    D3D12_COMMAND_LIST_TYPE_DIRECT,
    D3D12_COMMAND_LIST_TYPE_COPY,
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
];

/// One allocator and what it is used for.
struct Pooled {
    allocator: ID3D12CommandAllocator,
    kind: usize,
    /// Where it goes back to.
    home: &'static Home,
    /// An exclusive native recording. Check busy allocators without
    /// acquiring their lease-state locks.
    recording: AtomicBool,
    /// Its resets since it was made ([`retire_after`]).
    resets: AtomicU32,
    state: Mutex<State>,
}

// SAFETY: D3D12 allocators may be used from any thread; every use of this
// one (a list opened on it, its reset) is claimed under `state` first, so
// two threads never use it at once.
unsafe impl Send for Pooled {}
// SAFETY: as above.
unsafe impl Sync for Pooled {}

#[derive(Default)]
struct State {
    /// Leases out: lists recorded from it since its reset whose recording
    /// is not done with.
    leases: u32,
    /// In a thread's or the carriers' allocators for the frame ([`Taken`]):
    /// lists may still be opened on it.
    taken: bool,
    /// The last frame a list was opened on it, for the counts.
    frame: u64,
}

impl Drop for Pooled {
    fn drop(&mut self) {
        COUNTS[ALIVE].fetch_sub(1, Relaxed);
    }
}

/// What a list holds of the allocator it was opened on, until its recording
/// is done with: dropped, it gives the allocator back.
pub(crate) struct Lease {
    pooled: Arc<Pooled>,
    /// The list is recording (opened and not closed yet).
    recording: AtomicBool,
}

impl Lease {
    /// The list was closed: the allocator may take another list.
    pub(crate) fn closed(&self) {
        if self.recording.swap(false, Relaxed) {
            self.pooled.recording.store(false, Release);
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut state = lock(&self.pooled);
        if *self.recording.get_mut() {
            self.pooled.recording.store(false, Release);
        }
        state.leases -= 1;
        if state.leases == 0 && !state.taken {
            drop(state);
            free(self.pooled.clone());
        }
    }
}

fn lock(pooled: &Pooled) -> std::sync::MutexGuard<'_, State> {
    pooled.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// The allocators of one device.
struct Home {
    /// Reset, with no list recorded from them, by kind.
    free: Mutex<[Vec<Arc<Pooled>>; 3]>,
    /// The carriers' for the frame. Never held over an allocator's making or
    /// reset. A [`State`] may be locked under it, never the other way round.
    carriers: Mutex<Taken>,
}

impl Home {
    const fn new() -> Self {
        Home { free: Mutex::new([const { Vec::new() }; 3]), carriers: Mutex::new(Taken::at(0)) }
    }

    fn free(&self) -> MutexGuard<'_, [Vec<Arc<Pooled>>; 3]> {
        self.free.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The host device's.
static HOME: Home = Home::new();

/// About fifteen seconds for an allocator reset every frame at 40 FPS.
const RETIRE_AFTER_WINE: u32 = 600;

fn retirement_limit(asked: Option<&str>, wine: bool) -> u32 {
    asked.and_then(|s| s.trim().parse().ok()).unwrap_or(if wine { RETIRE_AFTER_WINE } else { 0 })
}

/// A zero limit disables retirement.
fn retire_after() -> u32 {
    static AFTER: OnceLock<u32> = OnceLock::new();
    *AFTER.get_or_init(|| {
        let asked = std::env::var("LARP_ALLOCATOR_RESETS").ok();
        let after = retirement_limit(asked.as_deref(), crate::host::on_wine());
        if after != 0 {
            tracing::info!(
                "command allocators: each is released after {after} resets, one a frame at most, so the host driver \
                 gives back the command buffers it keeps for it (LARP_ALLOCATOR_RESETS; 0 keeps them for good)"
            );
        }
        after
    })
}

/// The frame an allocator was last retired in: one a frame at most, so the
/// release of its command buffers is no hitch.
static RETIRED_AT: AtomicU64 = AtomicU64::new(u64::MAX);

fn claim_retirement(last: &AtomicU64, frame: u64) -> bool {
    // A delayed thread with an older frame must not reopen the current one.
    last.fetch_update(Relaxed, Relaxed, |prev| (prev == u64::MAX || prev < frame).then_some(frame)).is_ok()
}

/// Whether `pooled`, with no lease and no thread, is to be released now
/// rather than reset and kept.
fn retires(pooled: &Pooled) -> bool {
    let after = retire_after();
    if after == 0 {
        return false;
    }
    // Only free() can reach this allocator here. A due allocator that
    // misses this frame's slot stays due without growing the counter.
    let resets = pooled.resets.load(Relaxed);
    if resets < after {
        pooled.resets.store(resets + 1, Relaxed);
        return false;
    }
    claim_retirement(&RETIRED_AT, crate::queue::presented())
}

/// Resets an allocator no lease and no thread holds and keeps it for reuse,
/// or lets it go where it is due ([`retires`]).
/// (Nothing else can reach it: no thread takes it, no list is on it.)
fn free(pooled: Arc<Pooled>) {
    if retires(&pooled) {
        // Every list recorded from it has landed (no lease is out), which is
        // all D3D12 asks before an allocator's release. The last reference
        // goes with `pooled` here or with the lease that called.
        COUNTS[RETIRED].fetch_add(1, Relaxed);
        return;
    }
    // SAFETY: every list recorded from it since its reset gave its lease
    // back: none is recording, and none the card may still run.
    if let Err(e) = unsafe { pooled.allocator.Reset() } {
        crate::host::fail(format_args!("a command allocator did not reset ({e})"));
    }
    COUNTS[RESET].fetch_add(1, Relaxed);
    let kind = pooled.kind;
    let home = pooled.home;
    home.free()[kind].push(pooled);
}

/// The allocators of a thread, or of the carriers, for the frame, by kind.
struct Taken {
    frame: u64,
    by_kind: [Vec<Arc<Pooled>>; 3],
}

fn drain_preserving_capacity<T>(items: &mut Vec<T>, mut consume: impl FnMut(T)) {
    for item in items.drain(..) {
        consume(item);
    }
}

#[cfg(test)]
mod tests {
    use super::carrier::{Carrier, Landing, Recorded};
    use super::*;

    #[test]
    fn retirement_defaults_to_wine_and_respects_explicit_limits() {
        assert_eq!(retirement_limit(None, false), 0);
        assert_eq!(retirement_limit(None, true), 600);
        assert_eq!(retirement_limit(Some(" 0 "), true), 0);
        assert_eq!(retirement_limit(Some("12"), false), 12);
        assert_eq!(retirement_limit(Some("invalid"), true), 600);
    }

    #[test]
    fn retirement_allows_one_release_per_frame_even_with_late_callers() {
        let last = AtomicU64::new(u64::MAX);
        assert!(claim_retirement(&last, 0));
        assert!(!claim_retirement(&last, 0));
        assert!(claim_retirement(&last, 2));
        assert!(!claim_retirement(&last, 1));
        assert!(!claim_retirement(&last, 2));
        assert!(claim_retirement(&last, 3));
    }

    /// A bench whose allocators are a static of the test: the host device's
    /// pool is not touched, and nothing is leaked for a `'static` one.
    macro_rules! bench {
        () => {{
            static HOME: Home = Home::new();
            let Some(bench) = Bench::new(&HOME) else { return };
            bench
        }};
    }

    /// The card stands here until it is opened, at the latest with the test.
    struct Gate(ID3D12Fence);

    impl Gate {
        fn open(&self) {
            // SAFETY: a live fence the queue waits for.
            let _ = unsafe { self.0.Signal(1) };
        }
    }

    impl Drop for Gate {
        fn drop(&mut self) {
            self.open();
        }
    }

    /// A device without hardware, a queue and its fence.
    struct Bench {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        home: &'static Home,
    }

    impl Bench {
        fn new(home: &'static Home) -> Option<Self> {
            use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
            use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
            // SAFETY: plain creation of a standalone software device.
            let made = unsafe {
                CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()).and_then(|adapter| {
                    let mut device: Option<ID3D12Device> = None;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
                    let device = device.unwrap();
                    Ok(Bench {
                        queue: device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?,
                        fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                        device,
                        home,
                    })
                })
            };
            made.inspect_err(|e| eprintln!("no software device here, not tested: {e}")).ok()
        }

        fn list(&self) -> ID3D12GraphicsCommandList {
            closed_list(DIRECT, &self.device).unwrap()
        }

        fn claim(&self, frame: u64) -> Arc<Pooled> {
            // SAFETY: plain object creation.
            carriers_claim(self.home, frame, DIRECT, || unsafe { self.device.CreateCommandAllocator(KINDS[DIRECT]) }).unwrap()
        }

        fn open(&self, frame: u64) -> Carrier {
            // SAFETY: a new list, which nothing else refers to.
            unsafe { Carrier::open_on(self.claim(frame), self.list()) }.unwrap()
        }

        fn landing(&self) -> Landing {
            Landing::new(self.fence.clone())
        }

        fn gate(&self) -> Gate {
            // SAFETY: plain object creation, and a wait on this queue.
            let gate: ID3D12Fence = unsafe { self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            unsafe { self.queue.Wait(&gate, 1) }.unwrap();
            Gate(gate)
        }

        fn execute(&self, lists: &[Option<ID3D12CommandList>], value: u64) -> windows::core::Result<u64> {
            // SAFETY: closed lists of this device, kept by the landing.
            unsafe {
                self.queue.ExecuteCommandLists(lists);
                self.queue.Signal(&self.fence, value)?;
            }
            Ok(value)
        }

        fn send(&self, landing: &Landing, batch: Vec<Recorded>, value: u64) {
            // SAFETY: signalled behind the lists, in values that only grow.
            unsafe { landing.send(batch, |lists| self.execute(lists, value)) }.unwrap();
        }

        /// A closed list of `frame`, and its allocator.
        fn recorded(&self, frame: u64) -> (Recorded, std::sync::Weak<Pooled>) {
            let carrier = self.open(frame);
            let allocator = Arc::downgrade(carrier.pooled());
            (carrier.close().unwrap(), allocator)
        }

        fn wait(&self, value: u64) {
            // SAFETY: no event: the call blocks until the value is reached.
            unsafe { self.fence.SetEventOnCompletion(value, Default::default()) }.unwrap();
        }

        fn kept(&self) -> usize {
            self.home.free()[DIRECT].len()
        }

        /// The frame after `frame`, in which nothing is opened.
        fn end(&self, frame: u64) {
            let past = std::mem::replace(&mut *self.home.carriers.lock().unwrap(), Taken::at(frame + 1));
            drop(past);
        }

        /// Neither reset nor released, with the list's lease still out.
        fn assert_leased(&self, allocator: &std::sync::Weak<Pooled>) {
            let pooled = allocator.upgrade().expect("not released");
            assert_eq!(lock(&pooled).leases, 1);
            assert!(!self.home.free()[DIRECT].iter().any(|p| Arc::ptr_eq(p, &pooled)), "not reset");
        }
    }

    impl Drop for Bench {
        fn drop(&mut self) {
            let past = std::mem::replace(&mut *self.home.carriers.lock().unwrap_or_else(|e| e.into_inner()), Taken::at(0));
            drop(past);
            let free = std::mem::take(&mut *self.home.free());
            drop(free);
        }
    }

    #[test]
    fn carrier_moves_between_threads_and_its_allocator_waits_for_the_fence() {
        let b = bench!();
        let landing = b.landing();
        let gate = b.gate();

        // Opened, recorded twice and closed by four threads, each ending
        // before the next begins.
        let carrier = std::thread::scope(|s| s.spawn(|| b.open(1)).join().unwrap());
        let allocator = Arc::downgrade(carrier.pooled());
        let mut carrier = carrier;
        for _ in 0..2 {
            carrier = std::thread::scope(|s| {
                s.spawn(move || {
                    let recorder = carrier.record().expect("the writer before has ended");
                    // SAFETY: an open list, no descriptors needed.
                    unsafe { recorder.list().IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST) };
                    drop(recorder);
                    carrier
                }).join().unwrap()
            });
        }
        let recorded = std::thread::scope(|s| s.spawn(move || carrier.close().unwrap()).join().unwrap());
        b.send(&landing, vec![recorded], 1);

        // The frame is over, the thread that opened it gone; the card is not
        // done.
        b.end(1);
        assert!(landing.landed().is_empty());
        assert!(landing.landed_at(u64::MAX).is_empty(), "a removed device has finished nothing");
        assert_eq!(b.kept(), 0, "not reset under the card");
        assert_eq!(lock(&allocator.upgrade().unwrap()).leases, 1);

        gate.open();
        b.wait(1);
        let lists = landing.landed();
        assert_eq!((lists.len(), b.kept()), (1, 1));
        // Both are used again, by any thread.
        let again = b.claim(2);
        assert!(std::ptr::eq(Arc::as_ptr(&again), allocator.as_ptr()));
        // SAFETY: the landing gave the list back, and kept no reference.
        let carrier = unsafe { Carrier::open_on(again, lists.into_iter().next().unwrap()) }.unwrap();
        assert!(carrier.record().is_some());
    }

    /// The landing goes first, the card still at the lists: nothing is reset
    /// under it, then or later.
    #[test]
    fn landing_dropped_early_never_resets_an_allocator_under_the_card() {
        let b = bench!();
        let landing = b.landing();
        let gate = b.gate();
        let (recorded, allocator) = b.recorded(1);
        b.send(&landing, vec![recorded], 1);
        b.end(1);
        drop(landing);
        b.assert_leased(&allocator);
        assert_eq!(b.kept(), 0);
        gate.open();
        b.wait(1);
        b.assert_leased(&allocator);
        // The frames after go on with others.
        let (recorded, next) = b.recorded(2);
        assert!(!next.ptr_eq(&allocator));
        drop(recorded);
        b.end(2);
        assert_eq!(b.kept(), 1);
    }

    #[test]
    fn landing_shut_down_gives_back_what_has_run_and_keeps_the_rest() {
        let b = bench!();
        let landing = b.landing();
        let (ran, first) = b.recorded(1);
        b.send(&landing, vec![ran], 1);
        b.wait(1);
        let gate = b.gate();
        let ((two, second), (three, third)) = (b.recorded(2), b.recorded(2));
        b.send(&landing, vec![two], 2);
        b.send(&landing, vec![three], 3);
        b.end(2);
        assert_eq!(landing.shut_down().len(), 1);
        assert_eq!(b.kept(), 1);
        assert!(std::ptr::eq(Arc::as_ptr(&b.home.free()[DIRECT][0]), first.as_ptr()));
        gate.open();
        b.wait(3);
        // Two lists closed one after the other share the frame's allocator.
        assert!(second.ptr_eq(&third));
        assert_eq!(lock(&second.upgrade().unwrap()).leases, 2);
        assert_eq!(b.kept(), 1);
    }

    /// The queue has the lists, then the sending goes wrong before it can say
    /// when the card is done with them.
    #[test]
    fn landing_keeps_lists_whose_sending_failed_after_the_queue_had_them() {
        for way in ["panic", "error", "unknown value"] {
            let b = bench!();
            let landing = b.landing();
            let gate = b.gate();
            let (recorded, allocator) = b.recorded(1);
            let sent = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let submit = |lists: &[Option<ID3D12CommandList>]| {
                    assert_eq!(lists.len(), 1);
                    b.execute(lists, 1)?;
                    // Owned by the landing already, with no value to land at.
                    assert!(landing.landed_at(u64::MAX - 1).is_empty());
                    match way {
                        "panic" => panic!("after the queue had the lists (meant to)"),
                        "error" => Err(windows::core::Error::empty()),
                        _ => Ok(u64::MAX),
                    }
                };
                // SAFETY: no value is given that the fence reaches.
                unsafe { landing.send(vec![recorded], submit) }
            }));
            assert_eq!(sent.is_err(), way == "panic");
            assert_eq!(sent.is_ok_and(|s| s.is_err()), way == "error");
            b.end(1);
            b.assert_leased(&allocator);
            assert!(landing.landed_at(u64::MAX).is_empty());
            gate.open();
            b.wait(1);
            assert!(landing.landed().is_empty(), "{way}: nothing said which value is its");

            // The landing still works for what comes after.
            let (next, other) = b.recorded(2);
            assert!(!other.ptr_eq(&allocator));
            b.send(&landing, vec![next], 2);
            b.end(2);
            b.wait(2);
            assert_eq!((landing.landed().len(), b.kept()), (1, 1));
            assert!(landing.shut_down().is_empty());
            b.assert_leased(&allocator);
        }
    }

    #[test]
    fn carrier_has_one_writer_at_a_time() {
        let b = bench!();
        let carrier = b.open(1);
        let first = carrier.record().unwrap();
        assert!(carrier.record().is_none());
        std::thread::scope(|s| assert!(s.spawn(|| carrier.record().is_none()).join().unwrap()));
        drop(first);

        let (inside, most, turns) = (AtomicU32::new(0), AtomicU32::new(0), AtomicU32::new(0));
        let until = std::time::Instant::now() + std::time::Duration::from_secs(20);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let mut mine = 0;
                    while mine < 200 && std::time::Instant::now() < until {
                        let Some(recorder) = carrier.record() else {
                            std::thread::yield_now();
                            continue;
                        };
                        most.fetch_max(inside.fetch_add(1, Relaxed) + 1, Relaxed);
                        // SAFETY: an open list this thread alone records into.
                        unsafe { recorder.list().OMSetStencilRef(mine) };
                        inside.fetch_sub(1, Relaxed);
                        turns.fetch_add(1, Relaxed);
                        mine += 1;
                    }
                });
            }
        });
        assert_eq!((most.into_inner(), turns.into_inner()), (1, 800));
        assert!(carrier.close().is_ok(), "the recording is whole");
    }

    #[test]
    fn carriers_open_together_never_share_an_allocator_but_follow_on_one() {
        let b = bench!();
        let (one, two) = (b.open(5), b.open(5));
        let (first, second) = (Arc::as_ptr(one.pooled()), Arc::as_ptr(two.pooled()));
        assert_ne!(first, second);
        let one = one.close().unwrap();
        let three = b.open(5);
        assert_eq!(Arc::as_ptr(three.pooled()), first, "closed: its allocator takes the next of the frame");
        // A thread still at the frame before uses this frame's as well.
        drop(three);
        let late = b.open(4);
        assert_eq!(Arc::as_ptr(late.pooled()), first);
        assert_eq!(b.home.carriers.lock().unwrap().frame, 5);
        // Over the frame's end: still leased, so in no pool, then given back.
        b.end(5);
        assert_eq!(b.kept(), 0);
        drop((one, late));
        assert_eq!(b.kept(), 1);
        drop(two);
        assert_eq!(b.kept(), 2);
    }

    #[test]
    fn carrier_dropped_open_closes_its_list_and_gives_the_allocator_back() {
        let b = bench!();
        let list = b.list();
        // SAFETY: `list` is not used before this carrier is dropped.
        let carrier = unsafe { Carrier::open_on(b.claim(1), list.clone()) }.unwrap();
        b.end(1);
        assert_eq!(b.kept(), 0);
        drop(carrier);
        assert_eq!(b.kept(), 1);
        // Only a closed list can be opened.
        // SAFETY: the last reference, the carrier before gone.
        let carrier = unsafe { Carrier::open_on(b.claim(2), list) }.unwrap();
        drop(carrier.close().unwrap());
        b.end(2);
        assert_eq!(b.kept(), 1);
    }

    /// Carriers opened, recorded, closed, sent and landed by threads that pass
    /// them on, over many frames: at the end every allocator made is back once.
    #[test]
    fn carriers_passed_between_threads_leak_no_allocator() {
        let b = bench!();
        let (b, landing) = (&b, &b.landing());
        let made = &AtomicU32::new(0);
        const FRAMES: u64 = 40;
        let (opened, opens) = std::sync::mpsc::channel::<Carrier>();
        let (closed, closes) = std::sync::mpsc::channel::<Recorded>();
        std::thread::scope(|s| {
            for _ in 0..3 {
                let opened = opened.clone();
                s.spawn(move || {
                    for frame in 1..=FRAMES {
                        for i in 0..3 {
                            let pooled = carriers_claim(b.home, frame, DIRECT, || {
                                made.fetch_add(1, Relaxed);
                                // SAFETY: plain object creation.
                                unsafe { b.device.CreateCommandAllocator(KINDS[DIRECT]) }
                            });
                            // SAFETY: a new list, which nothing else refers to.
                            let carrier = unsafe { Carrier::open_on(pooled.unwrap(), b.list()) }.unwrap();
                            // Some are let go of in the middle.
                            if (frame + i) % 7 != 0 {
                                opened.send(carrier).unwrap();
                            }
                        }
                    }
                });
            }
            drop(opened);
            s.spawn(move || {
                for carrier in opens {
                    // SAFETY: an open list this thread alone records into.
                    unsafe { carrier.record().unwrap().list().OMSetStencilRef(1) };
                    closed.send(carrier.close().unwrap()).unwrap();
                }
            });
            s.spawn(move || {
                let mut value = 0;
                while let Ok(first) = closes.recv() {
                    value += 1;
                    let batch = std::iter::once(first).chain(closes.try_iter().take(3)).collect();
                    b.send(landing, batch, value);
                    landing.landed();
                }
                b.wait(value);
                landing.landed();
            });
        });
        assert!(landing.landed().is_empty());
        b.end(FRAMES);
        let kept = b.home.free();
        assert_eq!(kept[DIRECT].len(), made.load(Relaxed) as usize);
        let mut seen = std::collections::HashSet::new();
        for p in &kept[DIRECT] {
            assert!(seen.insert(Arc::as_ptr(p)), "given back twice");
            assert_eq!(Arc::strong_count(p), 1);
            assert!(!p.recording.load(Relaxed));
            let state = lock(p);
            assert_eq!((state.leases, state.taken), (0, false));
        }
    }

    /// A host list as a carrier: opened once, two title recordings made in it
    /// by two threads with no reset or close between them, closed by a third.
    /// Its allocator is the carriers', kept from every reset until the lease
    /// goes, which is after the card has run the list.
    #[test]
    fn carried_list_takes_segments_from_threads_in_turn_with_one_reset_and_close() {
        use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
        let b = bench!();
        let b = &b;
        let gate = b.gate();
        let list = b.list();
        let pooled = b.claim(3);
        let allocator = Arc::downgrade(&pooled);
        let lease = std::thread::scope(|s| s.spawn(|| open_carried_on(pooled, &list).unwrap()).join().unwrap());
        // While it is open no other carrier of the frame records from its
        // allocator, whichever thread asks.
        let other = std::thread::scope(|s| s.spawn(|| b.claim(3)).join().unwrap());
        assert!(!std::ptr::eq(Arc::as_ptr(&other), allocator.as_ptr()));
        drop(Lease { pooled: other, recording: AtomicBool::new(true) });
        // Two segments: the second sets nothing the first set again, and
        // records on with the state the list has.
        for reference in [1, 2] {
            std::thread::scope(|s| {
                s.spawn(|| {
                    // SAFETY: an open list with one writer at a time.
                    unsafe {
                        if reference == 1 {
                            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
                            list.OMSetBlendFactor(Some(&[0.5; 4]));
                        }
                        list.OMSetStencilRef(reference);
                    }
                });
            });
        }
        // SAFETY: the open list, no writer left.
        std::thread::scope(|s| s.spawn(|| unsafe { list.Close() }.unwrap()).join().unwrap());
        assert!(allocator.upgrade().unwrap().recording.load(Relaxed), "open: no other list records from it");
        lease.closed();
        // Closed: the frame's next carrier may follow on the same allocator.
        assert!(!allocator.upgrade().unwrap().recording.load(Relaxed));
        use windows::core::Interface;
        b.execute(&[Some(list.cast().unwrap())], 1).unwrap();
        // The frame is over: the other allocator is reset, this one is not.
        b.end(3);
        b.assert_leased(&allocator);
        assert_eq!(b.kept(), 1);
        gate.open();
        b.wait(1);
        // The holder says when its flight has landed, not the fence.
        b.assert_leased(&allocator);
        std::thread::scope(|s| s.spawn(move || drop(lease)).join().unwrap());
        assert_eq!(b.kept(), 2);
        // SAFETY: plain query.
        assert!(unsafe { b.device.GetDeviceRemovedReason() }.is_ok());
    }

    /// The leases of the lists there are already: opened on one thread's
    /// allocators, closed on a second, let go on a third after the first ended.
    #[test]
    fn thread_lease_still_outlives_its_thread_and_returns_once() {
        let b = bench!();
        let b = &b;
        let lease = std::thread::scope(|s| {
            s.spawn(|| {
                let mut mine = Taken::at(1);
                // SAFETY: plain object creation.
                let make = || unsafe { b.device.CreateCommandAllocator(KINDS[DIRECT]) };
                let p = take_from(b.home, DIRECT, true, make).unwrap();
                assert!(claim(&p, 1));
                mine.by_kind[DIRECT].push(p.clone());
                let list = b.list();
                // SAFETY: a closed list, onto an allocator claimed for it.
                let (lease, ()) = record_on(p, |a| unsafe { list.Reset(a, None) }).unwrap();
                assert!(mine.claimed(DIRECT, 1).is_none(), "one list records on it at a time");
                // SAFETY: the open list.
                unsafe { list.Close() }.unwrap();
                std::thread::scope(|s| s.spawn(|| lease.closed()).join().unwrap());
                let next = mine.claimed(DIRECT, 1).expect("closed elsewhere: free for the next");
                drop(Lease { pooled: next, recording: AtomicBool::new(true) });
                lease
            }).join().unwrap()
        });
        assert_eq!(b.kept(), 0, "its thread ended, its list may still run");
        std::thread::scope(|s| s.spawn(move || drop(lease)).join().unwrap());
        assert_eq!(b.kept(), 1);
    }

    #[test]
    fn draining_allocators_keeps_the_per_kind_vector_allocation() {
        let mut allocators = Vec::with_capacity(8);
        allocators.extend([1, 2, 3]);
        let allocation = allocators.as_ptr();
        let capacity = allocators.capacity();
        let mut released = Vec::new();

        drain_preserving_capacity(&mut allocators, |allocator| released.push(allocator));

        assert_eq!(released, [1, 2, 3]);
        assert!(allocators.is_empty());
        assert_eq!(allocators.as_ptr(), allocation);
        assert_eq!(allocators.capacity(), capacity);
    }
}

impl Taken {
    const fn at(frame: u64) -> Self {
        Taken { frame, by_kind: [const { Vec::new() }; 3] }
    }

    /// One of them no list is recording on, claimed.
    fn claimed(&self, kind: usize, frame: u64) -> Option<Arc<Pooled>> {
        self.by_kind[kind].iter().rev().find(|p| claim(p, frame)).cloned()
    }

    /// The frame moved on (or the thread ends): its allocators take no
    /// more lists, and those with no lease out are reset.
    fn let_go(&mut self) {
        for kind in &mut self.by_kind {
            drain_preserving_capacity(kind, |pooled| {
                let mut state = lock(&pooled);
                state.taken = false;
                if state.leases == 0 {
                    drop(state);
                    free(pooled);
                }
            });
        }
    }
}

impl Drop for Taken {
    fn drop(&mut self) {
        self.let_go();
    }
}

thread_local! {
    static TAKEN: RefCell<Taken> = const { RefCell::new(Taken::at(0)) };
}

/// Opens a list on an allocator of `kind` of this thread's (`with` resets a
/// list onto it, or makes one on it): the lease it holds, and what `with`
/// gave.
fn open_with<T>(
    kind: usize,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let frame = crate::queue::presented();
    let pooled = TAKEN
        .try_with(|taken| -> windows::core::Result<Arc<Pooled>> {
            let mut taken = taken.borrow_mut();
            if taken.frame != frame {
                taken.let_go();
                taken.frame = frame;
            }
            match taken.claimed(kind, frame) {
                Some(p) => Ok(p),
                None => {
                    let p = take(kind, true)?;
                    claim(&p, frame);
                    taken.by_kind[kind].push(p.clone());
                    Ok(p)
                }
            }
        })
        .unwrap_or_else(|_| {
            // The thread is ending: one allocator for this list alone.
            let p = take(kind, false)?;
            claim(&p, frame);
            Ok(p)
        })?;
    record_on(pooled, with)
}

/// The lease of a list that `with` opens on the claimed `pooled`.
fn record_on<T>(
    pooled: Arc<Pooled>,
    with: impl FnOnce(&ID3D12CommandAllocator) -> windows::core::Result<T>,
) -> windows::core::Result<(Lease, T)> {
    let lease = Lease { pooled, recording: AtomicBool::new(true) };
    COUNTS[LISTS].fetch_add(1, Relaxed);
    let made = with(&lease.pooled.allocator)?;
    Ok((lease, made))
}

/// Claims `pooled` for a list to record on, if none is recording on it.
fn claim(pooled: &Pooled, frame: u64) -> bool {
    if pooled.recording.load(Relaxed) || pooled.recording.swap(true, Acquire) {
        return false;
    }
    let mut state = lock(pooled);
    state.leases += 1;
    if state.frame != frame {
        state.frame = frame;
        COUNTS[USED].fetch_add(1, Relaxed);
    }
    true
}

/// A reset allocator of `kind`, kept or made, taken by a thread (`taken`)
/// or by one list alone.
fn take(kind: usize, taken: bool) -> windows::core::Result<Arc<Pooled>> {
    take_from(&HOME, kind, taken, || make_allocator(kind))
}

fn make_allocator(kind: usize) -> windows::core::Result<ID3D12CommandAllocator> {
    let Some(host) = crate::host::host() else {
        return Err(windows::core::Error::empty());
    };
    crate::made::at(if kind == COPY { "copy command allocator" } else { "command allocator" }, 0);
    // SAFETY: plain object creation.
    unsafe { host.device.CreateCommandAllocator(KINDS[kind]) }
}

fn take_from(
    home: &'static Home,
    kind: usize,
    taken: bool,
    make: impl FnOnce() -> windows::core::Result<ID3D12CommandAllocator>,
) -> windows::core::Result<Arc<Pooled>> {
    let kept = home.free()[kind].pop();
    let pooled = match kept {
        Some(p) => p,
        None => {
            let allocator = make()?;
            COUNTS[ALIVE].fetch_add(1, Relaxed);
            Arc::new(Pooled {
                allocator,
                kind,
                home,
                recording: AtomicBool::new(false),
                resets: AtomicU32::new(0),
                state: Mutex::default(),
            })
        }
    };
    lock(&pooled).taken = taken;
    Ok(pooled)
}

// The host's lists take the carriers' allocators through [`open_carried`] and
// keep their own flights. A carrier that owns its list from its opening to
// its landing is opened by the tests alone so far, on a device of their own.
#[allow(dead_code)]
pub(crate) mod carrier {
    use std::mem::ManuallyDrop;

    use super::*;

    /// An open list and the lease of its allocator. Whoever has the value has
    /// the list: it may be opened, recorded into and closed on different
    /// threads. Dropped open, it closes the list first, so that its allocator
    /// is never reset under a recording.
    pub(crate) struct Carrier {
        /// None once closed ([`Self::close`]).
        open: Option<Recorded>,
        /// A thread records into it ([`Self::record`]).
        writing: AtomicBool,
    }

    /// The right to record into a [`Carrier`], one at a time. It stays on the
    /// thread that took it.
    pub(crate) struct Recorder<'a> {
        carrier: &'a Carrier,
        _thread: std::marker::PhantomData<*const ()>,
    }

    /// A closed carrier. The list can only be had to send it
    /// ([`Landing::send`]), which keeps the lease until the card is done;
    /// dropped instead, it was never sent and its allocator goes back at once.
    pub(crate) struct Recorded {
        list: ID3D12GraphicsCommandList,
        lease: Lease,
    }

    /// What was sent to one host queue and has not landed. Dropped, it gives
    /// back none of that: end it with [`Self::shut_down`] once the queue has
    /// run.
    pub(crate) struct Landing {
        /// The queue's.
        fence: ID3D12Fence,
        line: Mutex<Line>,
    }

    struct Line {
        sent: u64,
        flights: Vec<Flight>,
    }

    /// Lists sent together. Dropped, it gives nothing back; only
    /// [`Landing::landed`] takes the lists out.
    struct Flight {
        number: u64,
        /// The fence's value from which the card is done with them.
        after: u64,
        batch: ManuallyDrop<Vec<Recorded>>,
    }

    /// No value of a fence: not sent yet, or it is not known when the card is
    /// done. A removed device's fence reads the same and says as little.
    const UNKNOWN: u64 = u64::MAX;

    impl Carrier {
        /// Opens `list`. Its earlier submission need not have finished.
        ///
        /// # Safety
        ///
        /// `list` is a closed list of the host device, of `kind`, and the
        /// carrier has it alone: it is a COM reference, and through any other
        /// one to the same list nothing is recorded, closed, reset or sent
        /// until the list is given back ([`Landing::landed`]) or what holds it
        /// (the carrier, then its [`Recorded`]) is dropped unsent.
        pub(crate) unsafe fn open(kind: usize, list: ID3D12GraphicsCommandList) -> windows::core::Result<Self> {
            let pooled = carriers_claim(&HOME, crate::queue::presented(), kind, || make_allocator(kind))?;
            // SAFETY: the caller's word for the list; the allocator is of the
            // host device and of `kind`, and was claimed just now.
            unsafe { Self::open_on(pooled, list) }
        }

        /// # Safety
        ///
        /// As [`Self::open`], for the device and the kind of `pooled`, which
        /// was claimed for this list.
        pub(super) unsafe fn open_on(pooled: Arc<Pooled>, list: ID3D12GraphicsCommandList) -> windows::core::Result<Self> {
            // SAFETY: a closed list nobody else uses, onto an allocator of its
            // type that was claimed for it: no other list is recording on it.
            let (lease, ()) = record_on(pooled, |allocator| unsafe { list.Reset(allocator, None) })?;
            Ok(Carrier { open: Some(Recorded { list, lease }), writing: AtomicBool::new(false) })
        }

        /// The right to record, or none while another holder has it.
        pub(crate) fn record(&self) -> Option<Recorder<'_>> {
            // Acquire and the Release at the end order one writer's commands
            // and its state after those of the writer before it.
            // (Made only on success: dropping one gives the right up.)
            (!self.writing.swap(true, Acquire))
                .then(|| Recorder { carrier: self, _thread: std::marker::PhantomData })
        }

        #[cfg(test)]
        pub(super) fn pooled(&self) -> &Arc<Pooled> {
            &self.open.as_ref().unwrap().lease.pooled
        }

        /// Closes the list; its allocator may take the next carrier of the
        /// frame. No [`Recorder`] can be left: each borrows the carrier.
        pub(crate) fn close(mut self) -> windows::core::Result<Recorded> {
            let recorded = self.open.take().expect("a carrier is closed once");
            recorded.close_list()?;
            Ok(recorded)
        }
    }

    impl Drop for Carrier {
        fn drop(&mut self) {
            if let Some(recorded) = self.open.take() {
                // Nothing of it is run, so an invalid recording is no matter.
                let _ = recorded.close_list();
            }
        }
    }

    impl Recorded {
        /// A list that fails to close records no more either.
        fn close_list(&self) -> windows::core::Result<()> {
            // SAFETY: an open list with no writer (the caller owns the carrier).
            let closed = unsafe { self.list.Close() };
            self.lease.closed();
            closed
        }
    }

    impl Recorder<'_> {
        /// The open list, to record into.
        ///
        /// # Safety
        ///
        /// The list is a COM reference, and a clone of it outlives every borrow
        /// the compiler sees. The caller keeps no clone past this recorder's
        /// end, gives none to another thread, and does not close or reset the
        /// list: [`Carrier::close`] does, with the lease.
        pub(crate) unsafe fn list(&self) -> &ID3D12GraphicsCommandList {
            &self.carrier.open.as_ref().expect("open while a recorder borrows it").list
        }
    }

    impl Drop for Recorder<'_> {
        fn drop(&mut self) {
            self.carrier.writing.store(false, Release);
        }
    }

    impl Landing {
        pub(crate) fn new(fence: ID3D12Fence) -> Self {
            Landing { fence, line: Mutex::new(Line { sent: 0, flights: Vec::new() }) }
        }

        fn line(&self) -> MutexGuard<'_, Line> {
            self.line.lock().unwrap_or_else(|e| e.into_inner())
        }

        /// Sends `batch` in order: `submit` gives its lists to the queue,
        /// signals the fence behind them and says with which value.
        ///
        /// The batch is in the line before `submit` runs. If that fails or
        /// panics, the card may have the lists all the same, so they are kept
        /// for good.
        ///
        /// # Safety
        ///
        /// The value is one the fence reaches only after the card has run every
        /// one of the lists, and `submit` keeps no clone of them.
        pub(crate) unsafe fn send(
            &self,
            batch: Vec<Recorded>,
            submit: impl FnOnce(&[Option<ID3D12CommandList>]) -> windows::core::Result<u64>,
        ) -> windows::core::Result<()> {
            let lists: smallvec::SmallVec<[_; 8]> = batch.iter().map(|r| Some(r.list.clone().into())).collect();
            let number = {
                let mut line = self.line();
                line.sent += 1;
                let number = line.sent;
                line.flights.push(Flight { number, after: UNKNOWN, batch: ManuallyDrop::new(batch) });
                number
            };
            let after = submit(&lists)?;
            // (It is still there: with no value known it cannot have landed.)
            if let Some(flight) = self.line().flights.iter_mut().find(|f| f.number == number) {
                flight.after = after;
            }
            Ok(())
        }

        /// Gives back what the fence says has run: the allocators to their
        /// pool, the closed lists to the caller to open again.
        pub(crate) fn landed(&self) -> Vec<ID3D12GraphicsCommandList> {
            // SAFETY: a plain query.
            self.landed_at(unsafe { self.fence.GetCompletedValue() })
        }

        pub(super) fn landed_at(&self, completed: u64) -> Vec<ID3D12GraphicsCommandList> {
            if completed == UNKNOWN {
                return Vec::new();
            }
            let done: Vec<_> = self.line().flights.extract_if(.., |f| f.after <= completed).collect();
            // An allocator's reset is the driver's: not under the lock.
            done.into_iter().flat_map(|f| ManuallyDrop::into_inner(f.batch)).map(|Recorded { list, lease }| {
                drop(lease);
                list
            }).collect()
        }

        /// The end of the queue: gives back what has run, as [`Self::landed`].
        /// It does not wait, so the caller does first; what the fence has not
        /// reached by now is kept for good.
        pub(crate) fn shut_down(self) -> Vec<ID3D12GraphicsCommandList> {
            self.landed()
        }
    }

    impl Drop for Landing {
        fn drop(&mut self) {
            let line = self.line.get_mut().unwrap_or_else(|e| e.into_inner());
            let lists: usize = line.flights.iter().map(|f| f.batch.len()).sum();
            if lists != 0 {
                // [`Flight`] keeps them.
                tracing::warn!(lists, "command allocators: a queue ended with lists the card may still run; they are kept for good");
            }
        }
    }
}

/// An allocator of `kind` for a carrier opened in `frame`, claimed: one of the
/// carriers' no list is recording on, else another.
fn carriers_claim(
    home: &'static Home,
    frame: u64,
    kind: usize,
    make: impl FnOnce() -> windows::core::Result<ID3D12CommandAllocator>,
) -> windows::core::Result<Arc<Pooled>> {
    let carriers = || home.carriers.lock().unwrap_or_else(|e| e.into_inner());
    let (found, _past) = {
        let mut now = carriers();
        // A thread that read the frame before another moved it on does not
        // move it back.
        let past = (frame > now.frame).then(|| std::mem::replace(&mut *now, Taken::at(frame)));
        (now.claimed(kind, now.frame), past)
    };
    // (`_past` lets the earlier frame's go here, with the lock given up.)
    if let Some(found) = found {
        return Ok(found);
    }
    let pooled = take_from(home, kind, true, make)?;
    claim(&pooled, frame);
    carriers().by_kind[kind].push(pooled.clone());
    Ok(pooled)
}

/// Opens the closed list `list`, of `kind`, as a carrier's: on one of the
/// frame's allocators for carriers, which belong to no thread, so the list may
/// be recorded into by one thread after another and stay open past the
/// thread that opened it. The lease it holds until its recording is done
/// with, as [`open`]'s: whoever has the list keeps it until the card has run
/// what was recorded, and lets one thread at a time record.
pub(crate) fn open_carried(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    let pooled = carriers_claim(&HOME, crate::queue::presented(), kind, || make_allocator(kind))?;
    open_carried_on(pooled, list)
}

/// [`open_carried`] on `pooled`, claimed for this list.
fn open_carried_on(pooled: Arc<Pooled>, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type that was
    // claimed for it: no other list is recording on it.
    record_on(pooled, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// Opens the closed list `list`, of `kind`, for recording on one of this
/// thread's allocators: the lease it holds until its recording is done
/// with. The list's earlier submission need not have finished.
pub(crate) fn open(kind: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<Lease> {
    // SAFETY: a closed list of ours, onto an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { list.Reset(allocator, None) }).map(|(lease, ())| lease)
}

/// A new list of `kind`, open for recording on one of this thread's
/// allocators, and its lease.
pub(crate) fn create(kind: usize, device: &ID3D12Device) -> windows::core::Result<(Lease, ID3D12GraphicsCommandList)> {
    // SAFETY: plain object creation, on an allocator of its type no other
    // list is recording on.
    open_with(kind, |allocator| unsafe { device.CreateCommandList(0, KINDS[kind], allocator, None) })
}

/// A new list of `kind`, closed, on no allocator ([`open`] opens it).
pub(crate) fn closed_list(kind: usize, device: &ID3D12Device) -> windows::core::Result<ID3D12GraphicsCommandList> {
    use windows::core::Interface;
    // SAFETY: plain object creation.
    unsafe { device.cast::<ID3D12Device4>()?.CreateCommandList1(0, KINDS[kind], D3D12_COMMAND_LIST_FLAG_NONE) }
}

const USED: usize = 0;
const RESET: usize = 1;
const LISTS: usize = 2;
const SKIPPED: usize = 3;
const ALIVE: usize = 4;
const RETIRED: usize = 5;
/// Since the last report: allocators a list was opened on in a frame
/// (counted once a frame each), allocator resets, lists opened on them,
/// host lists a submission did not send as they held nothing
/// ([`skipped`]); allocators alive; and, since the start, allocators
/// released for their age ([`retires`]).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// A submission did not send a host list: it was given back with nothing
/// recorded since (a title list submitted again with no reset).
pub(crate) fn skipped() {
    COUNTS[SKIPPED].fetch_add(1, Relaxed);
}

/// Since the last report (diagnostics): host lists sent that hold no work
/// by `crate::host::HostList::untouched` (no draw, dispatch, copy, clear,
/// texture state or bottom-of-pipe write; barriers on no texture and state
/// alone do not count).
#[cfg(feature = "diagnostics")]
static UNTOUCHED: AtomicU64 = AtomicU64::new(0);

/// A host list with no work by that measure was sent (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn sent_untouched() {
    UNTOUCHED.fetch_add(1, Relaxed);
}

/// The report's line, per frame (every build, beside the host objects
/// made).
pub(crate) fn log(frames: f64) {
    let [used, reset, lists, skipped] = [USED, RESET, LISTS, SKIPPED].map(|i| COUNTS[i].swap(0, Relaxed));
    let free = HOME.free().iter().map(Vec::len).sum::<usize>();
    #[cfg(feature = "diagnostics")]
    let untouched = format!(
        "; host lists sent that hold no work (no draw, dispatch, copy, clear, texture state or bottom-of-pipe write) {:.1}",
        UNTOUCHED.swap(0, Relaxed) as f64 / frames
    );
    #[cfg(not(feature = "diagnostics"))]
    let untouched = "";
    tracing::debug!(
        "command allocators a frame: {:.1} recorded into, {:.1} lists opened on them ({:.1} an allocator), {:.1} reset; \
         {} alive, {free} of them reset and free, {} released for their age since the start; host lists not sent as \
         they held nothing {:.1}{untouched}",
        used as f64 / frames,
        lists as f64 / frames,
        lists as f64 / used.max(1) as f64,
        reset as f64 / frames,
        COUNTS[ALIVE].load(Relaxed),
        COUNTS[RETIRED].load(Relaxed),
        skipped as f64 / frames,
    );
}
