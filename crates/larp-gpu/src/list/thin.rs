//! List calls that only write down their arguments (`LARP_DEFER_LISTS=1`);
//! what they mean is worked out by threads of ours, beside the title's.
//!
//! Why: the title's render workers spend most of their time inside our
//! translation of its list calls. An xperf at a heavy spot (12/07,
//! larp-r4-720p): six recording threads about 55% busy each, 72% of their
//! time inside larp and the driver below it, 28% in the title's own code;
//! the title's submitting thread hands them a phase of work and waits for
//! all of them (66% of its time), so the frame is that loop, while the rest
//! of a 36-thread processor sits idle. On the console such a call writes a
//! few words into the list's memory and the card reads them when the list
//! runs. So it is here now: a call appends its arguments (and copies of what
//! they point at) to a stream of words; threads of ours run the stream, call
//! by call and in order, through the list methods there were before, on a
//! list of ours ([`Recording::back`]) the title never sees. They begin while
//! the title still records (every [`CHUNK`] words are handed over), many
//! lists at a time. A submission waits until its lists are translated
//! (`crate::queue` takes the lists of ours in their place).
//!
//! The design is ReVictory's thin lists (`victory_gpu::list::thin`), made
//! for larp's lists without its line of submissions: the title's submitting
//! thread waits at its submission, and translates the list itself if no
//! thread of ours has begun it.
//!
//! What may be looked at later than before, and why that is all right: all
//! that the console's card looks at when the list runs (descriptor heaps,
//! tables, constants, upload memory, indirect arguments) must stay as it is
//! until the list has run. What D3D12 reads at the call is copied at the
//! call: the arrays and structures passed, and the render target, depth and
//! clear views, whose slots may be written again right after. What the
//! title's thread told us just before the call (a table it filled,
//! `crate::tablefill::noted`; a root view's size, `crate::rootsize`) is
//! taken at the call. A rewrite of a global block's table, once a frame,
//! excludes draws taking snapshots of that table until the rewrite ends
//! ([`drain`]). The rewrite puts a null entry there for a moment.
//!
//! A method not written down here still works: its function reaches the
//! list through `with_state` / `recording_host`, which wait until the stream so
//! far is translated and give it the list of ours ([`for_external`]).
//!
//! `LARP_DEFER_LISTS=auto`: lists are written down, and whether threads of
//! ours or the title's own translate them is tried and chosen while the
//! title runs ([`adapt`]).
//!
//! Size translators against their own affinity and yield to streaming bursts.

use super::*;
use crate::host::{STREAM_TOPOLOGY, WorkerCpus};
use crate::perf_flags::default_on_flag;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use crate::draw::{IndexView, VertexView};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

/// Words after which a stream is handed to the translating threads (384:
/// the best of 128, 384, 1024 and 4096 at a heavy spot).
const CHUNK: usize = 384;

fn chunk() -> usize {
    CHUNK
}

/// Translating threads with a lock of their own of each table ([`LOCKS`]);
/// more share the last.
const MOST_THREADS: usize = 32;

/// Whether list calls are only written down (`LARP_DEFER_LISTS=1`, with a
/// host device).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("LARP_DEFER_LISTS").ok().map(|v| v.trim().to_ascii_lowercase());
        let auto = asked.as_deref() == Some("auto");
        // Default ON in VODKA (benchmarked +6.8% city FPS, 100% GPU util); opt out via `LARP_DEFER_LISTS=0`/`off`.
        let enabled = match asked.as_deref() {
            Some("0" | "off" | "false" | "no") => false,
            _ => true,
        };
        if !enabled {
            return false;
        }
        // Asked for but no host device yet: said, so a tester does not take a run without it
        // for one with it (jfm1894 on #3863; every caller today comes after the device).
        if crate::host::host().is_none() {
            tracing::warn!(asked = asked.as_deref(), "LARP_DEFER_LISTS asked for before the host device was made: off for this run");
            return false;
        }
        let _ = AUTO.set(auto);
        start();
        true
    })
}

mod adapt;
mod trace;
use trace::RecordingTrace;

/// Which title recordings share a host list (a carrier,
/// `crate::host::carriers_on`), decided where their order is first known:
/// when their submission arrives ([`Batch::close`]).
///
/// A recording no thread of ours has begun by then is *free*: it goes behind
/// the one before it in the submission, into the same list of ours, as long
/// as that one is free too or was translated before and left its list open
/// for it (`crate::list::close_tail`). So that most are free, a recording of
/// less than a chunk is not handed to the threads when the title closes it but
/// held for its submission ([`Limits::small_words`]); a larger one starts as
/// before, while the title still records, and the wait for it stays short.
/// A run of free recordings is one job for one thread, the next run another's.
///
/// Never placed with another: a recording a thread is at, one the submission
/// names twice (the host runs its list again), and one with a wait for a
/// memory value, a bottom-of-pipe write a queue may wait for or a wait for
/// earlier work ([`carrier_breaker`]): their host lists end fence groups, are
/// held by the queue or are taken again. One of those met only at translation
/// (a slot first named by a wait in between) parts the carrier there
/// (`crate::list::carrier_goes_on`). A carrier is one of the lists a submission
/// names, so a queue that sends a submission in groups parts it between
/// carriers and never inside one.
///
/// A recording is placed by one submission ([`Recording::placer`]). Another
/// that names it meanwhile (the title submits a list again while the first
/// submission is still being translated) changes nothing of it: not its
/// chain, not its place among the queued, and it does not look at its list
/// of ours, which a thread may be translating into. It waits until the first
/// is through with the whole list the recording is in, then names that list
/// as any submission names a list taken before.
///
/// So that such waits never form a ring, submissions place one at a time
/// and in the order they are finished in ([`Order`]): a submission waits only
/// for ones placed before it, and none of those is finished behind it. And a
/// submission is through with its recordings only when the queue has taken
/// their lists ([`Placing`]), not when they are translated: until then a list
/// of its that goes to the queue open (`LARP_DEFER_CLOSE`) is no other's to
/// go on in.
mod carriers {
    use super::*;

    pub(super) fn on() -> bool {
        crate::host::carriers_on()
    }

    /// What is held for its submission, and how much one host list takes.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) struct Limits {
        /// `LARP_CARRIER_SMALL_WORDS`: a recording of at most so many words
        /// when the title closes it, none of them handed over yet, is held
        /// for its submission. At most a chunk (a longer one was handed over
        /// at its first chunk); 0 holds none.
        pub(super) small_words: usize,
        /// `LARP_CARRIER_MAX_WORDS`: the words of title recordings one host
        /// list takes. A host list's command memory is its allocator's until
        /// that is reset, and under Wine the driver keeps each command
        /// buffer's peak: no list grows past what a large title list asks.
        pub(super) max_words: u64,
        /// `LARP_CARRIER_MAX_SEGMENTS`: the title recordings one host list
        /// takes (1: each has its own).
        pub(super) max_segments: u32,
        /// `LARP_CARRIER_RUN_WORDS`: the words below which a run of free
        /// recordings is not shared out among several threads: each part is
        /// another host list.
        pub(super) run_words: u64,
    }

    impl Limits {
        pub(super) const DEFAULT: Limits =
            Limits { small_words: CHUNK, max_words: 8192, max_segments: 32, run_words: 1536 };

        pub(super) fn from(asked: impl Fn(&str) -> Option<String>) -> Self {
            let number = |name: &str| asked(name).and_then(|v| v.trim().parse::<u64>().ok());
            let d = Self::DEFAULT;
            Limits {
                small_words: number("LARP_CARRIER_SMALL_WORDS").map_or(d.small_words, |n| n.min(CHUNK as u64) as usize),
                max_words: number("LARP_CARRIER_MAX_WORDS").map_or(d.max_words, |n| n.clamp(CHUNK as u64, 1 << 20)),
                max_segments: number("LARP_CARRIER_MAX_SEGMENTS").map_or(d.max_segments, |n| n.clamp(1, 1024) as u32),
                run_words: number("LARP_CARRIER_RUN_WORDS").map_or(d.run_words, |n| n.max(1)),
            }
        }
    }

    pub(super) fn limits() -> &'static Limits {
        static LIMITS: OnceLock<Limits> = OnceLock::new();
        LIMITS.get_or_init(|| {
            let limits = Limits::from(|name| std::env::var(name).ok());
            if on() {
                tracing::info!(
                    small_words = limits.small_words,
                    max_words = limits.max_words,
                    max_segments = limits.max_segments,
                    run_words = limits.run_words,
                    "carriers: recordings of up to small_words are held for their submission; a host list takes up to \
                     max_segments of them and max_words (LARP_CARRIER_SMALL_WORDS, LARP_CARRIER_MAX_WORDS, \
                     LARP_CARRIER_MAX_SEGMENTS, LARP_CARRIER_RUN_WORDS)"
                );
            }
            limits
        })
    }

    /// The most words a recording closed with nothing handed over may have
    /// to be held for its submission; none where none is held.
    pub(super) fn hold_limit() -> Option<usize> {
        (on() && deferring()).then(|| limits().small_words).filter(|&words| words != 0)
    }

    pub(super) const HELD: usize = 0;
    pub(super) const JOINED: usize = 1;
    pub(super) const TAILS: usize = 2;
    pub(super) const PARTED: usize = 3;
    pub(super) const UNUSED: usize = 4;
    /// Since the last asking: recordings held for their submission, those
    /// placed behind another in its list, those of them behind one translated
    /// before, those parted from their carrier at translation, and lists left
    /// open that nothing followed in.
    static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

    pub(super) fn count(which: usize, n: u64) {
        COUNTS[which].fetch_add(n, Relaxed);
    }

    pub(super) fn counts() -> [u64; 5] {
        COUNTS.each_ref().map(|c| c.swap(0, Relaxed))
    }

    /// A slot of a submission, as the placing sees it.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(super) enum Slot {
        /// It names a list by itself: one recorded directly, a recording a
        /// thread of ours is at or has finished and closed, one named twice,
        /// one that ends a fence group or waits.
        Alone,
        /// A recording that holds nothing: no list of ours, and it parts
        /// nothing.
        Empty,
        /// A recording translated before, its list of `kind` left open with
        /// `words` in it.
        Tail { words: u64, kind: u32 },
        /// A recording of `words`, for a list of `kind`, that no thread has
        /// begun.
        Free { words: u64, kind: u32 },
    }

    /// Free recordings that go into one host list, in the submission's order:
    /// the slots of them, and the slot of the open list they go on in (none:
    /// the first of them opens one).
    #[derive(Debug, PartialEq)]
    pub(super) struct Run {
        pub(super) onto: Option<usize>,
        pub(super) slots: Vec<usize>,
    }

    /// Places the free recordings of a submission. Each is in one run, the
    /// runs and the slots of each in the submission's order, and a run's slots
    /// have only empty ones between them. `parts`: the threads that may each
    /// take a run.
    pub(super) fn plan(slots: &[Slot], limits: &Limits, parts: u64) -> Vec<Run> {
        let free: u64 = slots.iter().map(|s| if let Slot::Free { words, .. } = s { *words } else { 0 }).sum();
        // The words one thread translates into a list before the next
        // recording begins another, for another thread.
        let target = (free / parts.max(1)).max(limits.run_words).min(limits.max_words);
        let mut runs: Vec<Run> = Vec::new();
        // The run being filled: its kind, the words it translates, and the
        // words and recordings of its host list.
        let mut open: Option<(u32, u64, u64, u32)> = None;
        // The open list just before: its slot, kind and words.
        let mut tail: Option<(usize, u32, u64)> = None;
        for (i, slot) in slots.iter().enumerate() {
            match *slot {
                Slot::Empty => {}
                Slot::Alone => (open, tail) = (None, None),
                Slot::Tail { words, kind } => (open, tail) = (None, Some((i, kind, words))),
                Slot::Free { words, kind } => {
                    let tail = tail.take();
                    if let Some((run_kind, run_words, list_words, list_segments)) = &mut open
                        && *run_kind == kind
                        && *run_words + words <= target
                        && *list_words + words <= limits.max_words
                        && *list_segments < limits.max_segments
                    {
                        *run_words += words;
                        *list_words += words;
                        *list_segments += 1;
                        runs.last_mut().expect("an open run").slots.push(i);
                        continue;
                    }
                    let onto = tail.filter(|&(_, tail_kind, tail_words)| {
                        tail_kind == kind && tail_words + words <= limits.max_words && limits.max_segments > 1
                    });
                    let (list_words, list_segments) = onto.map_or((words, 1), |(_, _, tail_words)| (tail_words + words, 2));
                    open = Some((kind, words, list_words, list_segments));
                    runs.push(Run { onto: onto.map(|(slot, ..)| slot), slots: vec![i] });
                }
            }
        }
        runs
    }
}

/// Since the last asking: [`carriers`]' counts.
pub(super) fn carrier_counts() -> [u64; 5] {
    carriers::counts()
}

/// Whether a call written down keeps its recording out of a carrier
/// ([`carriers`]): a wait for a memory value (the list is cut there and the
/// queue holds what follows), a wait for earlier work (a submission that
/// names the list again runs the wait again), and a bottom-of-pipe write of
/// a value that a wait has named (its host list ends there, with a fence
/// signal behind it; `waited` says whether one has). The clocks and the
/// values no queue waits for count when their flight has run and end
/// nothing.
#[inline]
fn carrier_breaker(op: u64, args: &[u64], waited: impl FnOnce(u64, usize) -> bool) -> bool {
    const CLOCKS: std::ops::RangeInclusive<u64> = 1..=2;
    match op {
        plain_op::WAIT_VALUE | plain_op::WAIT_VALUE64 | plain_op::SYNC_WAIT => true,
        plain_op::WRITE32 => waited(word(args, 0), 4),
        // (address, value, flush, flags)
        plain_op::WRITE64 => !CLOCKS.contains(&(word(args, 3) & 0xffff_ffff)) && waited(word(args, 0), 8),
        _ => false,
    }
}

/// [`carrier_breaker`]'s `waited`, as `super::write_value` asks it at
/// translation. Asked only where recordings are placed: without carriers a
/// value write takes no lock at the title's call, as before.
#[cold]
fn write_waited(address: u64, bytes: usize) -> bool {
    address != 0 && carriers::on() && crate::host::late() && super::waited(address, bytes)
}

/// `LARP_DEFER_LISTS=auto` ([`adapt`]).
static AUTO: OnceLock<bool> = OnceLock::new();
/// Whether threads of ours translate what is handed over now (always with
/// `LARP_DEFER_LISTS=1`; as [`adapt`] decides with `auto`).
static DEFERRING: AtomicBool = AtomicBool::new(true);
static ADAPT: Mutex<Option<adapt::Adapt>> = Mutex::new(None);

fn deferring() -> bool {
    DEFERRING.load(Relaxed)
}

/// A frame the title presented (`crate::host`'s meter): with
/// `LARP_DEFER_LISTS=auto`, tells [`adapt`], which may switch who translates.
pub(crate) fn frame(now: std::time::Instant) {
    if on() {
        scheduling_line(now);
        if let Some(shed) = adaptive_shed() {
            // Producers publish under DirectStorage/mip locks. Recount
            // sleepers here, outside those locks, even with no new lists.
            shed.observe(&stream());
            shed.wake_recovered(|| wake_takers(&READY, &WORK, || Reserve::ours().room_now()));
        }
    }
    if !AUTO.get().copied().unwrap_or(false) {
        return;
    }
    let mut adapt = held(&ADAPT);
    let adapt = adapt.get_or_insert_with(|| {
        tracing::info!("deferred lists (auto): trying threads of ours and the title's own in turn");
        adapt::Adapt::new(now)
    });
    let verdict = adapt.frame(now, crate::draw::drawn());
    DEFERRING.store(adapt.defer(), Relaxed);
    if let Some(v) = verdict {
        tracing::info!(
            ours = v.defer,
            pairs = v.pairs,
            ours_better_in = v.wins,
            score_ours_over_titles = format_args!("{:.3}", v.ratio),
            "deferred lists (auto): {} translate for the next {} s",
            if v.defer { "threads of ours" } else { "the title's threads" },
            v.pause().as_secs(),
        );
    }
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Calls COM `IUnknown::AddRef` (vtable slot 1) on a non-null object pointer.
///
/// # Safety
/// `ptr` must be null or point to a live COM `Object` whose vtable slot 1 is `AddRef`.
#[inline]
unsafe fn com_add_ref(ptr: This) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: every console/host COM object starts with a vtable pointer whose
    // slot 1 is `extern "system" fn(This) -> u32` (`AddRef`).
    let vtable = unsafe { (*ptr).table() };
    let add_ref: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(1)) };
    add_ref(ptr);
}

/// Calls COM `IUnknown::Release` (vtable slot 2) on a non-null object pointer.
///
/// # Safety
/// `ptr` must match a prior [`com_add_ref`] call on a live COM `Object`.
#[inline]
unsafe fn com_release(ptr: This) {
    if ptr.is_null() {
        return;
    }
    let vtable = unsafe { (*ptr).table() };
    let release: extern "system" fn(This) -> u32 = unsafe { std::mem::transmute(*vtable.add(2)) };
    release(ptr);
}

fn release_refs(refs: impl IntoIterator<Item = usize>) {
    for ptr in refs {
        // SAFETY: every entry came from `Front::retain`, which called `com_add_ref`.
        unsafe { com_release(ptr as This) };
    }
}

static EMPTY_LISTS_ELIDED: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)] // Available to the host's telemetry.
pub(crate) fn empty_lists_elided() -> u64 {
    EMPTY_LISTS_ELIDED.load(Relaxed)
}

const RETAIN_SLOTS: usize = 32;

/// Non-owning membership index. Pins move to Inner at each handover and
/// cannot be released while the front is still open. Never evict a key:
/// a collision or overflow must not acquire a second pin.
#[derive(Default)]
struct Retained {
    slots: [usize; RETAIN_SLOTS],
    overflow: Option<Box<crate::host::FastSet<usize>>>,
    overflow_active: bool,
}

impl Retained {
    #[inline]
    fn insert(&mut self, addr: usize) -> bool {
        debug_assert_ne!(addr, 0);
        if self.overflow_active {
            return self.overflow.as_mut().expect("active overflow set").insert(addr);
        }
        let start = addr >> 5;
        for i in 0..RETAIN_SLOTS {
            let slot = &mut self.slots[(start + i) & (RETAIN_SLOTS - 1)];
            if *slot == addr {
                return false;
            }
            if *slot == 0 {
                *slot = addr;
                return true;
            }
        }
        let set = self.overflow.get_or_insert_with(|| Box::new(crate::host::FastSet::default()));
        set.clear();
        set.extend(self.slots);
        set.insert(addr);
        self.overflow_active = true;
        true
    }

    #[inline]
    fn clear(&mut self) {
        self.slots = [0; RETAIN_SLOTS];
        self.overflow_active = false;
        if let Some(set) = &mut self.overflow {
            set.clear();
            if set.capacity() > 512 {
                self.overflow = None;
            }
        }
    }
}

/// What a title list keeps: the recording being written and its words not
/// handed over yet.
#[derive(Default)]
pub(super) struct Front {
    recording: Option<Arc<Recording>>,
    words: Vec<u64>,
    /// COM objects (`Pipeline`, `Resource`, `Heap`, `Signature`, ...) referenced
    /// by `words` that have been `AddRef`d on the title thread and will move
    /// into [`Recording`]'s `inner.refs` at [`Self::hand_over`].
    refs: Vec<usize>,
    retained: Retained,
    /// Any command whose translation could be observed outside this list.
    has_work: bool,
    /// Even a state-only prefix can have external work recorded on its back.
    handed_any: bool,
    closed: bool,
    submitted: bool,
    /// Blocks [`allocate_upload`] handed out while nothing was recorded (the
    /// list closed): kept until the next reset, as without the deferral.
    unrecorded: Vec<Vec<u8>>,
}

impl Drop for Front {
    fn drop(&mut self) {
        self.leave();
    }
}

impl Front {
    /// Pins a COM object pointer (`Pipeline`, `Resource`, `Heap`, `Signature`, ...)
    /// until this recording finishes translating or drops, preventing UAF on
    /// `larp-list-*` translator threads if the title frees the object early.
    #[inline]
    fn retain(&mut self, ptr: This) {
        if self.closed || self.recording.is_none() || ptr.is_null() {
            return;
        }
        let addr = ptr as usize;
        if !self.retained.insert(addr) {
            return;
        }
        // SAFETY: title is actively passing this COM pointer into a list call.
        unsafe { com_add_ref(ptr) };
        self.refs.push(addr);
    }

    fn clear_refs(&mut self) {
        self.retained.clear();
        release_refs(self.refs.drain(..));
        if self.refs.capacity() > 512 {
            self.refs = Vec::new();
        }
    }

    /// Lets go of the recording there is: one never submitted is not run
    /// any further (its calls are passed over).
    fn leave(&mut self) {
        if let Some(recording) = self.recording.take()
            && !self.submitted
        {
            recording.abandoned.store(true, Release);
        }
        // Only this unfinished chunk is still ours. Handed-off chunks move
        // out of self.words and their uploads belong to the translator.
        for (op, args) in commands(&self.words) {
            if op == UPLOAD {
                // SAFETY: allocate_upload records each owned box exactly once.
                unsafe { drop(Box::from_raw(args[0] as *mut Upload)) };
            } else if op == COPY_TEXTURE_SNAPSHOT {
                // SAFETY: copy_texture_region records each owned snapshot once.
                unsafe { drop(Box::from_raw(args[0] as *mut HairCopySnapshot)) };
            }
        }
        self.words.clear();
        self.clear_refs();
    }

    /// Begins a recording, with `pipeline` bound.
    pub(super) fn begin(&mut self, kind: u32, pipeline: This) {
        self.leave();
        if self.words.capacity() == 0 {
            self.words = take_word_buf();
        }
        let recording = Arc::new(Recording::new(kind));
        self.recording = Some(recording);
        self.unrecorded.clear();
        self.has_work = false;
        self.handed_any = false;
        self.closed = false;
        self.submitted = false;
        self.retain(pipeline);
        self.put([RESET, pipeline as u64]);
    }

    #[inline]
    fn put<const N: usize>(&mut self, mut command: [u64; N]) {
        const { assert!(N > 0) }
        if self.closed || self.recording.is_none() {
            return;
        }
        self.has_work |= !is_pure_state_op(command[0]);
        if carrier_breaker(command[0], &command[1..], write_waited)
            && let Some(recording) = &self.recording
        {
            recording.solo.store(true, Relaxed);
        }
        // Include the header in the same append. Only the following words count as arguments.
        command[0] |= (N as u64 - 1) << 16;
        self.words.extend_from_slice(&command);
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    /// [`Self::put`] of some words and then the bytes of some things.
    fn put_with(&mut self, op: u64, args: &[u64], blobs: &[&[u8]]) {
        if self.closed || self.recording.is_none() {
            return;
        }
        self.has_work |= !is_pure_state_op(op);
        let at = self.words.len();
        self.words.push(0);
        self.words.extend_from_slice(args);
        for blob in blobs {
            let from = self.words.len();
            self.words.resize(from + blob.len().div_ceil(8), 0);
            // SAFETY: the words just made hold the bytes; plain data.
            unsafe {
                std::ptr::copy_nonoverlapping(blob.as_ptr(), self.words.as_mut_ptr().add(from).cast(), blob.len())
            };
        }
        let len = (self.words.len() - at - 1) as u64;
        self.words[at] = op | len << 16;
        if self.words.len() >= chunk() {
            self.hand_over();
        }
    }

    fn hand_over(&mut self) {
        let Some(recording) = &self.recording else { return };
        if self.words.is_empty() {
            return;
        }
        // Closed fronts will not record again until `begin()`; leave them empty
        // instead of holding a warm 5 KiB chunk buffer idle on every closed list.
        let words = if self.closed {
            std::mem::take(&mut self.words)
        } else {
            self.handed_any = true;
            std::mem::replace(&mut self.words, take_word_buf())
        };
        let word_count = words.len() as u64;
        let schedule = {
            let mut inner = held(&recording.inner);
            inner.chunks.push(words);
            inner.advance_by(&recording.handed_words, word_count);
            inner.advance(&recording.handed);
            // Keep the front's allocation warm. Membership spans chunks,
            // including pins that are now owned by the translator.
            inner.refs.append(&mut self.refs);
            let newly_scheduled = !std::mem::replace(&mut inner.scheduled, true);
            if newly_scheduled && let Some(t) = inner.trace_mut() {
                t.queued = Some(std::time::Instant::now());
            }
            newly_scheduled
        };
        if !schedule {
            // A thread (of ours, or the title's) is on it and takes this
            // chunk too, in order.
            return;
        }
        // Not deferring: translated here, at once, as without the deferral
        // ([`adapt`]). Not while this thread rewrites a global table: the
        // translation would wait for the rewrite it is inside.
        if translate_inline(deferring(), REWRITING.get(), stream_pressure) {
            recording.clone().run_guarded();
            return;
        }
        let reserve = Reserve::ours();
        if give(recording, &READY, reserve, || reserve.room_now()) {
            WORK.notify_one();
        }
    }

    fn close(&mut self) {
        self.close_holding(carriers::hold_limit());
    }

    /// [`Self::close`]. `hold`: a recording of at most so many words, none
    /// handed over yet, is not given to the threads now but kept whole for
    /// its submission, which places it ([`carriers`]).
    fn close_holding(&mut self, hold: Option<usize>) {
        if self.closed {
            return;
        }
        self.closed = true;
        let Some(recording) = &self.recording else { return };
        // RESET can emit a timestamp even before the first title command.
        // Decide before appending CLOSE, which could itself fill the chunk.
        if !self.has_work && !self.handed_any && !larp_tracy::ON && !crate::cardzones::times() {
            recording.mark_empty_done();
            give_back_to([std::mem::take(&mut self.words)], &WORDS);
            self.clear_refs();
            EMPTY_LISTS_ELIDED.fetch_add(1, Relaxed);
            return;
        }
        // Zero arguments. Hand over once, without taking a replacement buffer.
        self.words.push(CLOSE);
        if !self.handed_any && hold.is_some_and(|most| self.words.len() <= most) {
            // As a hand-over, with no thread told: whoever needs it first
            // takes it ([`Recording::claim`], [`Batch::place`]).
            let words = std::mem::take(&mut self.words);
            let count = words.len() as u64;
            let mut inner = held(&recording.inner);
            inner.chunks.push(words);
            inner.advance_by(&recording.handed_words, count);
            inner.advance(&recording.handed);
            inner.refs.append(&mut self.refs);
            inner.held = true;
            drop(inner);
            carriers::count(carriers::HELD, 1);
        } else {
            self.hand_over();
        }
        self.clear_refs();
    }
}

/// Streams' memory to use again.
static WORDS: Mutex<Pool> = Mutex::new(Pool::new());

/// The most bytes of streams [`WORDS`] keeps: a stream is usually made with
/// `chunk() + 256` words (5 KiB), so 1,024 of them are 5 MiB. Without a
/// ceiling in bytes, 1,024 streams grown to `16 * CHUNK` words would be kept
/// for good (48 MiB).
const POOL_BYTES: usize = 8 << 20;

/// Streams kept to use again, at most 1,024 and [`POOL_BYTES`].
struct Pool {
    streams: Vec<Vec<u64>>,
    bytes: usize,
}

impl Pool {
    const fn new() -> Self {
        Pool { streams: Vec::new(), bytes: 0 }
    }

    fn take(&mut self) -> Option<Vec<u64>> {
        let s = self.streams.pop()?;
        self.bytes -= s.capacity() * 8;
        Some(s)
    }

    /// Move a stream into the pool only if it fits.
    fn keep(&mut self, s: &mut Vec<u64>) {
        let bytes = s.capacity() * 8;
        if self.streams.len() < 1024 && s.capacity() <= 16 * CHUNK && self.bytes + bytes <= POOL_BYTES {
            s.clear();
            self.bytes += bytes;
            self.streams.push(std::mem::take(s));
        }
    }
}

/// Thread-local word-buffer cache so recording & translator threads recycle
/// 384-word chunks without hitting the global `WORDS` mutex on every hand-over.
const TLS_WORDS_MAX: usize = 8;
const TLS_WORDS_BATCH: usize = 4;

thread_local! {
    static TLS_WORDS: std::cell::RefCell<Vec<Vec<u64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_word_buf() -> Vec<u64> {
    if let Ok(Some(buf)) = TLS_WORDS.try_with(|c| c.borrow_mut().pop()) {
        return buf;
    }
    let mut pulled = [const { None }; TLS_WORDS_BATCH];
    let mut n = 0;
    {
        let mut pool = held(&WORDS);
        while n < TLS_WORDS_BATCH {
            if let Some(s) = pool.take() {
                pulled[n] = Some(s);
                n += 1;
            } else {
                break;
            }
        }
    }
    if n == 0 {
        return Vec::with_capacity(chunk() + 256);
    }
    let first = pulled[0].take().unwrap();
    if n > 1 {
        let _ = TLS_WORDS.try_with(|c| {
            let mut local = c.borrow_mut();
            for slot in &mut pulled[1..n] {
                if let Some(s) = slot.take() {
                    local.push(s);
                }
            }
        });
    }
    first
}

fn give_back(streams: Vec<Vec<u64>>) {
    give_back_to(streams, &WORDS);
}

fn give_back_to(mut streams: impl AsMut<[Vec<u64>]>, pool: &Mutex<Pool>) {
    let streams = streams.as_mut();
    if streams.is_empty() {
        return;
    }
    let mut streams = streams.iter_mut();
    let kept_local = TLS_WORDS.try_with(|c| {
        let mut local = c.borrow_mut();
        while local.len() < TLS_WORDS_MAX {
            let Some(s) = streams.next() else { break };
            if s.capacity() <= 16 * CHUNK {
                s.clear();
                local.push(std::mem::take(s));
            }
        }
    });
    if kept_local.is_ok() && streams.len() != 0 {
        let mut words = held(pool);
        // Rejected buffers stay in the caller's storage until after unlocking.
        for s in streams {
            words.keep(s);
        }
    }
}

/// Ready queue plus sleeping-worker count under one mutex so `hand_over()` and
/// `promote_pending()` skip `WakeConditionVariable` when every worker is busy
/// without any lost-wakeup window.
struct ReadyQueue {
    queue: VecDeque<Arc<Recording>>,
    idle: usize,
    /// Workers watching [`GIVEN`] instead of sleeping (`LARP_THIN_SPIN_US`).
    /// Each takes this lock and looks at the queue once more before it sleeps.
    spinning: usize,
    early_large: EarlyLarge,
}

/// Shared by all workers, so even concurrent picks alternate under READY.
#[derive(Clone, Copy)]
enum EarlyLarge {
    Off,
    Scan,
    Front,
}

impl ReadyQueue {
    const fn new() -> Self {
        Self { queue: VecDeque::new(), idle: 0, spinning: 0, early_large: EarlyLarge::Off }
    }

    /// Adapted from @Anon0ne (#3164). Only inspect atomics here: workers
    /// can already hold a recording's inner lock when they try READY.
    fn pick(&mut self, submitting: bool, by_size: bool) -> Option<Arc<Recording>> {
        if submitting || !by_size || matches!(self.early_large, EarlyLarge::Off) {
            return take_ready(&mut self.queue, submitting, by_size);
        }
        if matches!(self.early_large, EarlyLarge::Front) || self.queue.len() < 2 {
            self.early_large = EarlyLarge::Scan;
            return self.queue.pop_front();
        }

        let mut best = 0;
        let mut front = 0;
        let mut largest = 0;
        for (i, r) in self.queue.iter().take(8).enumerate() {
            if r.demanded() {
                return self.queue.pop_front();
            }
            let words = r.remaining_work();
            if i == 0 {
                front = words;
            } else if words >= 1536 && words / 2 >= front && words > largest && !r.abandoned.load(Acquire) {
                best = i;
                largest = words;
            }
        }
        if best == 0 {
            return self.queue.pop_front();
        }
        self.early_large = EarlyLarge::Front;
        self.queue.remove(best)
    }

    /// An entry was just queued: whether a sleeping worker has to be woken for
    /// it. Not while a spinning worker is there for every entry: each leaves
    /// its spin under this lock and takes an entry before it could sleep, so
    /// none is left behind, also when its time runs out right now.
    fn given(&self) -> bool {
        if self.spinning != 0 {
            GIVEN.fetch_add(1, Release);
        }
        self.idle != 0 && self.queue.len() > self.spinning
    }

    /// [`Self::given`] under a cap on speculative translation ([`Reserve`]):
    /// a sleeping worker is woken only for an entry one may take now, which
    /// is one asked for (`demanded`) or any while there is `room`. An entry
    /// left without a wake is taken by the worker whose end makes the room:
    /// each looks at the queue again when it lets go of its place.
    ///
    /// In a streaming burst one is told all the same, as before the cap: it
    /// then sleeps with a time limit, and so sees the burst's end.
    fn given_reserved(&self, demanded: bool, room: impl FnOnce() -> Room) -> bool {
        self.given() && (demanded || room().takes())
    }

    /// Under a cap on speculative translation ([`Reserve`]): the sleeping
    /// workers to wake for what is queued now, one for each entry a worker may
    /// take: all that are asked for, and of the others as many as `room`.
    /// Counted anew from the queue each time, so a wake left out before is
    /// made up for here. In a streaming burst one more, for what is left
    /// ([`Self::given_reserved`]).
    fn takers(&self, room: impl FnOnce() -> Room) -> usize {
        if self.idle == 0 || self.queue.is_empty() {
            return 0;
        }
        let demanded = self.queue.iter().filter(|r| r.demanded()).count();
        let speculative = self.queue.len() - demanded;
        if speculative == 0 {
            return demanded.min(self.idle);
        }
        let room = room();
        let left = speculative.saturating_sub(room.now);
        (demanded + speculative.min(room.now) + usize::from(room.burst && left != 0)).min(self.idle)
    }
}

/// Queues `recording`, which no thread has: whether a sleeping worker is to
/// be woken for it.
fn give(recording: &Arc<Recording>, queue: &Mutex<ReadyQueue>, reserve: Reserve, room: impl FnOnce() -> Room) -> bool {
    let mut ready = held(queue);
    if recording.required.load(Acquire) {
        ready.queue.push_front(recording.clone());
    } else {
        ready.queue.push_back(recording.clone());
    }
    if reserve.constrained() {
        ready.given_reserved(recording.demanded(), room)
    } else {
        ready.given()
    }
}

/// Under a cap on speculative translation ([`Reserve`]): wakes the sleeping
/// workers that may take an entry now ([`ReadyQueue::takers`]). For whoever
/// made queued recordings asked for without queueing them: a worker kept from
/// them by the cap sleeps until it is told, with no time limit.
fn wake_takers(queue: &Mutex<ReadyQueue>, work: &Condvar, room: impl FnOnce() -> Room) {
    let wake = held(queue).takers(room);
    wake_on(work, wake);
}

/// Moves when an entry is queued while a worker spins.
static GIVEN: AtomicU64 = AtomicU64::new(0);

/// Workers that may spin at once: the recorders are up to six, but each
/// spinner takes a processor a title thread could have.
const SPINNERS_MOST: usize = 2;

/// `LARP_THIN_SPIN_US`: the longest a translator (after a list that still
/// records) or a submitter (before a list about to end) watches for the next
/// step before it sleeps. Off by default: it trades processor time for wakes,
/// which only a run on the machine can price.
fn spin_us() -> u32 {
    static US: OnceLock<u32> = OnceLock::new();
    *US.get_or_init(|| spin_us_from(std::env::var("LARP_THIN_SPIN_US").ok().as_deref()))
}

fn spin_us_from(asked: Option<&str>) -> u32 {
    asked.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0).min(200)
}

/// One thread's spin before it sleeps, sized by whether the last ones paid:
/// doubled (to the limit) when the awaited step came in time, halved when it
/// did not. Once too short to matter it rests, and only one chance in
/// [`Spin::REST`] is tried, so a thread with nothing to do sleeps.
#[derive(Default)]
struct Spin {
    us: u32,
    rest: u32,
}

impl Spin {
    const LEAST: u32 = 8;
    const REST: u32 = 16;

    const fn new(most: u32) -> Self {
        Self { us: most, rest: 0 }
    }

    /// How long to spin now (0: sleep at once).
    fn next(&mut self, most: u32) -> u32 {
        if self.rest > 1 {
            self.rest -= 1;
            return 0;
        }
        if self.rest == 1 {
            self.rest = 0;
            self.us = Self::LEAST;
        }
        self.us.min(most)
    }

    fn ended(&mut self, came: bool, most: u32) {
        if came {
            SPINS[0].fetch_add(1, Relaxed);
            self.us = (self.us * 2).min(most);
        } else {
            SPINS[1].fetch_add(1, Relaxed);
            self.us /= 2;
            if self.us < Self::LEAST {
                self.rest = Self::REST;
            }
        }
    }
}

/// Watches `came` for at most `us` microseconds: whether it was seen.
fn spin_until(us: u32, came: impl Fn() -> bool) -> bool {
    let start = std::time::Instant::now();
    let most = std::time::Duration::from_micros(us.into());
    loop {
        for _ in 0..32 {
            if came() {
                return true;
            }
            std::hint::spin_loop();
        }
        if start.elapsed() >= most {
            return came();
        }
    }
}

/// Spins that saw what they waited for, and those that did not.
static SPINS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Times a translator went to sleep.
static PARKS: AtomicU64 = AtomicU64::new(0);
/// Translator priority calls into the OS: raises and drops.
static PRIORITY_CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Every 5 s, what the translators' sleeps and priority changes were a frame.
fn scheduling_line(now: std::time::Instant) {
    static SINCE: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
    let mut since = held(&SINCE);
    let (start, frames) = since.get_or_insert((now, 0));
    *frames += 1;
    if now.saturating_duration_since(*start) < std::time::Duration::from_secs(5) {
        return;
    }
    let frames = *frames as f64;
    *since = None;
    drop(since);
    if let Some(tail) = tail_boost() {
        tracing::debug!(boosts = tail.grants.swap(0, Relaxed), "deferred lists: timed-out submission boosts");
    }
    let per = |n: &AtomicU64| n.swap(0, Relaxed) as f64 / frames;
    tracing::debug!(
        "deferred lists, a frame: translators slept {:.1} times, priority raised {:.1} and dropped {:.1} times; \
         spins that paid {:.1}, that did not {:.1}",
        per(&PARKS),
        per(&PRIORITY_CALLS[0]),
        per(&PRIORITY_CALLS[1]),
        per(&SPINS[0]),
        per(&SPINS[1]),
    );
    if let Some(shed) = adaptive_shed() {
        tracing::debug!(
            first = shed.steps[0].swap(0, Relaxed), second = shed.steps[1].swap(0, Relaxed),
            withheld = shed.slots(), "deferred lists: speculative shedding steps"
        );
    }
}

/// Recordings with words to translate, waiting for a thread.
static READY: Mutex<ReadyQueue> = Mutex::new(ReadyQueue::new());
static WORK: Condvar = Condvar::new();

// Ordinary hand-offs default to FIFO. When a blocking submission is waiting, a worker
// draining a non-required background list yields at the very next chunk boundary
// (1 chunk) so required work never waits behind multi-chunk future-frame lists.
const WORKER_QUANTUM: usize = 1;
static SUBMITTING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn opt_in_flag(asked: Option<&str>) -> bool {
    asked.map(str::trim).is_some_and(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Pressure {
    Calm = 0,
    Active = 1,
    Critical = 2,
    BoostOnly = 3,
}

fn can_shed(logical: usize, physical: usize, background: usize) -> bool {
    background == 0 && (logical <= 12 || (1..=6).contains(&physical))
}

fn translate_inline(defer: bool, rewriting: bool, pressure: impl FnOnce() -> Pressure) -> bool {
    !rewriting && (!defer || pressure() == Pressure::Critical)
}

#[derive(Default)]
#[repr(align(64))]
struct StreamPressure {
    // Oldest queue timestamp in ms, urgent flag and depth (saturated at 16).
    reads: AtomicU64,
    detiles: AtomicUsize,
    // Low two bits are Pressure. Upper bits hold the step-down deadline.
    state: AtomicU64,
}

#[cfg(not(test))]
fn stream() -> &'static StreamPressure {
    static STREAM: StreamPressure = StreamPressure {
        reads: AtomicU64::new(0),
        detiles: AtomicUsize::new(0),
        state: AtomicU64::new(0),
    };
    &STREAM
}

// Queue tests run concurrently. Keep each producer's pressure local to its
// test and carry the same counter to any consumer that drops its marker.
#[cfg(test)]
fn stream() -> Arc<StreamPressure> {
    thread_local! {
        static STREAM: Arc<StreamPressure> = Arc::default();
    }
    STREAM.with(Arc::clone)
}

// Opt-in (default off): VIrage A/B on 6C/12T + 8 GB VRAM measured inline
// shedding + worker capping retaining ~400 MB extra RT/Bind VRAM and costing
// 3-4% city FPS, while default off delivers +7.15% fast-drive FPS and -41%
// severe hitches from the rest of the #1896 fixes.
fn legacy_stream_shed() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| opt_in_flag(std::env::var("LARP_THIN_STREAM_YIELD").ok().as_deref()))
}

fn streaming_boost_cap() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| default_on_flag(std::env::var("LARP_THIN_BOOST_CAP_STREAMING").ok().as_deref()))
}

/// LARP_THIN_ADAPTIVE_SHED is independent of the legacy inline/priority
/// policy. It only limits speculative work, on any size frame pool. As with
/// BACKGROUND_MAX, early marking is needed to distinguish submission demand.
fn adaptive_shed() -> Option<&'static AdaptiveShed> {
    static SHED: OnceLock<Option<AdaptiveShed>> = OnceLock::new();
    SHED.get_or_init(|| {
        let enabled = opt_in_flag(std::env::var("LARP_THIN_ADAPTIVE_SHED").ok().as_deref());
        (enabled && early_priority()).then(AdaptiveShed::default)
    }).as_ref()
}

#[derive(Default)]
struct AdaptiveShed {
    // Low two bits: slots withheld, bit 2: rising, upper bits: next step in ms.
    state: AtomicU64,
    recovered: AtomicBool,
    // Count transitions, without a counter update for each sample or frame.
    steps: [AtomicU64; 2],
}

impl AdaptiveShed {
    const FIRST_MS: u64 = 8;
    const SECOND_MS: u64 = 24;
    const RECOVER_MS: u64 = 50;
    const RISING: u64 = 4;

    fn slots(&self) -> usize {
        (self.state.load(Acquire) & 3) as usize
    }

    fn observe(&self, bus: &StreamPressure) {
        if self.state.load(Acquire) == 0 && bus.reads.load(Acquire) == 0 && bus.detiles.load(Acquire) < 8 {
            return;
        }
        self.sample_with(bus, || stream_ms(std::time::Instant::now()));
    }

    #[cfg(test)]
    fn sample(&self, bus: &StreamPressure, now: u64) {
        self.sample_with(bus, || now);
    }

    // Use the existing queue snapshots, not the hysteretic boost or inline
    // policy. A direction change always starts a fresh dwell. Even if the
    // sampler was preempted, take at most one step per observation.
    fn sample_with(&self, bus: &StreamPressure, mut clock: impl FnMut() -> u64) {
        let mut old = self.state.load(Acquire);
        loop {
            // A competing step can complete while this thread is off CPU.
            // Its new dwell must never be armed with our preemption time.
            let now = clock();
            let (waiting, age, _, detiles) = bus.backlog(now);
            let busy = waiting >= 4 || age >= 12 || detiles >= 8;
            let slots = old & 3;
            let rising = old & Self::RISING != 0;
            let deadline = old >> 3;
            let next = if busy != rising {
                slots
            } else if deadline == 0 || now < deadline {
                return;
            } else if busy {
                slots + 1
            } else {
                slots - 1
            };
            let new = match (busy, next) {
                (false, 0) => 0,
                (false, _) => ((now + Self::RECOVER_MS) << 3) | next,
                (true, 0) => ((now + Self::FIRST_MS) << 3) | Self::RISING,
                (true, 1) => ((now + Self::SECOND_MS) << 3) | Self::RISING | 1,
                (true, _) => Self::RISING | 2,
            };
            match self.state.compare_exchange_weak(old, new, AcqRel, Acquire) {
                Ok(_) => {
                    if next < slots {
                        self.recovered.store(true, Release);
                    } else if next > slots {
                        self.steps[slots as usize].fetch_add(1, Relaxed);
                    }
                    return;
                }
                Err(actual) => old = actual,
            }
        }
    }

    fn wake_recovered(&self, wake: impl FnOnce()) {
        if self.recovered.load(Acquire) && self.recovered.swap(false, AcqRel) {
            wake();
        }
    }
}

fn stream_enabled() -> bool {
    legacy_stream_shed() || streaming_boost_cap() || adaptive_shed().is_some()
}

fn stream_ms(at: std::time::Instant) -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    at.saturating_duration_since(*START.get_or_init(|| at)).as_millis() as u64
}

impl StreamPressure {
    fn publish(&self, waiting: usize, oldest: u64, urgent: bool) {
        let reads = if waiting == 0 { 0 } else {
            (oldest << 6) | (u64::from(urgent) << 5) | waiting.min(16) as u64
        };
        self.reads.store(reads, Release);
    }

    fn backlog(&self, now: u64) -> (u64, u64, bool, usize) {
        let reads = self.reads.load(Acquire);
        let waiting = reads & 31;
        let age = if waiting != 0 { now.saturating_sub(reads >> 6) } else { 0 };
        (waiting, age, reads & 32 != 0, self.detiles.load(Acquire))
    }

    // Re-evaluate on reads as well as writes: a staging stall ages even when
    // no worker is running, and an empty queue has no later event to clear it.
    fn sample(&self, now: u64, legacy: bool, cap: bool) -> Pressure {
        if !legacy && !cap {
            return Pressure::Calm;
        }
        let mut old = self.state.load(Acquire);
        loop {
            let (waiting, age, urgent, detiles) = self.backlog(now);
            let critical = age >= 40 || waiting >= 16 || urgent && age >= 15 || detiles >= 24;
            let active = waiting >= 4 || age >= 12 || detiles >= 8;
            let quiet = waiting < 2 && age < 8 && detiles < 4;
            let deadline = old >> 2;
            let (level, until) = if !legacy {
                // Never enter Active/Critical on the priority-only path.
                if age >= 15 || waiting >= 8 || detiles >= 12 {
                    (Pressure::BoostOnly, 0)
                } else if old != 0 && (deadline == 0 || now < deadline) {
                    (Pressure::BoostOnly, if deadline == 0 { now + 50 } else { deadline })
                } else {
                    (Pressure::Calm, 0)
                }
            } else if critical {
                (Pressure::Critical, 0)
            } else if old & 3 == 2 && (age >= 15 || waiting >= 4 || detiles >= 4) {
                (Pressure::Critical, 0)
            } else if old & 3 == 2 && (deadline == 0 || now < deadline) {
                (Pressure::Critical, if deadline == 0 { now + 200 } else { deadline })
            } else if active || old != 0 && !quiet {
                (Pressure::Active, 0)
            } else if old != 0 {
                let end = match (old & 3, deadline) {
                    (2, t) => t + 150,
                    (_, 0) => now + 150,
                    (_, t) => t,
                };
                if now < end { (Pressure::Active, end) } else { (Pressure::Calm, 0) }
            } else {
                (Pressure::Calm, 0)
            };
            let new = (until << 2) | level as u64;
            if new == old {
                return level;
            }
            match self.state.compare_exchange_weak(old, new, AcqRel, Acquire) {
                Ok(_) => return level,
                Err(actual) => old = actual,
            }
        }
    }

    #[inline]
    fn pressure(&self) -> Pressure {
        if let Some(shed) = adaptive_shed() {
            shed.observe(self);
        }
        if self.state.load(Acquire) == 0 && self.reads.load(Acquire) == 0 && self.detiles.load(Acquire) < 8 {
            return Pressure::Calm;
        }
        let (physical, background) = STREAM_TOPOLOGY.get().copied().unwrap_or_default();
        let logical = translator_logical();
        if !can_shed(logical, physical, background) {
            return Pressure::Calm;
        }
        self.sample(stream_ms(std::time::Instant::now()), legacy_stream_shed(), logical <= 12 && streaming_boost_cap())
    }
}

#[inline]
fn stream_pressure() -> Pressure {
    stream().pressure()
}

/// Called with the DirectStorage scheduler locked. Never acquire READY or
/// initialize the device here. Keep the timestamp so queue age keeps advancing.
/// Publication is shared, but the return value still controls only the
/// legacy reader boost. DirectStorage owns its independent priority policy.
pub fn update_dstorage_pressure(waiting: usize, oldest: Option<std::time::Instant>, urgent: bool) -> bool {
    if stream_enabled() {
        let bus = stream();
        bus.publish(waiting, oldest.map_or(0, stream_ms), urgent);
        bus.pressure();
    }
    legacy_stream_shed()
}

/// A zero-sized queue entry marker. Dequeue and queue destruction both
/// release the count. Failed or inline submissions never acquire it.
pub(crate) struct DetileQueued {
    #[cfg(test)]
    bus: Arc<StreamPressure>,
}

impl DetileQueued {
    pub(crate) fn new() -> Self {
        let bus = stream();
        if stream_enabled() && matches!(bus.detiles.fetch_add(1, AcqRel), 0 | 3 | 7 | 11 | 23) {
            bus.pressure();
        }
        Self {
            #[cfg(test)]
            bus,
        }
    }
}

impl Drop for DetileQueued {
    fn drop(&mut self) {
        #[cfg(test)]
        let bus = &self.bus;
        #[cfg(not(test))]
        let bus = stream();
        if stream_enabled() && matches!(bus.detiles.fetch_sub(1, AcqRel), 1 | 4 | 8 | 12 | 24) {
            bus.pressure();
        }
    }
}

fn early_priority() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        default_on_flag(std::env::var("LARP_THIN_EARLY_PRIORITY").ok().as_deref())
    })
}

struct Submission;

impl Submission {
    fn begin() -> Self {
        SUBMITTING.fetch_add(1, AcqRel);
        Self
    }
}

impl Drop for Submission {
    fn drop(&mut self) {
        SUBMITTING.fetch_sub(1, Release);
    }
}

// Copy and compute signals can unblock another queue. Preserve FIFO ties
// (and FIFO within each class when the size heuristic is disabled).
fn work_key(r: &Recording, by_size: bool) -> (bool, u64) {
    (r.kind != 0, if by_size { r.remaining_work() } else { 0 })
}

fn take_required(ready: &mut VecDeque<Arc<Recording>>, by_size: bool) -> Option<Arc<Recording>> {
    let (index, _) = ready.iter().enumerate()
        .filter(|(_, r)| r.required.load(Acquire))
        .min_by_key(|(_, r)| std::cmp::Reverse(work_key(r, by_size)))?;
    ready.remove(index)
}

fn take_ready(ready: &mut VecDeque<Arc<Recording>>, submitting: bool, by_size: bool) -> Option<Arc<Recording>> {
    if submitting && let Some(required) = take_required(ready, by_size) {
        return Some(required);
    }
    ready.pop_front()
}

// Called with the current recording's inner lock, before taking its next
// chunk. The old owner stops translating it here. The new owner will see
// scheduled=true, the published back list and the remaining chunks in order.
fn handoff(
    ready: &mut VecDeque<Arc<Recording>>,
    current: &Arc<Recording>,
    by_size: bool,
) -> Option<Arc<Recording>> {
    if current.required.load(Acquire) || current.waiters.load(Acquire) != 0 {
        return None;
    }
    let next = take_required(ready, by_size)?;
    ready.push_back(current.clone());
    Some(next)
}

/// Translator priority policy (`LARP_THIN_PRIORITY`):
/// - `Demand` (default / `demand` / `auto`): steady-state `NORMAL` (0) so idle or
///   background list translation never preempts title job/recording threads on busy
///   6C/8C CPUs (#2091), with instant priority inheritance to `ABOVE_NORMAL` (+1)
///   only while translating a `required` recording for a blocked submission (or a
///   recording a waiter is actively blocked on).
/// - `Normal` (`0` / `normal` / `off`): strictly `NORMAL` (0) at all times.
/// - `NormalUnthrottled` (`normal-unthrottled`): normal priority with the default power request.
/// - `AboveNormal` (`1` / `on` / `above` / `always`): `ABOVE_NORMAL` (+1) for all chunks within the streaming cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriorityMode {
    Normal,
    NormalUnthrottled,
    Demand,
    AboveNormal,
}

impl PriorityMode {
    fn parse(asked: Option<&str>) -> Self {
        match asked.map(str::trim) {
            Some("0" | "normal" | "off" | "NORMAL" | "OFF") => Self::Normal,
            Some(
                "1" | "on" | "true" | "above" | "above_normal" | "always" | "ON" | "TRUE" | "ABOVE" | "ABOVE_NORMAL"
                | "ALWAYS",
            ) => Self::AboveNormal,
            Some(s) if s.eq_ignore_ascii_case("normal-unthrottled") => Self::NormalUnthrottled,
            _ => Self::Demand,
        }
    }

    fn disable_throttling(self) -> bool {
        self != Self::Normal
    }

    fn peak_priority(self) -> i32 {
        match self {
            Self::Normal | Self::NormalUnthrottled => 0,
            Self::Demand | Self::AboveNormal => 1,
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::NormalUnthrottled => "normal-unthrottled",
            Self::Demand => "demand_above_normal",
            Self::AboveNormal => "above_normal",
        }
    }
}

fn priority_mode() -> PriorityMode {
    static MODE: OnceLock<PriorityMode> = OnceLock::new();
    *MODE.get_or_init(|| PriorityMode::parse(std::env::var("LARP_THIN_PRIORITY").ok().as_deref()))
}

#[inline]
pub(crate) fn pack_owner(slot: usize, epoch: u64) -> u64 {
    if slot >= 255 { return 0; }
    ((slot as u64) + 1) | (epoch << 8)
}

#[inline]
pub(crate) fn unpack_owner(packed: u64) -> Option<(usize, u64)> {
    let tag = (packed & 0xff) as usize;
    if tag == 0 {
        return None;
    }
    Some((tag - 1, packed >> 8))
}

#[cfg(windows)]
fn duplicate_current_thread_handle() -> usize {
    use windows_sys::Win32::Foundation::{DUPLICATE_SAME_ACCESS, DuplicateHandle, HANDLE};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThread, THREAD_SET_INFORMATION};
    let mut handle: HANDLE = std::ptr::null_mut();
    // SAFETY: pseudo-handles refer to the current process/thread. The slot
    // owns the duplicate until the worker registration drops.
    let ok = unsafe {
        let proc = GetCurrentProcess();
        DuplicateHandle(
            proc,
            GetCurrentThread(),
            proc,
            &raw mut handle,
            THREAD_SET_INFORMATION,
            0,
            0,
        )
    };
    if ok != 0 {
        return handle as usize;
    }
    let ok = unsafe {
        let proc = GetCurrentProcess();
        DuplicateHandle(proc, GetCurrentThread(), proc, &raw mut handle, 0, 0, DUPLICATE_SAME_ACCESS)
    };
    if ok != 0 { handle as usize } else { 0 }
}

#[cfg(not(windows))]
fn duplicate_current_thread_handle() -> usize {
    0
}

#[cfg(windows)]
fn set_thread_priority_os(handle: usize, is_self: bool, above_normal: bool) -> bool {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_NORMAL};
    let level = if above_normal { THREAD_PRIORITY_ABOVE_NORMAL } else { THREAD_PRIORITY_NORMAL };
    set_thread_level_os(handle, is_self, level, above_normal)
}

#[cfg(windows)]
fn set_tail_priority_os(handle: usize, raise: bool) -> bool {
    use windows_sys::Win32::System::Threading::{THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST};
    let level = if raise { THREAD_PRIORITY_HIGHEST } else { THREAD_PRIORITY_ABOVE_NORMAL };
    // The submitter raises a live duplicate. Only the worker restores itself.
    set_thread_level_os(handle, !raise, level, raise)
}

#[cfg(not(windows))]
fn set_tail_priority_os(_handle: usize, _raise: bool) -> bool {
    false
}

#[cfg(windows)]
fn set_thread_level_os(handle: usize, is_self: bool, level: i32, raise: bool) -> bool {
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    let target: HANDLE = if handle != 0 {
        handle as HANDLE
    } else if is_self {
        // SAFETY: pseudo-handle used synchronously on the calling thread.
        unsafe { GetCurrentThread() }
    } else {
        return false;
    };
    PRIORITY_CALLS[usize::from(!raise)].fetch_add(1, Relaxed);
    // SAFETY: `target` is either this thread's pseudo-handle or a live worker handle.
    unsafe { SetThreadPriority(target, level) != 0 }
}

#[cfg(not(windows))]
fn set_thread_priority_os(_handle: usize, _is_self: bool, _above_normal: bool) -> bool {
    false
}

pub(crate) struct WorkerRegistration<'a>(&'a WorkerSlot);

impl Drop for WorkerRegistration<'_> {
    fn drop(&mut self) {
        // Serialize removal with external SetThreadPriority calls. No stale
        // waiter can reach a closed (possibly recycled) handle.
        let handle = std::mem::take(&mut held(&self.0.ctrl).handle);
        #[cfg(windows)]
        if handle != 0 {
            // SAFETY: this is the unique duplicate removed from the slot.
            unsafe { windows_sys::Win32::Foundation::CloseHandle(handle as _) };
        }
    }
}

struct WorkerCtrl {
    handle: usize,
    boosted: bool,
    compiling: bool,
    tail: Option<TailPermit>,
}

/// Per-worker priority-inheritance slot.
///
/// `epoch` is even while the worker is between recordings and odd while it is
/// translating one. External callers (`submitted()`, `Recording::wait()`) can
/// safely raise a preempted worker mid-chunk by matching its active odd `epoch`,
/// using Dekker `SeqCst` ordering so a finishing worker cannot miss the boost.
#[repr(align(64))]
pub(crate) struct WorkerSlot {
    epoch: AtomicU64,
    boosted: AtomicBool,
    ctrl: Mutex<WorkerCtrl>,
}

impl WorkerSlot {
    pub(crate) const fn new() -> Self {
        Self {
            epoch: AtomicU64::new(0),
            boosted: AtomicBool::new(false),
            ctrl: Mutex::new(WorkerCtrl { handle: 0, boosted: false, compiling: false, tail: None }),
        }
    }

    pub(crate) fn register_current_thread(&self) -> WorkerRegistration<'_> {
        let mut ctrl = held(&self.ctrl);
        debug_assert_eq!(ctrl.handle, 0);
        ctrl.handle = duplicate_current_thread_handle();
        WorkerRegistration(self)
    }

    #[inline]
    pub(crate) fn is_boosted(&self) -> bool {
        // After end_recording(), even the gate before dropping READY must
        // participate in the booster's SeqCst ordering.
        self.boosted.load(SeqCst)
    }

    // A requested compile starts at NORMAL. An earlier waiter may already
    // have raised it while the worker was leaving the queue lock.
    pub(crate) fn if_unboosted(&self, run: impl FnOnce()) {
        let ctrl = held(&self.ctrl);
        if !ctrl.boosted {
            run();
        }
    }

    pub(crate) fn begin_recording(&self) -> u64 {
        self.epoch.fetch_add(1, SeqCst) + 1
    }

    pub(crate) fn end_recording(&self) {
        self.epoch.fetch_add(1, SeqCst);
    }

    fn boost_if_epoch(&self, ep: u64, is_self: bool, blocked: bool) -> bool {
        self.boost_if_epoch_with(ep, is_self, |handle, own, above| {
            let limit = boost_limit(stream_pressure(), blocked);
            reserve_boost(&BOOSTED_WORKERS, limit, || set_thread_priority_os(handle, own, above))
        })
    }

    pub(crate) fn boost_if_epoch_with(
        &self,
        ep: u64,
        is_self: bool,
        set_prio: impl FnOnce(usize, bool, bool) -> bool,
    ) -> bool {
        if ep & 1 == 0 || self.epoch.load(Acquire) != ep || self.boosted.load(Acquire) {
            return false;
        }
        let mut ctrl = held(&self.ctrl);
        if ctrl.boosted || self.epoch.load(SeqCst) != ep {
            return false;
        }
        // Publish `boosted` before re-checking `epoch` (Dekker ordering): if
        // the worker finishes `ep` after this point, its subsequent `ensure_normal`
        // observes the boost and attempts to restore NORMAL once this lock drops.
        self.boosted.store(true, SeqCst);
        if self.epoch.load(SeqCst) != ep {
            self.boosted.store(false, Release);
            return false;
        }
        if set_prio(ctrl.handle, is_self, true) {
            ctrl.boosted = true;
            true
        } else {
            self.boosted.store(false, Release);
            false
        }
    }

    /// The worker is about to sleep: it keeps its raised priority, which costs
    /// nothing while it sleeps, and gives up its place among the running
    /// raised workers (`count`). Whether it had one; [`Self::woken`] then
    /// takes it back. No OS call.
    ///
    /// Called between recordings, so no new raise can begin. One under way has
    /// published `boosted` already and is waited for at `ctrl`.
    fn sleeps_raised(&self, count: &AtomicUsize) -> bool {
        if !self.is_boosted() || !held(&self.ctrl).boosted {
            return false;
        }
        count.fetch_sub(1, AcqRel);
        true
    }

    /// Counted again without asking for room: the thread is raised and runs.
    /// With too many, the first chunk boundary lowers one
    /// ([`Self::demote_excess`]).
    fn woken(&self, count: &AtomicUsize) {
        count.fetch_add(1, AcqRel);
    }

    fn ensure_normal(&self) -> bool {
        self.ensure_normal_with(|handle, own, above| {
            if !set_thread_priority_os(handle, own, above) {
                return false;
            }
            BOOSTED_WORKERS.fetch_sub(1, AcqRel);
            true
        })
    }

    fn demote_excess(&self, count: &AtomicUsize, limit: usize, set_prio: impl FnMut(usize, bool, bool) -> bool) {
        // Claim the reduction before entering the OS. A failed restore still
        // owns its boost, including when both handle attempts failed.
        if claim_excess(count, limit) && !self.ensure_normal_with(set_prio) {
            count.fetch_add(1, AcqRel);
        }
    }

    pub(crate) fn ensure_normal_with(&self, mut set_prio: impl FnMut(usize, bool, bool) -> bool) -> bool {
        if !self.is_boosted() {
            return false;
        }
        let mut ctrl = held(&self.ctrl);
        if !ctrl.boosted {
            self.boosted.store(false, Release);
            return false;
        }
        // Only this worker restores its own priority. A zero handle selects
        // GetCurrentThread, also used directly when duplication failed.
        let restored =
            set_prio(ctrl.handle, true, false) || (ctrl.handle != 0 && set_prio(0, true, false));
        if !restored {
            // Keep the boost recorded for a later work cycle. The idle path
            // must still park even if the OS keeps rejecting both handles.
            let tail = ctrl.tail.is_some();
            drop(ctrl);
            if tail {
                static TAIL_WARNED: std::sync::Once = std::sync::Once::new();
                TAIL_WARNED.call_once(|| tracing::warn!("could not lower tail priority, retaining permit until priority recovers"));
            } else {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| tracing::warn!("could not restore worker priority"));
            }
            return false;
        }
        // This also releases a +2 donation on a mid-recording budget
        // demotion or a successful retry after a failed restore.
        ctrl.tail = None;
        ctrl.boosted = false;
        self.boosted.store(false, Release);
        true
    }
}

/// Whether a worker between recordings may spin with `spinning` others at it.
/// Never at a raised priority: it would keep a title thread off a processor.
/// Asked of the slot, as the OS may have refused to lower the worker.
fn may_spin(worker: &WorkerSlot, spinning: usize) -> bool {
    spinning < SPINNERS_MOST && !worker.is_boosted()
}

static WORKER_SLOTS: [WorkerSlot; MOST_THREADS] = [const { WorkerSlot::new() }; MOST_THREADS];

/// A narrower experiment than @VGLALALA's #3604: one existing demand
/// donation may go from +1 to +2 after a full 5 ms submission timeout on
/// the same required recording. Only translators qualify, and they
/// relinquish +2 for inline compiles and streaming budget demotions.
#[derive(Default)]
struct TailBoost {
    owner: Arc<AtomicU64>,
    grants: AtomicU64,
    writers: AtomicUsize,
}

// Installed and released under the worker's priority lock. Keep ownership
// through failed OS calls so a second worker can never acquire +2 as well.
struct TailPermit(Arc<AtomicU64>);

impl Drop for TailPermit {
    fn drop(&mut self) {
        self.0.store(0, Release);
    }
}

struct InlineCompile<'a>(&'a WorkerSlot);

impl Drop for InlineCompile<'_> {
    fn drop(&mut self) {
        held(&self.0.ctrl).compiling = false;
    }
}

pub(crate) fn inline_compile() -> Option<impl Drop> {
    let worker = WORKER_SLOTS.get(SHARD.get())?;
    tail_boost()?;
    worker.inline_compile_with(set_tail_priority_os, || worker.ensure_normal())
}

impl WorkerSlot {
    fn inline_compile_with(
        &self, set: impl FnMut(usize, bool) -> bool, normal: impl FnOnce() -> bool,
    ) -> Option<InlineCompile<'_>> {
        let mut ctrl = held(&self.ctrl);
        if ctrl.compiling {
            return None; // nested compile, still covered by the outer guard
        }
        ctrl.compiling = true;
        let guard = InlineCompile(self);
        Self::lower_tail(ctrl, set, normal);
        Some(guard)
    }

    fn lower_tail(
        mut ctrl: std::sync::MutexGuard<'_, WorkerCtrl>, mut set: impl FnMut(usize, bool) -> bool,
        normal: impl FnOnce() -> bool,
    ) {
        if ctrl.tail.is_none() {
            return;
        }
        // +2 to +1 keeps the ordinary donation and its budget accounting.
        if set(ctrl.handle, false) || set(0, false) {
            ctrl.tail = None;
            return;
        }
        drop(ctrl);
        // NORMAL accounts for the donation and releases the permit itself.
        normal();
    }
}

/// A global table rewrite may hold lanes which a translator needs at a
/// draw. Exclude new upgrades until the writer has released those lanes.
struct TailWriter<'a>(&'a TailBoost);

impl Drop for TailWriter<'_> {
    fn drop(&mut self) {
        self.0.writers.fetch_sub(1, Release);
    }
}

fn tail_boost() -> Option<&'static TailBoost> {
    static TAIL: OnceLock<Option<TailBoost>> = OnceLock::new();
    TAIL.get_or_init(|| {
        let asked = std::env::var("LARP_THIN_TAIL_BOOST").ok();
        TailBoost::requested(asked.as_deref(), priority_mode()).then(TailBoost::default)
    }).as_ref()
}

impl TailBoost {
    fn requested(asked: Option<&str>, mode: PriorityMode) -> bool {
        mode == PriorityMode::Demand && default_on_flag(asked)
    }

    fn writer(&self) -> TailWriter<'_> {
        self.writers.fetch_add(1, SeqCst);
        TailWriter(self)
    }

    // Paired with the upgrade's publication and writer check below. A
    // rewrite either prevents the +2 or matches it before taking any lane.
    fn writer_needs_highest(&self) -> bool {
        self.owner.load(SeqCst) != 0
    }

    fn timed_out(
        &self, rec: &Recording, token: u64, prefix: bool, slots: &[WorkerSlot],
        set: impl FnOnce(usize, bool) -> bool,
    ) -> bool {
        let Some((slot, epoch)) = unpack_owner(token) else { return false };
        let Some(worker) = slots.get(slot) else { return false };
        if epoch & 1 == 0 || self.owner.load(Relaxed) != 0 || self.writers.load(Relaxed) != 0
            || !rec.required.load(Acquire)
        {
            return false;
        }
        // Never wait for a worker to give up its priority lock on this path.
        let Ok(mut ctrl) = worker.ctrl.try_lock() else { return false };
        if !ctrl.boosted || ctrl.compiling || ctrl.handle == 0 || rec.owner.load(Acquire) != token
            || rec.done() || (prefix && rec.cut.load(Acquire))
            || self.owner.compare_exchange(0, token, SeqCst, Relaxed).is_err()
        {
            return false;
        }
        // As in boost_if_epoch_with: publish before the epoch check. Either
        // the owner has already ended or its finish sees us and takes ctrl
        // before it can start a successor, hand off, or park at +1.
        if worker.epoch.load(SeqCst) != epoch || self.writers.load(SeqCst) != 0 || !set(ctrl.handle, true) {
            self.owner.store(0, Release);
            return false;
        }
        ctrl.tail = Some(TailPermit(self.owner.clone()));
        self.grants.fetch_add(1, Relaxed);
        true
    }

    /// Called after end_recording on the worker. If the streaming budget
    /// already brought it to NORMAL there is nothing to restore. Never
    /// adjust BOOSTED_WORKERS for the +1 <-> +2 transition.
    fn finish(
        &self, worker: &WorkerSlot, token: u64, set: impl FnMut(usize, bool) -> bool,
        normal: impl FnOnce() -> bool,
    ) {
        if self.owner.load(SeqCst) != token {
            return;
        }
        let ctrl = held(&worker.ctrl);
        if self.owner.load(Acquire) != token {
            return; // a failed or stale donation
        }
        WorkerSlot::lower_tail(ctrl, set, normal);
    }
}

struct OwnerGuard<'a> {
    owner: &'a AtomicU64,
    worker: &'a WorkerSlot,
    token: u64,
}

impl Drop for OwnerGuard<'_> {
    fn drop(&mut self) {
        // Handoff or rescheduling can publish a successor before we unwind.
        let _ = self.owner.compare_exchange(self.token, 0, Release, Relaxed);
        self.worker.end_recording();
        if let Some(tail) = tail_boost() {
            tail.finish(self.worker, self.token, set_tail_priority_os, || self.worker.ensure_normal());
        }
    }
}

static BOOSTED_WORKERS: AtomicUsize = AtomicUsize::new(0);
static ACTIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);
// A failed spawn (or an exiting worker) must not prevent Submit from
// draining the queue, even if no translators could be started.
static LIVE_WORKERS: AtomicUsize = AtomicUsize::new(0);

struct WorkerLifetime;

impl Drop for WorkerLifetime {
    fn drop(&mut self) {
        LIVE_WORKERS.fetch_sub(1, Release);
    }
}

fn claim_excess(count: &AtomicUsize, limit: usize) -> bool {
    count.fetch_update(AcqRel, Acquire, |n| (n > limit).then(|| n - 1)).is_ok()
}

// One admission spans any number of handoffs. A pressure yield returns
// the admission under READY so the next worker sees the reduced count.
struct ActiveWorker {
    slot: usize,
    counted: bool,
    /// [`ACTIVE_WORKERS`] (a test's own count in a test).
    count: &'static AtomicUsize,
}

impl ActiveWorker {
    fn admit(slot: usize) -> Self {
        Self::admit_to(slot, &ACTIVE_WORKERS)
    }

    fn admit_to(slot: usize, count: &'static AtomicUsize) -> Self {
        count.fetch_add(1, AcqRel);
        Self { slot, counted: true, count }
    }

    fn yield_excess(&mut self, limit: usize) -> bool {
        if self.counted && claim_excess(self.count, limit) {
            self.counted = false;
            return true;
        }
        false
    }
}

impl Drop for ActiveWorker {
    fn drop(&mut self) {
        if self.counted {
            self.count.fetch_sub(1, Release);
        }
    }
}

fn background_limit(n: usize, pressure: Pressure) -> usize {
    if matches!(pressure, Pressure::Active | Pressure::Critical) { (n / 2).clamp(1, 3) } else { n }
}

/// `LARP_THIN_BACKGROUND_MAX` (unset or 0: off): the most workers at work
/// while one of them begins, or goes on with, a recording nothing asks for
/// yet ([`Recording::demanded`]): the title still records it, or has closed
/// it and not submitted it. Translating those ahead is speculative, and each
/// worker at it takes a processor from the title's own threads.
///
/// Every worker is started and stays there for what is asked for, whatever
/// the cap: a recording a waiting submission named, one a thread waits for
/// (a call made outside the stream too) and one its submission has placed,
/// with those chained behind it.
///
/// It needs the early priority (`LARP_THIN_EARLY_PRIORITY`, on by default):
/// without it no recording is marked for its submission, and all of a frame
/// would count as speculative.
fn background_max() -> usize {
    static MAX: OnceLock<usize> = OnceLock::new();
    *MAX.get_or_init(|| {
        background_max_from(std::env::var("LARP_THIN_BACKGROUND_MAX").ok().as_deref(), early_priority())
    })
}

fn background_max_from(asked: Option<&str>, early_priority: bool) -> usize {
    let max = asked.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
    if early_priority { max } else { 0 }
}

/// With LARP_THIN_BACKGROUND_PHASE the cap only protects active title
/// recording work. Keep the fixed cap until the execution hook is installed.
struct Phase {
    recording: AtomicUsize,
    submitting: &'static AtomicUsize,
}

impl Phase {
    fn active(&self) -> bool {
        self.recording.load(Acquire) != 0 && self.submitting.load(Acquire) == 0
    }

    fn enter(&self, wake: impl Fn()) -> impl Drop {
        self.recording.fetch_add(1, AcqRel);
        RecordingTask { phase: self, wake }
    }
}

struct RecordingTask<'a, F: Fn()> {
    phase: &'a Phase,
    wake: F,
}

impl<F: Fn()> Drop for RecordingTask<'_, F> {
    fn drop(&mut self) {
        // Publish first. Whoever went to sleep under the old cap held
        // READY until parking, so this recount cannot miss that sleeper.
        if self.phase.recording.fetch_sub(1, AcqRel) == 1 {
            (self.wake)();
        }
    }
}

static BACKGROUND_PHASE: OnceLock<Phase> = OnceLock::new();

/// Whether the speculative cap needs the title recording hook.
pub fn background_phase_requested() -> bool {
    background_max() != 0 && opt_in_flag(std::env::var("LARP_THIN_BACKGROUND_PHASE").ok().as_deref())
}

/// Called only after placing the recording hook, before the title or translators run.
pub fn enable_background_phase() {
    BACKGROUND_PHASE.get_or_init(|| Phase { recording: AtomicUsize::new(0), submitting: &SUBMITTING });
}

fn background_phase() -> Option<&'static Phase> {
    BACKGROUND_PHASE.get()
}

/// Hold for the duration of a title recording task, irrespective of yield
/// suppression. With phase scheduling off there is no counter or queue access.
#[must_use]
pub fn enter_recording_task() -> Option<impl Drop> {
    background_phase().map(|phase| phase.enter(|| {
        wake_takers(&READY, &WORK, || Reserve::ours().room_now());
    }))
}

/// The cap on speculative translation ([`background_max`]) and the counts it
/// is held against.
///
/// A worker kept from the queue by the cap sleeps with no time limit, so
/// each change that lets a sleeping worker take an entry tells one, under
/// the queue's lock:
/// - an entry is queued that is asked for, or any while there is room
///   ([`give`], [`enqueue`]);
/// - queued recordings become asked for: a submission marks its own
///   ([`Batch::close`]) and puts them first ([`promote_pending`]), both by a
///   count made anew from the queue ([`ReadyQueue::takers`]);
/// - in phase mode the last recording task exits or a submission starts
///   (after marking, in [`Batch::close`] or [`Batch::finish`]);
/// - a worker lets go of its place: it looks at the queue itself right after,
///   and wakes one more if more can be taken ([`Look::more`]).
///
/// A streaming burst can end with no new work. Adaptive recovery wakes
/// takers at the next frame. Even if that frame is blocked, both streaming
/// policies leave a timed sleeper ([`Look::timed`], [`Room::burst`]).
///
/// Off, nothing here is asked and every path is as before.
#[derive(Clone, Copy)]
struct Reserve {
    /// [`background_max`] (0: no cap).
    max: usize,
    phase: Option<&'static Phase>,
    adaptive: Option<&'static AdaptiveShed>,
    /// [`ACTIVE_WORKERS`] and [`LIVE_WORKERS`] (a test's own in a test).
    active: &'static AtomicUsize,
    live: &'static AtomicUsize,
}

/// What speculative translation may have now, under a cap ([`Reserve::room`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Room {
    /// How many more workers may begin speculative work.
    now: usize,
    /// A streaming burst lowers the limit, and its end raises it again with
    /// no event.
    burst: bool,
}

impl Room {
    /// Whether a sleeping worker is told of a speculative entry: it may take
    /// it, or it is to look again when the burst may have ended.
    fn takes(self) -> bool {
        self.now != 0 || self.burst
    }
}

impl Reserve {
    fn ours() -> Self {
        Reserve {
            max: background_max(), phase: background_phase(), adaptive: adaptive_shed(),
            active: &ACTIVE_WORKERS, live: &LIVE_WORKERS,
        }
    }

    fn on(&self) -> bool {
        self.max != 0 || self.adaptive.is_some()
    }

    // With no fixed limit and no slots withheld there are no speculative
    // sleepers to recount. Keep the default cheap wakes in calm scenes.
    fn constrained(&self) -> bool {
        self.max != 0 || self.adaptive.is_some_and(|shed| shed.slots() != 0)
    }

    /// The workers at work above which speculative translation neither
    /// begins nor goes on, where a streaming burst allows `pressure_limit`
    /// ([`background_limit`]). Without the cap that is the limit, as before.
    fn limit(&self, pressure_limit: usize, shed: usize) -> usize {
        if !self.on() {
            return pressure_limit;
        }
        let live = self.live.load(Acquire);
        // Subtract from the actual pool, never from a tighter manual or
        // legacy cap. A partial spawn still leaves one translator to drain.
        let available = pressure_limit.min(live).min(live.saturating_sub(shed).max(1));
        if self.max == 0 || self.phase.is_some_and(|phase| !phase.active()) {
            available
        } else {
            available.min(self.max)
        }
    }

    /// [`Room`], of `n` workers asked for.
    fn room(&self, n: usize, pressure: Pressure) -> Room {
        let pressure_limit = background_limit(n, pressure);
        let shed = self.adaptive.map_or(0, AdaptiveShed::slots);
        Room {
            now: self.limit(pressure_limit, shed).saturating_sub(self.active.load(Acquire)),
            burst: pressure_limit < n || shed != 0,
        }
    }

    /// [`Self::room`] of the threads of ours, as it is now.
    fn room_now(&self) -> Room {
        self.room(threads(), stream_pressure())
    }
}

/// What a worker with nothing in hand finds in the queue.
struct Look {
    taken: Option<Arc<Recording>>,
    /// Entries wait that it may not take now.
    capped: bool,
    /// What keeps it from them can end with no event (a streaming burst's
    /// hysteresis runs out): it looks again before long.
    timed: bool,
    /// Under a cap: another sleeping worker is to look at the queue too.
    more: bool,
}

/// A worker's look at the queue, with the queue's lock held. `n`: the workers
/// asked for. `submitting`: a submission waits for its recordings.
fn look(
    ready: &mut ReadyQueue,
    reserve: Reserve,
    n: usize,
    submitting: bool,
    by_size: bool,
    pressure: impl FnOnce() -> Pressure,
) -> Look {
    if !reserve.on() {
        let capped = !ready.queue.is_empty() && !submitting
            && reserve.active.load(Acquire) >= background_limit(n, pressure());
        let taken = if capped { None } else { ready.pick(submitting, by_size) };
        return Look { taken, capped, timed: capped, more: false };
    }
    if ready.queue.is_empty() {
        return Look { taken: None, capped: false, timed: false, more: false };
    }
    // Sampling can itself change the number of withheld slots. With none
    // withheld, keep the default pick and streaming rules during submission.
    let pressure = pressure();
    if !reserve.constrained() {
        let limit = background_limit(n, pressure);
        let capped = !submitting && reserve.active.load(Acquire) >= limit;
        let taken = if capped { None } else { ready.pick(submitting, by_size) };
        // A timed sleeper can observe recovery before the frame's recount.
        // Once that recount runs it wakes all eligible takers itself.
        let more = !capped && ready.idle != 0 && !ready.queue.is_empty()
            && reserve.adaptive.is_some_and(|shed| shed.recovered.load(Acquire))
            && reserve.room(n, pressure).now > 1;
        return Look { taken, capped, timed: capped, more };
    }
    let room = reserve.room(n, pressure);
    // What is asked for goes first, whatever the cap: a waiting submission's
    // in the order it had before, then the oldest of the others.
    let urgent = if submitting { take_required(&mut ready.queue, by_size) } else { None };
    let asked = urgent.or_else(|| {
        let oldest = ready.queue.iter().position(|r| r.demanded())?;
        ready.queue.remove(oldest)
    });
    // (This worker is counted once it has taken an entry: one place less.)
    let left = Room { now: room.now.saturating_sub(1), ..room };
    let (taken, more) = match asked {
        Some(r) => (Some(r), ready.takers(|| left) != 0),
        // Nothing queued is asked for. Required work was already checked
        // above, so a submitting worker need only take the front.
        None if room.now != 0 => {
            let next = if submitting { ready.queue.pop_front() } else { ready.pick(false, by_size) };
            (next, ready.idle != 0 && !ready.queue.is_empty() && left.takes())
        }
        None => (None, false),
    };
    let capped = taken.is_none();
    Look { taken, capped, timed: capped && room.burst, more }
}

fn boost_cap(logical: usize, n: usize, pressure: Pressure) -> usize {
    match pressure {
        Pressure::Calm => n,
        // Small pools and explicit one-worker overrides still need one donor.
        Pressure::BoostOnly => (logical / 2).saturating_sub(2).max(2).min(n.saturating_sub(1).max(1)),
        Pressure::Active | Pressure::Critical => (logical / 2).saturating_sub(1).clamp(1, n),
    }
}

fn translator_logical_for(cpus: WorkerCpus, fast_cores: bool) -> usize {
    if fast_cores { cpus.frame } else { cpus.unbound }
}

// Keep pool sizing and priority donations on the same budget as the workers
// spawned in start(). Only LARP_THIN_CORES=fast/pcores binds them.
fn translator_logical() -> usize {
    static LOGICAL: OnceLock<usize> = OnceLock::new();
    *LOGICAL.get_or_init(|| translator_logical_for(WorkerCpus::current(), fast_cores_enabled()))
}

fn boost_limit(pressure: Pressure, blocked: bool) -> usize {
    if pressure == Pressure::Calm {
        return threads();
    }
    let logical = translator_logical();
    // Reserve one donation for the list the submitter actually sleeps on.
    boost_cap(logical, threads(), pressure) - usize::from(!blocked)
}

fn reserve_boost(count: &AtomicUsize, limit: usize, apply: impl FnOnce() -> bool) -> bool {
    if count.fetch_update(AcqRel, Acquire, |n| (n < limit).then_some(n + 1)).is_err() {
        return false;
    }
    if apply() {
        return true;
    }
    count.fetch_sub(1, AcqRel);
    false
}

fn should_demote(required: bool, waiting: bool) -> bool {
    !required && !waiting
}

/// [`should_demote`], but with `LARP_THIN_PRIORITY_HOLD` not while a list a
/// submission waits for is still queued: this worker takes it at its next
/// chunk boundary and would be raised again at once.
fn demotion_due(required: bool, waiting: bool, hold: bool, urgent: impl FnOnce() -> bool) -> bool {
    should_demote(required, waiting) && !(hold && urgent())
}

/// Whether a blocked submission's list still waits for a worker.
fn urgent_queued() -> bool {
    SUBMITTING.load(Acquire) != 0 && held(&READY).queue.iter().any(|r| r.required.load(Acquire))
}

/// `LARP_THIN_PRIORITY_HOLD` (default on): a raised translator is not lowered
/// where that only hurts. On a busy processor the OS takes a thread off its
/// core the moment it is lowered, so:
/// - not between taking a recording and publishing its owner: a submission
///   that needs the recording could not raise the worker again and would wait
///   behind the title's threads for it;
/// - not just before sleeping: the worker would stay runnable but neither
///   asleep nor at work, and a submission would count and wake one too few;
/// - not while urgent work is queued ([`demotion_due`]).
///
/// It is lowered once it has background work in hand, where it can be raised
/// again. `0` lowers at each of these points, as before.
fn priority_hold() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| default_on_flag(std::env::var("LARP_THIN_PRIORITY_HOLD").ok().as_deref()))
}

fn boost_owner(rec: &Recording, blocked: bool) {
    if priority_mode().peak_priority() == 0 {
        return;
    }
    let packed = rec.owner.load(Acquire);
    if let Some((slot, ep)) = unpack_owner(packed) {
        WORKER_SLOTS[slot].boost_if_epoch(ep, false, blocked);
    }
}

fn wake_workers(wake_count: usize) {
    wake_on(&WORK, wake_count);
}

fn wake_on(work: &Condvar, wake_count: usize) {
    if wake_count > 1 {
        work.notify_all();
    } else if wake_count == 1 {
        work.notify_one();
    }
}

/// Optional per-submission wall times. Worker activity can overlap every
/// interval. This cannot by itself attribute time to the GPU or driver.
fn trace_us() -> u64 {
    static US: OnceLock<u64> = OnceLock::new();
    *US.get_or_init(|| {
        std::env::var("LARP_THIN_TRACE_MS")
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .unwrap_or(0)
            .saturating_mul(1_000)
    })
}


/// Maximum cached back-lists per host list type (`[0]` direct, `[1]` compute):
/// `BACKS_MOST * 2 <= 96` total (NOT Whiskey's 512) so idle lists never hoard
/// `Pool::Bind` / allocator VRAM.
const BACKS_MOST: usize = 48;

/// Shells that hold nothing at all (no host list, a cleared draw state) are
/// kept past [`BACKS_MOST`]: gameplay records well over a hundred lists a
/// frame, and each one thrown away is a draw state built again on a
/// translator. They pin neither card memory nor title resources.
const BACKS_PRISTINE_MOST: usize = 160;

/// Lists of ours no recording uses, split by host command list type:
/// `[0]` direct, `[1]` compute (`kind == 2`).
static BACKS: [Mutex<Vec<usize>>; 2] = [Mutex::new(Vec::new()), Mutex::new(Vec::new())];

/// A title list's calls, handed over in chunks, and the list of ours they
/// are made on.
pub(crate) struct Recording {
    kind: u32,
    inner: Mutex<Inner>,
    /// Translated to its end.
    done: AtomicBool,
    /// A translated memory wait already guarantees a queue cut. The
    /// submitter may use this bit, never the still-open back itself.
    cut: AtomicBool,
    /// Set before submission closes this recording. A reset gets a fresh one.
    required: AtomicBool,
    /// Number of threads currently waiting on [`Self::moved`]; avoids calling
    /// `Condvar::notify_all()` on every chunk when no submitter is waiting.
    waiters: std::sync::atomic::AtomicU32,
    /// Mirror of `inner.back` for lock-free reads once created.
    back_ptr: std::sync::atomic::AtomicUsize,
    /// Told when chunks are translated and when it is done.
    moved: Condvar,
    abandoned: AtomicBool,
    /// Chunks handed over, and translated.
    handed: AtomicU64,
    translated: AtomicU64,
    /// Command words handed over, and translated (finer-grained LPT estimate).
    handed_words: AtomicU64,
    translated_words: AtomicU64,
    /// Packed `(slot + 1) | (epoch << 8)` of the worker currently translating
    /// this recording (0 when none), for instant priority inheritance.
    owner: AtomicU64,
    /// It holds a call that keeps it out of a carrier ([`carrier_breaker`]),
    /// or a call made outside the stream.
    solo: AtomicBool,
    /// Its submission has come and placed it ([`Batch::place`]): its close
    /// leaves no list open for a recording after it.
    planned: AtomicBool,
    /// Another recording follows in its list of ours ([`Inner::chain`]): its
    /// close leaves that open (`super::close_segment`).
    continues: AtomicBool,
    /// It was translated into the list of the recording before it
    /// ([`Inner::carrier`]) and has none of its own.
    appended: AtomicBool,
    /// The words of the recordings chained behind it, for the order of work.
    chain_words: AtomicU64,
    /// The submission that placed it ([`Batch::place`]) and is not through
    /// with it yet, by its number (0: none). Only that one may chain it, take
    /// it from the queued or look at its list of ours: a second submission
    /// that names it meanwhile waits ([`Placed::waits`]).
    placer: AtomicU64,
}

#[derive(Default)]
struct Inner {
    trace: Option<Arc<RecordingTrace>>,
    /// Keep translated chunks in front of the pending ones. Commands can
    /// name places in their buffers until CLOSE.
    chunks: Vec<Vec<u64>>,
    finished: usize,
    /// COM objects (`This`) pinned via `AddRef` for the duration of this
    /// recording; released after `CLOSE` finishes translating or on `Drop`.
    refs: Vec<usize>,
    /// It is among [`READY`] or being translated.
    scheduled: bool,
    /// The list of ours (0: none yet).
    back: usize,
    /// External calls need intermediate progress. Submitters only need CLOSE.
    /// Registered and checked under the same lock as the translated count.
    progress_waiters: usize,
    /// That list was closed by the stream.
    closed: bool,
    /// Closed by the title with nothing handed over, and kept from the
    /// threads for its submission ([`Front::close_holding`]): its one chunk is
    /// here, and it is neither among [`READY`] nor being translated.
    held: bool,
    /// The recording translated right after this one, by the same thread,
    /// into the same list if that is still a carrier then
    /// ([`Recording::pass_carrier`]).
    chain: Option<Arc<Recording>>,
    /// The recording whose list of ours this one is translated into in place
    /// of one of its own (which keeps that list alive): set when it is placed
    /// behind one translated before, else when the recording before it in its
    /// run ends.
    carrier: Option<Arc<Recording>>,
    /// The last recording placed in the list of ours this one is in (none,
    /// or gone: nothing is to come there). Until that one is translated the
    /// list is open and a thread may be at it ([`Recording::group_done`]).
    group_last: std::sync::Weak<Recording>,
}

impl Inner {
    // Only a completed recording can have a reader. Keep its snapshot stable
    // even if a stream unexpectedly has more work after CLOSE.
    fn trace_mut(&mut self) -> Option<&mut RecordingTrace> {
        self.trace.as_mut().map(Arc::make_mut)
    }

    fn needs_wake(&self, closed: bool, waiters: &std::sync::atomic::AtomicU32) -> bool {
        self.progress_waiters != 0 || (closed && waiters.load(Acquire) != 0)
    }

    /// Only advance these counters under the recording lock. With writers
    /// serialized, a release store publishes the new count to waiters.
    fn advance(&mut self, count: &AtomicU64) {
        self.advance_by(count, 1);
    }

    fn advance_by(&mut self, count: &AtomicU64, delta: u64) {
        count.store(count.load(Relaxed).wrapping_add(delta), Release);
    }

    fn has_pending(&self) -> bool {
        self.finished < self.chunks.len()
    }

    /// The one scheduled translator takes a chunk out while the front can
    /// append more. Moving the Vec leaves the command words at the same address.
    fn next_chunk(&mut self) -> Option<Vec<u64>> {
        self.chunks.get_mut(self.finished).map(std::mem::take)
    }

    fn finish_chunk(&mut self, words: Vec<u64>) {
        debug_assert!(self.chunks[self.finished].is_empty());
        self.chunks[self.finished] = words;
        self.finished += 1;
    }

    fn take_finished(&mut self) -> Vec<Vec<u64>> {
        let mut chunks = std::mem::take(&mut self.chunks);
        let finished = std::mem::take(&mut self.finished);
        // CLOSE normally ends the stream. Leave any later chunks queued.
        if finished < chunks.len() {
            self.chunks = chunks.split_off(finished);
        }
        chunks
    }

    fn take_all(&mut self) -> Vec<Vec<u64>> {
        let mut chunks = std::mem::take(&mut self.chunks);
        let finished = std::mem::take(&mut self.finished);
        if finished < chunks.len() {
            // As before, return pending buffers before translated ones. A
            // panicking translator has already dropped its in-flight buffer.
            chunks.rotate_left(finished);
            if chunks[0].is_empty() {
                chunks.remove(0);
            }
        }
        chunks
    }
}

impl Recording {
    fn new(kind: u32) -> Self {
        Recording {
            kind,
            inner: Mutex::new(Inner {
                trace: (trace_us() != 0).then(Arc::<RecordingTrace>::default),
                ..Inner::default()
            }),
            done: AtomicBool::new(false),
            cut: AtomicBool::new(false),
            required: AtomicBool::new(false),
            waiters: std::sync::atomic::AtomicU32::new(0),
            back_ptr: std::sync::atomic::AtomicUsize::new(0),
            moved: Condvar::new(),
            abandoned: AtomicBool::new(false),
            handed: AtomicU64::new(0),
            translated: AtomicU64::new(0),
            handed_words: AtomicU64::new(0),
            translated_words: AtomicU64::new(0),
            owner: AtomicU64::new(0),
            solo: AtomicBool::new(false),
            planned: AtomicBool::new(false),
            continues: AtomicBool::new(false),
            appended: AtomicBool::new(false),
            chain_words: AtomicU64::new(0),
            placer: AtomicU64::new(0),
        }
    }

    /// Remaining untranslated work for LPT (`largest_first`) scheduling:
    /// prefers exact command word count when populated, falling back to chunk count.
    #[inline]
    fn remaining_work(&self) -> u64 {
        let words = self.handed_words.load(Relaxed).saturating_sub(self.translated_words.load(Relaxed));
        // (None but at the head of a run: one thread takes the whole of it.)
        let chained = self.chain_words.load(Relaxed);
        if words != 0 {
            words + chained
        } else {
            self.handed.load(Relaxed).saturating_sub(self.translated.load(Relaxed)) + chained
        }
    }

    fn done(&self) -> bool {
        self.done.load(Acquire)
    }

    /// Whether it is asked for, so that its translation is no longer
    /// speculative ([`Reserve`]): a waiting submission named it, a thread
    /// waits for it (a submission, a call made outside the stream, or a
    /// submission that waits for the one that placed it), or its submission
    /// has come and placed it. The last covers the first of a chain, which
    /// the recordings behind it wait for, and a submission taken ahead.
    #[inline]
    fn demanded(&self) -> bool {
        self.required.load(Acquire) || self.waiters.load(Acquire) != 0 || self.planned.load(Acquire)
    }

    /// A worker at a chunk boundary of this recording, which has more to
    /// translate and nobody to tell: whether it gave the recording back to
    /// `queue`, for more workers are at work than background work may have
    /// (a streaming burst began, or under a cap work that is asked for took
    /// the places, [`Reserve`]). It stays scheduled, and whoever takes it goes
    /// on where this worker stopped. Never one that is asked for.
    ///
    /// Called with the recording's own lock held, so `queue` is only tried.
    /// No worker is told: after this as many are at work as may be, and each
    /// of them looks at the queue when it ends.
    fn yields_excess(
        self: &Arc<Self>,
        active: &mut ActiveWorker,
        queue: &Mutex<ReadyQueue>,
        reserve: Reserve,
        n: usize,
        submitting: impl FnOnce() -> bool,
        pressure: impl Fn() -> Pressure,
    ) -> bool {
        if self.required.load(Acquire) || self.waiters.load(Acquire) != 0 {
            return false;
        }
        // Without a cap all work counts alike while a submission waits, and
        // a worker changes to its recordings instead ([`handoff`]).
        let kept = if reserve.constrained() { self.planned.load(Acquire) } else { submitting() };
        if kept {
            return false;
        }
        let current_limit = || reserve.limit(
            background_limit(n, pressure()), reserve.adaptive.map_or(0, AdaptiveShed::slots),
        );
        let limit = current_limit();
        if active.count.load(Acquire) <= limit {
            return false;
        }
        let Ok(mut ready) = queue.try_lock() else { return false };
        // Looked at again with the queue held: whoever comes to ask for it
        // says so first and looks at the queue after, so either it is seen
        // here or the recording is found there.
        if reserve.constrained() && self.demanded() {
            return false;
        }
        // A wave exit or submission may already have woken all takers
        // before we got READY. Never requeue against that obsolete cap.
        let limit = if reserve.phase.is_some() || reserve.adaptive.is_some() { current_limit() } else { limit };
        if !active.yield_excess(limit) {
            return false;
        }
        ready.queue.push_back(self.clone());
        true
    }

    fn publish_cut(&self) {
        // Pair with the check under inner just before parking.
        let inner = held(&self.inner);
        self.cut.store(true, Release);
        let wake = self.waiters.load(Acquire) != 0;
        drop(inner);
        if wake {
            self.moved.notify_all();
        }
    }

    /// No chunk escaped the front. A null back is omitted by submitted().
    fn mark_empty_done(&self) {
        let mut inner = held(&self.inner);
        debug_assert!(!inner.scheduled && inner.back == 0 && inner.chunks.is_empty());
        inner.closed = true;
        self.done.store(true, Release);
        let wake = inner.needs_wake(true, &self.waiters);
        drop(inner);
        if wake {
            self.moved.notify_all();
        }
    }

    /// The list of ours it went to (null: none yet).
    fn back(&self) -> This {
        let p = self.back_ptr.load(Acquire);
        if p != 0 {
            return p as This;
        }
        held(&self.inner).back as This
    }

    /// Takes it out of [`READY`] if no thread has taken it yet: the caller
    /// translates it ([`Self::run`]).
    fn claim(self: &Arc<Self>) -> bool {
        {
            let mut ready = held(&READY);
            if let Some(i) = ready.queue.iter().position(|r| Arc::ptr_eq(r, self)) {
                ready.queue.remove(i);
                return true;
            }
        }
        // Held for its submission ([`Front::close_holding`]): no thread has
        // it, and the first to need it takes it whole.
        let mut inner = held(&self.inner);
        let was_held = std::mem::take(&mut inner.held);
        inner.scheduled |= was_held;
        was_held
    }

    /// Whether every recording placed in its list of ours is translated: the
    /// list is whole, and no thread translates into it.
    fn group_done(&self) -> bool {
        let last = held(&self.inner).group_last.upgrade();
        last.is_none_or(|last| last.done())
    }

    /// The submission numbered `placer` is through with it: another may
    /// place it. Tells who waits for that ([`Placed::waits`]).
    fn release_placement(&self, placer: u64) {
        // (With the lock a waiter checks under before it sleeps.)
        let inner = held(&self.inner);
        let released = self.placer.compare_exchange(placer, 0, AcqRel, Acquire).is_ok();
        let wake = released && self.waiters.load(Acquire) != 0;
        drop(inner);
        if wake {
            self.moved.notify_all();
        }
    }

    /// How its `CLOSE` ends its list of ours.
    fn close_as(&self) -> Close {
        if self.continues.load(Acquire) {
            Close::Segment
        } else if !carriers::on()
            || self.planned.load(Acquire)
            || self.solo.load(Relaxed)
            || self.abandoned.load(Relaxed)
            || self.handed_words.load(Relaxed) >= carriers::limits().max_words
        {
            Close::Whole
        } else {
            Close::Tail
        }
    }

    /// This recording ended in `back` with that list left open, and `next`
    /// follows it there. If the list is still a carrier (nothing in the
    /// recording cut it or ended it at a write, which the placing did not
    /// see: a slot a wait named only since), `next` takes it. Else it is
    /// closed here, as the recording's own, and `next` opens another.
    fn pass_carrier(self: &Arc<Self>, next: &Arc<Recording>, head: Option<Arc<Recording>>, back: This) {
        if super::carrier_goes_on(back) {
            held(&next.inner).carrier = Some(head.unwrap_or_else(|| self.clone()));
        } else {
            super::close(back);
            carriers::count(carriers::PARTED, 1);
        }
    }

    /// Waits until the chunks handed over so far are translated (and with
    /// `whole`, until it is done); translates it here if no thread of ours
    /// has taken it.
    fn wait(self: &Arc<Self>, whole: bool) {
        let target = self.handed.load(Acquire);
        loop {
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            if self.claim() {
                self.run_guarded();
                continue;
            }
            let inner = held(&self.inner);
            let finished = if whole { self.done() } else { self.translated.load(Acquire) >= target };
            if finished {
                return;
            }
            // A claim can race the worker that takes the next chunk.
            self.wait_for_change(inner, whole, std::time::Duration::from_millis(2));
        }
    }

    fn wait_for_change(
        &self,
        mut inner: std::sync::MutexGuard<'_, Inner>,
        whole: bool,
        timeout: std::time::Duration,
    ) -> bool {
        if !whole {
            inner.progress_waiters += 1;
        }
        self.waiters.fetch_add(1, AcqRel);
        // Publish the waiter before donating so the next chunk cannot
        // mistake this for a completed external call and immediately demote.
        boost_owner(self, true);
        let (mut inner, result) = self.moved.wait_timeout(inner, timeout).unwrap_or_else(|e| e.into_inner());
        self.waiters.fetch_sub(1, Release);
        if !whole {
            inner.progress_waiters -= 1;
        }
        !result.timed_out()
    }

    fn run_guarded(self: &Arc<Self>) {
        // An inline caller must finish its work before returning: the
        // recording, and those chained behind it in its list ([`carriers`]).
        let mut next = self.run_slice(None);
        while let Some(recording) = next {
            next = recording.run_slice(None);
        }
    }

    fn run_slice(self: &Arc<Self>, active: Option<&mut ActiveWorker>) -> Option<Arc<Self>> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.run_inner(active.is_some(), active)))
            .unwrap_or_else(|_| crate::host::fail(format_args!("a thread that translates lists panicked")))
    }

    #[cfg(test)]
    fn run(self: &Arc<Self>, worker: bool) -> Option<Arc<Self>> {
        self.run_inner(worker, None)
    }

    /// Translates what there is. Combines recording the previous chunk's
    /// completion with taking the next chunk under a single `self.inner` lock.
    fn run_inner(self: &Arc<Self>, worker: bool, mut active: Option<&mut ActiveWorker>) -> Option<Arc<Self>> {
        let slot = active.as_ref().map(|worker| worker.slot);
        let mode = priority_mode();
        let demand_prio = slot.is_some() && mode == PriorityMode::Demand;
        let active_epoch = slot.map(|s| (s, WORKER_SLOTS[s].begin_recording()));
        let _owner_guard = active_epoch.map(|(s, ep)| {
            let token = pack_owner(s, ep);
            self.owner.store(token, Release);
            OwnerGuard {
                owner: &self.owner,
                worker: &WORKER_SLOTS[s],
                token,
            }
        });
        if demand_prio
            && let Some((s, ep)) = active_epoch
            && self.required.load(Acquire)
            && SUBMITTING.load(Acquire) != 0
        {
            WORKER_SLOTS[s].boost_if_epoch(ep, true, false);
        }

        let by_size = largest_first();
        let mut completed = 0usize;
        let mut prev: Option<(Vec<u64>, bool)> = None;
        let mut tracing = false;
        let mut timing = None;
        let mut back: This = std::ptr::null();
        loop {
            let (chunk, wake_done, need_back) = {
                let mut inner = held(&self.inner);
                if let Some((done_chunk, closed)) = prev.take() {
                    if let Some(t) = inner.trace_mut() && let Some(sample) = timing.take() {
                        t.chunk(sample);
                    }
                    let done_words = done_chunk.len() as u64;
                    inner.finish_chunk(done_chunk);
                    inner.advance_by(&self.translated_words, done_words);
                    inner.advance(&self.translated);
                    // Waking a submitter for each chunk makes it rescan a
                    // batch that is still running. handoff() still checks
                    // every waiter, including those waiting for CLOSE.
                    let wake = inner.needs_wake(closed, &self.waiters);
                    if closed {
                        inner.closed = true;
                        let kept = inner.take_finished();
                        let next_chunk = inner.next_chunk();
                        let refs = if next_chunk.is_none() {
                            inner.scheduled = false;
                            std::mem::take(&mut inner.refs)
                        } else {
                            Vec::new()
                        };
                        // The recording placed behind this one, and the
                        // recording whose list both are in (none: this one's).
                        let chained = inner.chain.take().map(|next| (next, inner.carrier.clone()));
                        // Its list goes to the one after it before it is
                        // known as done: a submission names a carrier once
                        // all of it is translated.
                        let mut wake = wake;
                        if let Some((next, head)) = &chained {
                            drop(inner);
                            self.pass_carrier(next, head.clone(), back);
                            inner = held(&self.inner);
                            // (Whoever began to wait meanwhile.)
                            wake |= inner.needs_wake(true, &self.waiters);
                        }
                        self.done.store(true, Release);
                        drop(inner);
                        // Completion has already been published. A sleeping
                        // submitter need not wait for recycling or COM cleanup.
                        if wake {
                            self.moved.notify_all();
                        }
                        give_back(kept);
                        if !refs.is_empty() {
                            release_refs(refs);
                        }
                        if let Some((next, _)) = chained {
                            // (A placed recording is closed: nothing follows its CLOSE.)
                            return Some(next);
                        }
                        (next_chunk?, false, false)
                    } else {
                        completed += 1;
                        // When a burst starts mid-recording, return excess
                        // background work at a chunk boundary. Keep scheduled
                        // set and never surrender a recording with a waiter.
                        if let Some(active) = active.as_deref_mut()
                            && !wake && inner.has_pending()
                            && self.yields_excess(
                                active, &READY, Reserve::ours(), threads(),
                                || SUBMITTING.load(Acquire) != 0, stream_pressure,
                            )
                        {
                            // (Whoever takes it waits for this lock first.)
                            if let Some(t) = inner.trace_mut() {
                                t.queued = Some(std::time::Instant::now());
                            }
                            return None;
                        }
                        if worker
                            && SUBMITTING.load(Acquire) != 0
                            && completed.is_multiple_of(WORKER_QUANTUM)
                            && !self.required.load(Acquire)
                            && inner.has_pending()
                            && !wake
                            && let Ok(mut ready) = READY.try_lock()
                            && let Some(next) = handoff(&mut ready.queue, self, by_size)
                        {
                            // Exchange one active recording for one queued one.
                            // The number of runnable jobs has not changed.
                            if let Some(t) = inner.trace_mut() {
                                t.queued = Some(std::time::Instant::now());
                                t.handoffs += 1;
                            }
                            return Some(next);
                        }
                        let next_chunk = inner.next_chunk();
                        if next_chunk.is_none() {
                            inner.scheduled = false;
                            drop(inner);
                            if wake {
                                self.moved.notify_all();
                            }
                            return None;
                        }
                        (next_chunk.unwrap(), wake, false)
                    }
                } else {
                    let Some(chunk) = inner.next_chunk() else {
                        inner.scheduled = false;
                        let wake = self.waiters.load(Acquire) != 0;
                        drop(inner);
                        if wake {
                            self.moved.notify_all();
                        }
                        return None;
                    };
                    if let Some(t) = inner.trace_mut() {
                        tracing = true;
                        t.resume(std::time::Instant::now());
                    }
                    let existing_back = inner.back;
                    if existing_back != 0 {
                        back = existing_back as This;
                    }
                    (chunk, false, existing_back == 0)
                }
            };
            if wake_done {
                self.moved.notify_all();
            }
            // Allocate/pop the host back-list off `self.inner` so recording and
            // submitting threads never stall behind `BACKS` or `CreateCommandList`.
            if need_back {
                // Behind another recording in its list ([`carriers`]): that
                // one's, which this recording names and does not own.
                let carrier = held(&self.inner).carrier.clone();
                let b = match carrier {
                    Some(head) => {
                        self.appended.store(true, Release);
                        head.back() as usize
                    }
                    None => {
                        let b = back_list(self.kind) as usize;
                        held(&self.inner).back = b;
                        b
                    }
                };
                self.back_ptr.store(b, Release);
                back = b as This;
            }
            if mode.peak_priority() > 0 && let Some((s, ep)) = active_epoch {
                let slot = &WORKER_SLOTS[s];
                let required = self.required.load(Acquire);
                let waiting = self.waiters.load(Acquire) != 0;
                if slot.is_boosted() {
                    if demand_prio && demotion_due(required, waiting, priority_hold(), urgent_queued) {
                        slot.ensure_normal();
                    } else {
                        let limit = boost_limit(stream_pressure(), waiting);
                        slot.demote_excess(&BOOSTED_WORKERS, limit, set_thread_priority_os);
                    }
                } else if mode == PriorityMode::AboveNormal || waiting || required && SUBMITTING.load(Acquire) != 0 {
                    slot.boost_if_epoch(ep, true, waiting);
                }
            }
            // (A global table is read under [`reading`], at each draw.)
            let start = tracing.then(trace::Start::now);
            let (calls, closed) = translate(back, &chunk, self);
            if let Some(start) = start {
                timing = Some(start.finish(calls, closed, worker));
            }
            prev = Some((chunk, closed));
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.retire_back(&BACKS);
        // A partial recording can still refer to its words while close flushes it.
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        if inner.held {
            // Held for a submission that never came: no thread took its
            // words, so the blocks they name are still theirs to free.
            for chunk in &inner.chunks {
                for (op, args) in commands(chunk) {
                    if op == UPLOAD {
                        // SAFETY: allocate_upload records each owned box exactly once.
                        unsafe { drop(Box::from_raw(args[0] as *mut Upload)) };
                    } else if op == COPY_TEXTURE_SNAPSHOT {
                        // SAFETY: copy_texture_region records each owned snapshot once.
                        unsafe { drop(Box::from_raw(args[0] as *mut HairCopySnapshot)) };
                    }
                }
            }
        }
        give_back(inner.take_all());
        release_refs(inner.refs.drain(..));
    }
}

impl Recording {
    fn retire_back(&mut self, pools: &[Mutex<Vec<usize>>; 2]) {
        let inner = self.inner.get_mut().unwrap_or_else(|e| e.into_inner());
        if inner.back != 0 {
            // FG inputs are keyed by the translated back, never the front.
            // Its next RESET may now be arbitrarily far away if lists are
            // elided. Retire abandoned inputs before pooling that back.
            if *self.abandoned.get_mut() {
                crate::dlssfg::discard_recording(inner.back as This);
            }
            if !inner.closed {
                // Left in the middle.
                super::close(inner.back as This);
            }
            let most = if super::release_back(inner.back as This) { BACKS_PRISTINE_MOST } else { BACKS_MOST };
            let pool = usize::from(compute_for(self.kind));
            let keep = {
                let mut backs = held(&pools[pool]);
                (backs.len() < most).then(|| backs.push(inner.back)).is_some()
            };
            if !keep {
                // SAFETY: `back_list` made it with `Box::into_raw`; nobody uses it.
                unsafe { drop(Box::from_raw(inner.back as *mut List)) };
            }
            inner.back = 0;
        }
    }
}

/// How a recording's `CLOSE` ends its list of ours ([`Recording::close_as`]).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Close {
    /// The list is closed, as the title's close did (`super::close`).
    Whole,
    /// Another recording follows in the list, which stays open
    /// (`super::close_segment`).
    Segment,
    /// The recording's submission has not come: the list may stay open for
    /// the recordings after it there (`super::close_tail`).
    Tail,
}

/// Cached shells have no host. RESET will acquire one on the translator.
fn back_list(kind: u32) -> This {
    let kept = held(&BACKS[usize::from(compute_for(kind))]).pop();
    if let Some(back) = kept {
        // SAFETY: a list of ours nobody uses.
        unsafe { (*(back as *mut List)).kind = kind };
        return back as This;
    }
    Box::into_raw(super::back_list_boxed(kind)).cast_const().cast()
}

thread_local! {
    /// This thread is one of ours that translates.
    static TRANSLATOR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

thread_local! {
    /// A submitting thread's spin before it sleeps on a list.
    static SUBMIT_SPIN: std::cell::RefCell<Option<Spin>> = const { std::cell::RefCell::new(None) };
}

fn fast_cores_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("LARP_THIN_CORES").ok().as_deref().map(str::trim),
            Some("1" | "fast" | "pcores" | "FAST" | "PCORES")
        )
    })
}

/// Called by thread placement before the first title list.
pub fn set_stream_topology(physical: usize, background: usize) {
    let _ = STREAM_TOPOLOGY.set((physical, background));
}

fn cap_16t() -> bool {
    static CAP: OnceLock<bool> = OnceLock::new();
    *CAP.get_or_init(|| opt_in_flag(std::env::var("LARP_THIN_CAP_16T").ok().as_deref()))
}

fn threads_for(logical: usize, physical: usize, explicit: Option<usize>, cap_16t: bool) -> usize {
    if let Some(n) = explicit.filter(|&n| n != 0) {
        n.min(MOST_THREADS)
    } else if logical <= 6 || (1..=4).contains(&physical) {
        2
    } else if logical <= 8 {
        3
    } else if cap_16t && logical <= 16 {
        // @amazedturnip (#3633): leave room beside the 7-8 recording
        // threads on 14-16T. Larger pools can already fit both sets of
        // eight, and a 12T pool still gets its usual six translators.
        (logical / 2).min(6)
    } else {
        (logical / 2).min(8)
    }
}

fn threads() -> usize {
    static COUNT: OnceLock<usize> = OnceLock::new();
    *COUNT.get_or_init(|| {
        let explicit = std::env::var("LARP_THIN_THREADS").ok().and_then(|s| s.trim().parse().ok());
        threads_for(translator_logical(), STREAM_TOPOLOGY.get().map_or(0, |t| t.0), explicit, cap_16t())
    })
}

#[cfg(test)]
fn priority_for(asked: Option<&str>) -> i32 {
    PriorityMode::parse(asked).peak_priority()
}

pub(super) fn priority() -> i32 {
    priority_mode().peak_priority()
}

fn early_large_enabled(by_size: bool, asked: Option<&str>) -> bool {
    by_size && default_on_flag(asked)
}

fn start() {
    let n = threads();
    let prio_mode = priority_mode();
    let fast_cores = fast_cores_enabled();
    let by_size = largest_first();
    let early_large = early_large_enabled(by_size, std::env::var("LARP_THIN_EARLY_LARGE").ok().as_deref());
    if early_large {
        held(&READY).early_large = EarlyLarge::Scan;
    }
    let reserve = Reserve::ours();
    // Pool startup runs once and covers even builds that skip the scheduler entirely.
    if reserve.phase.is_none() && background_phase_requested() {
        tracing::warn!(
            background_max = reserve.max,
            "LARP_THIN_BACKGROUND_PHASE inactive: lpt_exec_task hook not installed, using fixed LARP_THIN_BACKGROUND_MAX"
        );
    }
    if !reserve.on() && background_max_from(std::env::var("LARP_THIN_BACKGROUND_MAX").ok().as_deref(), true) != 0 {
        tracing::warn!(
            "LARP_THIN_BACKGROUND_MAX needs the early priority (LARP_THIN_EARLY_PRIORITY): no cap for this run"
        );
    }
    if !early_priority() && opt_in_flag(std::env::var("LARP_THIN_ADAPTIVE_SHED").ok().as_deref()) {
        tracing::warn!("LARP_THIN_ADAPTIVE_SHED needs LARP_THIN_EARLY_PRIORITY: disabled for this run");
    }
    for i in 0..n {
        LIVE_WORKERS.fetch_add(1, AcqRel);
        let lifetime = WorkerLifetime;
        let worker = move || {
            let _lifetime = lifetime;
            TRANSLATOR.set(true);
            let slot = i.min(MOST_THREADS - 1);
            SHARD.set(slot);
            if fast_cores {
                crate::host::frame_thread();
            }
            if prio_mode.disable_throttling() {
                crate::host::disable_thread_power_throttling();
            }
            let _registration = (prio_mode.peak_priority() > 0)
                .then(|| WORKER_SLOTS[slot].register_current_thread());
            let hold = priority_hold();
            let spin_most = spin_us();
            let mut spin = Spin::new(spin_most);
            // The last recording was left open: its recorder has more to come.
            let mut expecting = false;
            loop {
                // Raised, but not among BOOSTED_WORKERS while there is no work.
                let mut asleep_raised = false;
                let (mut recording, mut active, more) = {
                    let mut ready = held(&READY);
                    let mut tried_restore = false;
                    loop {
                        let submitting = SUBMITTING.load(Acquire) != 0;
                        let Look { taken, capped, timed, more } =
                            look(&mut ready, reserve, n, submitting, by_size, stream_pressure);
                        if let Some(r) = taken {
                            // Admissions are serialized by READY. Count calm work too so a
                            // pressure transition sees already-running background slices.
                            break (r, ActiveWorker::admit(slot), more);
                        }
                        // Only a worker about to park must restore unconditionally.
                        // Recheck READY after the OS call, even if it failed.
                        if !tried_restore && prio_mode.peak_priority() > 0 && WORKER_SLOTS[slot].is_boosted() {
                            drop(ready);
                            if hold {
                                asleep_raised = WORKER_SLOTS[slot].sleeps_raised(&BOOSTED_WORKERS);
                            } else {
                                WORKER_SLOTS[slot].ensure_normal();
                            }
                            tried_restore = true;
                            ready = held(&READY);
                            continue;
                        }
                        // Once per recording.
                        if std::mem::take(&mut expecting) && !capped && may_spin(&WORKER_SLOTS[slot], ready.spinning) {
                            let us = spin.next(spin_most);
                            if us != 0 {
                                ready.spinning += 1;
                                let seen = GIVEN.load(Acquire);
                                drop(ready);
                                let came = spin_until(us, || GIVEN.load(Acquire) != seen);
                                spin.ended(came, spin_most);
                                ready = held(&READY);
                                ready.spinning -= 1;
                                continue;
                            }
                        }
                        PARKS.fetch_add(1, Relaxed);
                        ready.idle += 1;
                        ready = if timed {
                            // Hysteresis can expire without another producer event.
                            WORK.wait_timeout(ready, std::time::Duration::from_millis(20))
                                .unwrap_or_else(|e| e.into_inner()).0
                        } else {
                            // (Also kept from the queue by the cap alone: each
                            // change that ends that tells a worker, [`Reserve`].)
                            WORK.wait(ready).unwrap_or_else(|e| e.into_inner())
                        };
                        ready.idle -= 1;
                    }
                };
                if more {
                    WORK.notify_one();
                }
                if asleep_raised {
                    WORKER_SLOTS[slot].woken(&BOOSTED_WORKERS);
                }
                loop {
                    // Held back, run_inner lowers it with the owner published.
                    if !hold
                        && prio_mode == PriorityMode::Demand
                        && WORKER_SLOTS[slot].is_boosted()
                        && (!recording.required.load(Acquire) || SUBMITTING.load(Acquire) == 0)
                    {
                        WORKER_SLOTS[slot].ensure_normal();
                    }
                    match recording.run_slice(Some(&mut active)) {
                        Some(next) => recording = next,
                        None => {
                            expecting = spin_most != 0 && !recording.done() && !recording.abandoned.load(Acquire);
                            break;
                        }
                    }
                }
            }
        };
        // A draw can make the pipeline it needs on this thread (make_here).
        let thread = crate::pipeline::worker_builder().name(format!("larp-list-{i}"));
        if let Err(e) = thread.spawn(worker) {
            tracing::warn!(error = %e, "deferred lists: a thread less to translate them");
        }
    }
    tracing::info!(
        threads = n,
        cap_16t = cap_16t(),
        early_priority = early_priority(),
        largest_first = by_size,
        early_large,
        priority = prio_mode.label(),
        priority_hold = priority_hold(),
        tail_boost = tail_boost().is_some(),
        spin_us = spin_us(),
        background_max = reserve.max,
        background_phase = reserve.phase.is_some(),
        adaptive_shed = reserve.adaptive.is_some(),
        disable_throttling = prio_mode.disable_throttling(),
        cores = if fast_cores { "fast" } else { "all" },
        "deferred lists: list calls are written down and translated by threads of ours (LARP_DEFER_LISTS=1, or auto: as tried)"
    );
}

/// The front of a title list whose calls are written down.
fn front<'a>(this: This) -> &'a mut Front {
    // SAFETY: only open-list recording methods call this. The title gives
    // one thread exclusive recording access until close. All submission
    // paths (including the priority pass) use locked_front instead.
    unsafe { (*this.cast_mut().cast::<List>()).thin.get_mut() }.unwrap_or_else(|e| e.into_inner())
}

fn locked_front<'a>(this: This) -> MutexGuard<'a, Front> {
    // SAFETY: a live front. Serialize only this list's handoff, and release
    // the guard before waiting for translation or touching another front.
    held(unsafe { &(*this.cast::<List>()).thin })
}

/// Whether `this` is a title list whose calls are written down.
pub(crate) fn is_front(this: This) -> bool {
    if this.is_null() {
        return false;
    }
    // SAFETY: an object whose first field is its function table.
    let table = unsafe { this.cast::<*const ()>().read() };
    table == super::THIN_FUNCTIONS.0.as_ptr().cast() || table == super::NEWER_THIN_FUNCTIONS.0.as_ptr().cast()
}

/// The list of ours to use for `this` now, for a call made outside the
/// stream (a method not written down, an upscaler's or a ray tracing
/// build's recording): what was handed over before is translated first, so
/// the call takes its place in order. `this` itself if it is not a title
/// list written down; null if it has no recording.
pub(crate) fn for_external(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    let recording = {
        let mut front = locked_front(this);
        front.hand_over();
        front.recording.clone()
    };
    let Some(recording) = recording else { return std::ptr::null() };
    // What is recorded outside the stream may leave the list of ours in a
    // state of its own, or key what it records by that list: it shares it
    // with no other recording ([`carriers`]).
    recording.solo.store(true, Relaxed);
    recording.wait(false);
    recording.back()
}

/// The list a submission of `this` will name in its place ([`submitted`]):
/// the list of ours of its recording so far (no wait), else `this`.
pub(crate) fn submitted_as(this: This) -> This {
    if !is_front(this) {
        return this;
    }
    match &locked_front(this).recording {
        Some(recording) => recording.back(),
        None => this,
    }
}

fn largest_first() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        default_on_flag(std::env::var("LARP_THIN_LARGEST_FIRST").ok().as_deref())
    })
}

fn steal_smallest() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| default_on_flag(std::env::var("LARP_THIN_STEAL_SMALLEST").ok().as_deref()))
}

fn prefix_flush() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| default_on_flag(std::env::var("LARP_THIN_PREFIX_FLUSH").ok().as_deref()))
}

// Adapted from Tequila v0.2.0. Only reorder translation work, never the
// submission slots. Cache each key once as workers advance during the sort.
fn promote_pending(
    pending: &mut [Arc<Recording>],
    queue: &Mutex<ReadyQueue>,
    by_size: bool,
    workers_first: bool,
) -> (Option<Arc<Recording>>, usize) {
    let reserve = Reserve::ours();
    promote_pending_under(pending, queue, by_size, workers_first, reserve, || reserve.room_now())
}

/// [`promote_pending`]. Under a cap on speculative translation the sleeping
/// workers to wake are counted from the whole queue ([`ReadyQueue::takers`]):
/// those promoted are asked for, and a worker the cap kept from them sleeps
/// until it is told.
fn promote_pending_under(
    pending: &mut [Arc<Recording>],
    queue: &Mutex<ReadyQueue>,
    by_size: bool,
    workers_first: bool,
    reserve: Reserve,
    room: impl FnOnce() -> Room,
) -> (Option<Arc<Recording>>, usize) {
    let wake = |ready: &ReadyQueue, promoted: usize| {
        if reserve.constrained() { ready.takers(room) } else { promoted.min(ready.idle) }
    };
    if pending.len() > 1 && (by_size || pending.iter().any(|r| r.kind != 0)) {
        pending.sort_by_cached_key(|r| std::cmp::Reverse(work_key(r, by_size)));
    }
    if pending.len() >= 16 {
        // Pending holds the pointers live. Rank duplicates by their first slot.
        let mut ranks = crate::host::FastMap::default();
        ranks.reserve(pending.len());
        for (rank, rec) in pending.iter().enumerate() {
            ranks.entry(Arc::as_ptr(rec) as usize).or_insert(rank);
        }
        let mut slots = vec![None; pending.len()];
        let mut ready = held(queue);
        for _ in 0..ready.queue.len() {
            let rec = ready.queue.pop_front().unwrap();
            if let Some(&rank) = ranks.get(&(Arc::as_ptr(&rec) as usize))
                && !rec.done() && slots[rank].is_none()
            {
                slots[rank] = Some(rec);
            } else {
                ready.queue.push_back(rec);
            }
        }
        let mut ordered = slots.iter_mut().filter_map(Option::take);
        let first = if workers_first { None } else { ordered.next() };
        let mut remaining = 0;
        for rec in ordered.rev() {
            ready.queue.push_front(rec);
            remaining += 1;
        }
        return (first, wake(&ready, remaining));
    }
    let mut promoted = smallvec::SmallVec::<[Arc<Recording>; 8]>::new();
    let mut ready = held(queue);
    if ready.queue.is_empty() {
        return (None, 0);
    }
    for rec in pending {
        if !rec.done()
            && let Some(pos) = ready.queue.iter().position(|r| Arc::ptr_eq(r, rec))
            && let Some(r) = ready.queue.remove(pos)
        {
            promoted.push(r);
        }
    }
    let mut ordered = promoted.into_iter();
    let first = if workers_first { None } else { ordered.next() };
    let remaining = ordered.len();
    for r in ordered.rev() {
        ready.queue.push_front(r);
    }
    let wake = wake(&ready, remaining);
    (first, wake)
}

// Only remove a live queue entry from this batch. Running jobs can
// change size during promotion, and copies sort ahead of graphics, so
// pending.last() alone need not be the smallest available job.
fn claim_pending(
    ready: &mut VecDeque<Arc<Recording>>,
    pending: &[Arc<Recording>],
    smallest: bool,
    active: usize,
    workers: usize,
) -> Option<Arc<Recording>> {
    if ready.is_empty() || smallest && active < workers {
        return None;
    }
    // The smallest is usually still queued. Avoid a search of READY
    // for every larger entry while holding the worker admission lock.
    if smallest && let Some(lightest) = pending.iter().min_by_key(|r| r.remaining_work())
        && let Some(pos) = ready.iter().position(|r| Arc::ptr_eq(r, lightest))
    {
        return ready.remove(pos);
    }
    let mut best = None;
    for rec in pending {
        let size = if smallest { rec.remaining_work() } else { 0 };
        if best.is_some_and(|(_, weight)| size >= weight) {
            continue;
        }
        if let Some(pos) = ready.iter().position(|r| Arc::ptr_eq(r, rec)) {
            best = Some((pos, size));
            if size == 0 {
                break;
            }
        }
    }
    ready.remove(best?.0)
}

// Resolve only completed slots, compacting in place. Null direct slots
// survive as before, while an elided or missing translated back contributes
// nothing. Never look through a gap, even if later workers have finished.
#[derive(Default)]
struct Prefix {
    next: usize,
    written: usize,
}

impl Prefix {
    fn advance(
        &mut self,
        slots: &[Option<Arc<Recording>>],
        placed: &Placed,
        out: &mut [This],
        check_cut: bool,
    ) -> bool {
        while self.next < slots.len() {
            let list = match &slots[self.next] {
                None => out[self.next],
                Some(rec) => {
                    if !rec.done() {
                        return check_cut && rec.cut.load(Acquire);
                    }
                    if placed.on {
                        // Translated into the list of a recording before it
                        // ([`carriers`]): that one's slot named it.
                        if placed.follows(self.next) && rec.appended.load(Acquire) {
                            self.next += 1;
                            continue;
                        }
                        // A list is named once every recording placed in it
                        // is translated (it is whole, and closed, only then),
                        // and once the submission that placed it is through.
                        if placed.waits_at(self.next) || !rec.group_done() {
                            return false;
                        }
                    }
                    let back = rec.back();
                    if back.is_null() {
                        self.next += 1;
                        continue;
                    }
                    back
                }
            };
            if check_cut && super::cut_list(list) {
                return true;
            }
            out[self.written] = list;
            self.written += 1;
            self.next += 1;
        }
        false
    }
}

impl crate::queue::ThinBatch<'_> {
    pub(crate) fn prefix_enabled() -> bool {
        prefix_flush()
    }

    /// The lists of ours for a submission of `lists`, and its hold on their
    /// recordings, to keep until the lists are taken ([`Placing`]).
    pub(crate) fn translate(&mut self, lists: &[This]) -> (Vec<This>, Placing) {
        submitted_prefix(lists, Some(|ready: &[This]| self.send_prefix(ready)))
    }

    /// Takes a submission off the title's lists without waiting for their
    /// translation: afterwards the title may reset or release them. None, with
    /// nothing touched, if a list is recorded directly (its host side can only
    /// be taken now) or no thread of ours could translate what is left.
    ///
    /// `order`: held by the caller until what this gives has its place in the
    /// line of submissions finished one after the other ([`Order`]). What it
    /// gives holds its recordings until it is dropped, which is to be after
    /// their lists are taken ([`Placing`]).
    pub(crate) fn defer(lists: &[This], order: &Order) -> Option<Box<dyn crate::queue::Translation>> {
        if LIVE_WORKERS.load(Acquire) == 0 || !deferrable(lists) {
            return None;
        }
        Some(Box::new(Batch::close(lists, false, order)))
    }
}

fn deferrable(lists: &[This]) -> bool {
    !lists.is_empty() && lists.iter().all(|&l| l.is_null() || is_front(l))
}

impl crate::queue::Translation for Batch {
    fn finish(&mut self, send: Option<&mut dyn FnMut(&[This])>) -> Vec<This> {
        Batch::finish(self, send, false)
    }
}

/// The lists of ours for the title lists of a submission, in order, each
/// translated to its end (lists not written down as they are).
///
/// Batch-aware submission drain (VODKA Wave 8 + v0.7.3): marks the entire batch
/// `required` upfront so workers immediately preempt background/next-frame lists
/// and inherit `ABOVE_NORMAL` priority on demand, promotes still-queued recordings
/// largest-first to the front of [`READY`], wakes idle workers, and lets the
/// submitting thread steal & translate queued work before waiting on in-flight lists.
pub(crate) fn submitted_held(lists: &[This]) -> (Vec<This>, Placing) {
    submitted_prefix(lists, None::<fn(&[This])>)
}

/// [`submitted_held`] with nothing to take the lists: its hold ends at once.
#[cfg(test)]
pub(crate) fn submitted(lists: &[This]) -> Vec<This> {
    submitted_held(lists).0
}

fn submitted_prefix(lists: &[This], send: Option<impl FnOnce(&[This])>) -> (Vec<This>, Placing) {
    // Finished on this thread, at once: it is ordered with the other
    // submissions by its placing alone.
    let mut batch = {
        let order = order();
        Batch::close(lists, true, &order)
    };
    let out = batch.finish(send, true);
    (out, Placing(batch))
}

/// One submission places its recordings at a time ([`Order`]).
static PLACING: Mutex<()> = Mutex::new(());

/// The turn to place a submission's recordings ([`Batch::place`]), and with
/// it the submission's place among the others.
///
/// A submission may have to wait for one that placed a recording of its
/// first ([`Placed::waits`]). Two that took a recording each of the other's
/// would wait for each other for good, and so would one that is finished
/// ahead of the one it waits for. So a submission takes all of its
/// recordings in one turn (whoever is second finds them all taken, and
/// waits only for a submission placed before it), and where submissions are
/// finished one after the other on another thread (`crate::submitahead`'s
/// line) the turn is kept until the submission is in that line: the line's
/// order is the order of the turns. Where the submitting thread finishes
/// it itself, the turn ends with the placing.
///
/// Nothing is held without carriers (nothing is placed).
pub(crate) struct Order(Option<std::sync::MutexGuard<'static, ()>>);

/// The next turn ([`Order`]).
pub(crate) fn order() -> Order {
    Order(carriers::on().then(|| held(&PLACING)))
}

impl Order {
    /// A turn whatever the switch says, for what places by itself.
    #[cfg(test)]
    fn taken() -> Self {
        Order(Some(held(&PLACING)))
    }
}

/// A submission's hold on the recordings it placed ([`Recording::placer`]).
/// Whoever submits keeps it until the queue has taken the recordings' lists
/// of ours, and lets go only then: translated is not taken, and until a
/// list is taken another submission could find it left open (it stays so
/// for the queue with `LARP_DEFER_CLOSE`) and go on in it.
pub(crate) struct Placing(Batch);

impl Placing {
    /// Lets go before the lists are taken, for a caller that must first
    /// wait for the submissions ahead of it (which may name these lists
    /// themselves, and would wait for this hold): no list of ours is left
    /// open behind it, whatever keeps lists open for the queue.
    pub(crate) fn release_closed(self) {
        if self.0.placer != 0 {
            for rec in self.0.slots.iter().flatten() {
                let back = rec.back();
                if !back.is_null() {
                    super::close_left_open(back);
                }
            }
        }
    }
}

/// What [`Batch::place`] made of a submission's slots ([`carriers`]).
struct Placed {
    /// Something was placed. Not ([`Self::apart`]): every recording is in a
    /// list of its own, nothing below holds anything (no memory is taken for
    /// it) and none of it is looked at.
    on: bool,
    /// By slot: its recording was placed behind another one, in that one's
    /// list of ours (which it took, unless the carrier was parted before it:
    /// [`Recording::appended`]).
    follows: Vec<bool>,
    /// Recordings translated before whose lists were left open and that
    /// nothing follows in: closed before the queue has them.
    seal: Vec<Arc<Recording>>,
    /// The words of the recordings no thread had begun.
    free_words: u64,
    /// Slots whose recording is another submission's to place, with that
    /// one's number ([`Recording::placer`]), or is in a list an earlier one
    /// left unfinished ([`NOBODY`]): not named, and its list not looked at,
    /// until it is [`settled`].
    waits: Vec<(usize, u64)>,
}

/// In [`Placed::waits`]: no submission is waited for, only the list.
const NOBODY: u64 = u64::MAX;

/// The numbers of the submissions that place recordings ([`Recording::placer`]).
static PLACERS: AtomicU64 = AtomicU64::new(1);

/// Whether the submission numbered `placer` is through with `rec` and the
/// list of ours it is in is whole: translated to its last recording, with no
/// thread at it. Only then may another submission name or look at that list.
fn settled(rec: &Recording, placer: u64) -> bool {
    rec.placer.load(Acquire) != placer && rec.done() && rec.group_done()
}

/// [`settled`] with `rec`'s lock held, so that a submission that lets go
/// of it meanwhile tells the caller ([`Recording::release_placement`]).
fn settled_unlocked(rec: &Recording, inner: &Inner, placer: u64) -> bool {
    rec.placer.load(Acquire) != placer && rec.done() && inner.group_last.upgrade().is_none_or(|last| last.done())
}

impl Placed {
    /// Every recording in a list of its own.
    fn apart() -> Self {
        Placed { on: false, follows: Vec::new(), seal: Vec::new(), free_words: 0, waits: Vec::new() }
    }

    fn follows(&self, slot: usize) -> bool {
        self.follows.get(slot).is_some_and(|&follows| follows)
    }

    /// Whether the recording at `slot` is still waited for ([`Self::waits`]).
    fn waits_at(&self, slot: usize) -> bool {
        self.waits.iter().any(|&(waited, _)| waited == slot)
    }

    /// Lets go of the slots whose recordings are [`settled`].
    fn settle(&mut self, slots: &[Option<Arc<Recording>>]) {
        self.waits.retain(|&(slot, placer)| slots[slot].as_ref().is_some_and(|rec| !settled(rec, placer)));
    }
}

/// Queues recordings no thread has, each with those chained behind it.
fn enqueue(recordings: Vec<Arc<Recording>>, queue: &Mutex<ReadyQueue>) {
    let reserve = Reserve::ours();
    wake_workers(enqueue_under(recordings, queue, reserve, || reserve.room_now()));
}

/// [`enqueue`]: the sleeping workers to wake. Under a cap on speculative
/// translation, as many as may take an entry now ([`ReadyQueue::takers`]).
fn enqueue_under(
    recordings: Vec<Arc<Recording>>,
    queue: &Mutex<ReadyQueue>,
    reserve: Reserve,
    room: impl FnOnce() -> Room,
) -> usize {
    if recordings.is_empty() {
        return 0;
    }
    let mut ready = held(queue);
    let count = recordings.len();
    for recording in recordings {
        if recording.required.load(Acquire) {
            ready.queue.push_front(recording);
        } else {
            ready.queue.push_back(recording);
        }
    }
    if ready.spinning != 0 {
        GIVEN.fetch_add(1, Release);
    }
    if reserve.constrained() { ready.takers(room) } else { count.min(ready.idle) }
}

/// The recordings of one submission in its order, closed and owned: what is
/// left to do needs nothing of the title's lists. The lists of ours that
/// [`Self::finish`] names live as long as this does.
struct Batch {
    out: Vec<This>,
    slots: Vec<Option<Arc<Recording>>>,
    pending: Vec<Arc<Recording>>,
    priority: Option<Submission>,
    placed: Placed,
    /// Its number as the one that places its recordings
    /// ([`Recording::placer`]; 0: it places none).
    placer: u64,
    lists: usize,
    began: std::time::Instant,
    closed_us: u64,
}

impl Drop for Batch {
    fn drop(&mut self) {
        // Its lists were taken by the queue, or it was let go of: its
        // recordings are another submission's to place.
        release_placed(&self.slots, &mut self.placer);
    }
}

/// The submission numbered `placer` is through with its recordings.
fn release_placed(slots: &[Option<Arc<Recording>>], placer: &mut u64) {
    let through = std::mem::take(placer);
    if through != 0 {
        for rec in slots.iter().flatten() {
            rec.release_placement(through);
        }
    }
}

// SAFETY: `out` is the only field that is not Send by itself. It holds null or
// lists of ours kept alive by `slots`, and for a batch that changes threads
// ([`deferrable`]) no list of the title's. One thread has the batch at a time.
unsafe impl Send for Batch {}

impl Batch {
    /// Closes the title's `lists`. `urgent`: the caller goes on to wait for
    /// them now, so their translation goes ahead of all other from here on.
    /// Else [`Self::finish`] says so, once the batch is the next to be sent.
    ///
    /// `order`: the submission's turn to place its recordings ([`Order`]).
    fn close(lists: &[This], urgent: bool, order: &Order) -> Self {
        let began = std::time::Instant::now();
        let prioritize = urgent && early_priority();
        let mut priority = None;
        let mut out = Vec::with_capacity(lists.len());
        let mut slots: Vec<Option<Arc<Recording>>> = Vec::with_capacity(lists.len());
        let mut pending: Vec<Arc<Recording>> = Vec::new();
        // Pre-mark every incomplete recording in this batch before closing any list
        // so workers waking or hitting a chunk boundary immediately see the full
        // batch (including large recordings near the end of `lists`).
        if prioritize && lists.len() > 1 {
            for &l in lists {
                if is_front(l)
                    && let Some(r) = &locked_front(l).recording
                    && !r.done()
                {
                    priority.get_or_insert_with(Submission::begin);
                    r.required.store(true, Release);
                }
            }
            // Under a cap on speculative translation those of them that are
            // queued stood behind it, with workers asleep: told here, where
            // they became this submission's, and not only once every list is
            // closed ([`Reserve`]). No list's lock is held.
            let reserve = Reserve::ours();
            if reserve.constrained() && priority.is_some() {
                wake_takers(&READY, &WORK, || reserve.room_now());
            }
        }
        let premarked = priority.is_some();
        for &l in lists {
            if !is_front(l) {
                out.push(l);
                slots.push(None);
                continue;
            }
            let mut front = locked_front(l);
            // Workers may take work while this loop closes the rest of the batch.
            if prioritize && let Some(r) = &front.recording && !r.done() {
                priority.get_or_insert_with(Submission::begin);
                r.required.store(true, Release);
            }
            front.close();
            front.submitted = true;
            if let Some(recording) = front.recording.clone() {
                if !recording.done() {
                    pending.push(recording.clone());
                }
                out.push(std::ptr::null());
                slots.push(Some(recording));
            }
        }
        // A single list skips the pre-mark pass. Recount for the newly
        // uncapped queue only after dropping the last front lock.
        if !premarked && priority.is_some()
            && (background_phase().is_some() || adaptive_shed().is_some_and(|s| s.slots() != 0))
        {
            wake_takers(&READY, &WORK, || Reserve::ours().room_now());
        }
        // Its order is known from here: which of its recordings share lists.
        let (placer, placed) = if carriers::on() {
            let placer = PLACERS.fetch_add(1, Relaxed);
            let parts = LIVE_WORKERS.load(Acquire) as u64 + 1;
            let open = |back: This| super::tail_open(back).is_some();
            (placer, Self::place(&slots, placer, carriers::limits(), parts, &READY, open, super::claim_tail, order))
        } else {
            (0, Placed::apart())
        };
        let closed_us = if trace_us() != 0 { began.elapsed().as_micros() as u64 } else { 0 };
        Batch { out, slots, pending, priority, placed, placer, lists: lists.len(), began, closed_us }
    }

    /// Places the recordings of a submission that no thread has begun
    /// ([`carriers`]): those held for it and those still among `queue`. Each
    /// run of them is chained, its first queued for one thread, and goes into
    /// one list of ours: that of the recording just before the run if it was
    /// translated before and left its list open (`tail_open`, taken with
    /// `claim_tail`), else one the run's first opens. `parts`: the threads
    /// that may each take a run.
    ///
    /// The submission is numbered `placer`, and places only the recordings
    /// it is the first to name: one another submission placed and is not
    /// through with is left exactly as it is, its list of ours not looked at,
    /// and waited for ([`Placed::waits`]). It takes them all in its turn
    /// (`order`): no other submission takes one in between.
    #[allow(clippy::too_many_arguments)]
    fn place(
        slots: &[Option<Arc<Recording>>],
        placer: u64,
        limits: &carriers::Limits,
        parts: u64,
        queue: &Mutex<ReadyQueue>,
        tail_open: impl Fn(This) -> bool,
        claim_tail: impl Fn(This) -> bool,
        order: &Order,
    ) -> Placed {
        debug_assert!(order.0.is_some(), "recordings are placed in a submission's turn");
        let key = |rec: &Arc<Recording>| Arc::as_ptr(rec) as usize;
        let mut placed = Placed { on: true, follows: vec![false; slots.len()], ..Placed::apart() };
        // This submission's to place, and how often it names each: one named
        // twice is run twice.
        let mut named = crate::host::FastMap::<usize, u32>::default();
        for (slot, rec) in slots.iter().enumerate() {
            let Some(rec) = rec else { continue };
            match rec.placer.compare_exchange(0, placer, AcqRel, Acquire) {
                Ok(_) => {
                    // The submission has come: a recording still being
                    // translated closes its list, with no recording to
                    // wait for behind it.
                    rec.planned.store(true, Release);
                    named.insert(key(rec), 1);
                }
                Err(mine) if mine == placer => *named.entry(key(rec)).or_default() += 1,
                // Another submission's, until that one is through.
                Err(other) => placed.waits.push((slot, other)),
            }
        }
        // Those queued and not begun are taken back from the threads.
        let mut queued = crate::host::FastSet::<usize>::default();
        {
            let mut ready = held(queue);
            ready.queue.retain(|rec| {
                let mine = named.contains_key(&key(rec)) && !rec.done();
                if mine {
                    queued.insert(key(rec));
                }
                !mine
            });
        }
        // Taken, and to be translated each by itself.
        let mut alone: Vec<Arc<Recording>> = Vec::new();
        let mut kinds = Vec::with_capacity(slots.len());
        for (slot, rec) in slots.iter().enumerate() {
            let Some(rec) = rec else {
                kinds.push(carriers::Slot::Alone);
                continue;
            };
            let Some(&times) = named.get(&key(rec)) else {
                kinds.push(carriers::Slot::Alone);
                continue;
            };
            let solo = times > 1 || rec.solo.load(Relaxed);
            if rec.done() {
                let back = rec.back();
                kinds.push(if back.is_null() {
                    carriers::Slot::Empty
                } else if !rec.group_done() {
                    // In a list whose submission let go of it unfinished: a
                    // thread may still be at that list.
                    placed.waits.push((slot, NOBODY));
                    carriers::Slot::Alone
                } else if !solo && held(&rec.inner).back != 0 && tail_open(back) {
                    carriers::Slot::Tail { words: rec.handed_words.load(Relaxed), kind: rec.kind }
                } else {
                    carriers::Slot::Alone
                });
                continue;
            }
            let (taken, fresh) = {
                let mut inner = held(&rec.inner);
                let was_held = std::mem::take(&mut inner.held);
                inner.scheduled |= was_held;
                // Not begun: no list of ours yet, nothing translated.
                let fresh = inner.back == 0 && inner.finished == 0 && rec.translated.load(Acquire) == 0;
                (was_held || queued.remove(&key(rec)), fresh)
            };
            kinds.push(if !taken {
                // A thread of ours is at it (or this is its second naming).
                carriers::Slot::Alone
            } else if solo || !fresh || rec.abandoned.load(Relaxed) {
                alone.push(rec.clone());
                carriers::Slot::Alone
            } else {
                carriers::Slot::Free { words: rec.handed_words.load(Relaxed), kind: rec.kind }
            });
        }
        let mut firsts = Vec::new();
        let mut followed = crate::host::FastSet::<usize>::default();
        for run in carriers::plan(&kinds, limits, parts) {
            let recs: Vec<&Arc<Recording>> = run.slots.iter().filter_map(|&i| slots[i].as_ref()).collect();
            let Some(&last) = recs.last() else { continue };
            // The open list before the run, if it is still to be had.
            let onto = run.onto.filter(|&tail| slots[tail].as_ref().is_some_and(|head| claim_tail(head.back())));
            let head = onto.and_then(|tail| slots[tail].as_ref());
            if let Some(head) = head {
                // Its list is open again until the run's last is translated.
                held(&head.inner).group_last = Arc::downgrade(last);
            }
            let mut after: u64 = recs.iter().map(|rec| rec.handed_words.load(Relaxed)).sum();
            placed.free_words += after;
            for (j, rec) in recs.iter().enumerate() {
                after -= rec.handed_words.load(Relaxed);
                rec.chain_words.store(after, Relaxed);
                rec.continues.store(j + 1 < recs.len(), Release);
                let mut inner = held(&rec.inner);
                inner.chain = recs.get(j + 1).map(|&next| next.clone());
                inner.group_last = Arc::downgrade(last);
                if j == 0 {
                    inner.carrier = head.cloned();
                }
            }
            for (j, &slot) in run.slots.iter().enumerate() {
                placed.follows[slot] = j != 0 || onto.is_some();
            }
            if let Some(tail) = onto {
                followed.insert(tail);
                carriers::count(carriers::TAILS, 1);
            }
            carriers::count(carriers::JOINED, (recs.len() - usize::from(onto.is_none())) as u64);
            firsts.push(recs[0].clone());
        }
        for (slot, kind) in kinds.iter().enumerate() {
            if matches!(kind, carriers::Slot::Tail { .. }) && !followed.contains(&slot) {
                placed.seal.extend(slots[slot].clone());
            }
        }
        firsts.extend(alone);
        enqueue(firsts, queue);
        placed
    }

    /// Closes the list of ours of `rec` if it was left open for recordings
    /// after it and none came ([`carriers`]).
    fn seal(rec: &Arc<Recording>) {
        let back = rec.back();
        if !back.is_null() && super::seal_tail(back) {
            carriers::count(carriers::UNUSED, 1);
        }
    }

    /// Waits until the whole batch is translated: the lists of ours, in the
    /// order of the submission. `send` gets the part before the first list cut
    /// at a memory wait as soon as that is known, once at most. `steal`: this
    /// thread may translate queued lists itself. That needs a stack a pipeline
    /// can be made on (`crate::pipeline::worker_builder`).
    fn finish(&mut self, mut send: Option<impl FnOnce(&[This])>, steal: bool) -> Vec<This> {
        let Batch { out, slots, pending, priority, placed, placer: _, lists, began, closed_us } = self;
        let (lists, began, closed_us) = (*lists, *began, *closed_us);
        let mut out = std::mem::take(out);
        let thin_t0 = if steal { began } else { std::time::Instant::now() };
        // It became the next to be sent: what [`Self::close`] left out.
        if priority.is_none() && early_priority() {
            for r in pending.iter().filter(|r| !r.done()) {
                priority.get_or_insert_with(Submission::begin);
                r.required.store(true, Release);
            }
        }
        let mut prefix = Prefix::default();
        let mut send_us = 0;
        let threshold = trace_us();
        let by_size = largest_first();
        let demand_boost = priority_mode() == PriorityMode::Demand;
        let mut inline_us = 0u64;
        let mut sleep_us = 0u64;
        let mut inline_lists = 0usize;
        let mut waits = 0usize;
        let mut tail_boosts = 0usize;
        let incomplete = pending.len();
        if !pending.is_empty() || !placed.waits.is_empty() {
            // Immediately elevate any worker already translating an in-flight
            // recording from this batch so it runs in parallel with our inline work.
            if demand_boost {
                for rec in pending.iter() {
                    boost_owner(rec, false);
                }
            }
            let mut run_inline = |rec: Arc<Recording>| {
                let start = (threshold != 0).then(std::time::Instant::now);
                rec.run_guarded();
                if let Some(start) = start {
                    inline_us += start.elapsed().as_micros() as u64;
                    inline_lists += 1;
                }
            };
            // Promotion recounts the whole queue under READY after marking,
            // including speculative work uncapped by this deferred submission.
            // Rollback retains the original eager first claim.
            let smallest = steal_smallest();
            let (mut first, wake) = promote_pending(pending, &READY, by_size, smallest || !steal);
            wake_workers(wake);
            // Held recordings of less than a chunk between them: translated
            // here, sooner than a thread of ours wakes for them.
            if steal && first.is_none() && (1..=CHUNK as u64).contains(&placed.free_words) {
                first = claim_pending(&mut held(&READY).queue, pending, false, 0, 0);
            }
            // Drain all remaining incomplete recordings: prefer stealing any
            // queued item in this batch over sleeping on an in-flight item.
            let mut check_ready = steal;
            loop {
                pending.retain(|r| !r.done());
                placed.settle(slots);
                if pending.is_empty() && placed.waits.is_empty() {
                    break;
                }
                // Only the immediate group before a real memory wait is
                // independent of the untranslated suffix. An arbitrary gap
                // could hide a setup sync, a readback or a preparation hazard.
                //
                // Not while a recording of the submission is another one's
                // to finish ([`Placed::waits`]): sending the part takes the
                // queue's order and keeps it, and that other submission needs
                // the same order to have its lists taken and let go.
                if send.is_some() && placed.waits.is_empty() && prefix.advance(slots, placed, &mut out, true) {
                    let flush = send.take().unwrap();
                    if prefix.written != 0 {
                        if carriers::on() {
                            // (Each is whole by now: no list goes out open.)
                            slots[..prefix.next].iter().flatten().for_each(Self::seal);
                        }
                        let start = std::time::Instant::now();
                        flush(&out[..prefix.written]);
                        send_us = start.elapsed().as_micros() as u64;
                    }
                }
                if let Some(rec) = first.take() {
                    run_inline(rec);
                    continue;
                }
                if check_ready {
                    let claimed = {
                        let mut ready = held(&READY);
                        // Retry after a completion if workers are still waking.
                        // With no queued work, only a timed-out wait needs a rescan.
                        check_ready = smallest && !ready.queue.is_empty();
                        claim_pending(
                            &mut ready.queue, pending, smallest,
                            ACTIVE_WORKERS.load(Acquire), LIVE_WORKERS.load(Acquire),
                        )
                    };
                    if let Some(rec) = claimed {
                        check_ready = true;
                        run_inline(rec);
                        continue;
                    }
                }
                // A list left open that nothing follows in: closed here,
                // while the threads translate, in place of a wait.
                if let Some(rec) = placed.seal.pop() {
                    Self::seal(&rec);
                    continue;
                }
                if pending.is_empty() {
                    // All of its own are translated: what is left is another
                    // submission's to finish ([`Placed::waits`]). Told when
                    // that one lets go, and looked at again before long.
                    if let Some((rec, placer)) = placed.waits.first().and_then(|&(slot, placer)| Some((slots[slot].as_ref()?, placer)))
                    {
                        let inner = held(&rec.inner);
                        if !settled_unlocked(rec, &inner, placer) {
                            rec.wait_for_change(inner, true, std::time::Duration::from_millis(2));
                        }
                    }
                    continue;
                }
                if demand_boost {
                    for rec in pending.iter() {
                        boost_owner(rec, false);
                    }
                }
                // While a prefix can still be sent, donate to the first gap
                // in guest order. Promotion order is only for scheduling.
                let gap = send.as_ref().and_then(|_| slots.get(prefix.next)).and_then(Option::as_ref);
                // (A slot translated but not named yet waits for the rest of
                // its list, or for another submission: not for itself.)
                let gap = gap.filter(|rec| !placed.on || !rec.done());
                let target = gap.unwrap_or(&pending[0]);
                // A list in its last chunk: its end may be nearer than a wake.
                let most = spin_us();
                if most != 0 && target.remaining_work() <= CHUNK as u64 {
                    SUBMIT_SPIN.with_borrow_mut(|spin| {
                        let us = spin.get_or_insert_with(|| Spin::new(most)).next(most);
                        if us != 0 {
                            let came = spin_until(us, || target.done() || gap.is_some() && target.cut.load(Acquire));
                            spin.as_mut().unwrap().ended(came, most);
                        }
                    });
                }
                let inner = held(&target.inner);
                if !target.done() && !(gap.is_some() && target.cut.load(Acquire)) {
                    let candidate = tail_boost().map(|tail| (tail, target.owner.load(Acquire)));
                    let start = (threshold != 0).then(std::time::Instant::now);
                    let notified = target.wait_for_change(inner, true, std::time::Duration::from_millis(5));
                    if let Some(start) = start {
                        sleep_us += start.elapsed().as_micros() as u64;
                        waits += 1;
                    }
                    if !notified {
                        check_ready = steal;
                        if let Some((tail, token)) = candidate
                            && tail.timed_out(target, token, gap.is_some(), &WORKER_SLOTS, set_tail_priority_os)
                        {
                            tail_boosts += 1;
                        }
                    }
                }
            }
        }
        drop(priority.take());
        if carriers::on() {
            // No list of ours goes to the queue open: those left open for
            // recordings that did not come, and any a thread left open as
            // the submission arrived.
            placed.seal.clear();
            for (slot, rec) in slots.iter().enumerate().skip(prefix.next) {
                if let Some(rec) = rec
                    && !placed.follows(slot)
                {
                    Self::seal(rec);
                }
            }
        }
        let last_done = if threshold != 0 && thin_t0.elapsed().as_micros() >= u128::from(threshold) {
            trace::last_done(slots, thin_t0)
        } else {
            None
        };
        prefix.advance(slots, placed, &mut out, false);
        out.truncate(prefix.written);
        // (Its recordings stay its own until it is dropped, which whoever
        // submits does once the queue has taken these lists: [`Placing`].)
        let total_us = (thin_t0.elapsed().as_micros() as u64).saturating_sub(send_us);
        crate::host::note_hitch_us(crate::host::HITCH_THIN_WAIT, total_us);
        if threshold != 0 && total_us >= threshold {
            tracing::info!(
                total_us, closed_us, inline_us, sleep_us, inline_lists, waits, incomplete,
                lists,
                other_us = total_us.saturating_sub(closed_us + inline_us + sleep_us),
                tail_boosts = (tail_boosts != 0).then_some(tail_boosts),
                "deferred lists: submission time on the calling thread"
            );
            if let Some(t) = last_done {
                t.report(thin_t0);
            }
        }
        out
    }
}

/// Before the title rewrites a global block's table (once a frame): while the
/// returned guard lives, each persistent table this thread writes is kept from
/// the draws being translated, from its first write on ([`table_writing`]).
/// The caller lets one rewrite run at a time (the front end's lock): a rewrite
/// takes tables' locks in the order it writes them. (Waiting first for
/// everything handed over to be translated cost the title's threads ~119 ms a
/// frame at a heavy spot.)
pub(crate) fn drain() -> Option<Rewriting> {
    on().then(Rewriting::begin)
}

/// The title's persistent tables: 62 global blocks, two frame halves each. A
/// set of them is a `u128`; more tables would share locks.
const TABLES: usize = 128;

/// Per persistent table, a lock per translating thread (and one for the
/// others), each on its own cache line: a draw being translated reads a table
/// under its thread's ([`reading`]); a rewrite takes them all. With one lock
/// for all tables every draw stayed out of any rewrite: in a trace of a heavy
/// spot, seven or eight of eight translating threads stood at it a quarter of
/// the time a submission waited for them. A draw holds one table's lock at a
/// time and waits for no other, so a rewrite may take them in any order.
#[repr(align(64))]
struct Shard(std::sync::RwLock<()>);
const SHARDS: usize = MOST_THREADS + 1;
static LOCKS: [[Shard; SHARDS]; TABLES] = [const { [const { Shard(std::sync::RwLock::new(())) }; SHARDS] }; TABLES];

/// The locks a table has in use: one for each translating thread and one for
/// the others.
fn lanes() -> usize {
    static LANES: OnceLock<usize> = OnceLock::new();
    *LANES.get_or_init(|| threads().min(MOST_THREADS) + 1)
}

thread_local! {
    /// This thread's lock of each table.
    static SHARD: std::cell::Cell<usize> = const { std::cell::Cell::new(MOST_THREADS) };
    /// A rewrite is under way on this thread (what it hands over then goes to
    /// threads of ours, whatever [`adapt`] says), the tables it has locked,
    /// and their locks.
    static REWRITING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    #[cfg(windows)]
    static REWRITE_PREV_PRIO: std::cell::Cell<Option<i32>> = const { std::cell::Cell::new(None) };
    static LOCKED: std::cell::Cell<u128> = const { std::cell::Cell::new(0) };
    static HELD: std::cell::RefCell<Vec<std::sync::RwLockWriteGuard<'static, ()>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// A rewrite of a global table under way on this thread (not `Send`: the locks
/// it takes are the thread's).
pub(crate) struct Rewriting {
    _thread: std::marker::PhantomData<*const ()>,
    // Dropped after Rewriting::drop releases every lane and restores priority.
    _tail: Option<TailWriter<'static>>,
}

impl Rewriting {
    fn begin() -> Self {
        REWRITING.set(true);
        Rewriting { _thread: std::marker::PhantomData, _tail: tail_boost().map(TailBoost::writer) }
    }
}

impl Drop for Rewriting {
    fn drop(&mut self) {
        REWRITING.set(false);
        LOCKED.set(0);
        HELD.with_borrow_mut(Vec::clear);
        #[cfg(windows)]
        if let Some(previous) = REWRITE_PREV_PRIO.take() {
            set_rewrite_priority(previous);
        }
    }
}

#[cfg(windows)]
fn set_rewrite_priority(level: i32) -> bool {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
    #[cfg(test)]
    HELD.with_borrow(|held| assert!(held.is_empty(), "priority changed while holding table locks"));
    // SAFETY: the rewrite and its non-Send guard run on this same thread.
    unsafe { SetThreadPriority(GetCurrentThread(), level) != 0 }
}

#[cfg(windows)]
fn elevate_writer() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST,
    };
    let level = if tail_boost().is_some_and(TailBoost::writer_needs_highest) {
        THREAD_PRIORITY_HIGHEST
    } else {
        THREAD_PRIORITY_ABOVE_NORMAL
    };
    // SAFETY: synchronous query on this thread. The error sentinel is i32::MAX.
    let before = unsafe { GetThreadPriority(GetCurrentThread()) };
    if before < level && set_rewrite_priority(level) {
        REWRITE_PREV_PRIO.set(Some(before));
    }
}

/// Whether this thread is rewriting a global table.
pub(crate) fn rewriting() -> bool {
    REWRITING.get()
}

/// Persistent table `i` is about to be written on this thread: in a rewrite,
/// no draw reads it until the rewrite ends.
pub(crate) fn table_writing(i: u32) {
    if i as usize >= TABLES {
        // Tables past the locks' count share them (more waiting, no lock missed): said once.
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!(table = i, locks = TABLES, "deferred lists: a table past the lock count; it shares a lock"));
    }
    let table = i as usize % TABLES;
    if !REWRITING.get() || LOCKED.get() >> table & 1 != 0 {
        return;
    }
    #[cfg(windows)]
    if LOCKED.get() == 0 && priority_mode().peak_priority() > 0 {
        elevate_writer();
    }
    HELD.with_borrow_mut(|held| {
        let shards = &LOCKS[table][..lanes()];
        // Grow before taking the first lane so allocation never stalls
        // readers behind a partially acquired table.
        held.reserve(shards.len());
        held.extend(shards.iter().map(|s| s.0.write().unwrap_or_else(|e| e.into_inner())));
    });
    LOCKED.set(LOCKED.get() | 1 << table);
}

/// Protect a draw's snapshot of table `i` and its write count. Descriptor
/// construction can proceed from those words after releasing this guard.
pub(crate) fn reading(i: u32) -> Option<std::sync::RwLockReadGuard<'static, ()>> {
    if !on() {
        return None;
    }
    let lane = SHARD.get().min(lanes() - 1);
    Some(LOCKS[i as usize % TABLES][lane].0.read().unwrap_or_else(|e| e.into_inner()))
}

// ---------------------------------------------------------------------------
// The words of a call.

/// An argument as a word.
trait Word: Copy {
    fn word(self) -> u64;
    fn unword(w: u64) -> Self;
    /// Retain any COM object pointer carried by this argument.
    #[inline]
    fn retain(self, _front: &mut Front) {}
}
macro_rules! words {
    ($($t:ty),*) => { $(impl Word for $t {
        #[inline]
        fn word(self) -> u64 { self as u64 }
        #[inline]
        fn unword(w: u64) -> Self { w as $t }
    })* };
}
words!(u8, u32, i32, u64);
impl Word for This {
    #[inline]
    fn word(self) -> u64 {
        self as u64
    }
    #[inline]
    fn unword(w: u64) -> Self {
        w as This
    }
    #[inline]
    fn retain(self, front: &mut Front) {
        front.retain(self);
    }
}
impl Word for f32 {
    #[inline]
    fn word(self) -> u64 {
        u64::from(self.to_bits())
    }
    #[inline]
    fn unword(w: u64) -> Self {
        f32::from_bits(w as u32)
    }
}

/// The methods whose arguments are all plain values: the one the title
/// calls, and the call made of it later.
macro_rules! plain {
    ($($op:ident $name:ident = $was:path, ($($a:ident: $t:ty),*);)*) => {
        #[allow(clippy::upper_case_acronyms, non_camel_case_types)]
        #[repr(u64)]
        enum Plain { $($op),* , END }
        $(extern "system" fn $name(this: This $(, $a: $t)*) {
            let f = front(this);
            $(Word::retain($a, f);)*
            f.put([Plain::$op as u64, $(Word::word($a)),*]);
        })*
        /// The same numbers as constants: patterns of one jump table, where
        /// a guard for each would be compared in turn.
        mod plain_op {
            $(pub(super) const $op: u64 = super::Plain::$op as u64;)*
        }
        /// Whether `op` was one of them; made on `list`.
        #[inline]
        fn run_plain(op: u64, list: This, w: &[u64]) -> bool {
            match op {
                $(plain_op::$op => {
                    let mut words = w.iter();
                    $(let $a: $t = Word::unword(words.next().copied().unwrap_or(0));)*
                    let _ = words;
                    let _ = $was(list $(, $a)*);
                })*
                _ => return false,
            }
            true
        }
    };
}

plain! {
    TOPOLOGY topology = state::topology, (v: u32);
    STENCIL_REF stencil_ref = state::stencil_ref, (v: u32);
    DEPTH_BOUNDS depth_bounds = state::depth_bounds, (min: f32, max: f32);
    QUAD_MASK quad_mask = state::quad_mask, (mask: u64);
    COMPUTE_CONSTANT compute_constant = state::compute_constant, (slot: u32, value: u32, offset: u32);
    GRAPHICS_CONSTANT graphics_constant = state::graphics_constant, (slot: u32, value: u32, offset: u32);
    COMPUTE_VIEW compute_view = state::compute_view, (slot: u32, address: u64);
    GRAPHICS_VIEW graphics_view = state::graphics_view, (slot: u32, address: u64);
    SET_PIPELINE set_pipeline = super::set_pipeline, (pipeline: This);
    DRAW draw = state::draw, (vertices: u32, instances: u32, first: u32, first_instance: u32);
    DRAW_INDEXED draw_indexed = state::draw_indexed, (indices: u32, instances: u32, first: u32, base: i32, first_instance: u32);
    DISPATCH dispatch = state::dispatch, (x: u32, y: u32, z: u32);
    DISPATCH_X dispatch_x = super::dispatch_x, (x: u32, y: u32, z: u32, flags: u32);
    DISPATCH_MESH dispatch_mesh = state::dispatch_mesh, (x: u32, y: u32, z: u32);
    DISPATCH_MESH_X dispatch_mesh_x = state::dispatch_mesh_x, (x: u32, flags: u64, indirect: u64, payload: u64);
    COPY_BUFFER copy_buffer_region = super::copy_buffer_region, (dst: This, dst_offset: u64, src: This, src_offset: u64, len: u64);
    COPY_RESOURCE copy_resource = super::copy_resource, (dst: This, src: This);
    COPY_RESOURCE_X copy_resource_x = super::copy_resource_x, (dst: This, src: This, flags: u32);
    COPY_MEMORY copy_memory = super::copy_memory, (dst: u64, src: u64, len: u64, flags: u32);
    RESOLVE resolve = super::resolve, (dst: This, dst_sub: u32, src: This, src_sub: u32, format: u32);
    BEGIN_QUERY begin_query = super::begin_query, (heap: This, kind: u32, index: u32);
    END_QUERY end_query = super::end_query, (heap: This, kind: u32, index: u32);
    RESOLVE_QUERIES resolve_queries = super::resolve_queries, (heap: This, kind: u32, first: u32, count: u32, buffer: This, offset: u64);
    EXECUTE_INDIRECT execute_indirect = super::execute_indirect, (signature: This, max: u32, arguments: This, offset: u64, count: This, count_offset: u64);
    WRITE32 write32 = super::write32, (address: u64, value: u32, flush: u32, flags: u32);
    WRITE64 write64 = super::write64, (address: u64, value: u64, flush: u32, flags: u32);
    WAIT_VALUE wait_value = super::wait_value, (address: u64, comparison: u32, reference: u32, mask: u32, flags: u32);
    WAIT_VALUE64 wait_value64 = super::wait_value64, (address: u64, comparison: u32, reference: u64, flags: u32);
    SYNC_CACHE sync_cache = super::sync_cache, (flags: u32, control: u32, address: u64, size: u64);
    SYNC_WAIT sync_wait = super::sync_wait, (flags: u32, control: u32, address: u64, size: u64);
}

const fn after(n: u64) -> u64 {
    Plain::END as u64 + n
}
const RESET: u64 = after(0);
const CLOSE: u64 = after(1);
const UPLOAD: u64 = after(2);
const BARRIER: u64 = after(3);
const BARRIER_GROUPS: u64 = after(4);
const VIEWPORTS: u64 = after(5);
const SCISSORS: u64 = after(6);
const BLEND_FACTOR: u64 = after(7);
const HEAPS: u64 = after(8);
const COMPUTE_CONSTANTS: u64 = after(9);
const GRAPHICS_CONSTANTS: u64 = after(10);
const INDEX_BUFFER: u64 = after(11);
const VERTEX_BUFFERS: u64 = after(12);
const TARGETS: u64 = after(13);
const CLEAR_RTV: u64 = after(14);
const CLEAR_DSV: u64 = after(15);
const COPY_TEXTURE: u64 = after(16);
const TABLE: u64 = after(17);
const ROOT_VIEW: u64 = after(18);
// after(19) .. after(21): UAV clears and discards, recorded where the list has them (not in this line:
// its list table leaves those methods unimplemented, so they are not written down).
/// Hair colour-table copy with source bytes snapshotted on the recording thread (#4932).
const COPY_TEXTURE_SNAPSHOT: u64 = after(22);

struct HairCopySnapshot(Box<[u8]>);

/// Only translation that can be discarded with a fresh, unshared back.
/// RESET's initial pipeline is just stored. SET_PIPELINE logs first use,
/// TOPOLOGY can warn once, TABLE can populate persistent layouts and TARGETS
/// can publish G-buffer bindings. Keep all of those and unknown opcodes.
#[inline]
const fn is_pure_state_op(op: u64) -> bool {
    match op {
        RESET | CLOSE | VIEWPORTS | SCISSORS | BLEND_FACTOR | HEAPS | COMPUTE_CONSTANTS
        | GRAPHICS_CONSTANTS | INDEX_BUFFER | VERTEX_BUFFERS | ROOT_VIEW
        | plain_op::COMPUTE_CONSTANT | plain_op::GRAPHICS_CONSTANT => true,
        // Capture, quad counters and CBV writer tracking run at translation
        // under diagnostics. ROOT_VIEW already took its size on the front.
        plain_op::STENCIL_REF | plain_op::DEPTH_BOUNDS | plain_op::QUAD_MASK
        | plain_op::COMPUTE_VIEW | plain_op::GRAPHICS_VIEW => !cfg!(feature = "diagnostics"),
        _ => false,
    }
}

/// The bytes of `count` things at `items` (none if null).
fn bytes_of<'a, T>(items: *const T, count: usize) -> &'a [u8] {
    if items.is_null() || count == 0 {
        return &[];
    }
    // SAFETY: the title passes `count` items.
    unsafe { std::slice::from_raw_parts(items.cast(), count * size_of::<T>()) }
}

/// Where the things are in a stream (null for none).
fn at<T>(w: &[u64], from: usize, count: usize) -> *const T {
    if count == 0 || from >= w.len() { std::ptr::null() } else { w[from..].as_ptr().cast() }
}

/// [`at`] where an empty array is not null.
fn at_or<T>(w: &[u64], from: usize) -> *const T {
    // SAFETY: at most one past the end.
    unsafe { w.as_ptr().add(from.min(w.len())).cast() }
}

/// A render target or depth view's record: as large as `RtvRecord` (the
/// title's view slots are 128 bytes apart).
const RECORD: usize = size_of::<crate::descriptor::RtvRecord>().div_ceil(8);
fn record(handle: u64) -> [u64; RECORD] {
    let mut words = [0u64; RECORD];
    if handle != 0 {
        // SAFETY: a view slot the title passes (larger than a record).
        unsafe {
            std::ptr::copy_nonoverlapping(
                handle as *const u8,
                words.as_mut_ptr().cast(),
                size_of::<crate::descriptor::RtvRecord>(),
            )
        };
    }
    words
}

// ---------------------------------------------------------------------------
// The methods that write their calls down.

extern "system" fn list_close(this: This) -> HRESULT {
    locked_front(this).close();
    S_OK
}
extern "system" fn list_reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    super::record_priority::recording_priority();
    // SAFETY: the title passes one of our lists.
    let kind = unsafe { (*this.cast::<List>()).kind };
    locked_front(this).begin(kind, pipeline);
    S_OK
}
extern "system" fn list_reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    list_reset(this, allocator, pipeline)
}

/// A block handed out by [`allocate_upload`]: ours until the list of ours
/// takes it (its stream's `UPLOAD`).
struct Upload {
    block: Vec<u8>,
    place: u64,
    size: u64,
    #[cfg(test)]
    _lifetime: Option<Arc<()>>,
}

/// As [`super::allocate_upload`]: the block is made now (the title writes
/// it at once); the list of ours keeps it and its state is told its range
/// in order.
extern "system" fn allocate_upload(this: This, size: u32, alignment: u32) -> *mut u8 {
    let (size, align) = (u64::from(size), (alignment as usize).max(16));
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let mut f = locked_front(this);
    let mut block = vec![0u8; len];
    let start = block.as_mut_ptr();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let place = unsafe { start.add(start.align_offset(align)) };
    if f.closed || f.recording.is_none() {
        // Not null: without the deferral a block is handed out whatever the
        // list's state, and the title reads through what it is given.
        f.unrecorded.push(block);
        return place;
    }
    // (Moving the vector keeps its heap block where it is.)
    let upload = Box::new(Upload {
        block,
        place: place as u64,
        size,
        #[cfg(test)]
        _lifetime: None,
    });
    f.put([UPLOAD, Box::into_raw(upload) as u64]);
    place
}

extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    if !barriers.is_null() {
        let f = front(this);
        // SAFETY: the title passes `count` barriers.
        let slice = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        for b in slice {
            f.retain(b.first);
            if b.kind == 1 {
                f.retain(b.second as This);
            }
        }
        f.put_with(BARRIER, &[u64::from(count)], &[bytes_of(barriers, count as usize)]);
    }
    0
}

/// `D3D12_BARRIER_GROUP` as the title builds it (`crate::barriers`): its
/// records' size by kind (global, texture, buffer).
#[repr(C)]
#[derive(Clone, Copy)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}
const _: () = assert!(size_of::<Group>() == 16);
fn group_record_size(kind: u32) -> Option<usize> {
    match kind {
        0 => Some(16),
        1 => Some(64),
        2 => Some(40),
        _ => None,
    }
}
/// The most groups and records a call has (as `crate::barriers` reads them).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

/// The groups and their records copied: `(count, carried)`, then per group
/// its kind and count, then the records. Not carried (a group of a kind
/// unknown, too many): null groups, which `crate::barriers` takes as a full
/// barrier.
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    let carried = !groups.is_null() && count > 0 && count <= MOST_GROUPS && {
        // SAFETY: the title passes `count` groups.
        let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        gs.iter().all(|g| {
            group_record_size(g.kind).is_some() && (g.count == 0 || (!g.records.is_null() && g.count <= MOST_RECORDS))
        })
    };
    if !carried {
        front(this).put([BARRIER_GROUPS, u64::from(count), 0]);
        return;
    }
    // SAFETY: as above.
    let gs = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    let f = front(this);
    let mut args: smallvec::SmallVec<[u64; 10]> = smallvec::SmallVec::with_capacity(2 + gs.len());
    args.push(u64::from(count));
    args.push(1);
    let mut blobs: smallvec::SmallVec<[&[u8]; 8]> = smallvec::SmallVec::with_capacity(gs.len());
    for g in gs {
        args.push(u64::from(g.kind) | u64::from(g.count) << 32);
        let size = group_record_size(g.kind).unwrap_or(0);
        let bytes = bytes_of(g.records, size * g.count as usize);
        // Retain every `ID3D12Resource*` referenced by texture (offset 24, stride 64)
        // or buffer (offset 16, stride 40) barrier records.
        let res_off = match g.kind {
            1 => Some(24usize),
            2 => Some(16usize),
            _ => None,
        };
        if let Some(off) = res_off
            && size >= off + size_of::<usize>()
        {
            for rec in bytes.chunks_exact(size) {
                let raw = usize::from_ne_bytes(rec[off..off + size_of::<usize>()].try_into().unwrap());
                f.retain(raw as This);
            }
        }
        blobs.push(bytes);
    }
    f.put_with(BARRIER_GROUPS, &args, &blobs);
}

extern "system" fn viewports(this: This, count: u32, items: *const D3D12_VIEWPORT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(VIEWPORTS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn scissors(this: This, count: u32, items: *const RECT) {
    let count = if items.is_null() { 0 } else { count };
    front(this).put_with(SCISSORS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
    let given = !factor.is_null();
    front(this).put_with(BLEND_FACTOR, &[u64::from(given)], &[bytes_of(factor, usize::from(given))]);
}
extern "system" fn heaps(this: This, count: u32, items: *const This) {
    let count = if items.is_null() { 0 } else { count };
    let f = front(this);
    if count > 0 {
        // SAFETY: the title passes `count` descriptor heap pointers.
        for &heap in unsafe { std::slice::from_raw_parts(items, count as usize) } {
            f.retain(heap);
        }
    }
    f.put_with(HEAPS, &[u64::from(count)], &[bytes_of(items, count as usize)]);
}
fn constants(this: This, op: u64, slot: u32, count: u32, values: *const u32, offset: u32) {
    let count = if values.is_null() { 0 } else { count };
    front(this).put_with(
        op,
        &[u64::from(slot) | u64::from(offset) << 32, u64::from(count)],
        &[bytes_of(values, count as usize)],
    );
}
extern "system" fn compute_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, COMPUTE_CONSTANTS, slot, count, values, offset);
}
extern "system" fn graphics_constants(this: This, slot: u32, count: u32, values: *const u32, offset: u32) {
    constants(this, GRAPHICS_CONSTANTS, slot, count, values, offset);
}

/// A table bound: with the layout of the fill this thread made just before
/// (`crate::tablefill::noted`, taken now: it is this thread's).
fn bind_table(this: This, compute: bool, slot: u32, handle: u64) {
    let noted = crate::tablefill::noted(handle);
    front(this).put([
        TABLE,
        u64::from(compute) | u64::from(noted.is_some()) << 1 | u64::from(slot) << 32,
        handle,
        noted.unwrap_or(0),
    ]);
}
extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
    bind_table(this, true, slot, handle);
}
extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
    bind_table(this, false, slot, handle);
}

/// A root shader resource or unordered access view: with the size the
/// engine's setter stored on this thread (`crate::rootsize`, taken now).
fn root_view(this: This, compute: bool, uav: bool, slot: u32, address: u64) {
    let size = state::root_size(compute, uav, slot, address);
    front(this).put([
        ROOT_VIEW,
        u64::from(compute) | u64::from(slot) << 32,
        address,
        size,
    ]);
}
extern "system" fn compute_srv(this: This, slot: u32, address: u64) {
    root_view(this, true, false, slot, address);
}
extern "system" fn graphics_srv(this: This, slot: u32, address: u64) {
    root_view(this, false, false, slot, address);
}
extern "system" fn compute_uav(this: This, slot: u32, address: u64) {
    root_view(this, true, true, slot, address);
}
extern "system" fn graphics_uav(this: This, slot: u32, address: u64) {
    root_view(this, false, true, slot, address);
}

extern "system" fn index_buffer(this: This, view: *const IndexView) {
    let given = !view.is_null();
    front(this).put_with(INDEX_BUFFER, &[u64::from(given)], &[bytes_of(view, usize::from(given))]);
}
extern "system" fn vertex_buffers(this: This, start: u32, count: u32, views: *const VertexView) {
    let given = !views.is_null();
    front(this).put_with(
        VERTEX_BUFFERS,
        &[u64::from(start) | u64::from(count) << 32, u64::from(given)],
        &[bytes_of(views, if given { count as usize } else { 0 })],
    );
}
extern "system" fn targets(this: This, count: u32, handles: *const u64, one_range: i32, depth: *const u64) {
    let count = if handles.is_null() { 0 } else { (count as usize).min(8) };
    // SAFETY: the title passes a handle or null.
    let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
    let mut records = [0u64; RECORD * 9];
    let mut present = 0u64;
    for i in 0..count {
        // SAFETY: the title passes `count` handles, or the first of a range
        // of views 128 bytes apart.
        let handle = unsafe { if one_range != 0 { *handles + 128 * i as u64 } else { *handles.add(i) } };
        present |= u64::from(handle != 0) << i;
        records[i * RECORD..(i + 1) * RECORD].copy_from_slice(&record(handle));
    }
    records[count * RECORD..(count + 1) * RECORD].copy_from_slice(&record(depth));
    let records = &records[..(count + 1) * RECORD];
    front(this).put_with(
        TARGETS,
        &[count as u64, present, u64::from(depth != 0)],
        &[bytes_of(records.as_ptr(), records.len())],
    );
}
extern "system" fn clear_rtv(this: This, handle: u64, color: *const [f32; 4], count: u32, rects: *const Rect) {
    if handle == 0 || color.is_null() {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_RTV,
        &[u64::from(count)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(color, 1), bytes_of(rects, count as usize)],
    );
}
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    if handle == 0 {
        return;
    }
    let count = if rects.is_null() { 0 } else { count };
    let view = record(handle);
    front(this).put_with(
        CLEAR_DSV,
        &[u64::from(count), u64::from(flags) | u64::from(stencil) << 32, Word::word(depth)],
        &[bytes_of(view.as_ptr(), RECORD), bytes_of(rects, count as usize)],
    );
}
#[allow(clippy::too_many_arguments)]
fn encode_copy_texture_snapshot(
    f: &mut Front,
    bytes: Box<[u8]>,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let boxed = !source_box.is_null();
    let ptr = Box::into_raw(Box::new(HairCopySnapshot(bytes))) as u64;
    f.put_with(
        COPY_TEXTURE_SNAPSHOT,
        &[ptr, u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
        &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
    );
}

#[allow(clippy::type_complexity)]
fn decode_copy_texture_snapshot(
    w: &[u64],
) -> (Box<HairCopySnapshot>, *const CopyLocation, u32, u32, u32, *const CopyLocation, *const [u32; 6]) {
    // SAFETY: encode_copy_texture_snapshot records each owned snapshot once.
    let snapshot = unsafe { Box::from_raw(w[0] as *mut HairCopySnapshot) };
    let step = size_of::<CopyLocation>().div_ceil(8);
    let boxed = (w[2] >> 32) as usize;
    (
        snapshot,
        at_or(w, 3),
        w[1] as u32,
        (w[1] >> 32) as u32,
        w[2] as u32,
        at_or(w, 3 + step),
        at(w, 3 + 2 * step, boxed),
    )
}

extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    let f = front(this);
    if f.closed || f.recording.is_none() {
        return;
    }
    // SAFETY: checked non-null; the title passes copy locations.
    let snapshot = unsafe {
        f.retain((*dst).resource);
        f.retain((*src).resource);
        super::snapshot_hair_footprint(&*dst, &*src)
    };
    let boxed = !source_box.is_null();
    match snapshot {
        super::HairSnapshot::Captured(bytes) => {
            encode_copy_texture_snapshot(f, bytes, dst, x, y, z, src, source_box);
        }
        super::HairSnapshot::NotApplicable => {
            f.put_with(
                COPY_TEXTURE,
                &[u64::from(x) | u64::from(y) << 32, u64::from(z) | u64::from(boxed) << 32],
                &[bytes_of(dst, 1), bytes_of(src, 1), bytes_of(source_box, usize::from(boxed))],
            );
        }
        super::HairSnapshot::Unavailable => {}
    }
}
#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

// ---------------------------------------------------------------------------
// The calls made of the words.

/// Both translation and abandonment must skip complete payloads, including
/// inline data that happens to look like an upload command.
#[inline]
fn commands(mut stream: &[u64]) -> impl Iterator<Item = (u64, &[u64])> {
    std::iter::from_fn(move || {
        let (&header, rest) = stream.split_first()?;
        let (args, next) = rest.split_at(((header >> 16) as usize).min(rest.len()));
        stream = next;
        Some((header & 0xffff, args))
    })
}

#[inline(always)]
fn word(w: &[u64], i: usize) -> u64 {
    w.get(i).copied().unwrap_or(0)
}

/// Typed slice of `count` values packed into `w[from..]` (alignment <= 8).
#[inline]
fn at_slice<T>(w: &[u64], from: usize, count: usize) -> &[T] {
    debug_assert!(align_of::<T>() <= align_of::<u64>());
    if count == 0 || from >= w.len() {
        return &[];
    }
    let avail_bytes = (w.len() - from) * size_of::<u64>();
    let Some(need_bytes) = count.checked_mul(size_of::<T>()) else {
        return &[];
    };
    if need_bytes > avail_bytes {
        return &[];
    }
    // SAFETY: `w[from..]` is 8-byte aligned and holds at least `need_bytes` bytes.
    unsafe { std::slice::from_raw_parts(w[from..].as_ptr().cast::<T>(), count) }
}

/// Makes the calls of a stream on `list`: how many, and whether the last
/// one closed it. A recording let go of passes its calls over (all but
/// its reset and close, and the upload blocks it took).
fn translate(list: This, stream: &[u64], recording: &Recording) -> (u64, bool) {
    let mut progress = Progress { calls: 0, skip: recording.abandoned.load(Acquire), counts: ChunkCounts::default() };
    let mut commands = commands(stream);
    let mut closed = false;
    // SAFETY: `list` is always a non-thin back `List` owned exclusively by
    // this translator. The borrow ends with each run of calls, before a call
    // that takes the list itself and so makes its own.
    while let Some((op, w)) = translate_run(unsafe { super::recording(list) }, &mut commands, recording, &mut progress) {
        closed |= translate_call(list, op, w, recording);
    }
    (progress.calls, closed)
}

/// What [`translate`] keeps over a chunk.
struct Progress {
    calls: u64,
    /// The recording was let go of: its calls are passed over.
    skip: bool,
    counts: ChunkCounts,
}

/// State, draws and dispatches, up to the next call that needs the list
/// itself, which is returned (none: the stream is at its end).
#[inline]
fn translate_run<'a>(
    back: &mut Recorded,
    commands: &mut impl Iterator<Item = (u64, &'a [u64])>,
    recording: &Recording,
    Progress { calls, skip, counts }: &mut Progress,
) -> Option<(u64, &'a [u64])> {
    for (op, w) in commands {
        *calls += 1;
        if *calls % 64 == 0 {
            *skip = recording.abandoned.load(Acquire);
        }
        if op == UPLOAD {
            // SAFETY: made by `allocate_upload`, named once.
            let Upload { block, place, size, .. } = *unsafe { Box::from_raw(w[0] as *mut Upload) };
            back.uploads.push(block);
            if back.host.is_some() && !*skip {
                back.state.upload_block(place, size);
            }
            continue;
        }
        if *skip && op != CLOSE && op != RESET {
            if op == COPY_TEXTURE_SNAPSHOT {
                // SAFETY: copy_texture_region records each owned snapshot once.
                unsafe { drop(Box::from_raw(w[0] as *mut HairCopySnapshot)) };
            }
            continue;
        }
        let n = w.first().map_or(0, |&n| n as usize);
        match op {
            plain_op::SET_PIPELINE => {
                let _zone = larp_tracy::zone_fine!("list: set pipeline");
                let pipeline = word(w, 0) as This;
                crate::pipeline::bound(pipeline);
                super::with_back_state(back, |_, s| s.set_pipeline(pipeline));
            }
            TABLE => {
                let _zone = larp_tracy::zone_fine!("list: table");
                let (compute, noted, slot) = (w[0] & 1 != 0, w[0] & 2 != 0, (w[0] >> 32) as u32);
                let (handle, layout) = (w[1], noted.then_some(w[2]));
                super::with_back_state(back, |_, s| s.set_table_noted(compute, slot, handle, layout));
            }
            ROOT_VIEW => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (compute, slot) = (w[0] & 1 != 0, (w[0] >> 32) as u32);
                let (address, size) = (w[1], w[2]);
                super::with_back_state(back, |_, s| s.set_view(compute, slot, address, size));
            }
            plain_op::GRAPHICS_VIEW => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (slot, address) = (word(w, 0) as u32, word(w, 1));
                #[cfg(feature = "diagnostics")]
                crate::writers::view(false, slot, address, false);
                super::with_back_state(back, |_, s| s.set_view(false, slot, address, 0));
            }
            plain_op::COMPUTE_VIEW => {
                let _zone = larp_tracy::zone_fine!("list: root view");
                let (slot, address) = (word(w, 0) as u32, word(w, 1));
                #[cfg(feature = "diagnostics")]
                crate::writers::view(true, slot, address, false);
                super::with_back_state(back, |_, s| s.set_view(true, slot, address, 0));
            }
            plain_op::GRAPHICS_CONSTANT => {
                let (slot, value, offset) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(back, |_, s| s.set_constants(false, slot, &[value], offset));
            }
            plain_op::COMPUTE_CONSTANT => {
                let (slot, value, offset) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(back, |_, s| s.set_constants(true, slot, &[value], offset));
            }
            GRAPHICS_CONSTANTS => {
                let _zone = larp_tracy::zone_fine!("list: constants");
                let (slot, offset, count) = (w[0] as u32, (w[0] >> 32) as u32, w[1] as usize);
                let values = at_slice::<u32>(w, 2, count);
                super::with_back_state(back, |_, s| s.set_constants(false, slot, values, offset));
            }
            COMPUTE_CONSTANTS => {
                let _zone = larp_tracy::zone_fine!("list: constants");
                let (slot, offset, count) = (w[0] as u32, (w[0] >> 32) as u32, w[1] as usize);
                let values = at_slice::<u32>(w, 2, count);
                super::with_back_state(back, |_, s| s.set_constants(true, slot, values, offset));
            }
            plain_op::DRAW_INDEXED => {
                let _zone = larp_tracy::zone_fine!("list: draw");
                counts.draws += 1;
                let (indices, instances, first, base, first_instance) = (
                    word(w, 0) as u32,
                    word(w, 1) as u32,
                    word(w, 2) as u32,
                    word(w, 3) as i32,
                    word(w, 4) as u32,
                );
                super::with_back_state(back, |host, s| {
                    s.draw_indexed(host, indices, instances, first, base, first_instance)
                });
            }
            plain_op::DRAW => {
                let _zone = larp_tracy::zone_fine!("list: draw");
                counts.draws += 1;
                let (vertices, instances, first, first_instance) = (
                    word(w, 0) as u32,
                    word(w, 1) as u32,
                    word(w, 2) as u32,
                    word(w, 3) as u32,
                );
                super::with_back_state(back, |host, s| {
                    s.draw(host, vertices, instances, first, first_instance)
                });
            }
            plain_op::DISPATCH => {
                let _zone = larp_tracy::zone_fine!("list: dispatch");
                counts.dispatches += 1;
                let (x, y, z) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                super::with_back_state(back, |host, s| s.dispatch(host, x, y, z, false));
            }
            plain_op::DISPATCH_X => {
                let _zone = larp_tracy::zone_fine!("list: dispatch");
                counts.dispatches += 1;
                let (x, y, z, flags) = (
                    word(w, 0) as u32,
                    word(w, 1) as u32,
                    word(w, 2) as u32,
                    word(w, 3) as u32,
                );
                #[cfg(feature = "diagnostics")]
                super::note_dispatch_x_flags(flags);
                let threads = flags & super::USE_THREAD_DIMENSIONS != 0;
                super::with_back_state(back, |host, s| s.dispatch(host, x, y, z, threads));
            }
            plain_op::DISPATCH_MESH => {
                let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
                counts.draws += 1;
                let (x, y, z) = (word(w, 0) as u32, word(w, 1) as u32, word(w, 2) as u32);
                if y * z != 1 {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(x, y, z, "mesh dispatches: one with y or z groups; only x is run (said once)")
                    });
                }
                super::with_back_state(back, |host, s| s.dispatch_mesh(host, x));
            }
            plain_op::DISPATCH_MESH_X => {
                let _zone = larp_tracy::zone_fine!("list: mesh dispatch");
                counts.draws += 1;
                let (x, indirect) = (word(w, 0) as u32, word(w, 2));
                if indirect != 0 {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| tracing::warn!("mesh dispatches: an indirect one dropped (said once)"));
                } else {
                    super::with_back_state(back, |host, s| s.dispatch_mesh(host, x));
                }
            }
            plain_op::EXECUTE_INDIRECT => {
                counts.draws += 1;
                super::execute_indirect_back(
                    Some(&mut *back),
                    word(w, 0) as This,
                    word(w, 1) as u32,
                    word(w, 2) as This,
                    word(w, 3),
                    word(w, 4) as This,
                    word(w, 5),
                );
            }
            VERTEX_BUFFERS => {
                let _zone = larp_tracy::zone_fine!("list: vertex buffers");
                let (start, count) = (w[0] as u32, (w[0] >> 32) as u32);
                if w[1] == 0 {
                    super::with_back_state(back, |_, s| s.clear_vertex_buffers(start, count));
                } else {
                    let views = at_slice::<VertexView>(w, 2, count as usize);
                    super::with_back_state(back, |_, s| s.set_vertex_buffers(start, views));
                }
            }
            INDEX_BUFFER => {
                let _zone = larp_tracy::zone_fine!("list: index buffer");
                let view = at_slice::<IndexView>(w, 1, n).first();
                super::with_back_state(back, |_, s| s.set_index_buffer(view));
            }
            plain_op::TOPOLOGY => {
                let topology = word(w, 0) as u32;
                super::with_back_state(back, |host, s| s.set_topology(host, topology));
            }
            VIEWPORTS => {
                let items = at_slice::<D3D12_VIEWPORT>(w, 1, n);
                super::with_back_state(back, |host, s| s.set_viewports(host, items));
            }
            SCISSORS => {
                let items = at_slice::<RECT>(w, 1, n);
                super::with_back_state(back, |host, s| s.set_scissors(host, items));
            }
            plain_op::STENCIL_REF => {
                let reference = word(w, 0) as u32;
                super::with_back_state(back, |host, s| s.set_stencil_ref(host, reference));
            }
            BLEND_FACTOR => {
                let factor = at_slice::<[f32; 4]>(w, 1, n).first();
                super::with_back_state(back, |host, s| s.set_blend_factor(host, factor));
            }
            plain_op::DEPTH_BOUNDS => {
                let (min, max) = (f32::unword(word(w, 0)), f32::unword(word(w, 1)));
                super::with_back_state(back, |host, s| s.set_depth_bounds(host, min, max));
            }
            plain_op::QUAD_MASK => {
                let mask = word(w, 0);
                super::with_back_state(back, |_, s| s.set_quad_mask(mask));
            }
            HEAPS => {
                let items = at_slice::<This>(w, 1, n);
                super::with_back_state(back, |_, s| s.set_heaps(items));
            }
            TARGETS => {
                let _zone = larp_tracy::zone_fine!("list: targets");
                let count = n.min(8);
                let mut handles = [0u64; 8];
                let place = |k: usize| w[3 + k * RECORD..].as_ptr() as u64;
                for (k, h) in handles.iter_mut().enumerate().take(count) {
                    if w[1] >> k & 1 != 0 {
                        *h = place(k);
                    }
                }
                let depth = if w[2] != 0 { place(count) } else { 0 };
                super::with_back_state(back, |host, s| s.set_targets(host, &handles[..count], depth));
            }
            _ => return Some((op, w)),
        }
    }
    None
}

/// The rest of [`translate`]: a call made on the list itself, not on its
/// borrowed recording. Whether it closed the list.
#[inline(never)]
fn translate_call(list: This, op: u64, w: &[u64], recording: &Recording) -> bool {
    let n = w.first().map_or(0, |&n| n as usize);
    match op {
        RESET => {
            if recording.appended.load(Relaxed) {
                // Behind another recording in its list ([`carriers`]).
                super::reset_segment(list, w[0] as This);
            } else {
                // (Only whether there is an allocator is looked at.)
                let allocator: This = std::ptr::NonNull::<u64>::dangling().as_ptr().cast_const().cast();
                super::reset(list, allocator, w[0] as This);
            }
        }
        CLOSE => {
            match recording.close_as() {
                Close::Whole => {
                    super::close(list);
                }
                Close::Segment => super::close_segment(list),
                Close::Tail => super::close_tail(list),
            }
            return true;
        }
        BARRIER => {
            super::barrier(list, n as u32, at_or(w, 1));
        }
        BARRIER_GROUPS => {
            let carried = w.get(1) == Some(&1);
            if !carried {
                super::barrier_groups(list, n as u32, std::ptr::null());
                return false;
            }
            let mut groups: smallvec::SmallVec<[Group; 8]> = smallvec::SmallVec::with_capacity(n);
            let mut from = 2 + n;
            for k in 0..n {
                let head = w[2 + k];
                let (kind, count) = (head as u32, (head >> 32) as u32);
                let bytes = group_record_size(kind).unwrap_or(0) * count as usize;
                groups.push(Group { kind, count, records: at(w, from, bytes) });
                from += bytes.div_ceil(8);
            }
            super::barrier_groups(list, n as u32, groups.as_ptr().cast());
        }
        CLEAR_RTV => {
            super::clear_rtv(list, w[1..].as_ptr() as u64, at_or(w, 1 + RECORD), n as u32, at(w, 1 + RECORD + 2, n));
        }
        CLEAR_DSV => {
            super::clear_dsv(
                list,
                w[3..].as_ptr() as u64,
                w[1] as u32,
                Word::unword(w[2]),
                (w[1] >> 32) as u8,
                n as u32,
                at(w, 3 + RECORD, n),
            );
        }
        COPY_TEXTURE => {
            let step = size_of::<CopyLocation>().div_ceil(8);
            let boxed = (w[1] >> 32) as usize;
            super::copy_texture_region(
                list,
                at_or(w, 2),
                w[0] as u32,
                (w[0] >> 32) as u32,
                w[1] as u32,
                at_or(w, 2 + step),
                at(w, 2 + 2 * step, boxed),
            );
        }
        COPY_TEXTURE_SNAPSHOT => {
            let (snapshot, dst, x, y, z, src, source_box) = decode_copy_texture_snapshot(w);
            super::copy_texture_region_snapshot(list, dst, x, y, z, src, source_box, Some(&snapshot.0));
        }
        plain_op::WAIT_VALUE | plain_op::WAIT_VALUE64 => {
            let _ = run_plain(op, list, w);
            // A failed host allocation may have left no actual wait.
            // SAFETY: the translator's own back, the call on it returned.
            if prefix_flush() && !recording.cut.load(Relaxed) && super::waits_in(unsafe { super::recording(list) }) {
                recording.publish_cut();
            }
        }
        _ => {
            let _ = run_plain(op, list, w);
        }
    }
    false
}

/// The table of a list whose calls are written down: that of the others
/// with the methods that record replaced (slots as in [`super::METHODS`]).
pub(super) const fn table(newer: bool) -> [*const (); 160] {
    let mut f = super::list_table(newer);
    let mut i = 0;
    while i < MINE.len() {
        let (slot, method) = MINE[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[142] = quad_mask as *const ();
        f[146] = barrier_groups as *const ();
        f[148] = allocate_upload as *const ();
    }
    f
}

const MINE: [(usize, *const ()); 56] = [
    (9, list_close as *const ()),
    (10, list_reset as *const ()),
    (12, draw as *const ()),
    (13, draw_indexed as *const ()),
    (14, dispatch as *const ()),
    (15, copy_buffer_region as *const ()),
    (16, copy_texture_region as *const ()),
    (17, copy_resource as *const ()),
    (19, resolve as *const ()),
    (20, topology as *const ()),
    (21, viewports as *const ()),
    (22, scissors as *const ()),
    (23, blend_factor as *const ()),
    (24, stencil_ref as *const ()),
    (25, set_pipeline as *const ()),
    (26, barrier as *const ()),
    (28, begin_query as *const ()),
    (29, end_query as *const ()),
    (30, resolve_queries as *const ()),
    (32, heaps as *const ()),
    (35, compute_table as *const ()),
    (36, graphics_table as *const ()),
    (37, compute_constant as *const ()),
    (38, graphics_constant as *const ()),
    (39, compute_constants as *const ()),
    (40, graphics_constants as *const ()),
    (41, compute_view as *const ()),
    (42, graphics_view as *const ()),
    (43, compute_srv as *const ()),
    (44, graphics_srv as *const ()),
    (45, compute_uav as *const ()),
    (46, graphics_uav as *const ()),
    (47, index_buffer as *const ()),
    (48, vertex_buffers as *const ()),
    (50, targets as *const ()),
    (51, clear_dsv as *const ()),
    (52, clear_rtv as *const ()),
    (59, execute_indirect as *const ()),
    (60, copy_memory as *const ()),
    (68, depth_bounds as *const ()),
    (69, write32 as *const ()),
    (70, write64 as *const ()),
    (71, wait_value as *const ()),
    (72, wait_value64 as *const ()),
    (78, dispatch_x as *const ()),
    (83, copy_texture_region_x as *const ()),
    (84, copy_resource_x as *const ()),
    (98, dispatch_mesh_x as *const ()),
    (127, dispatch_mesh as *const ()),
    (129, sync_cache as *const ()),
    (130, sync_wait as *const ()),
    (137, list_reset_x as *const ()),
    // (Kept as they are, written here so the table says so: they do not
    // touch the list.)
    (33, super::ignored_state as *const ()),
    (34, super::ignored_state as *const ()),
    (73, super::ignored_state as *const ()),
    (124, super::ignored_state as *const ()),
];

#[cfg(test)]
mod scheduler_tests {
    use super::*;

    #[test]
    fn normal_unthrottled_changes_only_priority() {
        assert!(!PriorityMode::Normal.disable_throttling());
        assert!(PriorityMode::Demand.disable_throttling());
        for asked in ["normal-unthrottled", " NORMAL-UNTHROTTLED "] {
            let mode = PriorityMode::parse(Some(asked));
            assert_eq!(mode, PriorityMode::NormalUnthrottled);
            assert_eq!(mode.peak_priority(), 0);
            assert!(mode.disable_throttling());
            assert_eq!(mode.label(), "normal-unthrottled");
        }
    }

    #[test]
    fn translator_priority_preserves_the_existing_normal_overrides() {
        for asked in [None, Some("fast"), Some("Normal"), Some(""), Some("demand"), Some("auto")] {
            assert_eq!(priority_for(asked), 1);
            assert_eq!(PriorityMode::parse(asked), PriorityMode::Demand);
        }
        for asked in ["normal", "NORMAL", " normal ", "0", "off", "OFF"] {
            assert_eq!(priority_for(Some(asked)), 0);
            assert_eq!(PriorityMode::parse(Some(asked)), PriorityMode::Normal);
        }
        for asked in ["1", "on", "true", "above", "above_normal", "always", " ABOVE "] {
            assert_eq!(priority_for(Some(asked)), 1);
            assert_eq!(PriorityMode::parse(Some(asked)), PriorityMode::AboveNormal);
        }
    }

    #[test]
    fn early_large_requires_size_ordering_and_honors_default_on_opt_outs() {
        for asked in [None, Some(""), Some("yes"), Some("unknown")] {
            assert!(early_large_enabled(true, asked));
            assert!(!early_large_enabled(false, asked));
        }
        for asked in ["0", "OFF", "false", "no", " No "] {
            assert!(!early_large_enabled(true, Some(asked)));
        }
    }

    #[test]
    fn early_priority_and_largest_first_default_on_with_opt_out() {
        for asked in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("yes")] {
            assert!(default_on_flag(asked));
        }
        for asked in ["0", "off", "OFF", "false", "FALSE", "no", " NO "] {
            assert!(!default_on_flag(Some(asked)));
        }
    }

    fn job(required: bool) -> Arc<Recording> {
        let r = Arc::new(Recording::new(0));
        r.required.store(required, Release);
        r
    }

    #[test]
    fn submitted_keeps_direct_and_duplicate_slots_after_a_missing_back() {
        let direct = super::upload_tests::closed_list();
        let direct_ptr: This = (&raw const *direct).cast();
        let back = super::upload_tests::closed_list();
        let back_ptr: This = (&raw const *back).cast();
        let finished = |ptr: This| {
            let mut list = super::upload_tests::closed_list();
            list.object = Object::new(&THIN_FUNCTIONS);
            let recording = job(false);
            // The fixture owns the list. Publish only the completed pointer,
            // keeping it out of the recording's recycling pool.
            recording.back_ptr.store(ptr as usize, Release);
            recording.done.store(true, Release);
            list.thin.get_mut().unwrap().recording = Some(recording);
            list
        };
        let mut missing = finished(std::ptr::null());
        let mut translated = finished(back_ptr);
        let gap: This = (&raw mut *missing).cast_const().cast();
        let front: This = (&raw mut *translated).cast_const().cast();
        assert_eq!(
            submitted(&[gap, direct_ptr, front, gap, std::ptr::null(), front]),
            [direct_ptr, back_ptr, std::ptr::null(), back_ptr]
        );
        assert!(submitted(&[gap]).is_empty());
    }

    #[test]
    fn prefix_waits_for_the_first_gap_and_finishes_the_tail_once() {
        let backs: Vec<_> = (0..4).map(|_| super::upload_tests::closed_list()).collect();
        let ptr = |i: usize| (&raw const *backs[i]).cast::<crate::object::Object>();
        let records: Vec<_> = (0..5).map(|_| job(false)).collect();
        let fronts: Vec<_> = records.iter().map(|rec| {
            let mut list = super::upload_tests::closed_list();
            list.object = Object::new(&THIN_FUNCTIONS);
            list.thin.get_mut().unwrap().recording = Some(rec.clone());
            list
        }).collect();
        let front = |i: usize| (&raw const *fronts[i]).cast::<crate::object::Object>();
        // No back for slot 0 (elided) or 4 (missing). Slot 3 finishes
        // before 1, while 2 publishes a cut but must not be inspected.
        records[0].mark_empty_done();
        records[1].back_ptr.store(ptr(1) as usize, Release);
        records[2].back_ptr.store(ptr(2) as usize, Release);
        records[3].back_ptr.store(ptr(3) as usize, Release);
        let lists = [front(0), ptr(0), front(1), front(2), front(3), front(4), std::ptr::null()];
        let (sent, sent_rx) = std::sync::mpsc::channel();
        let mut executed = Vec::new();
        let all = std::thread::scope(|scope| {
            let jobs = &records;
            let worker = scope.spawn(move || {
                jobs[3].mark_empty_done();
                jobs[2].publish_cut();
                jobs[1].mark_empty_done();
                let flushed = sent_rx.recv_timeout(std::time::Duration::from_secs(3));
                jobs[4].mark_empty_done();
                jobs[2].mark_empty_done();
                flushed.unwrap();
            });
            let (all, _placing) = submitted_prefix(&lists, Some(|prefix: &[This]| {
                assert_eq!(prefix, [ptr(0), ptr(1)]);
                assert!(!records[2].done());
                executed.extend_from_slice(prefix);
                sent.send(()).unwrap();
            }));
            worker.join().unwrap();
            all
        });
        assert_eq!(executed.len(), 2);
        executed.extend_from_slice(&all[executed.len()..]);
        assert_eq!(executed, [ptr(0), ptr(1), ptr(2), ptr(3), std::ptr::null()]);
        assert_eq!(all, executed);
    }

    /// Whether `came` within ten seconds. Never panics itself: a test ends what
    /// its threads wait for first, or their scope would never be left.
    fn within_bound(came: impl Fn() -> bool) -> bool {
        (0..50_000).any(|_| spin_until(200, &came))
    }

    fn front_of(recording: Arc<Recording>) -> Box<List> {
        let mut list = super::upload_tests::closed_list();
        list.object = Object::new(&THIN_FUNCTIONS);
        list.thin.get_mut().unwrap().recording = Some(recording);
        list
    }

    /// The contract `Ahead` rests on: the title's call is over and its lists
    /// are recorded again, and what was submitted is still translated, whole
    /// and in order, on another thread.
    #[test]
    fn deferred_batch_outlives_the_title_lists_and_keeps_their_order() {
        use crate::queue::Translation;
        let backs: Vec<_> = (0..3).map(|_| super::upload_tests::closed_list()).collect();
        let back = |i: usize| (&raw const *backs[i]).cast::<Object>() as usize;
        let records: Vec<_> = (0..4).map(|_| job(false)).collect();
        // Nothing recorded in slot 1: it has no list of ours.
        records[1].mark_empty_done();
        for (rec, i) in [(0, 0), (2, 1), (3, 2)] {
            records[rec].back_ptr.store(back(i), Release);
        }
        let mut fronts: Vec<_> = records.iter().map(|r| front_of(r.clone())).collect();
        let lists: Vec<This> = fronts.iter().map(|f| (&raw const **f).cast()).collect();
        let lists = [lists[0], lists[1], std::ptr::null(), lists[2], lists[3], lists[0]];
        assert!(deferrable(&lists));
        // No worker runs here: a close that waited would hang.
        let mut batch = Batch::close(&lists, false, &order());
        assert!(records.iter().all(|r| !r.required.load(Acquire)), "urgent only once it is next in line");
        // The title resets one list and releases the others at once.
        fronts[0].thin.get_mut().unwrap().begin(0, std::ptr::null());
        fronts.truncate(1);
        assert!(records.iter().all(|r| !r.abandoned.load(Acquire)), "submitted: it must still run");

        let jobs = records.clone();
        drop(records);
        std::thread::scope(|scope| {
            let layer = scope.spawn(move || {
                let got: Vec<usize> = Translation::finish(&mut batch, None).iter().map(|&l| l as usize).collect();
                (got, batch)
            });
            // Finished out of order.
            let waited = [3, 0, 2].map(|i| {
                let urgent = !early_priority() || within_bound(|| jobs[i].required.load(Acquire));
                let waiting = !layer.is_finished();
                jobs[i].mark_empty_done();
                (urgent, waiting)
            });
            let (got, batch) = layer.join().unwrap();
            assert_eq!(waited, [(true, true); 3]);
            assert_eq!(got, [back(0), 0, back(1), back(2), back(0)]);
            // The lists of ours live as long as the batch, also when nobody
            // else has their recordings any more.
            let weak: Vec<_> = jobs.iter().map(Arc::downgrade).collect();
            drop(jobs);
            assert!(weak.iter().all(|w| w.strong_count() != 0));
            drop(batch);
            assert!(weak.iter().all(|w| w.strong_count() == 0), "and no longer");
        });
    }

    #[test]
    fn deferred_batch_is_refused_whole_for_a_directly_recorded_list() {
        let direct = super::upload_tests::closed_list();
        let direct: This = (&raw const *direct).cast();
        let rec = job(false);
        let front = front_of(rec.clone());
        let front_ptr: This = (&raw const *front).cast();
        assert!(deferrable(&[front_ptr, std::ptr::null()]));
        assert!(!deferrable(&[front_ptr, direct]));
        assert!(!deferrable(&[]));
        assert!(crate::queue::ThinBatch::defer(&[front_ptr, direct], &order()).is_none());
        assert!(!locked_front(front_ptr).submitted, "left for the title's thread as it was");
        assert!(!rec.required.load(Acquire));
    }

    /// The layer thread's stack is not made for pipeline creation.
    #[test]
    fn deferred_batch_never_translates_on_the_waiting_thread() {
        use crate::queue::Translation;
        let rec = job(false);
        held(&rec.inner).scheduled = true;
        held(&READY).queue.push_back(rec.clone());
        let front = front_of(rec.clone());
        let mut batch = Batch::close(&[(&raw const *front).cast()], false, &order());
        std::thread::scope(|scope| {
            let layer = scope.spawn(move || Translation::finish(&mut batch, None).len());
            // It sleeps, is timed out and sleeps again, several times over.
            let slept = (0..4).all(|_| {
                within_bound(|| rec.waiters.load(Acquire) != 0) && within_bound(|| rec.waiters.load(Acquire) == 0)
            });
            let queued = rec.claim();
            held(&rec.inner).scheduled = false;
            rec.mark_empty_done();
            assert_eq!(layer.join().unwrap(), 0);
            assert!(slept);
            assert!(queued, "still queued for a worker");
        });
    }

    /// Two submissions of one list with no reset between: both name the same
    /// list of ours, so the second is seen as the repeat it is.
    #[test]
    fn deferred_batches_of_one_recording_name_the_same_list() {
        use crate::queue::Translation;
        let back = super::upload_tests::closed_list();
        let back: This = (&raw const *back).cast();
        let rec = job(false);
        rec.back_ptr.store(back as usize, Release);
        let front = front_of(rec.clone());
        let lists = [(&raw const *front).cast()];
        // (One turn after the other: a turn is one submission's.)
        let mut a = Batch::close(&lists, false, &order());
        let mut b = Batch::close(&lists, false, &order());
        rec.mark_empty_done();
        assert_eq!(Translation::finish(&mut a, None), [back]);
        drop(a);
        assert_eq!(Translation::finish(&mut b, None), [back]);
    }

    #[test]
    fn deferred_batch_sends_the_part_before_a_wait_once() {
        use crate::queue::Translation;
        let backs: Vec<_> = (0..2).map(|_| super::upload_tests::closed_list()).collect();
        let back = |i: usize| (&raw const *backs[i]).cast::<Object>();
        let records: Vec<_> = (0..2).map(|_| job(false)).collect();
        for i in 0..2 {
            records[i].back_ptr.store(back(i) as usize, Release);
        }
        let fronts: Vec<_> = records.iter().map(|r| front_of(r.clone())).collect();
        let lists: Vec<This> = fronts.iter().map(|f| (&raw const **f).cast()).collect();
        let mut batch = Batch::close(&lists, false, &order());
        records[0].mark_empty_done();
        records[1].publish_cut();
        let mut sent = Vec::new();
        let all = Translation::finish(&mut batch, Some(&mut |ready: &[This]| {
            assert!(!records[1].done());
            sent.extend_from_slice(ready);
            records[1].mark_empty_done();
        }));
        assert_eq!(sent, [back(0)]);
        assert_eq!(all, [back(0), back(1)]);
    }

    #[test]
    fn prefix_never_crosses_an_unknown_dependency_or_a_missing_back() {
        let list = super::upload_tests::closed_list();
        let ptr: This = (&raw const *list).cast();
        let missing = job(false);
        let gap = job(false);
        let later = job(false);
        later.publish_cut();
        later.mark_empty_done();
        let slots = [None, Some(missing.clone()), Some(gap.clone()), Some(later), None];
        let mut out = [ptr, std::ptr::null(), std::ptr::null(), std::ptr::null(), ptr];
        let mut cursor = Prefix::default();
        assert!(!cursor.advance(&slots, &Placed::apart(), &mut out, true));
        assert_eq!((cursor.next, cursor.written), (1, 1));
        missing.mark_empty_done();
        assert!(!cursor.advance(&slots, &Placed::apart(), &mut out, true));
        assert_eq!((cursor.next, cursor.written), (2, 1));
        gap.back_ptr.store(ptr as usize, Release);
        gap.mark_empty_done();
        assert!(!cursor.advance(&slots, &Placed::apart(), &mut out, true));
        assert_eq!(&out[..cursor.written], &[ptr, ptr, ptr]);
    }

    #[test]
    fn translator_pool_and_streaming_boosts_follow_worker_affinity() {
        // frame threads, physical frame cores, background, available, fast, logical, workers, boost-only, active
        for (frame, physical, background, available, fast, budget, workers, boost_only, active) in [
            (8, 8, 16, 24, false, 24, 8, 7, 8),
            (8, 8, 16, 24, true, 8, 3, 2, 3),
            (8, 8, 16, 12, false, 12, 6, 4, 5),
            (12, 6, 8, 20, false, 20, 8, 7, 8),
            (16, 8, 8, 24, false, 24, 8, 7, 8),
            (8, 4, 0, 8, false, 8, 2, 1, 2),
            (12, 6, 0, 12, false, 12, 6, 4, 5),
            (16, 8, 0, 16, false, 16, 8, 6, 7),
            (8, 8, 0, 16, false, 8, 3, 2, 3),
        ] {
            let logical = translator_logical_for(WorkerCpus::new(frame, background, available), fast);
            assert_eq!(logical, budget);
            let n = threads_for(logical, physical, None, false);
            assert_eq!(n, workers);
            assert_eq!(boost_cap(logical, n, Pressure::BoostOnly), boost_only);
            assert_eq!(boost_cap(logical, n, Pressure::Active), active);
            assert_eq!(boost_cap(logical, n, Pressure::Critical), active);
        }
    }

    #[test]
    fn frame_pool_sizing_honours_physical_cores_and_overrides() {
        for (logical, physical, expected, capped) in [
            (6, 6, 2, 2), (8, 4, 2, 2), (8, 8, 3, 3), (10, 5, 5, 5), (12, 6, 6, 6),
            (14, 7, 7, 6), (15, 0, 7, 6), (16, 8, 8, 6), (16, 4, 2, 2), (17, 0, 8, 8),
            (24, 12, 8, 8), (32, 16, 8, 8),
        ] {
            for (cap, count) in [(false, expected), (true, capped)] {
                assert_eq!(threads_for(logical, physical, None, cap), count);
                assert_eq!(threads_for(logical, physical, Some(0), cap), count);
                for n in [1, 7, 8, 12, usize::MAX] {
                    assert_eq!(threads_for(logical, physical, Some(n), cap), n.min(MOST_THREADS));
                }
            }
        }
        assert_eq!(cap_16t(), opt_in_flag(std::env::var("LARP_THIN_CAP_16T").ok().as_deref()));
        assert!(can_shed(12, 6, 0));
        assert!(!can_shed(16, 8, 0));
        assert!(!can_shed(12, 6, 2));
        assert!(!can_shed(12, 6, 4));
    }

    #[test]
    fn adaptive_shedding_needs_sustained_backlog_and_recovers_one_slot_at_a_time() {
        for (waiting, age, detiles) in [(4, 0u64, 0), (1, 12, 0), (0, 0, 8)] {
            let shed = AdaptiveShed::default();
            let bus = StreamPressure::default();
            let check = |ms: u64, slots: usize| {
                shed.sample(&bus, age + ms);
                assert_eq!(shed.slots(), slots, "reads={waiting} age={age} detiles={detiles} at {ms}");
            };
            let pressure = |on| {
                bus.publish(if on { waiting } else { 0 }, 0, false);
                bus.detiles.store(if on { detiles } else { 0 }, Release);
            };
            pressure(true);
            check(0, 0);
            check(7, 0);
            pressure(false);
            check(8, 0);
            pressure(true);
            check(9, 0);
            check(16, 0);
            check(17, 1);
            check(40, 1);
            check(41, 2);
            pressure(false);
            check(50, 2);
            check(99, 2);
            pressure(true);
            check(100, 2);
            pressure(false);
            check(101, 2);
            shed.wake_recovered(|| panic!("a short lull cannot free a slot"));
            check(151, 1);
            let mut wakes = 0;
            shed.wake_recovered(|| wakes += 1);
            shed.wake_recovered(|| wakes += 1);
            assert_eq!(wakes, 1);
            check(200, 1);
            check(201, 0);
            shed.wake_recovered(|| wakes += 1);
            assert_eq!(wakes, 2);
            assert_eq!(bus.state.load(Acquire), 0, "no legacy boost or inline state");
        }
    }

    #[test]
    fn adaptive_samples_racing_on_an_aged_read_take_only_one_step() {
        let bus = StreamPressure::default();
        let shed = AdaptiveShed::default();
        bus.publish(1, 1, false);
        shed.sample(&bus, 12);
        shed.sample(&bus, 13);
        assert_eq!(shed.slots(), 0);
        let race = |now, expected| {
            std::thread::scope(|scope| {
                for _ in 0..8 {
                    scope.spawn(|| shed.sample(&bus, now));
                }
            });
            assert_eq!(shed.slots(), expected);
        };
        race(100, 1);
        race(124, 2);
        assert_eq!(shed.steps.each_ref().map(|n| n.load(Relaxed)), [1, 1]);
        bus.publish(0, 0, false);
        shed.sample(&bus, 125);
        race(500, 1);
        race(550, 0);
    }

    #[test]
    fn racing_pressure_samples_start_recovery_from_the_fresh_clock() {
        let bus = StreamPressure::default();
        let shed = AdaptiveShed::default();
        bus.publish(4, 0, false);
        shed.sample(&bus, 0);
        let mut preempted = false;
        shed.sample_with(&bus, || {
            if !std::mem::replace(&mut preempted, true) {
                // Between reading the state and seeing an empty queue, a
                // different sampler withheld a slot and the reads drained.
                shed.sample(&bus, 8);
                bus.publish(0, 0, false);
                2
            } else {
                25
            }
        });
        shed.sample(&bus, 74);
        assert_eq!(shed.slots(), 1);
        shed.sample(&bus, 75);
        assert_eq!(shed.slots(), 0);
    }

    #[test]
    fn pressure_ages_without_new_reads_and_steps_down_only_after_quiet_intervals() {
        use Pressure::*;
        let bus = StreamPressure::default();
        let sample = |now| bus.sample(now, true, false);
        assert_eq!(sample(0), Calm);
        bus.publish(1, 10, false);
        assert_eq!(sample(21), Calm);
        assert_eq!(sample(22), Active);
        assert_eq!(sample(50), Critical);
        bus.publish(0, 0, false);
        assert_eq!(sample(51), Critical);
        assert_eq!(sample(250), Critical);
        bus.publish(4, 250, false);
        assert_eq!(sample(250), Critical);
        bus.publish(0, 0, false);
        assert_eq!(sample(251), Critical);
        assert_eq!(sample(450), Critical);
        assert_eq!(sample(451), Active);
        assert_eq!(sample(600), Active);
        assert_eq!(sample(601), Calm);
        bus.publish(1, 700, true);
        assert_eq!(sample(700), Calm);
        assert_eq!(sample(711), Calm);
        assert_eq!(sample(712), Active);
        assert_eq!(sample(715), Critical);
        assert_eq!(bus.sample(716, false, false), Calm);
    }

    #[test]
    fn active_pressure_can_expire_under_light_continuous_streaming() {
        use Pressure::*;
        let bus = StreamPressure::default();
        bus.publish(4, 0, false);
        assert_eq!(bus.sample(0, true, false), Active);
        bus.detiles.store(3, Release);
        for now in 1..=151 {
            bus.publish(1, now, true);
            assert_eq!(bus.sample(now, true, false), if now < 151 { Active } else { Calm });
        }
        bus.publish(16, 0, true);
        bus.detiles.store(24, Release);
        assert_eq!(bus.sample(200, false, false), Calm);
        assert_eq!(bus.state.load(Acquire), 0);
    }

    #[test]
    fn runtime_rollbacks_default_on_and_honor_the_process_environment() {
        for (key, actual) in [
            ("LARP_THIN_BOOST_CAP_STREAMING", streaming_boost_cap()),
            ("LARP_THIN_STEAL_SMALLEST", steal_smallest()),
            ("LARP_THIN_PREFIX_FLUSH", prefix_flush()),
            ("LARP_THIN_PRIORITY_HOLD", priority_hold()),
        ] {
            let value = std::env::var(key).ok();
            assert_eq!(actual, default_on_flag(value.as_deref()), "{key}");
            assert!(default_on_flag(None));
            assert!(!default_on_flag(Some("0")));
        }
    }

    #[test]
    fn streaming_cap_reserves_a_donor_without_shedding_or_parking() {
        use Pressure::*;
        for (waiting, age, detiles) in [(1, 15, 0), (8, 0, 0), (0, 0, 12), (16, 40, 24)] {
            let bus = StreamPressure::default();
            bus.publish(waiting, 0, true);
            bus.detiles.store(detiles, Release);
            assert_eq!(bus.sample(age, false, false), Calm);
            let level = bus.sample(age, false, true);
            assert_eq!(level, BoostOnly);
            assert!(!translate_inline(true, false, || level));
            assert_eq!(background_limit(6, level), 6);
            assert_eq!(boost_cap(12, 6, level), 4);
            assert_eq!(boost_cap(6, 2, level), 1);
            assert_eq!(boost_cap(12, 1, level), 1);
            let count = AtomicUsize::new(0);
            for _ in 0..3 {
                assert!(reserve_boost(&count, 3, || true));
            }
            assert!(!reserve_boost(&count, 3, || unreachable!()));
            assert!(reserve_boost(&count, 4, || true));
            assert!(!reserve_boost(&count, 4, || unreachable!()));
            bus.publish(0, 0, false);
            bus.detiles.store(0, Release);
            assert_eq!(bus.sample(50, false, true), BoostOnly);
            assert_eq!(bus.sample(99, false, true), BoostOnly);
            assert_eq!(bus.sample(100, false, true), Calm);
        }
        let bus = StreamPressure::default();
        bus.publish(7, 0, true);
        bus.detiles.store(11, Release);
        assert_eq!(bus.sample(14, false, true), Calm);
        for cap in [false, true] {
            let legacy = bus.sample(40, true, cap);
            assert_eq!(legacy, Critical);
            assert!(translate_inline(true, false, || legacy));
            assert_eq!(background_limit(6, legacy), 3);
            assert_eq!(boost_cap(12, 6, legacy), 5);
        }
    }

    #[test]
    fn read_publication_does_not_opt_in_the_legacy_reader_boost() {
        for asked in [None, Some(""), Some("0"), Some("off"), Some("false"), Some("no")] {
            assert!(!opt_in_flag(asked));
        }
        for asked in ["1", "on", "ON", "true", "TRUE", "yes", " YES "] {
            assert!(opt_in_flag(Some(asked)));
        }
        let enabled = opt_in_flag(std::env::var("LARP_THIN_STREAM_YIELD").ok().as_deref());
        assert_eq!(update_dstorage_pressure(16, Some(std::time::Instant::now()), true), enabled);
        let bus = stream();
        assert_eq!(bus.reads.load(Acquire) != 0, stream_enabled());
        if !stream_enabled() {
            assert_eq!(stream_pressure(), Pressure::Calm);
        }
        update_dstorage_pressure(0, None, false);
    }

    #[test]
    fn detile_markers_balance_on_another_thread_without_sharing_test_pressure() {
        let bus = stream();
        let markers: Vec<_> = (0..8).map(|_| DetileQueued::new()).collect();
        assert_eq!(bus.detiles.load(Acquire), if stream_enabled() { 8 } else { 0 });
        std::thread::spawn(move || {
            assert_eq!(stream().detiles.load(Acquire), 0);
            drop(markers);
            assert_eq!(stream().detiles.load(Acquire), 0);
        }).join().unwrap();
        assert_eq!(bus.detiles.load(Acquire), 0);
    }

    #[test]
    fn pressure_sources_combine_and_large_or_hybrid_cpus_never_shed() {
        use Pressure::*;
        for shed in [true, false] {
            let bus = StreamPressure::default();
            let active = if shed { Active } else { Calm };
            let severe = if shed { Critical } else { Calm };
            bus.publish(4, 1, false);
            assert_eq!(bus.sample(1, shed, false), active);
            bus.publish(16, 1, false);
            assert_eq!(bus.sample(1, shed, false), severe);
            let bus = StreamPressure::default();
            bus.detiles.store(8, Release);
            assert_eq!(bus.sample(1, shed, false), active);
            bus.detiles.store(24, Release);
            assert_eq!(bus.sample(2, shed, false), severe);
            bus.publish(0, 0, false);
            assert_eq!(bus.sample(500, shed, false), severe);
            assert!(!translate_inline(true, true, || unreachable!()));
            assert_eq!(translate_inline(true, false, || severe), shed);
            assert!(!translate_inline(true, false, || Calm));
            assert!(translate_inline(false, false, || unreachable!()));
        }
    }

    #[test]
    fn pressure_keeps_the_calm_pool_and_limits_boosts_during_bursts() {
        let count = AtomicUsize::new(0);
        for (logical, n) in [(6, 2), (8, 3), (12, 6), (16, 8)] {
            assert_eq!(background_limit(n, Pressure::Calm), n);
            assert_eq!(boost_cap(logical, n, Pressure::Calm), n);
            assert_eq!(background_limit(n, Pressure::Active), (n / 2).clamp(1, 3));
            let cap = boost_cap(logical, n, Pressure::Active);
            assert!(cap <= logical - 2);
            assert!(!reserve_boost(&count, cap, || false));
            for _ in 0..cap - 1 {
                assert!(reserve_boost(&count, cap - 1, || true));
            }
            assert!(!reserve_boost(&count, cap - 1, || unreachable!()));
            assert!(reserve_boost(&count, cap, || true));
            assert!(!reserve_boost(&count, cap, || unreachable!()));
            count.store(0, Release);
        }
    }

    #[test]
    fn concurrent_step_down_only_demotes_excess_workers_and_retries_failed_restores() {
        let count = AtomicUsize::new(8);
        let calls = AtomicUsize::new(0);
        let start = std::sync::Barrier::new(8);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    let slot = WorkerSlot::new();
                    let epoch = slot.begin_recording();
                    assert!(slot.boost_if_epoch_with(epoch, true, |_, _, _| true));
                    start.wait();
                    slot.demote_excess(&count, 3, |_, _, above| {
                        assert!(!above);
                        calls.fetch_add(1, Relaxed);
                        true
                    });
                    slot.end_recording();
                });
            }
        });
        assert_eq!(calls.load(Relaxed), 5);
        assert_eq!(count.load(Relaxed), 3);
        assert!(!claim_excess(&count, 3));
        let slot = WorkerSlot::new();
        let epoch = slot.begin_recording();
        assert!(slot.boost_if_epoch_with(epoch, true, |_, _, _| true));
        slot.demote_excess(&count, 2, |_, _, _| false);
        assert_eq!(count.load(Relaxed), 3);
        assert!(slot.is_boosted());
        slot.demote_excess(&count, 2, |_, _, _| true);
        assert_eq!(count.load(Relaxed), 2);
        assert!(!slot.is_boosted());
        slot.end_recording();
    }

    #[test]
    fn external_donation_ends_at_the_first_unblocked_chunk() {
        let r = job(false);
        let slot = WorkerSlot::new();
        let epoch = slot.begin_recording();
        assert!(slot.boost_if_epoch_with(epoch, false, |_, _, _| true));
        for (required, waiters) in [(false, 1), (true, 0), (false, 0)] {
            r.required.store(required, Release);
            r.waiters.store(waiters, Release);
            if should_demote(r.required.load(Acquire), r.waiters.load(Acquire) != 0) {
                assert!(slot.ensure_normal_with(|_, _, above| !above));
            }
            assert_eq!(slot.is_boosted(), required || waiters != 0);
        }
        slot.end_recording();
    }

    #[test]
    fn copies_and_compute_precede_graphics_without_reordering_equal_work() {
        let make = |kind, words| {
            let r = Arc::new(Recording::new(kind));
            r.required.store(true, Release);
            r.handed_words.store(words, Release);
            r
        };
        let [small, big, compute, copy] = [make(0, 90), make(0, 4000), make(2, 32), make(3, 32)];
        for by_size in [false, true] {
            let mut pending = [small.clone(), compute.clone(), big.clone(), copy.clone()];
            let mut queue = VecDeque::from(pending.clone());
            let expected = if by_size { [&compute, &copy, &big, &small] } else { [&compute, &copy, &small, &big] };
            for r in expected {
                assert!(Arc::ptr_eq(&take_required(&mut queue, by_size).unwrap(), r));
            }
            let queue = Mutex::new(ReadyQueue { queue: VecDeque::from(pending.clone()), idle: 3, ..ReadyQueue::new() });
            let (first, wake) = promote_pending(&mut pending, &queue, by_size, false);
            assert!(Arc::ptr_eq(&first.unwrap(), &compute));
            assert_eq!(wake, 3);
            for (got, want) in pending.iter().zip(expected) {
                assert!(Arc::ptr_eq(got, want));
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn rewrite_boost_is_lazy_and_restored_only_with_no_held_lanes() {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadPriority, SetThreadPriority};
        std::thread::spawn(|| {
            // SAFETY: all priority operations are local to this test worker.
            let thread = unsafe { GetCurrentThread() };
            let priority = || unsafe { GetThreadPriority(thread) };
            assert_ne!(unsafe { SetThreadPriority(thread, -1) }, 0);
            drop(Rewriting::begin());
            assert_eq!(priority(), -1);
            let guard = Rewriting::begin();
            assert_eq!(priority(), -1);
            table_writing(118);
            table_writing(118);
            table_writing(119);
            let enabled = priority_mode().peak_priority() > 0;
            assert_eq!(priority(), if enabled { 1 } else { -1 });
            assert_eq!(REWRITE_PREV_PRIO.get(), enabled.then_some(-1));
            HELD.with_borrow(|held| assert_eq!(held.len(), 2 * lanes()));
            drop(guard); // set_rewrite_priority asserts HELD is empty.
            assert_eq!(priority(), -1);
            assert_eq!(REWRITE_PREV_PRIO.get(), None);
        }).join().unwrap();
    }

    #[test]
    fn workers_get_first_pick_and_submit_takes_the_smallest_fifo_tie() {
        for n in [3, 20] {
            let jobs: Vec<_> = (0..n).map(|i| {
                let r = job(true);
                r.handed_words.store(if i < 2 { 1 } else { i as u64 * 100 }, Release);
                r
            }).collect();
            let mut pending = jobs.clone();
            pending.push(jobs[0].clone());
            let other = job(false);
            let queue = Mutex::new(ReadyQueue { queue: jobs.iter().rev().cloned().collect(), idle: n, ..ReadyQueue::new() });
            held(&queue).queue.push_front(other.clone());
            let (first, wake) = promote_pending(&mut pending, &queue, true, true);
            assert!(first.is_none());
            assert_eq!(wake, n);
            let ready = &mut held(&queue).queue;
            assert!(claim_pending(ready, &pending, true, 5, 6).is_none());
            assert!(Arc::ptr_eq(&take_ready(ready, true, true).unwrap(), jobs.last().unwrap()));
            for expected in &jobs[..2] {
                assert!(Arc::ptr_eq(&claim_pending(ready, &pending, true, 6, 6).unwrap(), expected));
            }
            // Even if every spawn failed, the submitter makes progress.
            while claim_pending(ready, &pending, true, 0, 0).is_some() {}
            assert_eq!(ready.len(), 1);
            assert!(Arc::ptr_eq(&ready[0], &other));
        }
    }

    #[test]
    fn simultaneous_worker_and_smallest_steals_have_one_owner_each() {
        let jobs: Vec<_> = (1..=64).map(|words| {
            let r = job(true);
            r.handed_words.store(words, Release);
            r
        }).collect();
        let ready = Mutex::new(VecDeque::from(jobs.clone()));
        let start = std::sync::Barrier::new(2);
        let claims = std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                start.wait();
                std::iter::from_fn(|| take_required(&mut held(&ready), true)).collect::<Vec<_>>()
            });
            start.wait();
            let mut claims: Vec<_> = std::iter::from_fn(|| {
                claim_pending(&mut held(&ready), &jobs, true, 1, 1)
            }).collect();
            claims.extend(worker.join().unwrap());
            claims
        });
        assert_eq!(claims.len(), jobs.len());
        assert!(jobs.iter().all(|r| claims.iter().filter(|c| Arc::ptr_eq(c, r)).count() == 1));
    }

    #[test]
    fn promotion_orders_only_pending_work_and_claims_each_recording_once() {
        // As in Batch::finish, only the pending lists are required. This
        // also makes the wake count independent of the runtime cap.
        let [small, big, tie, running] = std::array::from_fn(|_| job(true));
        let other = job(false);
        small.handed.store(10, Release);
        small.translated.store(9, Release);
        big.handed.store(5, Release);
        tie.handed.store(7, Release);
        tie.translated.store(2, Release);
        running.handed.store(20, Release);
        let slots = [small.clone(), big.clone(), running.clone(), tie.clone(), big.clone()];
        for by_size in [false, true] {
            let mut pending = slots.clone();
            let queue = Mutex::new(ReadyQueue {
                queue: VecDeque::from([other.clone(), tie.clone(), small.clone(), big.clone()]),
                idle: 4,
                ..ReadyQueue::new()
            });
            let (first, wake) = promote_pending(&mut pending, &queue, by_size, false);
            let first = first.unwrap();
            assert_eq!(wake, 2);
            let expected = if by_size { [&big, &tie, &small] } else { [&small, &big, &tie] };
            assert!(Arc::ptr_eq(&first, expected[0]));
            let ready = held(&queue);
            assert_eq!(ready.queue.len(), 3);
            assert!(Arc::ptr_eq(&ready.queue[0], expected[1]));
            assert!(Arc::ptr_eq(&ready.queue[1], expected[2]));
            assert!(Arc::ptr_eq(&ready.queue[2], &other));
        }
    }

    #[test]
    fn burst_promotion_matches_scalar_order_and_wake_count() {
        let mut seed = 17usize;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 12
        };
        for n in [0, 1, 15, 16, 17, 64] {
            for by_size in [false, true] {
                for idle in 0..=6 {
                    let jobs: Vec<_> = (0..70).map(|i| {
                        let r = Arc::new(Recording::new(if i % 5 == 0 { 2 } else { 0 }));
                        r.handed_words.store((random() % 5) as u64, Release);
                        r.done.store(i % 7 == 0, Release);
                        r
                    }).collect();
                    let mut pending: Vec<_> = (0..n).map(|_| jobs[random() % 60].clone()).collect();
                    // Match the submission's pre-marking even with a cap
                    // configured and no live workers in this fixture.
                    for r in pending.iter().filter(|r| !r.done()) {
                        r.required.store(true, Release);
                    }
                    let mut expected = VecDeque::from(jobs[8..].to_vec());
                    expected.rotate_left(random() % 60);
                    let queue = Mutex::new(ReadyQueue { queue: expected.clone(), idle, ..ReadyQueue::new() });
                    let mut sorted = pending.clone();
                    sorted.sort_by_cached_key(|r| std::cmp::Reverse(work_key(r, by_size)));
                    let mut hits = VecDeque::new();
                    for rec in sorted {
                        if !rec.done() && let Some(i) = expected.iter().position(|r| Arc::ptr_eq(r, &rec)) {
                            hits.push_back(expected.remove(i).unwrap());
                        }
                    }
                    let (first, wake) = promote_pending(&mut pending, &queue, by_size, false);
                    assert_eq!(first.as_ref().map(Arc::as_ptr), hits.pop_front().as_ref().map(Arc::as_ptr));
                    assert_eq!(wake, idle.min(hits.len()));
                    hits.append(&mut expected);
                    assert!(held(&queue).queue.iter().map(Arc::as_ptr).eq(hits.iter().map(Arc::as_ptr)));
                }
            }
        }
    }

    #[test]
    fn racing_promotions_and_worker_claim_each_entry_once() {
        let jobs: Vec<_> = (0..64).map(|_| job(true)).collect();
        let queue = Mutex::new(ReadyQueue { queue: jobs.clone().into(), idle: 1, ..ReadyQueue::new() });
        let gate = std::sync::Barrier::new(3);
        let mut claims = std::thread::scope(|scope| {
            let submit = || {
                let mut pending = jobs.clone();
                gate.wait();
                promote_pending(&mut pending, &queue, true, false).0.unwrap()
            };
            let a = scope.spawn(submit);
            let b = scope.spawn(submit);
            gate.wait();
            let worker = held(&queue).queue.pop_front().unwrap();
            vec![worker, a.join().unwrap(), b.join().unwrap()]
        });
        claims.extend(held(&queue).queue.drain(..));
        assert_eq!(claims.len(), jobs.len());
        assert!(jobs.iter().all(|r| claims.iter().filter(|c| Arc::ptr_eq(c, r)).count() == 1));
    }

    #[test]
    fn promotion_caps_wake_count_to_idle_workers_and_prefers_word_volume() {
        let [tiny_one_chunk, heavy_one_chunk, multi_chunk] = std::array::from_fn(|_| job(true));
        tiny_one_chunk.handed.store(1, Release);
        tiny_one_chunk.handed_words.store(4, Release);
        heavy_one_chunk.handed.store(1, Release);
        heavy_one_chunk.handed_words.store(360, Release);
        multi_chunk.handed.store(3, Release);
        multi_chunk.handed_words.store(1100, Release);
        multi_chunk.translated_words.store(384, Release); // 716 remaining > 360 > 4

        let mut pending = [tiny_one_chunk.clone(), heavy_one_chunk.clone(), multi_chunk.clone()];
        let queue = Mutex::new(ReadyQueue {
            queue: VecDeque::from([tiny_one_chunk.clone(), heavy_one_chunk.clone(), multi_chunk.clone()]),
            idle: 1,
            ..ReadyQueue::new()
        });
        let (first, wake) = promote_pending(&mut pending, &queue, true, false);
        assert!(Arc::ptr_eq(&first.unwrap(), &multi_chunk));
        // 2 remaining promoted items, but only 1 idle worker -> wake == 1.
        assert_eq!(wake, 1);
        let ready = held(&queue);
        assert!(Arc::ptr_eq(&ready.queue[0], &heavy_one_chunk));
        assert!(Arc::ptr_eq(&ready.queue[1], &tiny_one_chunk));
    }

    #[test]
    fn submission_waits_for_close_but_external_calls_see_each_chunk() {
        let rec = job(false);
        let mut inner = held(&rec.inner);
        assert!(!inner.needs_wake(true, &rec.waiters));
        rec.waiters.store(1, Release);
        assert!(!inner.needs_wake(false, &rec.waiters));
        assert!(inner.needs_wake(true, &rec.waiters));
        inner.progress_waiters += 1;
        rec.waiters.fetch_add(1, AcqRel);
        assert!(inner.needs_wake(false, &rec.waiters));
        assert!(inner.needs_wake(true, &rec.waiters));
        inner.progress_waiters -= 1;
        rec.waiters.fetch_sub(1, Release);
        assert!(!inner.needs_wake(false, &rec.waiters));
        assert!(inner.needs_wake(true, &rec.waiters));
    }

    #[test]
    fn partial_and_close_waiters_are_notified_before_timeout() {
        let rec = job(false);
        // Exercise the real worker with a CPU-only back list. A live D3D
        // list must be reset before CLOSE, which this fixture never submits.
        let back = Box::into_raw(super::upload_tests::closed_list()) as usize;
        held(&rec.inner).back = back;
        rec.back_ptr.store(back, Release);
        for whole in [false, true] {
            {
                let mut inner = held(&rec.inner);
                inner.scheduled = true;
                inner.chunks.push(if whole { vec![CLOSE] } else { vec![] });
                inner.advance(&rec.handed);
            }
            std::thread::scope(|scope| {
                let (tx, rx) = std::sync::mpsc::channel();
                let r = &rec;
                let waiter = scope.spawn(move || {
                    let mut inner = held(&r.inner);
                    tx.send(()).unwrap();
                    while if whole { !r.done() } else { r.translated.load(Acquire) == 0 } {
                        assert!(r.wait_for_change(inner, whole, std::time::Duration::from_secs(5)));
                        inner = held(&r.inner);
                    }
                });
                rx.recv().unwrap();
                // The worker cannot acquire the lock until registration.
                assert!(rec.run(false).is_none());
                waiter.join().unwrap();
            });
            assert_eq!(rec.done(), whole);
            assert_eq!(rec.waiters.load(Acquire), 0);
            assert_eq!(held(&rec.inner).progress_waiters, 0);
        }
        let back = std::mem::take(&mut held(&rec.inner).back);
        rec.back_ptr.store(0, Release);
        // SAFETY: the scoped workers have joined. Reclaim the test fixture
        // here so the CPU-only list never enters the device recycling pool.
        unsafe { drop(Box::from_raw(back as *mut List)) };
    }

    #[test]
    fn early_priority_is_stable_and_normal_work_stays_fifo() {
        let [a, b, c, d] = [job(false), job(true), job(false), job(true)];
        let mut queue = VecDeque::from([a.clone(), b.clone(), c.clone(), d.clone()]);
        let mut fifo = queue.clone();
        for expected in [&b, &d, &a, &c] {
            assert!(Arc::ptr_eq(&take_ready(&mut queue, true, false).unwrap(), expected));
        }
        assert!(queue.is_empty());
        for expected in [&a, &b, &c, &d] {
            assert!(Arc::ptr_eq(&take_ready(&mut fifo, false, true).unwrap(), expected));
        }
    }

    #[test]
    fn take_required_largest_first_picks_heaviest_and_breaks_ties_fifo() {
        let [bg, small, tie_a, huge, tie_b] = [job(false), job(true), job(true), job(true), job(true)];
        bg.handed_words.store(9999, Release);
        small.handed_words.store(100, Release);
        tie_a.handed_words.store(500, Release);
        huge.handed_words.store(2000, Release);
        tie_b.handed_words.store(500, Release);
        let mut queue = VecDeque::from([bg.clone(), small.clone(), tie_a.clone(), huge.clone(), tie_b.clone()]);
        for expected in [&huge, &tie_a, &tie_b, &small, &bg] {
            assert!(Arc::ptr_eq(&take_ready(&mut queue, true, true).unwrap(), expected));
        }
        assert!(queue.is_empty());
    }

    #[test]
    fn handoff_only_exchanges_a_background_job_for_a_required_one() {
        let active = job(false);
        let other = job(false);
        let small_urgent = job(true);
        let big_urgent = job(true);
        small_urgent.handed_words.store(120, Release);
        big_urgent.handed_words.store(900, Release);
        let mut queue = VecDeque::from([other.clone()]);
        let mut inner = held(&active.inner);
        inner.scheduled = true;
        inner.chunks.extend([vec![0], vec![11], vec![22]]);
        let first = inner.next_chunk().unwrap();
        inner.finish_chunk(first);
        assert!(inner.has_pending());
        assert!(handoff(&mut queue, &active, true).is_none());
        queue.push_back(small_urgent.clone());
        queue.push_back(big_urgent.clone());
        active.waiters.store(1, Release);
        assert!(handoff(&mut queue, &active, true).is_none());
        active.waiters.store(0, Release);
        active.required.store(true, Release);
        assert!(handoff(&mut queue, &active, true).is_none());
        active.required.store(false, Release);
        assert!(Arc::ptr_eq(&handoff(&mut queue, &active, true).unwrap(), &big_urgent));
        assert_eq!(queue.len(), 3);
        assert!(Arc::ptr_eq(&queue[0], &other));
        assert!(Arc::ptr_eq(&queue[1], &small_urgent));
        assert!(Arc::ptr_eq(&queue[2], &active));
        assert!(inner.scheduled);
        drop(inner);
        let resumed = queue.pop_back().unwrap();
        let mut inner = held(&resumed.inner);
        for value in [11, 22] {
            let next = inner.next_chunk().unwrap();
            assert_eq!(next, [value]);
            inner.finish_chunk(next);
        }
        assert!(!inner.has_pending());
        assert_eq!(inner.take_finished(), [vec![0], vec![11], vec![22]]);
    }

    #[test]
    fn outgoing_owner_does_not_clear_a_successor_after_handoff() {
        let first = WorkerSlot::new();
        let next = WorkerSlot::new();
        let token = pack_owner(0, first.begin_recording());
        let owner = AtomicU64::new(token);
        let outgoing = OwnerGuard {
            owner: &owner,
            worker: &first,
            token,
        };

        let successor = pack_owner(1, next.begin_recording());
        owner.store(successor, Release);
        let incoming = OwnerGuard {
            owner: &owner,
            worker: &next,
            token: successor,
        };
        drop(outgoing);
        assert_eq!(owner.load(Acquire), successor);
        assert_eq!(first.epoch.load(Acquire), 2);
        assert_eq!(next.epoch.load(Acquire), 1);
        drop(incoming);
        assert_eq!(owner.load(Acquire), 0);
        assert_eq!(next.epoch.load(Acquire), 2);
    }

    #[test]
    fn tail_boost_defaults_on_only_in_demand_mode() {
        for mode in [PriorityMode::Normal, PriorityMode::NormalUnthrottled, PriorityMode::AboveNormal, PriorityMode::Demand] {
            for value in ["0", "off", "false", "no", " NO "] {
                assert!(!TailBoost::requested(Some(value), mode));
            }
            for value in [None, Some(""), Some("1"), Some(" on "), Some("True"), Some("invalid")] {
                assert_eq!(TailBoost::requested(value, mode), mode == PriorityMode::Demand);
            }
        }
        let value = std::env::var("LARP_THIN_TAIL_BOOST").ok();
        assert_eq!(tail_boost().is_some(), TailBoost::requested(value.as_deref(), priority_mode()));
    }

    fn tail_candidate(slots: &[WorkerSlot], index: usize) -> (Recording, u64) {
        let worker = &slots[index];
        held(&worker.ctrl).handle = 10 + index;
        let epoch = worker.begin_recording();
        assert!(worker.boost_if_epoch_with(epoch, false, |_, _, _| true));
        let rec = Recording::new(0);
        let token = pack_owner(index, epoch);
        rec.required.store(true, Release);
        rec.owner.store(token, Release);
        (rec, token)
    }

    #[test]
    fn a_timeout_needs_the_same_live_donated_worker_and_an_unfinished_gap() {
        let tail = TailBoost::default();
        let slots = [WorkerSlot::new()];
        let worker = &slots[0];
        let (rec, token) = tail_candidate(&slots, 0);
        let reject = |t| tail.timed_out(&rec, t, true, &slots, |_, _| unreachable!());
        reject(0);
        reject(pack_owner(0, 2));
        reject(pack_owner(1, 1));
        rec.required.store(false, Release);
        reject(token);
        rec.required.store(true, Release);
        rec.owner.store(0, Release);
        reject(token);
        rec.owner.store(token, Release);
        rec.done.store(true, Release);
        reject(token);
        rec.done.store(false, Release);
        rec.cut.store(true, Release);
        reject(token);
        rec.cut.store(false, Release);
        held(&worker.ctrl).handle = 0;
        reject(token);
        held(&worker.ctrl).handle = 10;
        {
            let _busy = held(&worker.ctrl);
            reject(token);
        }
        tail.timed_out(&rec, token, false, &slots, |_, _| false);
        assert_eq!(tail.owner.load(Acquire), 0);
        assert_eq!(tail.grants.load(Relaxed), 0);
        worker.end_recording();
        let next = worker.begin_recording();
        reject(token); // the old recording still names it
        assert_eq!(tail.owner.load(Acquire), 0);
        assert!(worker.ensure_normal_with(|_, _, _| true));
        let new_token = pack_owner(0, next);
        rec.owner.store(new_token, Release);
        reject(new_token); // no existing donation to upgrade
        worker.end_recording();
    }

    #[test]
    fn a_table_rewrite_blocks_new_upgrades_and_matches_an_existing_one() {
        let tail = TailBoost::default();
        let slots = [WorkerSlot::new()];
        let (rec, token) = tail_candidate(&slots, 0);
        let reject = || tail.timed_out(&rec, token, false, &slots, |_, _| unreachable!());
        let writer = tail.writer();
        assert!(!tail.writer_needs_highest());
        assert!(!reject());
        assert_eq!(tail.owner.load(Acquire), 0);
        drop(writer);
        assert!(tail.timed_out(&rec, token, false, &slots, |_, up| up));
        assert_eq!(tail.grants.load(Relaxed), 1);
        let writer = tail.writer();
        assert!(tail.writer_needs_highest());
        slots[0].end_recording();
        tail.finish(&slots[0], token, |_, up| !up, || unreachable!());
        assert!(!tail.writer_needs_highest());
        let next = pack_owner(0, slots[0].begin_recording());
        rec.owner.store(next, Release);
        tail.timed_out(&rec, next, false, &slots, |_, _| unreachable!());
        drop(writer);
        assert_eq!(tail.writers.load(Acquire), 0);
        assert_eq!(tail.owner.load(Acquire), 0);
        slots[0].end_recording();
    }

    #[test]
    fn tail_boost_is_exclusive_and_does_not_follow_a_successor_or_undo_a_budget_demotion() {
        let tail = TailBoost::default();
        let slots = [WorkerSlot::new(), WorkerSlot::new()];
        let candidates = [tail_candidate(&slots, 0), tail_candidate(&slots, 1)];
        let gate = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            let (gate, tail, workers) = (&gate, &tail, &slots[..]);
            for (rec, token) in &candidates {
                scope.spawn(move || {
                    gate.wait();
                    tail.timed_out(rec, *token, false, workers, |handle, raise| {
                        assert!(raise);
                        assert_eq!(handle, 10 + unpack_owner(*token).unwrap().0);
                        true
                    });
                });
            }
        });
        let winner = tail.owner.load(Acquire);
        let (index, _) = unpack_owner(winner).unwrap();
        let other = 1 - index;
        assert_eq!(tail.grants.load(Relaxed), 1);
        tail.timed_out(&candidates[index].0, winner, false, &slots, |_, _| unreachable!());
        slots[index].end_recording();
        let mut attempts = Vec::new();
        tail.finish(&slots[index], winner, |handle, raise| {
            assert!(!raise);
            attempts.push(handle);
            handle == 0
        }, || unreachable!());
        assert_eq!(attempts, [10 + index, 0]);
        assert!(slots[index].is_boosted(), "retain the ordinary +1 donation");
        assert_eq!(tail.owner.load(Acquire), 0);
        let (rec, token) = &candidates[other];
        tail.timed_out(rec, *token, false, &slots, |_, raise| raise);
        assert_eq!(tail.owner.load(Acquire), *token);
        tail.finish(&slots[index], winner, |_, _| unreachable!(), || unreachable!());
        assert!(slots[other].ensure_normal_with(|_, _, above| !above));
        slots[other].end_recording();
        tail.finish(&slots[other], *token, |_, _| unreachable!(), || unreachable!());
        assert_eq!(tail.owner.load(Acquire), 0);
        assert!(!slots[other].is_boosted());
    }

    #[test]
    fn inline_compile_drops_tail_priority_and_blocks_upgrades_until_exit() {
        let tail = TailBoost::default();
        let slots = [WorkerSlot::new()];
        let worker = &slots[0];
        let (rec, token) = tail_candidate(&slots, 0);
        let raise = || tail.timed_out(&rec, token, false, &slots, |_, up| up);
        {
            let _guard = worker.inline_compile_with(|_, _| unreachable!(), || unreachable!()).unwrap();
            assert!(!raise());
        }
        assert!(raise());
        {
            let _guard = worker.inline_compile_with(|handle, up| {
                assert_eq!((handle, up), (10, false));
                true
            }, || unreachable!()).unwrap();
            assert!(worker.is_boosted());
            assert!(!tail.writer_needs_highest());
            assert!(worker.inline_compile_with(|_, _| unreachable!(), || unreachable!()).is_none());
            assert!(!raise());
        }
        assert!(raise());
        worker.end_recording();
        tail.finish(worker, token, |_, up| !up, || unreachable!());
        assert!(!tail.writer_needs_highest());
    }

    #[test]
    fn budget_demotion_releases_tail_permit_before_recording_ends() {
        let tail = TailBoost::default();
        let slots = [WorkerSlot::new(), WorkerSlot::new()];
        let (rec, token) = tail_candidate(&slots, 0);
        let (next, other) = tail_candidate(&slots, 1);
        let count = AtomicUsize::new(2);
        assert!(tail.timed_out(&rec, token, false, &slots, |_, up| up));
        slots[0].demote_excess(&count, 1, |_, _, _| false);
        assert!(tail.writer_needs_highest());
        assert_eq!(count.load(Acquire), 2);
        slots[0].demote_excess(&count, 1, |_, _, above| !above);
        assert!(!tail.writer_needs_highest());
        assert_eq!(count.load(Acquire), 1);
        assert!(!slots[0].is_boosted());
        assert!(tail.timed_out(&next, other, false, &slots, |_, up| up));
        slots[0].end_recording();
        tail.finish(&slots[0], token, |_, _| unreachable!(), || unreachable!());
        assert_eq!(tail.owner.load(Acquire), other);
        slots[1].end_recording();
        tail.finish(&slots[1], other, |_, up| !up, || unreachable!());
    }

    #[test]
    fn finishing_waits_out_an_in_progress_tail_raise_and_reports_failed_restores() {
        use std::sync::mpsc;
        use std::time::Duration;
        for (succeeds, restored) in [(true, true), (true, false), (false, false)] {
            let tail = TailBoost::default();
            let slots = [WorkerSlot::new()];
            let (rec, token) = tail_candidate(&slots, 0);
            let (entered, started) = mpsc::channel();
            let (resume, paused) = mpsc::channel();
            let limit = Duration::from_secs(5);
            std::thread::scope(|scope| {
                let raise = move |handle, up| {
                    assert_eq!((handle, up), (10, true));
                    entered.send(()).unwrap();
                    paused.recv_timeout(limit).unwrap();
                    succeeds
                };
                let request = scope.spawn(|| tail.timed_out(&rec, token, false, &slots, raise));
                started.recv_timeout(limit).unwrap();
                let writer = tail.writer();
                assert!(tail.writer_needs_highest(), "a raise in the OS already counts");
                slots[0].end_recording();
                let finish = scope.spawn(|| {
                    tail.finish(&slots[0], token, |_, _| false, || {
                        assert!(succeeds);
                        slots[0].ensure_normal_with(|_, _, _| restored)
                    });
                });
                resume.send(()).unwrap();
                assert_eq!(request.join().unwrap(), succeeds);
                finish.join().unwrap();
                drop(writer);
            });
            assert_eq!(tail.owner.load(Acquire), if succeeds && !restored { token } else { 0 });
            assert_eq!(tail.grants.load(Relaxed), u64::from(succeeds));
            assert_eq!(slots[0].is_boosted(), !restored);
            if succeeds && !restored {
                // A later work cycle has a different epoch, but this slot
                // still owns the failed restore.
                slots[0].begin_recording();
                assert!(slots[0].ensure_normal_with(|_, _, above| !above));
                assert!(!tail.writer_needs_highest());
                slots[0].end_recording();
            }
        }
    }

    #[test]
    fn worker_priority_inheritance_boosts_matching_epoch_and_restores_cleanly() {
        use std::sync::atomic::AtomicI32;

        let slot = WorkerSlot::new();
        held(&slot.ctrl).handle = 0x1234;
        let level = AtomicI32::new(0);
        let calls = AtomicU64::new(0);
        let mock_set = |handle: usize, is_self: bool, above: bool| {
            if handle == 0 && !is_self {
                return false;
            }
            calls.fetch_add(1, Relaxed);
            level.store(i32::from(above), Relaxed);
            true
        };

        // Even epoch (idle): external boost is rejected.
        assert!(!slot.boost_if_epoch_with(0, false, mock_set));
        assert!(!slot.is_boosted());
        assert_eq!(calls.load(Relaxed), 0);

        // Begin recording (epoch 1, odd): external boost succeeds once and is idempotent.
        let ep1 = slot.begin_recording();
        assert_eq!(ep1, 1);
        let packed = pack_owner(3, ep1);
        assert_eq!(unpack_owner(packed), Some((3, 1)));
        assert_eq!(unpack_owner(0), None);
        assert!(slot.boost_if_epoch_with(ep1, false, mock_set));
        assert!(slot.is_boosted());
        assert_eq!(level.load(Relaxed), 1);
        assert_eq!(calls.load(Relaxed), 1);
        // Redundant boost does not repeat the OS call.
        assert!(!slot.boost_if_epoch_with(ep1, true, mock_set));
        assert_eq!(calls.load(Relaxed), 1);

        // End recording (epoch 2, even): restore drops priority back to NORMAL.
        slot.end_recording();
        assert!(slot.ensure_normal_with(mock_set));
        assert!(!slot.is_boosted());
        assert_eq!(level.load(Relaxed), 0);
        assert_eq!(calls.load(Relaxed), 2);
        // Second restore is a lock-free no-op.
        assert!(!slot.ensure_normal_with(mock_set));
        assert_eq!(calls.load(Relaxed), 2);

        // Start a second recording (epoch 3): stale epoch 1 boost is ignored.
        let ep3 = slot.begin_recording();
        assert_eq!(ep3, 3);
        assert!(!slot.boost_if_epoch_with(ep1, false, mock_set));
        assert!(!slot.is_boosted());
        assert_eq!(calls.load(Relaxed), 2);

        // Missing handle rejects non-self external boost, but still allows self boost.
        held(&slot.ctrl).handle = 0;
        assert!(!slot.boost_if_epoch_with(ep3, false, mock_set));
        assert!(!slot.is_boosted());
        assert!(slot.boost_if_epoch_with(ep3, true, mock_set));
        assert!(slot.is_boosted());
        slot.end_recording();
        assert!(slot.ensure_normal_with(mock_set));
        assert_eq!(level.load(Relaxed), 0);
    }

    #[test]
    fn worker_priority_restore_falls_back_to_the_current_thread() {
        let slot = WorkerSlot::new();
        held(&slot.ctrl).handle = 0x1234;
        let ep = slot.begin_recording();
        assert!(slot.boost_if_epoch_with(ep, false, |_, _, _| true));
        slot.end_recording();

        let mut calls = Vec::new();
        assert!(slot.ensure_normal_with(|handle, is_self, above| {
            calls.push((handle, is_self, above));
            handle == 0 && is_self
        }));
        assert_eq!(calls, [(0x1234, true, false), (0, true, false)]);
        assert!(!slot.is_boosted());
        assert!(!held(&slot.ctrl).boosted);
    }

    #[test]
    fn worker_priority_restore_bounds_failed_attempts_and_can_recover() {
        for handle in [0, 0x1234] {
            let slot = WorkerSlot::new();
            held(&slot.ctrl).handle = handle;
            let ep = slot.begin_recording();
            assert!(slot.boost_if_epoch_with(ep, true, |_, _, _| true));
            slot.end_recording();

            let mut calls = 0;
            assert!(!slot.ensure_normal_with(|_, _, _| {
                calls += 1;
                assert!(calls <= 2);
                false
            }));
            assert_eq!(calls, if handle == 0 { 1 } else { 2 });
            assert!(slot.is_boosted());
            assert!(held(&slot.ctrl).boosted);
            assert!(slot.ensure_normal_with(|_, _, _| true));
            assert!(!slot.is_boosted());
        }
    }

    #[test]
    fn worker_priority_inheritance_never_stays_stuck_boosted_under_concurrent_finish() {
        use std::sync::atomic::AtomicI32;

        struct StopBooster<'a>(&'a AtomicBool);
        impl Drop for StopBooster<'_> {
            fn drop(&mut self) {
                self.0.store(true, Release);
            }
        }

        let slot = WorkerSlot::new();
        held(&slot.ctrl).handle = 0x5678;
        let level = AtomicI32::new(0);
        let mock_set = |_handle: usize, _is_self: bool, above: bool| {
            level.store(i32::from(above), Release);
            true
        };
        let owner = AtomicU64::new(0);
        let done = AtomicBool::new(false);

        std::thread::scope(|scope| {
            let booster = scope.spawn(|| {
                while !done.load(Acquire) {
                    if let Some((_, ep)) = unpack_owner(owner.load(Acquire)) {
                        slot.boost_if_epoch_with(ep, false, mock_set);
                    }
                    std::hint::spin_loop();
                }
            });
            // Drop before scope joins the booster, including on assertion panic.
            let stop = StopBooster(&done);
            for _ in 0..4_000 {
                let ep = slot.begin_recording();
                owner.store(pack_owner(0, ep), Release);
                std::hint::spin_loop();
                owner.store(0, Release);
                slot.end_recording();
                slot.ensure_normal_with(mock_set);
                // A stale booster can transiently publish true before rejecting
                // this epoch. Inspect only the state committed under ctrl.
                let ctrl = held(&slot.ctrl);
                assert!(!ctrl.boosted);
                assert!(!slot.is_boosted());
                assert_eq!(level.load(Acquire), 0);
            }
            drop(stop);
            booster.join().unwrap();
        });
        assert!(!slot.is_boosted());
        assert_eq!(level.load(Acquire), 0);
    }

    #[test]
    fn priority_hold_lowers_only_background_work_with_nothing_urgent_queued() {
        for hold in [false, true] {
            for urgent in [false, true] {
                // Wanted or waited for: never, and the queue is not looked at.
                assert!(!demotion_due(true, false, hold, || unreachable!()));
                assert!(!demotion_due(false, true, hold, || unreachable!()));
                assert_eq!(demotion_due(false, false, hold, || urgent), !(hold && urgent));
            }
        }
        // As before the switch: one answer, without taking READY.
        assert!(demotion_due(false, false, false, || unreachable!()));
    }

    #[test]
    fn priority_hold_sleeps_and_wakes_raised_without_an_os_call_or_a_held_place() {
        let slot = WorkerSlot::new();
        let count = AtomicUsize::new(0);
        assert!(!slot.sleeps_raised(&count), "a worker at normal priority has no place to give up");
        assert_eq!(count.load(Relaxed), 0);

        let ep = slot.begin_recording();
        assert!(slot.boost_if_epoch_with(ep, true, |_, _, _| reserve_boost(&count, 1, || true)));
        slot.end_recording();
        assert_eq!(count.load(Relaxed), 1);
        assert!(slot.sleeps_raised(&count));
        // Asleep it is still raised, and the one place is another's to take.
        assert!(slot.is_boosted());
        assert!(reserve_boost(&count, 1, || true));

        // Woken with the limit met: counted over it, until a chunk boundary
        // lowers exactly one.
        slot.woken(&count);
        assert_eq!(count.load(Relaxed), 2);
        let mut lowered = 0;
        for _ in 0..2 {
            slot.demote_excess(&count, 1, |_, _, above| {
                assert!(!above);
                lowered += 1;
                true
            });
        }
        assert_eq!((lowered, count.load(Relaxed), slot.is_boosted()), (1, 1, false));
        assert!(!slot.sleeps_raised(&count));
    }

    #[test]
    fn priority_hold_waits_for_a_raise_under_way_before_sleeping() {
        let slot = WorkerSlot::new();
        let count = AtomicUsize::new(0);
        let ep = slot.begin_recording();
        let (inside, entered) = std::sync::mpsc::channel();
        let (go, proceed) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let (slot, count) = (&slot, &count);
            scope.spawn(move || {
                assert!(slot.boost_if_epoch_with(ep, false, |_, _, _| {
                    inside.send(()).unwrap();
                    proceed.recv().unwrap();
                    reserve_boost(count, 1, || true)
                }));
            });
            entered.recv().unwrap();
            // The raise passed its epoch check; the worker finishes now.
            slot.end_recording();
            let sleeper = scope.spawn(move || slot.sleeps_raised(count));
            go.send(()).unwrap();
            assert!(sleeper.join().unwrap(), "the late raise is seen");
        });
        assert_eq!(count.load(Relaxed), 0);
        assert!(slot.is_boosted());
        // No raise can land on a sleeping worker.
        assert!(!slot.boost_if_epoch_with(ep, false, |_, _, _| unreachable!()));
    }

    #[test]
    fn spin_is_off_unless_asked_for_and_bounded() {
        for asked in [None, Some(""), Some("0"), Some("off"), Some("-5")] {
            assert_eq!(spin_us_from(asked), 0);
        }
        assert_eq!(spin_us_from(Some(" 50 ")), 50);
        assert_eq!(spin_us_from(Some("100000")), 200);
        assert_eq!(Spin::new(0).next(0), 0);
    }

    #[test]
    fn spin_grows_on_success_and_an_idle_thread_almost_never_spins() {
        let mut spin = Spin::new(64);
        assert_eq!(spin.next(64), 64);
        spin.ended(false, 64);
        assert_eq!(spin.next(64), 32);
        spin.ended(true, 64);
        assert_eq!(spin.next(64), 64);
        spin.ended(true, 64);
        assert_eq!(spin.next(64), 64, "never past the limit");
        // Nothing ever comes: what it burns over many sleeps stays small.
        let mut burnt = 0;
        for _ in 0..1600 {
            let us = spin.next(64);
            if us != 0 {
                burnt += us;
                spin.ended(false, 64);
            }
        }
        assert!(burnt <= 64 + 32 + 16 + 8 + 100 * Spin::LEAST, "{burnt} us");
        // One success after a rest and it grows again.
        assert!((0..100).any(|_| spin.next(64) != 0));
        spin.ended(true, 64);
        assert_eq!(spin.next(64), 2 * Spin::LEAST);
    }

    /// With `LARP_THIN_PRIORITY_HOLD=0` a worker is lowered before it spins,
    /// but the OS may refuse.
    #[test]
    fn spin_never_runs_at_a_priority_the_os_would_not_lower() {
        let slot = WorkerSlot::new();
        assert!(may_spin(&slot, 0));
        assert!(!may_spin(&slot, SPINNERS_MOST));
        let ep = slot.begin_recording();
        assert!(slot.boost_if_epoch_with(ep, true, |_, _, _| true));
        slot.end_recording();
        assert!(!slot.ensure_normal_with(|_, _, _| false));
        assert!(!may_spin(&slot, 0), "still raised");
        assert!(slot.ensure_normal_with(|_, _, _| true));
        assert!(may_spin(&slot, 0));
    }

    #[test]
    fn spin_ends_when_the_step_comes_or_its_time_is_up() {
        let calls = std::cell::Cell::new(0);
        assert!(spin_until(1_000_000, || {
            calls.set(calls.get() + 1);
            calls.get() == 40
        }));
        assert_eq!(calls.get(), 40);
        assert!(!spin_until(20, || false));
    }

    #[test]
    fn spin_takes_the_wake_only_while_a_spinner_is_there_for_every_entry() {
        let mut ready = ReadyQueue::new();
        ready.queue.push_back(job(false));
        assert!(!ready.given(), "nobody sleeps");
        ready.idle = 2;
        assert!(ready.given(), "no spinner: wake a sleeper");
        ready.spinning = 1;
        let before = GIVEN.load(Acquire);
        assert!(!ready.given(), "the spinner takes the one entry");
        assert_ne!(GIVEN.load(Acquire), before, "and is told");
        ready.queue.push_back(job(false));
        assert!(ready.given(), "a second entry needs a sleeper");
    }

    /// The race a skipped wake must survive: a spin's time runs out as an
    /// entry is queued. The workers really sleep here, and only a wake that
    /// [`ReadyQueue::given`] asks for ends it: a stranded entry times out.
    #[test]
    fn spin_that_times_out_never_strands_an_entry() {
        const ENTRIES: usize = 3_000;
        let queue = Mutex::new(ReadyQueue::new());
        let work = Condvar::new();
        let stop = AtomicBool::new(false);
        let (taken, took) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            for _ in 0..3 {
                let (queue, work, stop, taken) = (&queue, &work, &stop, taken.clone());
                scope.spawn(move || {
                    let mut expecting = false;
                    let mut ready = held(queue);
                    loop {
                        if ready.queue.pop_front().is_some() {
                            taken.send(()).unwrap();
                            expecting = true;
                            continue;
                        }
                        if stop.load(Acquire) {
                            return;
                        }
                        if std::mem::take(&mut expecting) && ready.spinning < SPINNERS_MOST {
                            ready.spinning += 1;
                            let seen = GIVEN.load(Acquire);
                            drop(ready);
                            spin_until(2, || GIVEN.load(Acquire) != seen);
                            ready = held(queue);
                            ready.spinning -= 1;
                            continue;
                        }
                        ready.idle += 1;
                        ready = work.wait(ready).unwrap();
                        ready.idle -= 1;
                    }
                });
            }
            let mut stranded = 0;
            for i in 0..ENTRIES {
                let wake = {
                    let mut ready = held(&queue);
                    ready.queue.push_back(job(false));
                    ready.given()
                };
                if wake {
                    work.notify_one();
                }
                // One at a time, so that nobody but the waker's choice helps;
                // a varying pause walks the push across the spin's end.
                if took.recv_timeout(std::time::Duration::from_secs(5)).is_err() {
                    stranded += 1;
                    break;
                }
                spin_until((i % 5) as u32, || false);
            }
            stop.store(true, Release);
            drop(held(&queue));
            work.notify_all();
            assert_eq!(stranded, 0);
        });
        let ready = held(&queue);
        assert_eq!((ready.spinning, ready.idle), (0, 0));
    }

    #[test]
    fn closed_front_releases_its_chunk_buffer_instead_of_hoarding_it() {
        let mut front = Front::default();
        front.begin(0, std::ptr::null());
        front.put([Plain::DRAW as u64, 3, 1, 0, 0]);
        assert!(front.words.capacity() >= chunk());
        let recording = front.recording.clone().unwrap();
        held(&recording.inner).scheduled = true;
        front.close();
        assert!(front.words.is_empty());
        assert_eq!(front.words.capacity(), 0);
        assert!(recording.remaining_work() > 0);
    }
}

/// The cap on speculative translation (`LARP_THIN_BACKGROUND_MAX`, [`Reserve`]).
#[cfg(test)]
mod reserve_tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    /// No sleep of a pool here ends by itself: an entry left behind with
    /// workers asleep shows as this running out.
    const LONG: Duration = Duration::from_secs(30);
    /// Long enough for what must not happen to have happened.
    const SHORT: Duration = Duration::from_millis(120);

    fn leaked(n: usize) -> &'static AtomicUsize {
        Box::leak(Box::new(AtomicUsize::new(n)))
    }

    fn reserve(max: usize, active: usize, live: usize) -> Reserve {
        Reserve { max, phase: None, adaptive: None, active: leaked(active), live: leaked(live) }
    }

    /// Room for `now` more, in no burst.
    fn room(now: usize) -> Room {
        Room { now, burst: false }
    }

    /// A recording of `chunks` chunks as the queue holds it; each chunk is
    /// its number. (Too large for the streams kept to use again, which other
    /// tests take theirs from.)
    fn job(chunks: u64) -> Arc<Recording> {
        let recording = Arc::new(Recording::new(0));
        let mut inner = held(&recording.inner);
        inner.chunks.extend((0..chunks).map(|i| {
            let mut words = Vec::with_capacity(16 * CHUNK + 1);
            words.push(i);
            words
        }));
        inner.scheduled = true;
        drop(inner);
        recording
    }

    fn id(recording: &Arc<Recording>) -> usize {
        Arc::as_ptr(recording) as usize
    }

    fn ids(queue: &VecDeque<Arc<Recording>>) -> Vec<usize> {
        queue.iter().map(id).collect()
    }

    #[test]
    fn the_cap_is_off_unless_a_count_is_asked_for_and_needs_the_early_priority() {
        let never = [
            None, Some(""), Some("0"), Some(" 0 "), Some("off"), Some("on"), Some("true"), Some("-1"), Some("4.5"),
            Some("four"), Some("4 6"), Some("99999999999999999999999999"),
        ];
        for asked in never {
            assert_eq!(background_max_from(asked, true), 0, "{asked:?}");
            assert_eq!(background_max_from(asked, false), 0, "{asked:?}");
        }
        for (asked, max) in [("1", 1), ("4", 4), (" 6 ", 6), ("64", 64)] {
            assert_eq!(background_max_from(Some(asked), true), max);
            assert_eq!(background_max_from(Some(asked), false), 0, "no recording is marked for its submission");
        }
        let asked = std::env::var("LARP_THIN_BACKGROUND_MAX").ok();
        assert_eq!(background_max(), background_max_from(asked.as_deref(), early_priority()));
        let ours = Reserve::ours();
        let adaptive = early_priority() && opt_in_flag(std::env::var("LARP_THIN_ADAPTIVE_SHED").ok().as_deref());
        assert_eq!(ours.adaptive.is_some(), adaptive);
        assert_eq!((ours.max, ours.on()), (background_max(), background_max() != 0 || adaptive));
        assert!(std::ptr::eq(ours.active, &ACTIVE_WORKERS) && std::ptr::eq(ours.live, &LIVE_WORKERS));
    }

    #[test]
    fn speculative_work_has_the_least_of_the_live_pool_the_pressure_limit_and_the_cap() {
        use Pressure::*;
        for live in [0, 1, 4, 6] {
            for max in [1, 4, 6, 8] {
                for (n, pressure) in [(6, Calm), (6, BoostOnly), (6, Active), (6, Critical), (2, Active), (1, Calm)] {
                    let pressure_limit = background_limit(n, pressure);
                    let cap = reserve(max, 0, live);
                    assert!(cap.on());
                    assert_eq!(cap.limit(pressure_limit, 0), live.min(pressure_limit).min(max));
                    for active in 0..=live + 1 {
                        cap.active.store(active, Release);
                        let now = live.min(pressure_limit).min(max).saturating_sub(active);
                        // A burst is one whether or not it is what leaves no room.
                        let burst = matches!(pressure, Active | Critical) && n > 1;
                        assert_eq!(cap.room(n, pressure), Room { now, burst });
                        assert_eq!(cap.room(n, pressure).takes(), now != 0 || burst);
                    }
                    // Off: the pressure limit alone, as before, whoever lives.
                    let off = Reserve { max: 0, ..cap };
                    assert!(!off.on());
                    assert_eq!(off.limit(pressure_limit, 0), pressure_limit);
                }
            }
        }
        // A burst's limit of three of six and a cap of four or of two.
        assert_eq!(reserve(4, 0, 6).limit(background_limit(6, Active), 0), 3);
        assert_eq!(reserve(2, 0, 6).limit(background_limit(6, Active), 0), 2);
        assert_eq!(reserve(4, 0, 6).limit(background_limit(6, Calm), 0), 4);
    }

    #[test]
    fn adaptive_budget_uses_live_workers_and_survives_phase_and_submission_changes() {
        let shed: &'static AdaptiveShed = Box::leak(Box::new(AdaptiveShed::default()));
        let bus = StreamPressure::default();
        let phase = Box::leak(Box::new(Phase { recording: AtomicUsize::new(1), submitting: leaked(0) }));
        let cap = Reserve { adaptive: Some(shed), ..reserve(0, 0, 6) };
        assert_eq!(cap.room(6, Pressure::Calm), room(6));
        assert!(!cap.constrained());
        bus.publish(16, 0, true);
        shed.sample(&bus, 0);
        shed.sample(&bus, 8);
        assert!(cap.constrained());
        assert_eq!(cap.room(6, Pressure::Calm), Room { now: 5, burst: true });
        shed.sample(&bus, 32);
        for n in [1, 2, 3, 6, 8, 12, MOST_THREADS] {
            for live in 0..=n {
                cap.live.store(live, Release);
                let available = if live == 0 { 0 } else { live.saturating_sub(2).max(1) };
                assert_eq!(cap.room(n, Pressure::Calm).now, available);
                assert_eq!(cap.room(n, Pressure::BoostOnly).now, available);
            }
        }
        cap.live.store(6, Release);
        let wave = Reserve { max: 2, phase: Some(phase), ..cap };
        assert_eq!(wave.room(6, Pressure::Calm).now, 2);
        phase.submitting.store(1, Release);
        assert_eq!(wave.room(6, Pressure::Calm).now, 4);
        assert_eq!(wave.room(6, Pressure::Critical).now, 3);
        cap.active.store(4, Release);
        for demanded in asked_for() {
            let mut ready = ReadyQueue::new();
            ready.queue.extend([job(1), demanded.clone()]);
            let take = |ready: &mut ReadyQueue| look(ready, wave, 6, true, true, || Pressure::Calm);
            assert!(Arc::ptr_eq(&take(&mut ready).taken.unwrap(), &demanded));
            let left = take(&mut ready);
            assert!(left.taken.is_none() && left.capped && left.timed);
        }
        let mut worker = ActiveWorker::admit_to(0, cap.active);
        let queue = Mutex::new(ReadyQueue::new());
        for demanded in asked_for() {
            assert!(!demanded.yields_excess(&mut worker, &queue, cap, 6, || true, || Pressure::Calm));
        }
        assert!(job(2).yields_excess(&mut worker, &queue, cap, 6, || true, || Pressure::Calm));
        assert_eq!(cap.active.load(Acquire), 4);
        assert_eq!(held(&queue).queue.len(), 1);
    }

    #[test]
    fn calm_adaptive_shed_preserves_default_wakes_and_submission_under_stream_pressure() {
        let shed = Box::leak(Box::new(AdaptiveShed::default()));
        let cap = Reserve { adaptive: Some(shed), ..reserve(0, 0, 6) };
        let mut ready = ReadyQueue { idle: 3, ..ReadyQueue::new() };
        ready.queue.extend((0..5).map(|_| job(1)));
        let pick = |ready: &mut ReadyQueue| look(ready, cap, 6, false, true, || Pressure::Calm);
        assert!(!pick(&mut ready).more);
        shed.recovered.store(true, Release);
        assert!(pick(&mut ready).more);
        shed.wake_recovered(|| {});
        assert!(!pick(&mut ready).more);

        cap.active.store(3, Release);
        assert!(look(&mut ready, cap, 6, false, true, || Pressure::Active).capped);
        let found = look(&mut ready, cap, 6, true, true, || Pressure::Active);
        assert!(found.taken.is_some() && !found.more);
        let mut worker = ActiveWorker::admit_to(0, cap.active);
        let queue = Mutex::new(ready);
        assert!(!job(2).yields_excess(&mut worker, &queue, cap, 6, || true, || Pressure::Active));
        assert!(job(2).yields_excess(&mut worker, &queue, cap, 6, || false, || Pressure::Active));
    }

    #[test]
    fn recovering_under_ready_cancels_an_obsolete_pressure_yield() {
        let shed: &'static AdaptiveShed = Box::leak(Box::new(AdaptiveShed::default()));
        let bus = StreamPressure::default();
        let queue = Mutex::new(ReadyQueue::new());
        let cap = Reserve { adaptive: Some(shed), ..reserve(0, 5, 6) };
        let mut worker = ActiveWorker::admit_to(0, cap.active);
        bus.publish(4, 0, false);
        shed.sample(&bus, 0);
        shed.sample(&bus, 8);
        bus.publish(0, 0, false);
        shed.sample(&bus, 9);
        let pressure = || {
            if queue.try_lock().is_err() {
                shed.sample(&bus, 59);
            }
            Pressure::Calm
        };
        assert!(!job(2).yields_excess(&mut worker, &queue, cap, 6, || true, pressure));
        assert!(worker.counted && held(&queue).queue.is_empty());
        assert_eq!(cap.active.load(Acquire), 6);
        assert!(!cap.constrained());
    }

    #[test]
    fn phase_request_keeps_the_fixed_cap_until_the_recording_hook_is_installed() {
        // Isolate the cached settings and one-time hook registration from other tests.
        const CHILD: &str = "TEST_THIN_BACKGROUND_PHASE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap()])
                .env(CHILD, "1")
                .env("LARP_THIN_EARLY_PRIORITY", "1")
                .env("LARP_THIN_BACKGROUND_MAX", "2")
                .env("LARP_THIN_BACKGROUND_PHASE", "1")
                .status().unwrap();
            assert!(status.success());
            return;
        }
        let live = leaked(5);
        let limit = || Reserve { live, ..Reserve::ours() }.limit(6, 0);
        assert!(background_phase_requested());
        assert!(enter_recording_task().is_none());
        assert_eq!(limit(), 2);

        enable_background_phase();
        assert_eq!(limit(), 5);
        let recording = enter_recording_task().unwrap();
        assert_eq!(limit(), 2);
        drop(recording);
        assert_eq!(limit(), 5);
    }

    #[test]
    fn only_an_active_wave_without_a_submission_applies_the_phase_cap() {
        let phase = Box::leak(Box::new(Phase { recording: AtomicUsize::new(0), submitting: leaked(0) }));
        let fixed = reserve(2, 0, 5);
        let dynamic = Reserve { phase: Some(phase), ..fixed };
        for (recording, submitting, expected) in [(0, 0, 5), (2, 0, 2), (1, 1, 5), (0, 1, 5)] {
            phase.recording.store(recording, Release);
            phase.submitting.store(submitting, Release);
            assert_eq!(dynamic.room(6, Pressure::Calm).now, expected);
            assert_eq!(dynamic.room(6, Pressure::Active).now, expected.min(3));
            assert_eq!(fixed.room(6, Pressure::Calm).now, 2);
            assert_eq!(fixed.room(6, Pressure::Active).now, 2);
        }
    }

    #[test]
    fn a_worker_rechecks_the_phase_under_ready_before_yielding() {
        for submission in [false, true] {
            let phase = Box::leak(Box::new(Phase { recording: AtomicUsize::new(1), submitting: leaked(0) }));
            let cap = Reserve { phase: Some(phase), ..reserve(1, 1, 4) };
            let queue = Mutex::new(ReadyQueue::new());
            let mut worker = ActiveWorker::admit_to(0, cap.active);
            // Publish the transition between the initial decision and the
            // second limit read. Only the latter holds the queue.
            let pressure = || {
                if queue.try_lock().is_err() {
                    if submission {
                        phase.submitting.store(1, Release);
                    } else {
                        phase.recording.store(0, Release);
                    }
                }
                Pressure::Calm
            };
            assert!(!job(2).yields_excess(&mut worker, &queue, cap, 4, || unreachable!(), pressure));
            assert!(!phase.active());
            assert!(worker.counted && held(&queue).queue.is_empty());
        }
    }

    fn backlog(words: u64) -> Arc<Recording> {
        let r = job(1);
        r.handed_words.store(words, Relaxed);
        r
    }

    #[test]
    fn early_large_needs_both_the_word_threshold_and_double_the_front() {
        for cap in [reserve(0, 0, 4), reserve(2, 0, 4)] {
            for (front, words, early) in [(1, 1535, false), (768, 1536, true), (900, 1799, false), (900, 1800, true)] {
                let jobs = [backlog(front), backlog(words)];
                let mut ready = ReadyQueue { early_large: EarlyLarge::Scan, ..ReadyQueue::new() };
                ready.queue.extend(jobs.iter().cloned());
                let picked = look(&mut ready, cap, 4, false, true, || Pressure::Calm).taken.unwrap();
                assert!(Arc::ptr_eq(&picked, &jobs[usize::from(early)]), "{front} vs {words}");
            }
        }
    }

    #[test]
    fn early_large_scans_eight_breaks_ties_by_age_and_alternates_with_fifo() {
        for cap in [reserve(0, 0, 4), reserve(2, 0, 4)] {
            let mut ready = ReadyQueue { early_large: EarlyLarge::Scan, ..ReadyQueue::new() };
            let jobs = [100, 100, 9000, 2000, 2000, 100, 100, 1500, 8000].map(backlog);
            jobs[2].translated_words.store(8900, Relaxed);
            jobs[7].chain_words.store(1000, Relaxed);
            ready.queue.extend(jobs.iter().cloned());
            // The eighth wins over earlier entries. The ninth must wait
            // for the front, and the two ties each wait their turn.
            for i in [7, 0, 8, 1, 3, 2, 4, 5, 6] {
                let picked = look(&mut ready, cap, 4, false, true, || Pressure::Calm).taken.unwrap();
                assert!(Arc::ptr_eq(&picked, &jobs[i]), "expected job {i}");
            }
            assert!(ready.queue.is_empty());
        }
    }

    #[test]
    fn early_large_preserves_fifo_when_disabled_and_never_bypasses_demand() {
        for cap in [reserve(0, 0, 4), reserve(2, 0, 4)] {
            for (mode, by_size, submitting) in [
                (EarlyLarge::Off, true, false), (EarlyLarge::Scan, false, false), (EarlyLarge::Scan, true, true),
            ] {
                let jobs = [100, 2000, 8000].map(backlog);
                let mut ready = ReadyQueue { early_large: mode, ..ReadyQueue::new() };
                ready.queue.extend(jobs.iter().cloned());
                for expected in &jobs {
                    let picked = look(&mut ready, cap, 4, submitting, by_size, || Pressure::Calm).taken.unwrap();
                    assert!(Arc::ptr_eq(&picked, expected));
                }
            }
            for demanded in asked_for() {
                let mut ready = ReadyQueue { early_large: EarlyLarge::Scan, ..ReadyQueue::new() };
                let front = backlog(100);
                ready.queue.extend([front.clone(), backlog(8000), demanded.clone()]);
                let picked = look(&mut ready, cap, 4, false, true, || Pressure::Calm).taken.unwrap();
                assert!(Arc::ptr_eq(&picked, if cap.on() { &demanded } else { &front }));
            }
            let mut ready = ReadyQueue { early_large: EarlyLarge::Scan, ..ReadyQueue::new() };
            let [front, abandoned, urgent] = [100, 8000, 1].map(backlog);
            abandoned.abandoned.store(true, Release);
            urgent.required.store(true, Release);
            ready.queue.extend([front.clone(), abandoned, urgent.clone()]);
            let picked = look(&mut ready, cap, 4, true, true, || Pressure::Calm).taken.unwrap();
            assert!(Arc::ptr_eq(&picked, &urgent));
            let picked = look(&mut ready, cap, 4, false, true, || Pressure::Calm).taken.unwrap();
            assert!(Arc::ptr_eq(&picked, &front));
        }
    }

    /// Each of the three ways a recording is asked for.
    fn asked_for() -> [Arc<Recording>; 3] {
        let asked: [Arc<Recording>; 3] = std::array::from_fn(|_| job(1));
        asked[0].required.store(true, Release);
        asked[1].waiters.store(1, Release);
        asked[2].planned.store(true, Release);
        asked
    }

    #[test]
    fn a_recording_is_asked_for_by_a_submission_a_waiter_or_its_placing() {
        let recording = job(1);
        assert!(!recording.demanded());
        // Let go of, or one that parts a carrier: still nobody's.
        recording.abandoned.store(true, Release);
        recording.solo.store(true, Release);
        assert!(!recording.demanded());
        assert!(asked_for().iter().all(|r| r.demanded()));
        recording.waiters.store(2, Release);
        assert!(recording.demanded());
        recording.waiters.store(0, Release);
        assert!(!recording.demanded());
    }

    #[test]
    fn without_a_cap_a_worker_takes_and_sleeps_exactly_as_before() {
        use Pressure::*;
        let off = reserve(0, 0, 6);
        let speculative = job(1);
        let [required, waited, placed] = asked_for();
        let heavy = job(1);
        heavy.required.store(true, Release);
        heavy.handed_words.store(900, Release);
        let shapes: [Vec<&Arc<Recording>>; 5] = [
            vec![],
            vec![&speculative],
            vec![&speculative, &required, &heavy, &waited],
            vec![&waited, &placed, &speculative],
            vec![&placed, &heavy, &required],
        ];
        for shape in &shapes {
            for submitting in [false, true] {
                for pressure in [Calm, BoostOnly, Active, Critical] {
                    for active in 0..=6 {
                        for by_size in [false, true] {
                            off.active.store(active, Release);
                            let queue: VecDeque<_> = shape.iter().map(|&r| r.clone()).collect();
                            // As the worker's loop read before there was a cap.
                            let mut before = queue.clone();
                            let capped = !before.is_empty() && !submitting && active >= background_limit(6, pressure);
                            let taken = if capped { None } else { take_ready(&mut before, submitting, by_size) };
                            let mut ready = ReadyQueue { queue, idle: 3, ..ReadyQueue::new() };
                            let found = look(&mut ready, off, 6, submitting, by_size, || pressure);
                            assert_eq!(found.taken.as_ref().map(id), taken.as_ref().map(id));
                            assert_eq!((found.capped, found.timed, found.more), (capped, capped, false));
                            assert_eq!(ids(&ready.queue), ids(&before));
                        }
                    }
                }
            }
        }
        // The pressure is asked for no more often than before.
        let mut ready = ReadyQueue::new();
        assert!(look(&mut ready, off, 6, false, true, || unreachable!()).taken.is_none());
        ready.queue.push_back(speculative.clone());
        assert!(look(&mut ready, off, 6, true, true, || unreachable!()).taken.is_some());
    }

    #[test]
    fn under_a_cap_what_is_asked_for_is_taken_and_the_rest_waits_for_room() {
        use Pressure::*;
        // Six workers, four of them at work, a cap of four: no room.
        let cap = reserve(4, 4, 6);
        let [a, b] = [job(1), job(1)];
        let mut ready = ReadyQueue { queue: [a.clone(), b.clone()].into(), idle: 2, ..ReadyQueue::new() };
        for submitting in [false, true] {
            let found = look(&mut ready, cap, 6, submitting, true, || Calm);
            assert!(found.taken.is_none() && found.capped && !found.more);
            assert!(!found.timed, "the cap alone ends with an event: no time limit");
            let found = look(&mut ready, cap, 6, submitting, true, || Active);
            assert!(found.taken.is_none() && found.capped && found.timed, "a burst's end comes with none");
        }
        assert_eq!(ids(&ready.queue), [id(&a), id(&b)]);
        // An empty queue keeps nobody from anything, and the pressure is not asked.
        let found = look(&mut ReadyQueue::new(), cap, 6, false, true, || unreachable!());
        assert!(found.taken.is_none() && !found.capped && !found.timed && !found.more);

        // Each way of being asked for, with no submission waiting, behind the
        // speculative ones: taken past the cap.
        for asked in asked_for() {
            ready.queue.push_back(asked.clone());
            let found = look(&mut ready, cap, 6, false, true, || Calm);
            assert!(Arc::ptr_eq(&found.taken.unwrap(), &asked));
            assert!(!found.capped && !found.timed && !found.more);
            assert_eq!(ids(&ready.queue), [id(&a), id(&b)]);
        }

        // A waiting submission's first, the largest of them first; then the
        // oldest of the others asked for; the speculative ones stay.
        let [required, waited, placed] = asked_for();
        let heavy = job(1);
        heavy.required.store(true, Release);
        heavy.handed_words.store(900, Release);
        let order = |submitting: bool| {
            let mut ready = ReadyQueue {
                queue: [&a, &waited, &required, &b, &heavy, &placed].map(Arc::clone).into(),
                idle: 0,
                ..ReadyQueue::new()
            };
            let taken: Vec<_> = std::iter::from_fn(|| look(&mut ready, cap, 6, submitting, true, || Calm).taken)
                .map(|r| id(&r))
                .collect();
            assert_eq!(ids(&ready.queue), [id(&a), id(&b)]);
            taken
        };
        assert_eq!(order(true), [&heavy, &required, &waited, &placed].map(id));
        assert_eq!(order(false), [&waited, &required, &heavy, &placed].map(id));

        // Room for one: the oldest speculative one, and no other worker told.
        cap.active.store(3, Release);
        let mut ready = ReadyQueue { queue: [a.clone(), b.clone()].into(), idle: 2, ..ReadyQueue::new() };
        let found = look(&mut ready, cap, 6, false, true, || Calm);
        assert!(Arc::ptr_eq(&found.taken.unwrap(), &a) && !found.capped && !found.more);
        // (The caller counts itself from here on.)
        cap.active.store(4, Release);
        assert!(look(&mut ready, cap, 6, true, true, || Calm).taken.is_none());
        // A burst takes the room away, and gives it back.
        cap.active.store(3, Release);
        let found = look(&mut ready, cap, 6, false, true, || Active);
        assert!(found.taken.is_none() && found.capped && found.timed);
        assert!(look(&mut ready, cap, 6, false, true, || Calm).taken.is_some());
        // In a burst a sleeping worker is told of what is left, room or not:
        // it then sleeps with a time limit and sees the burst's end.
        cap.active.store(2, Release);
        let mut ready = ReadyQueue { queue: [a.clone(), b.clone()].into(), idle: 2, ..ReadyQueue::new() };
        let found = look(&mut ready, cap, 6, false, true, || Active);
        assert!(found.taken.is_some() && found.more);
        ready.idle = 0;
        assert!(!look(&mut ready, cap, 6, false, true, || Active).more, "nobody sleeps");

        // Room for more than this worker takes: a sleeping one is told.
        cap.active.store(1, Release);
        let mut ready = ReadyQueue { queue: [a.clone(), b.clone()].into(), idle: 2, ..ReadyQueue::new() };
        assert!(look(&mut ready, cap, 6, false, true, || Calm).more);
        cap.active.store(2, Release);
        assert!(!look(&mut ready, cap, 6, false, true, || Calm).more, "the last entry");
        let mut ready = ReadyQueue { queue: [a.clone(), b.clone()].into(), idle: 0, ..ReadyQueue::new() };
        assert!(!look(&mut ready, cap, 6, false, true, || Calm).more, "nobody sleeps");
        // More asked for than this worker takes: one is told whatever the room.
        cap.active.store(6, Release);
        let [required, waited, _] = asked_for();
        let mut ready = ReadyQueue { queue: [a.clone(), required, waited].into(), idle: 1, ..ReadyQueue::new() };
        assert!(look(&mut ready, cap, 6, false, true, || Calm).more);
        assert!(!look(&mut ready, cap, 6, false, true, || Calm).more, "only speculative work is left");
        assert_eq!(ids(&ready.queue), [id(&a)]);
    }

    #[test]
    fn a_sleeping_worker_is_woken_only_for_an_entry_one_may_take() {
        let mut ready = ReadyQueue::new();
        assert_eq!(ready.takers(|| unreachable!()), 0, "nothing queued");
        let speculative: [Arc<Recording>; 3] = std::array::from_fn(|_| job(1));
        ready.queue.extend(speculative.iter().cloned());
        assert_eq!(ready.takers(|| unreachable!()), 0, "nobody sleeps");
        ready.idle = 2;
        assert_eq!(ready.takers(|| room(0)), 0);
        assert_eq!(ready.takers(|| room(1)), 1);
        assert_eq!(ready.takers(|| room(5)), 2, "no more than sleep");
        // In a burst one more, for what is left: it is to see the burst's end.
        assert_eq!(ready.takers(|| Room { now: 0, burst: true }), 1);
        ready.idle = 6;
        assert_eq!(ready.takers(|| Room { now: 1, burst: true }), 2);
        assert_eq!(ready.takers(|| Room { now: 3, burst: true }), 3, "nothing is left");
        ready.idle = 2;
        let [required, waited, placed] = asked_for();
        ready.queue.push_back(required);
        assert_eq!(ready.takers(|| room(0)), 1);
        ready.queue.push_front(waited);
        assert_eq!(ready.takers(|| room(0)), 2);
        ready.idle = 6;
        ready.queue.push_back(placed);
        assert_eq!(ready.takers(|| room(0)), 3);
        assert_eq!(ready.takers(|| room(2)), 5);
        assert_eq!(ready.takers(|| room(9)), 6);
        assert_eq!(ready.takers(|| Room { now: 0, burst: true }), 4);
        ready.queue.retain(|r| r.demanded());
        assert_eq!(ready.takers(|| unreachable!()), 3, "the room is not asked for what is asked for");

        // One entry queued ([`give`]): told for one asked for, or while there is room.
        let cap = reserve(4, 4, 6);
        let queue = Mutex::new(ReadyQueue { queue: VecDeque::new(), idle: 2, ..ReadyQueue::new() });
        use Pressure::*;
        assert!(!give(&speculative[0], &queue, cap, || cap.room(6, Calm)), "no room");
        cap.active.store(3, Release);
        assert!(give(&speculative[1], &queue, cap, || cap.room(6, Calm)));
        assert_eq!(cap.room(6, Active), Room { now: 0, burst: true });
        assert!(give(&speculative[2], &queue, cap, || cap.room(6, Active)), "to see the burst's end");
        cap.active.store(6, Release);
        let [required, waited, placed] = asked_for();
        for asked in [&waited, &placed, &required] {
            assert!(give(asked, &queue, cap, || unreachable!()));
        }
        // (A waiting submission's goes first, as before.)
        assert_eq!(ids(&held(&queue).queue), [&required, &speculative[0], &speculative[1], &speculative[2], &waited, &placed].map(id));
        held(&queue).idle = 0;
        assert!(!give(&job(1), &queue, cap, || unreachable!()), "nobody sleeps");
        // A spinning worker is told as before, also of an entry the cap keeps.
        let mut ready = held(&queue);
        (ready.idle, ready.spinning) = (1, 1);
        let before = GIVEN.load(Acquire);
        assert!(ready.given_reserved(false, || room(0)) || GIVEN.load(Acquire) != before);
        assert!(!ready.given_reserved(false, || room(0)));
        assert!(ready.given_reserved(false, || room(1)));
        assert!(ready.given_reserved(false, || Room { now: 0, burst: true }));
        assert!(ready.given_reserved(true, || unreachable!()));
        drop(ready);
        // Off: as before, whatever the entry.
        let off = Reserve { max: 0, ..cap };
        assert!(give(&job(1), &queue, off, || unreachable!()));

        // Several queued by a submission ([`enqueue`]), and its own put first
        // ([`promote_pending`]): counted from the whole queue under a cap.
        let queue = Mutex::new(ReadyQueue { queue: VecDeque::new(), idle: 3, ..ReadyQueue::new() });
        assert_eq!(enqueue_under(Vec::new(), &queue, cap, || unreachable!()), 0);
        assert_eq!(enqueue_under(vec![job(1), job(1)], &queue, cap, || cap.room(6, Calm)), 0, "no room");
        assert_eq!(enqueue_under(vec![job(1), job(1)], &queue, off, || unreachable!()), 2, "as before");
        let [required, waited, placed] = asked_for();
        assert_eq!(enqueue_under(vec![placed], &queue, cap, || cap.room(6, Calm)), 1);
        assert_eq!(enqueue_under(vec![waited, job(1)], &queue, cap, || cap.room(6, Calm)), 2, "counted anew: both asked for");
        cap.active.store(3, Release);
        assert_eq!(enqueue_under(vec![required.clone()], &queue, cap, || cap.room(6, Calm)), 3, "and no more than sleep");
        cap.active.store(6, Release);
        let own = [job(1), job(1)];
        held(&queue).queue.extend(own.iter().cloned());
        for by_size in [false, true] {
            // Not marked (no early priority, which the cap needs): the cap keeps them.
            let mut pending = own.clone();
            held(&queue).queue.retain(|r| !r.demanded());
            let (first, wake) = promote_pending_under(&mut pending, &queue, by_size, true, cap, || cap.room(6, Calm));
            assert!(first.is_none());
            assert_eq!(wake, 0);
            assert_eq!(ids(&held(&queue).queue)[..2], own.each_ref().map(id));
            let (_, wake) = promote_pending_under(&mut pending, &queue, by_size, true, off, || unreachable!());
            assert_eq!(wake, 2, "as before");
        }
        own.iter().for_each(|r| r.required.store(true, Release));
        let mut pending = own.clone();
        let (first, wake) = promote_pending_under(&mut pending, &queue, true, true, cap, || cap.room(6, Calm));
        assert!(first.is_none());
        assert_eq!(wake, 2, "a submission's own, past the cap");
        let (first, wake) = promote_pending_under(&mut pending, &queue, true, false, cap, || cap.room(6, Calm));
        assert!(first.is_some());
        assert_eq!(wake, 1, "one is the submitting thread's");
    }

    #[test]
    fn a_worker_over_the_cap_gives_back_only_what_nothing_asks_for() {
        use Pressure::*;
        let never = || -> bool { unreachable!("with a cap, a waiting submission changes nothing") };
        let queue = Mutex::new(ReadyQueue::new());
        // Four workers, a cap of two; this worker and one more at speculative work.
        let cap = reserve(2, 1, 4);
        let recording = job(3);
        let mut worker = ActiveWorker::admit_to(0, cap.active);
        assert!(!recording.yields_excess(&mut worker, &queue, cap, 4, never, || Calm), "within the cap");
        // Two more took what a submission asked for.
        cap.active.store(4, Release);
        for asked in asked_for() {
            assert!(!asked.yields_excess(&mut worker, &queue, cap, 4, never, || Calm));
        }
        {
            let _taken = held(&queue);
            assert!(!recording.yields_excess(&mut worker, &queue, cap, 4, never, || Calm), "the queue is only tried");
        }
        assert_eq!(cap.active.load(Acquire), 4);
        assert!(held(&queue).queue.is_empty());
        assert!(recording.yields_excess(&mut worker, &queue, cap, 4, never, || Calm));
        assert_eq!(cap.active.load(Acquire), 3);
        assert!(!worker.counted);
        assert_eq!(ids(&held(&queue).queue), [id(&recording)]);
        assert!(held(&recording.inner).scheduled, "whoever takes it goes on with it");
        // Not given back twice, nor its place twice.
        let other = job(2);
        assert!(!other.yields_excess(&mut worker, &queue, cap, 4, never, || Calm));
        drop(worker);
        assert_eq!(cap.active.load(Acquire), 3);
        // The other speculative worker too, and then no more: two are left.
        let mut worker = ActiveWorker { slot: 1, counted: true, count: cap.active };
        assert!(other.yields_excess(&mut worker, &queue, cap, 4, never, || Calm));
        let mut worker = ActiveWorker { slot: 2, counted: true, count: cap.active };
        assert!(!job(2).yields_excess(&mut worker, &queue, cap, 4, never, || Calm));
        assert_eq!(cap.active.load(Acquire), 2);
        worker.counted = false;
        assert_eq!(ids(&held(&queue).queue), [id(&recording), id(&other)]);
        // A burst lowers what the cap allows: three of six.
        let cap = reserve(4, 4, 6);
        let mut worker = ActiveWorker { slot: 0, counted: true, count: cap.active };
        assert!(!job(2).yields_excess(&mut worker, &queue, cap, 6, never, || Calm));
        assert!(job(2).yields_excess(&mut worker, &queue, cap, 6, never, || Active));
        assert_eq!(cap.active.load(Acquire), 3);

        // Without a cap, as before: never while a submission waits, only in
        // a burst, and whether its submission placed it is not looked at.
        let queue = Mutex::new(ReadyQueue::new());
        let off = reserve(0, 5, 6);
        let mut worker = ActiveWorker { slot: 0, counted: true, count: off.active };
        let [required, waited, placed] = asked_for();
        held(&placed.inner).chunks.push(Vec::with_capacity(16 * CHUNK + 1));
        assert!(!placed.yields_excess(&mut worker, &queue, off, 6, || true, || unreachable!()));
        assert!(!placed.yields_excess(&mut worker, &queue, off, 6, || false, || Calm));
        assert!(!required.yields_excess(&mut worker, &queue, off, 6, || unreachable!(), || unreachable!()));
        assert!(!waited.yields_excess(&mut worker, &queue, off, 6, || unreachable!(), || unreachable!()));
        assert!(placed.yields_excess(&mut worker, &queue, off, 6, || false, || Active));
        assert_eq!(off.active.load(Acquire), 4);
        assert_eq!(ids(&held(&queue).queue), [id(&placed)]);
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Event {
        /// A worker began this chunk of a recording.
        Chunk(usize, u64),
        Done(usize),
    }

    /// Where a chunk's translation stands still until the test lets it go on.
    struct Gate {
        /// The chunks still let through (none: all).
        passes: Mutex<Option<usize>>,
        moved: Condvar,
    }

    impl Gate {
        fn new(shut: bool) -> Self {
            Gate { passes: Mutex::new(shut.then_some(0)), moved: Condvar::new() }
        }

        fn pass(&self) {
            let mut passes = held(&self.passes);
            loop {
                match *passes {
                    None => return,
                    Some(0) => passes = self.moved.wait(passes).unwrap_or_else(|e| e.into_inner()),
                    Some(left) => {
                        *passes = Some(left - 1);
                        return;
                    }
                }
            }
        }

        fn let_through(&self, chunks: usize) {
            let mut passes = held(&self.passes);
            *passes = Some(passes.unwrap_or(0) + chunks);
            drop(passes);
            self.moved.notify_all();
        }

        fn open(&self) {
            *held(&self.passes) = None;
            self.moved.notify_all();
        }

        fn shut(&self) {
            *held(&self.passes) = Some(0);
        }
    }

    /// Translating threads as [`start`] makes them, with a queue and counts
    /// of their own. They look at the queue with [`look`], are given entries
    /// with [`give`] and give them back with [`Recording::yields_excess`], as
    /// the threads of ours do; a chunk's translation is a stop at a gate.
    struct Pool {
        queue: Mutex<ReadyQueue>,
        work: Condvar,
        reserve: Reserve,
        /// The workers asked for.
        n: usize,
        submitting: &'static AtomicUsize,
        /// A streaming burst.
        shed: AtomicBool,
        stop: AtomicBool,
        /// For chunks of speculative recordings, and of those asked for.
        gates: [Gate; 2],
        /// Workers inside a chunk of a speculative recording, and the most there were.
        speculative: AtomicUsize,
        most: AtomicUsize,
        yields: AtomicUsize,
        /// Sleeps with a time limit.
        timed: AtomicUsize,
        events: mpsc::Sender<Event>,
    }

    /// Ends the pool's workers when the test is through with them, or fails.
    struct Ending<'a>(&'a Pool);

    impl Drop for Ending<'_> {
        fn drop(&mut self) {
            let pool = self.0;
            pool.stop.store(true, Release);
            pool.gates.iter().for_each(Gate::open);
            drop(held(&pool.queue));
            pool.work.notify_all();
        }
    }

    impl Pool {
        fn new(n: usize, max: usize, shut: bool) -> (Self, mpsc::Receiver<Event>) {
            let (events, seen) = mpsc::channel();
            let pool = Pool {
                queue: Mutex::new(ReadyQueue::new()),
                work: Condvar::new(),
                reserve: reserve(max, 0, 0),
                n,
                submitting: leaked(0),
                shed: AtomicBool::new(false),
                stop: AtomicBool::new(false),
                gates: [Gate::new(shut), Gate::new(shut)],
                speculative: AtomicUsize::new(0),
                most: AtomicUsize::new(0),
                yields: AtomicUsize::new(0),
                timed: AtomicUsize::new(0),
                events,
            };
            (pool, seen)
        }

        fn pressure(&self) -> Pressure {
            if self.shed.load(Acquire) { Pressure::Active } else { Pressure::Calm }
        }

        fn room(&self) -> Room {
            self.reserve.room(self.n, self.pressure())
        }

        /// Waits for what the workers count, without taking the queue's lock
        /// (a worker at a chunk boundary only tries it).
        fn counts(&self, what: &str, count: &AtomicUsize, expected: usize) {
            let until = Instant::now() + LONG;
            while count.load(Acquire) != expected {
                assert!(Instant::now() < until, "never came: {what}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        fn counts_at_least(&self, what: &str, count: &AtomicUsize, least: usize) {
            let until = Instant::now() + LONG;
            while count.load(Acquire) < least {
                assert!(Instant::now() < until, "never came: {what}");
                std::thread::yield_now();
            }
        }

        fn active(&self) -> usize {
            self.reserve.active.load(Acquire)
        }

        /// A translating thread ([`start`]).
        fn worker(&self, slot: usize) {
            self.reserve.live.fetch_add(1, AcqRel);
            loop {
                let (recording, mut active) = {
                    let mut ready = held(&self.queue);
                    loop {
                        let submitting = self.submitting.load(Acquire) != 0;
                        let found = look(&mut ready, self.reserve, self.n, submitting, true, || self.pressure());
                        if let Some(recording) = found.taken {
                            let active = ActiveWorker::admit_to(slot, self.reserve.active);
                            if found.more {
                                self.work.notify_one();
                            }
                            break (recording, active);
                        }
                        if self.stop.load(Acquire) {
                            self.reserve.live.fetch_sub(1, Release);
                            return;
                        }
                        ready.idle += 1;
                        ready = if found.timed {
                            self.timed.fetch_add(1, AcqRel);
                            self.work.wait_timeout(ready, Duration::from_millis(20)).unwrap_or_else(|e| e.into_inner()).0
                        } else {
                            self.work.wait(ready).unwrap_or_else(|e| e.into_inner())
                        };
                        ready.idle -= 1;
                    }
                };
                self.run(&recording, &mut active);
            }
        }

        /// [`Recording::run_inner`]'s way through the chunks.
        fn run(&self, recording: &Arc<Recording>, active: &mut ActiveWorker) {
            let id = id(recording);
            let mut prev: Option<Vec<u64>> = None;
            loop {
                let chunk = {
                    let mut inner = held(&recording.inner);
                    if let Some(done) = prev.take() {
                        inner.finish_chunk(done);
                        inner.advance(&recording.translated);
                        if !inner.has_pending() {
                            inner.scheduled = false;
                            recording.done.store(true, Release);
                            drop(inner);
                            recording.moved.notify_all();
                            let _ = self.events.send(Event::Done(id));
                            return;
                        }
                        let submitting = || self.submitting.load(Acquire) != 0;
                        if recording.yields_excess(active, &self.queue, self.reserve, self.n, submitting, || self.pressure()) {
                            self.yields.fetch_add(1, AcqRel);
                            return;
                        }
                    }
                    inner.next_chunk().expect("a queued recording has a chunk to translate")
                };
                let speculative = !recording.demanded();
                if speculative {
                    let now = self.speculative.fetch_add(1, AcqRel) + 1;
                    self.most.fetch_max(now, AcqRel);
                }
                let _ = self.events.send(Event::Chunk(id, chunk[0]));
                self.gates[usize::from(!speculative)].pass();
                if speculative {
                    self.speculative.fetch_sub(1, AcqRel);
                }
                prev = Some(chunk);
            }
        }

        /// [`Front::hand_over`]'s queueing.
        fn give(&self, recording: &Arc<Recording>) {
            if give(recording, &self.queue, self.reserve, || self.room()) {
                self.work.notify_one();
            }
        }

        /// What a submission does once it has marked its recordings ([`Batch::close`]).
        fn wake_takers(&self) {
            wake_takers(&self.queue, &self.work, || self.room());
        }

        /// Takes `recording` out of the queue, as its submission
        /// ([`Batch::place`]) or a caller that translates it itself
        /// ([`Recording::claim`]) does.
        fn take_back(&self, recording: &Arc<Recording>) -> Arc<Recording> {
            let mut ready = held(&self.queue);
            let at = ready.queue.iter().position(|r| Arc::ptr_eq(r, recording)).expect("still queued");
            ready.queue.remove(at).unwrap()
        }

        fn settle(&self, what: &str, settled: impl Fn(&ReadyQueue) -> bool) {
            let until = Instant::now() + LONG;
            while !settled(&held(&self.queue)) {
                assert!(Instant::now() < until, "never came: {what}");
                std::thread::sleep(Duration::from_millis(1));
            }
        }

        /// All is translated: every worker sleeps, with no place taken.
        fn rests(&self, workers: usize) {
            self.settle("every worker asleep at an empty queue", |ready| ready.queue.is_empty() && ready.idle == workers);
            assert_eq!(self.active(), 0);
            assert_eq!(self.speculative.load(Acquire), 0);
        }
    }

    fn next(seen: &mpsc::Receiver<Event>) -> Event {
        seen.recv_timeout(LONG).expect("work was left behind with workers asleep")
    }

    /// Nothing happens: no worker began or ended anything.
    fn nothing(seen: &mpsc::Receiver<Event>) {
        assert_eq!(seen.recv_timeout(SHORT).ok(), None);
    }

    /// Each of `want` comes, in any order, and nothing else meanwhile.
    fn expect(seen: &mpsc::Receiver<Event>, want: impl IntoIterator<Item = Event>) {
        let mut want: Vec<Event> = want.into_iter().collect();
        while !want.is_empty() {
            let event = next(seen);
            let Some(at) = want.iter().position(|w| *w == event) else {
                panic!("{event:?} came while waiting for {want:?}")
            };
            want.swap_remove(at);
        }
    }

    /// What is left of `recordings` of `chunks` chunks, `begun` of them
    /// stopped inside their first chunk and the others still queued.
    fn rest(recordings: &[Arc<Recording>], begun: usize, chunks: u64) -> Vec<Event> {
        let mut events = Vec::new();
        for (i, recording) in recordings.iter().enumerate() {
            let from = u64::from(i < begun);
            events.extend((from..chunks).map(|chunk| Event::Chunk(id(recording), chunk)));
            events.push(Event::Done(id(recording)));
        }
        events
    }

    #[test]
    fn wave_exit_and_submission_wake_sleepers_without_another_enqueue() {
        // Wave exit alone, submission alone, and both racing for READY.
        for (exit, submit) in [(true, false), (false, true), (true, true)] {
            let (mut pool, seen) = Pool::new(4, 1, true);
            let phase = Box::leak(Box::new(Phase { recording: AtomicUsize::new(0), submitting: pool.submitting }));
            pool.reserve.phase = Some(phase);
            let pool = &pool;
            std::thread::scope(|scope| {
                let _ending = Ending(pool);
                for slot in 0..4 {
                    scope.spawn(move || pool.worker(slot));
                }
                pool.rests(4);
                let wave = phase.enter(|| pool.wake_takers());
                let nested = phase.enter(|| panic!("only the last task should wake workers"));
                let jobs = [job(1), job(1), job(1), job(1)];
                jobs.iter().for_each(|r| pool.give(r));
                assert_eq!(next(&seen), Event::Chunk(id(&jobs[0]), 0));
                drop(nested);
                pool.settle("three sleepers behind the cap", |ready| ready.idle == 3 && ready.queue.len() == 3);
                assert_eq!(pool.active(), 1);

                let mut wave = Some(wave);
                let barrier = std::sync::Barrier::new(2);
                std::thread::scope(|race| {
                    let submitter = || {
                        barrier.wait();
                        if submit {
                            pool.submitting.fetch_add(1, AcqRel);
                            jobs[3].required.store(true, Release);
                            pool.wake_takers();
                        }
                    };
                    race.spawn(submitter);
                    barrier.wait();
                    if exit {
                        drop(wave.take());
                    }
                });
                // The first worker is still blocked. All three sleepers
                // must start, even when only one entry became required.
                expect(&seen, jobs[1..].iter().map(|r| Event::Chunk(id(r), 0)));
                assert_eq!(pool.active(), 4);
                assert_eq!(pool.timed.load(Acquire), 0);
                pool.submitting.store(0, Release);
                drop(wave);
                pool.gates.iter().for_each(Gate::open);
                expect(&seen, rest(&jobs, 4, 1));
                pool.rests(4);
            });
        }
    }

    #[test]
    fn pools_of_one_four_and_six_keep_to_the_cap_and_leave_nothing_behind() {
        for workers in [1, 4, 6] {
            for max in [1, 4, 6, 8] {
                let limit = workers.min(max);
                let (pool, seen) = Pool::new(6, max, true);
                let pool = &pool;
                std::thread::scope(|scope| {
                    let _ending = Ending(pool);
                    for slot in 0..workers {
                        scope.spawn(move || pool.worker(slot));
                    }
                    // From an empty queue with every worker asleep to a full
                    // one and back, three times.
                    for burst in 0..3 {
                        pool.rests(workers);
                        let recordings: Vec<_> = (0..limit + 3).map(|_| job(2)).collect();
                        recordings.iter().for_each(|r| pool.give(r));
                        // The oldest begin, as many as the cap allows.
                        expect(&seen, recordings[..limit].iter().map(|r| Event::Chunk(id(r), 0)));
                        pool.settle("the rest waits", |ready| ready.queue.len() == 3 && ready.idle == workers - limit);
                        assert_eq!(pool.active(), limit);
                        if burst == 0 {
                            nothing(&seen);
                        }
                        // Each place let go of goes to the next, with no one told.
                        pool.gates[0].open();
                        expect(&seen, rest(&recordings, limit, 2));
                        pool.rests(workers);
                        pool.gates[0].shut();
                    }
                });
                assert_eq!(pool.most.load(Acquire), limit, "{workers} workers, a cap of {max}");
                assert_eq!(pool.timed.load(Acquire), 0, "no sleep under the cap has a time limit");
                assert_eq!(pool.reserve.live.load(Acquire), 0);
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Asked {
        /// A thread waits for the oldest queued (a call made outside the
        /// stream), with no submission at all.
        Waited,
        /// Its submission placed it: the first of a chain, which the others
        /// of its list wait for. No submission waits yet.
        Placed,
        /// A waiting submission begins and marks one.
        Required,
        /// A waiting submission marks two and puts them first.
        Promoted,
    }

    #[test]
    fn workers_asleep_under_the_cap_are_told_at_once_of_what_is_asked_for() {
        for asked in [Asked::Waited, Asked::Placed, Asked::Required, Asked::Promoted] {
            let (pool, seen) = Pool::new(6, 4, true);
            let pool = &pool;
            std::thread::scope(|scope| {
                let _ending = Ending(pool);
                for slot in 0..6 {
                    scope.spawn(move || pool.worker(slot));
                }
                pool.rests(6);
                let recordings: Vec<_> = (0..8).map(|_| job(2)).collect();
                recordings.iter().for_each(|r| pool.give(r));
                expect(&seen, recordings[..4].iter().map(|r| Event::Chunk(id(r), 0)));
                pool.settle("two workers sleep at a full queue", |ready| ready.queue.len() == 4 && ready.idle == 2);
                nothing(&seen);
                let targets: Vec<usize> = match asked {
                    Asked::Waited => {
                        recordings[4].waiters.fetch_add(1, AcqRel);
                        pool.wake_takers();
                        vec![4]
                    }
                    Asked::Placed => {
                        let taken = pool.take_back(&recordings[5]);
                        taken.planned.store(true, Release);
                        let wake = enqueue_under(vec![taken], &pool.queue, pool.reserve, || pool.room());
                        assert_eq!(wake, 1);
                        wake_on(&pool.work, wake);
                        vec![5]
                    }
                    Asked::Required => {
                        pool.submitting.fetch_add(1, AcqRel);
                        recordings[6].required.store(true, Release);
                        pool.wake_takers();
                        vec![6]
                    }
                    Asked::Promoted => {
                        pool.submitting.fetch_add(1, AcqRel);
                        let mut pending = vec![recordings[5].clone(), recordings[7].clone()];
                        pending.iter().for_each(|r| r.required.store(true, Release));
                        let (first, wake) =
                            promote_pending_under(&mut pending, &pool.queue, true, true, pool.reserve, || pool.room());
                        assert!(first.is_none());
                        assert_eq!(wake, 2);
                        wake_on(&pool.work, wake);
                        vec![5, 7]
                    }
                };
                // Taken past the cap, by workers that slept with no time limit.
                expect(&seen, targets.iter().map(|&t| Event::Chunk(id(&recordings[t]), 0)));
                let left = 4 - targets.len();
                pool.settle("only what is asked for left the queue", |ready| {
                    ready.queue.len() == left && ready.idle == 2 - targets.len()
                });
                assert_eq!(pool.active(), 4 + targets.len(), "{asked:?}");
                nothing(&seen);
                // It ends: its worker finds the cap full again and sleeps.
                pool.gates[1].open();
                expect(&seen, targets.iter().flat_map(|&t| [Event::Chunk(id(&recordings[t]), 1), Event::Done(id(&recordings[t]))]));
                pool.settle("the speculative ones still wait", |ready| ready.queue.len() == left && ready.idle == 2);
                assert_eq!(pool.active(), 4);
                nothing(&seen);
                pool.submitting.store(0, Release);
                pool.gates[0].open();
                let others: Vec<_> =
                    recordings.iter().enumerate().filter(|(i, _)| !targets.contains(i)).map(|(_, r)| r.clone()).collect();
                expect(&seen, rest(&others, 4, 2));
                pool.rests(6);
            });
            assert_eq!(pool.most.load(Acquire), 4, "{asked:?}");
            assert_eq!(pool.timed.load(Acquire), 0, "{asked:?}");
        }
    }

    #[test]
    fn a_place_let_go_of_goes_to_the_oldest_entry_with_no_one_told() {
        let (pool, seen) = Pool::new(6, 2, true);
        let pool = &pool;
        std::thread::scope(|scope| {
            let _ending = Ending(pool);
            for slot in 0..6 {
                scope.spawn(move || pool.worker(slot));
            }
            pool.rests(6);
            let recordings: Vec<_> = (0..7).map(|_| job(1)).collect();
            recordings.iter().for_each(|r| pool.give(r));
            expect(&seen, recordings[..2].iter().map(|r| Event::Chunk(id(r), 0)));
            pool.settle("four workers sleep at a full queue", |ready| ready.queue.len() == 5 && ready.idle == 4);
            let mut running = vec![id(&recordings[0]), id(&recordings[1])];
            for next_up in 2..9 {
                // One ends, and nobody queues or tells anything.
                pool.gates[0].let_through(1);
                let Event::Done(ended) = next(&seen) else { panic!("a recording ends first") };
                let at = running.iter().position(|&r| r == ended).expect("one that ran");
                running.swap_remove(at);
                if let Some(recording) = recordings.get(next_up) {
                    assert_eq!(next(&seen), Event::Chunk(id(recording), 0));
                    running.push(id(recording));
                    assert_eq!(pool.active(), 2);
                }
            }
            assert!(running.is_empty());
            pool.rests(6);
        });
        assert_eq!(pool.most.load(Acquire), 2);
        assert_eq!(pool.timed.load(Acquire), 0);
    }

    #[test]
    fn at_a_chunk_boundary_speculative_work_makes_way_and_is_gone_on_with_in_order() {
        let (pool, seen) = Pool::new(4, 2, true);
        let pool = &pool;
        let speculative = [job(3), job(3)];
        // The chunks of each a worker began, in the order they came.
        let chunks: Mutex<[Vec<u64>; 2]> = Mutex::default();
        let began = |event: Event| match event {
            Event::Chunk(recording, chunk) => {
                let at = speculative.iter().position(|r| id(r) == recording).expect("a speculative one");
                held(&chunks)[at].push(chunk);
            }
            Event::Done(recording) => assert!(speculative.iter().any(|r| id(r) == recording)),
        };
        std::thread::scope(|scope| {
            let _ending = Ending(pool);
            for slot in 0..4 {
                scope.spawn(move || pool.worker(slot));
            }
            pool.rests(4);
            speculative.iter().for_each(|r| pool.give(r));
            (0..2).for_each(|_| began(next(&seen)));
            pool.settle("two workers sleep", |ready| ready.queue.is_empty() && ready.idle == 2);
            // A submission's recordings come: taken past the cap.
            pool.submitting.fetch_add(1, AcqRel);
            let required = [job(1), job(1)];
            required.iter().for_each(|r| r.required.store(true, Release));
            required.iter().for_each(|r| pool.give(r));
            expect(&seen, required.iter().map(|r| Event::Chunk(id(r), 0)));
            pool.settle("every worker at work", |ready| ready.queue.is_empty() && ready.idle == 0);
            assert_eq!(pool.active(), 4);
            // Each speculative one is given back at its next chunk boundary,
            // submission or not, and its worker sleeps.
            for gave in 1..=2 {
                pool.gates[0].let_through(1);
                pool.counts("given back", &pool.yields, gave);
                pool.settle("its worker sleeps", |ready| ready.queue.len() == gave && ready.idle == gave);
                assert_eq!(pool.active(), 4 - gave);
            }
            for recording in &speculative {
                assert!(held(&recording.inner).scheduled && !recording.done());
                assert_eq!(recording.translated.load(Acquire), 1);
            }
            nothing(&seen);
            // The submission's end in sight: the workers that end its
            // recordings go on with those given back, each where it stopped.
            pool.gates[1].open();
            for _ in 0..4 {
                match next(&seen) {
                    Event::Done(recording) if required.iter().any(|r| id(r) == recording) => {}
                    event => began(event),
                }
            }
            pool.submitting.fetch_sub(1, AcqRel);
            pool.settle("two at work again", |ready| ready.queue.is_empty() && ready.idle == 2);
            assert_eq!(pool.active(), 2);
            assert_eq!(*held(&chunks), [[0, 1], [0, 1]]);
            pool.gates[0].open();
            (0..4).for_each(|_| began(next(&seen)));
            pool.rests(4);
        });
        assert_eq!(*held(&chunks), [[0, 1, 2], [0, 1, 2]], "each chunk once, in order");
        assert!(speculative.iter().all(|r| r.done() && r.translated.load(Acquire) == 3));
        assert_eq!(pool.yields.load(Acquire), 2);
        assert_eq!(pool.most.load(Acquire), 2);
        assert_eq!(pool.timed.load(Acquire), 0);
    }

    /// Submissions begin and end while the title records on: none of their
    /// recordings, and none of the others, is left behind, and each waits
    /// for its own with no help from a time limit of the workers'.
    #[test]
    fn submissions_beginning_and_ending_leave_nothing_behind_under_the_cap() {
        const RECORDINGS: usize = 600;
        let (pool, seen) = Pool::new(6, 4, false);
        let pool = &pool;
        let recorded: Mutex<Vec<Arc<Recording>>> = Mutex::new(Vec::new());
        let recording = AtomicBool::new(true);
        let submissions = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let _ending = Ending(pool);
            for slot in 0..6 {
                scope.spawn(move || pool.worker(slot));
            }
            // The title's recording threads.
            scope.spawn(|| {
                for i in 0..RECORDINGS {
                    let job = job(1 + (i % 3) as u64);
                    held(&recorded).push(job.clone());
                    pool.give(&job);
                    spin_until((i % 7) as u32 * 4, || false);
                    // A submission for every hundred at the least, however
                    // the threads are scheduled: it takes what came since.
                    if (i + 1) % 100 == 0 {
                        pool.counts_at_least("a submission began", &submissions, (i + 1) / 100);
                    }
                }
                recording.store(false, Release);
            });
            // Its submitting thread: what was recorded since the last time.
            scope.spawn(|| {
                let until = Instant::now() + LONG;
                loop {
                    let last = !recording.load(Acquire);
                    let batch = std::mem::take(&mut *held(&recorded));
                    if !batch.is_empty() {
                        submissions.fetch_add(1, AcqRel);
                        pool.submitting.fetch_add(1, AcqRel);
                        batch.iter().filter(|r| !r.done()).for_each(|r| r.required.store(true, Release));
                        pool.wake_takers();
                        for job in &batch {
                            loop {
                                let inner = held(&job.inner);
                                if job.done() {
                                    break;
                                }
                                assert!(Instant::now() < until, "a submission's recording was left behind");
                                job.wait_for_change(inner, true, Duration::from_millis(5));
                            }
                        }
                        pool.submitting.fetch_sub(1, AcqRel);
                    }
                    if last {
                        return;
                    }
                    spin_until(40, || false);
                }
            });
            let mut done = 0;
            while done < RECORDINGS {
                done += usize::from(matches!(next(&seen), Event::Done(_)));
            }
            pool.rests(6);
        });
        assert!(submissions.load(Acquire) >= RECORDINGS / 100);
        assert!(pool.most.load(Acquire) <= 4);
        assert_eq!(pool.timed.load(Acquire), 0);
        assert_eq!(pool.submitting.load(Acquire), 0);
    }

    #[test]
    fn workers_that_start_late_or_never_keep_the_cap_to_the_live_pool() {
        // Six asked for, a cap of four, and the queue full before the first is there.
        let (pool, seen) = Pool::new(6, 4, true);
        let pool = &pool;
        let recordings: Vec<_> = (0..8).map(|_| job(1)).collect();
        recordings.iter().for_each(|r| pool.give(r));
        std::thread::scope(|scope| {
            let _ending = Ending(pool);
            for slot in 0..6 {
                scope.spawn(move || pool.worker(slot));
                if slot < 4 {
                    // It takes the oldest as it comes: nobody tells it.
                    assert_eq!(next(&seen), Event::Chunk(id(&recordings[slot]), 0));
                    assert_eq!(pool.active(), slot + 1);
                } else {
                    pool.settle("kept out by the cap", |ready| ready.idle == slot - 3 && ready.queue.len() == 4);
                }
                assert_eq!(pool.reserve.live.load(Acquire), slot + 1);
            }
            nothing(&seen);
            pool.gates[0].open();
            expect(&seen, rest(&recordings, 4, 1));
            pool.rests(6);
        });
        assert_eq!(pool.most.load(Acquire), 4);
        assert_eq!(pool.timed.load(Acquire), 0);

        // Three of the six started: a cap of four keeps none of them out.
        let (pool, seen) = Pool::new(6, 4, true);
        let pool = &pool;
        std::thread::scope(|scope| {
            let _ending = Ending(pool);
            for slot in 0..3 {
                scope.spawn(move || pool.worker(slot));
            }
            // (A thread that could not be started counts until it is known.)
            pool.reserve.live.fetch_add(1, AcqRel);
            pool.reserve.live.fetch_sub(1, AcqRel);
            pool.rests(3);
            let recordings: Vec<_> = (0..5).map(|_| job(1)).collect();
            recordings.iter().for_each(|r| pool.give(r));
            expect(&seen, recordings[..3].iter().map(|r| Event::Chunk(id(r), 0)));
            pool.settle("all three at work", |ready| ready.queue.len() == 2 && ready.idle == 0);
            nothing(&seen);
            pool.gates[0].open();
            expect(&seen, rest(&recordings, 3, 1));
            pool.rests(3);
        });
        assert_eq!(pool.most.load(Acquire), 3);
    }

    #[test]
    fn adaptive_submission_admits_demand_then_recovers_with_and_without_a_frame() {
        let (mut pool, seen) = Pool::new(6, 0, true);
        let shed: &'static AdaptiveShed = Box::leak(Box::new(AdaptiveShed::default()));
        pool.reserve.adaptive = Some(shed);
        let pool = &pool;
        let bus = StreamPressure::default();
        bus.detiles.store(8, Release);
        for ms in [0, 8, 32] {
            shed.sample(&bus, ms);
        }
        pool.submitting.store(1, Release);
        std::thread::scope(|scope| {
            let _ending = Ending(pool);
            for slot in 0..6 {
                scope.spawn(move || pool.worker(slot));
            }
            pool.rests(6);
            let jobs: Vec<_> = (0..6).map(|_| job(1)).collect();
            jobs.iter().for_each(|r| pool.give(r));
            expect(&seen, jobs[..4].iter().map(|r| Event::Chunk(id(r), 0)));
            pool.settle("two speculative recordings wait", |r| r.idle == 2 && r.queue.len() == 2);
            pool.counts_at_least("a timer for recovery", &pool.timed, 1);
            pool.gates[1].open();
            for demanded in asked_for() {
                pool.give(&demanded);
                expect(&seen, rest(&[demanded], 0, 1));
            }
            pool.counts("only speculative workers", pool.reserve.active, 4);
            bus.detiles.store(0, Release);
            shed.sample(&bus, 33);
            shed.sample(&bus, 83);
            shed.wake_recovered(|| pool.wake_takers());
            assert_eq!(next(&seen), Event::Chunk(id(&jobs[4]), 0));
            pool.settle("one more timed sleeper", |r| r.idle == 1 && r.queue.len() == 1);
            // No frame, new submission or completed chunk to signal a worker.
            shed.sample(&bus, 133);
            assert_eq!(next(&seen), Event::Chunk(id(&jobs[5]), 0));
            assert_eq!(pool.active(), 6);
            pool.gates[0].open();
            expect(&seen, rest(&jobs, 6, 1));
            pool.rests(6);
        });
    }

    #[test]
    fn a_streaming_burst_lowers_the_cap_and_its_end_raises_it_with_no_event() {
        let (pool, seen) = Pool::new(6, 4, true);
        let pool = &pool;
        std::thread::scope(|scope| {
            let _ending = Ending(pool);
            for slot in 0..6 {
                scope.spawn(move || pool.worker(slot));
            }
            pool.rests(6);
            // In a burst: three of six, less than the cap.
            pool.shed.store(true, Release);
            let recordings: Vec<_> = (0..8).map(|_| job(1)).collect();
            recordings[..3].iter().for_each(|r| pool.give(r));
            expect(&seen, recordings[..3].iter().map(|r| Event::Chunk(id(r), 0)));
            pool.settle("three at work, three never needed", |ready| ready.queue.is_empty() && ready.idle == 3);
            // The three that sleep went to sleep at an empty queue, with no
            // time limit. An entry the burst keeps them from has one told all
            // the same: it is to sleep with a time limit from here on.
            recordings[3..].iter().for_each(|r| pool.give(r));
            pool.settle("three sleep at a full queue", |ready| ready.queue.len() == 5 && ready.idle == 3);
            pool.counts("active", pool.reserve.active, 3);
            nothing(&seen);
            assert!(pool.timed.load(Acquire) > 0);
            // The burst's end tells nobody: the workers it kept out look
            // again by themselves, and the cap allows one more.
            pool.shed.store(false, Release);
            assert_eq!(next(&seen), Event::Chunk(id(&recordings[3]), 0));
            assert!(pool.timed.load(Acquire) > 0);
            nothing(&seen);
            assert_eq!(pool.active(), 4);
            // What is asked for is taken at once, in a burst too.
            pool.shed.store(true, Release);
            recordings[7].waiters.fetch_add(1, AcqRel);
            pool.wake_takers();
            assert_eq!(next(&seen), Event::Chunk(id(&recordings[7]), 0));
            pool.settle("one more at work", |ready| ready.queue.len() == 3 && ready.idle == 1);
            assert_eq!(pool.active(), 5);
            pool.gates.iter().for_each(Gate::open);
            let mut left = rest(&recordings[..7], 4, 1);
            left.push(Event::Done(id(&recordings[7])));
            expect(&seen, left);
            pool.rests(6);
        });
        assert_eq!(pool.most.load(Acquire), 4);
    }

    #[test]
    fn recordings_let_go_of_or_taken_back_leave_no_place_taken_under_the_cap() {
        let (pool, seen) = Pool::new(4, 2, true);
        let pool = &pool;
        let recordings: Vec<_> = (0..6).map(|_| job(2)).collect();
        std::thread::scope(|scope| {
            let _ending = Ending(pool);
            for slot in 0..4 {
                scope.spawn(move || pool.worker(slot));
            }
            pool.rests(4);
            recordings.iter().for_each(|r| pool.give(r));
            expect(&seen, recordings[..2].iter().map(|r| Event::Chunk(id(r), 0)));
            pool.settle("two sleep at a full queue", |ready| ready.queue.len() == 4 && ready.idle == 2);
            // The title resets lists whose recordings wait, and one being
            // translated: they are let go of where they are (`Front::leave`).
            for abandoned in [0, 2, 3] {
                recordings[abandoned].abandoned.store(true, Release);
            }
            // A caller takes one out of the queue to translate it itself.
            let claimed = pool.take_back(&recordings[4]);
            nothing(&seen);
            assert_eq!(pool.active(), 2);
            pool.settle("nobody was told", |ready| ready.queue.len() == 3 && ready.idle == 2);
            // Those let go of are cleared in their turn like any other.
            pool.gates[0].open();
            let mut left = rest(&recordings[..4], 2, 2);
            left.extend(rest(&recordings[5..], 0, 2));
            expect(&seen, left);
            pool.rests(4);
            assert!(!claimed.done() && held(&claimed.inner).scheduled);
            assert_eq!(claimed.translated.load(Acquire), 0);
        });
        assert_eq!(pool.most.load(Acquire), 2);
        assert_eq!(pool.timed.load(Acquire), 0);
        assert_eq!(pool.yields.load(Acquire), 0);
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;

    #[test]
    fn the_pool_keeps_at_most_its_bytes() {
        let mut pool = Pool::new();
        // 1,024 streams grown to the most a stream may be kept at: 48 MiB
        // without the ceiling.
        for _ in 0..1024 {
            pool.keep(&mut Vec::with_capacity(16 * CHUNK));
        }
        assert!(pool.bytes <= POOL_BYTES, "{} bytes kept", pool.bytes);
        assert_eq!(pool.bytes, pool.streams.iter().map(|s| s.capacity() * 8).sum::<usize>());
        // Bigger than a stream is kept at: freed.
        let before = pool.streams.len();
        let mut pool2 = Pool::new();
        pool2.keep(&mut Vec::with_capacity(16 * CHUNK + 1));
        assert!(pool2.streams.is_empty() && pool2.bytes == 0);
        // Taking gives the bytes back, and room for another.
        let mut s = pool.take().expect("a stream kept");
        assert!(s.is_empty());
        assert_eq!(pool.streams.len(), before - 1);
        assert_eq!(pool.bytes, pool.streams.iter().map(|s| s.capacity() * 8).sum::<usize>());
        pool.keep(&mut s);
        assert_eq!(pool.streams.len(), before);
        assert!(pool.bytes <= POOL_BYTES);
    }

    #[test]
    fn only_accepted_streams_transfer_their_storage() {
        let mut pool = Pool::new();
        let mut oversized = vec![7; 16 * CHUNK + 1];
        pool.keep(&mut oversized);
        assert_eq!(oversized.len(), 16 * CHUNK + 1);

        let mut reused = vec![9; CHUNK];
        let storage = reused.as_ptr();
        pool.keep(&mut reused);
        assert_eq!(reused.capacity(), 0);
        let buffer = pool.take().unwrap();
        assert_eq!(buffer.as_ptr(), storage);
        assert!(buffer.is_empty());
        assert_eq!(pool.bytes, 0);
    }

    #[test]
    fn streams_fill_local_slots_before_the_shared_pool_and_skip_oversized_buffers() {
        std::thread::spawn(|| {
            let mut streams = vec![vec![1; 16 * CHUNK + 1], vec![2; CHUNK]];
            let first = streams[1].as_ptr();
            streams.extend((1..TLS_WORDS_MAX).map(|_| vec![3; CHUNK]));
            let shared = Mutex::new(Pool::new());
            let a = vec![4; CHUNK];
            let b = vec![5; 2 * CHUNK];
            let storage = [a.as_ptr(), b.as_ptr()];
            let bytes = (a.capacity() + b.capacity()) * 8;
            streams.extend([a, vec![6; 16 * CHUNK + 1], b]);

            give_back_to(streams, &shared);
            TLS_WORDS.with_borrow(|local| {
                assert_eq!(local.len(), TLS_WORDS_MAX);
                assert_eq!(local[0].as_ptr(), first);
                assert!(local.iter().all(Vec::is_empty));
            });
            let mut pool = shared.into_inner().unwrap();
            assert_eq!(pool.streams.len(), 2);
            assert_eq!(pool.bytes, bytes);
            for ptr in storage.into_iter().rev() {
                let stream = pool.take().unwrap();
                assert!(stream.is_empty());
                assert_eq!(stream.as_ptr(), ptr);
            }
            assert_eq!(pool.bytes, 0);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn streams_of_the_usual_size_are_kept_as_before() {
        let mut pool = Pool::new();
        for _ in 0..2000 {
            pool.keep(&mut Vec::with_capacity(chunk() + 256));
        }
        // The count, not the bytes, is what stops them (5 MiB < 8 MiB).
        assert_eq!(pool.streams.len(), 1024);
        let mut extra = vec![42; CHUNK];
        pool.keep(&mut extra);
        assert_eq!(extra.len(), CHUNK);
        assert!(pool.bytes <= POOL_BYTES);
        while pool.take().is_some() {}
        assert_eq!(pool.bytes, 0);
    }
}

#[cfg(test)]
mod table_tests {
    use super::*;

    /// Methods of the list table that a list written down may keep as they
    /// are: they do not touch the list's host side, or only for PIX (a
    /// front list has no host list, so its markers are logged only).
    fn kept_as_is() -> [*const (); 6] {
        [
            super::super::list_query as *const (),
            super::super::list_release as *const (),
            object::parent_device as *const (),
            super::super::list_type as *const (),
            super::super::ignored_state as *const (),
            super::super::driver_hint as *const (),
        ]
    }

    /// Every method the list table implements is written down by a list
    /// whose calls are written down, or is one of [`kept_as_is`]: a method
    /// added to the table later and not written down would reach the front
    /// list, which has no host list, and its call would be lost.
    #[test]
    fn every_implemented_list_method_is_written_down_or_kept_on_purpose() {
        let missing = object::d3d12_object(object::missing_table::<LIST, 160>());
        let kept = kept_as_is();
        for newer in [false, true] {
            let plain = super::super::list_table(newer);
            let thin = table(newer);
            for slot in 0..160 {
                if plain[slot] == missing[slot] {
                    assert_eq!(thin[slot], missing[slot], "slot {slot} (newer {newer}) is new in the thin table only");
                    continue;
                }
                if kept.contains(&plain[slot]) {
                    continue;
                }
                assert_ne!(
                    thin[slot], plain[slot],
                    "slot {slot} (newer {newer}): implemented by the list table but not written down (thin::MINE)"
                );
            }
        }
    }
}

#[cfg(test)]
mod elision_tests {
    use super::*;

    // A pipeline header with non-deleting AddRef/Release slots. Reset only
    // stores the initial pointer, so no device or pipeline is needed.
    static HEADER: Table<3> = Table(object::missing_table::<{ object::PIPELINE }, 3>());

    // Force all objects to hash to the same slot, even before overflow.
    #[repr(C, align(1024))]
    struct Counted {
        object: Object,
        adds: AtomicUsize,
        releases: AtomicUsize,
    }

    impl Counted {
        fn new() -> Self {
            extern "system" fn add(ptr: This) -> u32 {
                // SAFETY: this table belongs only to Counted, whose first field is Object.
                unsafe { &*ptr.cast::<Counted>() }.adds.fetch_add(1, Relaxed);
                object::add_ref(ptr)
            }
            extern "system" fn release(ptr: This) -> u32 {
                // SAFETY: the test keeps the object alive through the last release.
                unsafe { &*ptr.cast::<Counted>() }.releases.fetch_add(1, Relaxed);
                object::release(ptr)
            }
            static TABLE: Table<3> = Table([std::ptr::null(), add as *const (), release as *const ()]);
            Self { object: Object::new(&TABLE), adds: 0.into(), releases: 0.into() }
        }

        fn check(&self, adds: usize, releases: usize) {
            assert_eq!((self.adds.load(Relaxed), self.releases.load(Relaxed)), (adds, releases));
        }
    }

    #[test]
    fn retain_once_across_collisions_overflow_handover_and_completion() {
        let objects: Vec<_> = (0..65).map(|_| Counted::new()).collect();
        let mut front = Front::default();
        front.begin(0, std::ptr::null());
        let recording = front.recording.clone().unwrap();
        held(&recording.inner).scheduled = true;
        for object in &objects[..RETAIN_SLOTS] {
            front.retain(&object.object);
            front.retain(&objects[0].object);
        }
        assert!(front.retained.overflow.is_none());
        let buffer = front.refs.as_ptr();
        front.hand_over();
        assert!(front.refs.is_empty());
        assert_eq!(front.refs.as_ptr(), buffer);
        assert_eq!(held(&recording.inner).refs.len(), RETAIN_SLOTS);
        for object in objects.iter().rev().chain(&objects) {
            front.retain(&object.object);
        }
        assert!(front.retained.overflow_active && front.retained.overflow.is_some());
        front.close();
        assert!(
            !front.retained.overflow_active
                && front.retained.overflow.as_ref().is_some_and(|set| set.is_empty())
                && front.retained.slots == [0; RETAIN_SLOTS]
        );
        for object in &objects {
            object.check(1, 0);
        }
        assert!(recording.run(false).is_none());
        for object in &objects {
            object.check(1, 1);
        }
        drop(front);
        drop(recording);
        for object in &objects {
            object.check(1, 1);
        }
    }

    #[test]
    fn retain_resets_on_abandon_elision_and_drop() {
        let (a, b) = (Counted::new(), Counted::new());
        let mut front = Front::default();
        front.begin(0, std::ptr::null());
        let abandoned = front.recording.clone().unwrap();
        held(&abandoned.inner).scheduled = true;
        front.retain(&a.object);
        front.hand_over();
        front.retain(&b.object);
        front.retain(&a.object);
        front.leave();
        b.check(1, 1);
        a.check(1, 0);
        drop(abandoned);
        a.check(1, 1);

        front.begin(0, std::ptr::null());
        for _ in 0..3 {
            front.retain(&a.object);
            front.retain(&b.object);
        }
        let recording = front.recording.clone().unwrap();
        if larp_tracy::ON || crate::cardzones::times() {
            // Reserve the job only when timestamps preclude elision.
            held(&recording.inner).scheduled = true;
        }
        front.close();
        if !recording.done() {
            assert!(recording.run(false).is_none());
        }
        a.check(2, 2);
        b.check(2, 2);
        front.begin(0, std::ptr::null());
        front.retain(&a.object);
        front.retain(&a.object);
        drop(front);
        a.check(3, 3);
    }

    #[test]
    fn state_only_recording_short_circuits_without_worker_or_host_list() {
        let pipeline = Object::new(&HEADER);
        let mut list = boxed(0, std::ptr::null(), Made::Front);
        let this: This = (&raw mut *list).cast_const().cast();
        assert_eq!(object::add_ref(&pipeline), 1);
        assert_eq!(list_reset(this, this, &pipeline), S_OK);
        assert_eq!(object::release(&pipeline), 1);
        viewports(this, 1, &D3D12_VIEWPORT::default());
        compute_constant(this, 0, 42, 0);
        let (rec, storage, remaining) = {
            let f = locked_front(this);
            assert_eq!(f.refs.len(), 1);
            (f.recording.clone().unwrap(), f.words.as_ptr(), chunk() - 1 - f.words.len())
        };
        // A final CLOSE would hit the handover threshold exactly.
        let values = vec![0u32; (remaining - 3) * 2];
        graphics_constants(this, 1, values.len() as u32, values.as_ptr(), 0);
        assert_eq!(locked_front(this).words.len(), chunk() - 1);
        let before = empty_lists_elided();
        assert_eq!(list_close(this), S_OK);
        if larp_tracy::ON || crate::cardzones::times() {
            rec.wait(true);
            assert_eq!(rec.handed.load(Acquire), 1);
            return;
        }
        assert!(rec.done() && held(&rec.inner).closed);
        assert!(empty_lists_elided() > before);
        assert_eq!(rec.handed.load(Acquire), 0);
        assert!(!held(&READY).queue.iter().any(|r| Arc::ptr_eq(r, &rec)));
        assert!(rec.back().is_null() && host_list(this).is_none());
        assert_eq!(object::add_ref(&pipeline), 1, "initial pipeline still pinned");
        object::release(&pipeline);
        {
            let f = locked_front(this);
            assert!(f.refs.is_empty() && f.retained.slots == [0; RETAIN_SLOTS] && f.retained.overflow.is_none());
            assert_eq!(f.words.capacity(), 0);
        }
        TLS_WORDS.with_borrow(|local| assert!(local.iter().any(|s| s.is_empty() && s.as_ptr() == storage)));
        let lists = submitted(&[this, this]);
        assert!(lists.is_empty() && detach_parts(&lists).is_empty());
        assert!(submitted_as(this).is_null());
    }

    #[test]
    fn side_effecting_opcodes_force_full_translation() {
        // Independent inventory of the full stream, including all plain
        // commands, reserved clear/discard slots and a future opcode.
        let mut work = vec![
            Plain::TOPOLOGY as u64, Plain::SET_PIPELINE as u64, Plain::DRAW as u64,
            Plain::DRAW_INDEXED as u64, Plain::DISPATCH as u64, Plain::DISPATCH_X as u64,
            Plain::DISPATCH_MESH as u64, Plain::DISPATCH_MESH_X as u64, Plain::COPY_BUFFER as u64,
            Plain::COPY_RESOURCE as u64, Plain::COPY_RESOURCE_X as u64, Plain::COPY_MEMORY as u64,
            Plain::RESOLVE as u64, Plain::BEGIN_QUERY as u64, Plain::END_QUERY as u64,
            Plain::RESOLVE_QUERIES as u64, Plain::EXECUTE_INDIRECT as u64, Plain::WRITE32 as u64,
            Plain::WRITE64 as u64, Plain::WAIT_VALUE as u64, Plain::WAIT_VALUE64 as u64,
            Plain::SYNC_CACHE as u64, Plain::SYNC_WAIT as u64, UPLOAD, BARRIER, BARRIER_GROUPS,
            TARGETS, CLEAR_RTV, CLEAR_DSV, COPY_TEXTURE, COPY_TEXTURE_SNAPSHOT, TABLE, after(19), after(20), after(21), 0xffff,
        ];
        if cfg!(feature = "diagnostics") {
            work.extend([
                Plain::STENCIL_REF as u64, Plain::DEPTH_BOUNDS as u64, Plain::QUAD_MASK as u64,
                Plain::COMPUTE_VIEW as u64, Plain::GRAPHICS_VIEW as u64,
            ]);
        }
        for op in 0..=ROOT_VIEW {
            assert_eq!(is_pure_state_op(op), !work.contains(&op), "opcode {op}");
        }
        assert!((ROOT_VIEW + 1..=0xffff).all(|op| !is_pure_state_op(op)));
        assert!(!is_pure_state_op(u64::MAX));
        for op in work {
            for blob in [false, true] {
                let mut f = Front::default();
                f.begin(0, std::ptr::null());
                let rec = f.recording.clone().unwrap();
                // Reserve the translator to inspect both writers' handoffs.
                // UPLOAD and COPY_TEXTURE_SNAPSHOT own data, so give each a real box and drain it.
                held(&rec.inner).scheduled = true;
                let arg = if op == UPLOAD {
                    Box::into_raw(Box::new(Upload {
                        block: vec![0; 16], place: 0, size: 16, _lifetime: None,
                    })) as u64
                } else if op == COPY_TEXTURE_SNAPSHOT {
                    Box::into_raw(Box::new(HairCopySnapshot(vec![0; 16].into_boxed_slice()))) as u64
                } else {
                    0
                };
                if blob {
                    f.put_with(op, &[arg], &[]);
                } else {
                    f.put([op, arg]);
                }
                f.put([Plain::COMPUTE_CONSTANT as u64, 0, 1, 0]);
                assert!(f.has_work && !f.handed_any, "opcode {op}, blob {blob}");
                f.close();
                assert!(!rec.done());
                assert_eq!(rec.handed.load(Acquire), 1);
                assert_eq!(held(&rec.inner).chunks[0].last(), Some(&CLOSE));
                if op == UPLOAD || op == COPY_TEXTURE_SNAPSHOT {
                    if op == COPY_TEXTURE_SNAPSHOT {
                        rec.abandoned.store(true, Release);
                    }
                    assert!(rec.run(true).is_none() && rec.done());
                }
            }
        }
    }

    #[test]
    fn hair_table_copy_snapshots_bytes_at_thin_recording_before_source_overwrite() {
        use super::{
            COPY_TEXTURE_SNAPSHOT, CopyLocation, HairCopySnapshot, decode_copy_texture_snapshot,
            encode_copy_texture_snapshot,
        };

        for source_box in [None, Some([1u32, 2, 3, 4, 5, 6])] {
            let mut source = vec![0x42u8; 256];
            let mut captured = vec![0u8; source.len()];
            crate::host::fill_at_recording(captured.as_mut_ptr(), source.as_ptr(), source.len());

            // SAFETY: test copy-location payloads for verifying thin-stream encoding and decoding.
            let mut dst: CopyLocation = unsafe { std::mem::zeroed() };
            let mut src: CopyLocation = unsafe { std::mem::zeroed() };
            dst.resource = 0x1110 as This;
            src.resource = 0x2220 as This;

            let mut f = Front::default();
            f.begin(0, std::ptr::null());
            let rec = f.recording.clone().unwrap();
            held(&rec.inner).scheduled = true;
            let box_ptr = source_box.as_ref().map_or(std::ptr::null(), |b| b as *const [u32; 6]);
            encode_copy_texture_snapshot(&mut f, captured.into_boxed_slice(), &dst, 11, 22, 33, &src, box_ptr);
            // Overwrite the title source BEFORE decoding/translating the held recording.
            source.fill(0x99);
            f.close();

            let chunk = held(&rec.inner).chunks[0].clone();
            let args = commands(&chunk)
                .find_map(|(op, args)| (op == COPY_TEXTURE_SNAPSHOT).then_some(args))
                .expect("queued snapshot op");
            let (snapshot, d_ptr, x, y, z, s_ptr, b_ptr) = decode_copy_texture_snapshot(args);
            assert_eq!((x, y, z), (11, 22, 33));
            // SAFETY: decoded from the aligned word payload produced by encode_copy_texture_snapshot.
            unsafe {
                assert_eq!((*d_ptr).resource, dst.resource);
                assert_eq!((*s_ptr).resource, src.resource);
                match source_box {
                    Some(expected) => {
                        assert!(!b_ptr.is_null());
                        assert_eq!(*b_ptr, expected);
                    }
                    None => assert!(b_ptr.is_null()),
                }
            }
            assert!(snapshot.0.iter().all(|&b| b == 0x42), "deferred thin copy must keep pre-overwrite bytes");
            // Neutralize the chunk entry now that decode_copy_texture_snapshot consumed the box,
            // then test abandon & leave cleanup with fresh boxes below.
            held(&rec.inner).chunks.clear();
            rec.abandoned.store(true, Release);
            let _ = rec.run(true);
        }

        // Abandoning a queued recording and leaving an unclosed front list both free snapshots cleanly.
        let mut f = Front::default();
        f.begin(0, std::ptr::null());
        let rec = f.recording.clone().unwrap();
        held(&rec.inner).scheduled = true;
        let ptr = Box::into_raw(Box::new(HairCopySnapshot(vec![0x55; 64].into_boxed_slice()))) as u64;
        f.put_with(COPY_TEXTURE_SNAPSHOT, &[ptr, 0, 0], &[]);
        f.close();
        rec.abandoned.store(true, Release);
        assert!(rec.run(true).is_none() && rec.done());

        let mut abandoned_front = Front::default();
        abandoned_front.begin(0, std::ptr::null());
        let ptr2 = Box::into_raw(Box::new(HairCopySnapshot(vec![0x77; 64].into_boxed_slice()))) as u64;
        abandoned_front.put_with(COPY_TEXTURE_SNAPSHOT, &[ptr2, 0, 0], &[]);
        abandoned_front.leave();
    }

    #[test]
    fn handed_off_chunk_never_short_circuits_on_close() {
        let mut list = boxed(0, std::ptr::null(), Made::Front);
        let this: This = (&raw mut *list).cast_const().cast();
        assert_eq!(list_reset(this, this, std::ptr::null()), S_OK);
        // RT builds/copies and upscalers reach the back through this drain.
        let back = for_external(this);
        assert!(!back.is_null());
        let rec = {
            let f = locked_front(this);
            assert!(f.handed_any && !f.has_work);
            f.recording.clone().unwrap()
        };
        held(&rec.inner).scheduled = true;
        assert_eq!(list_close(this), S_OK);
        assert!(!rec.done());
        assert_eq!(rec.handed.load(Acquire), 2);
        assert!(rec.run(true).is_none() && rec.done());
        assert_eq!(submitted(&[this]), [back]);
    }

    #[test]
    fn short_circuit_handles_re_reset_and_drop_cleanly() {
        let pipeline = Object::new(&HEADER);
        let mut list = boxed(0, std::ptr::null(), Made::Front);
        let this: This = (&raw mut *list).cast_const().cast();
        assert_eq!(list_close(this), S_OK);
        assert!(submitted(&[this]).is_empty());
        assert_eq!(list_reset(this, this, &pipeline), S_OK);
        let first = locked_front(this).recording.clone().unwrap();
        draw(this, 3, 1, 0, 0);
        assert_eq!(list_reset(this, std::ptr::null(), &pipeline), E_INVALIDARG);
        assert!(Arc::ptr_eq(&first, locked_front(this).recording.as_ref().unwrap()));
        assert_eq!(list_reset_x(this, this, &pipeline, 0), S_OK);
        assert!(first.abandoned.load(Acquire));
        let next = locked_front(this).recording.clone().unwrap();
        assert!(!locked_front(this).has_work);
        let lists = submitted(&[this]); // implicit close
        if !larp_tracy::ON && !crate::cardzones::times() {
            assert!(lists.is_empty() && next.done());
        }
        assert_eq!(list_close(this), S_OK);
        assert_eq!(submitted(&[this]), lists);
        assert_eq!(list_reset(this, this, &pipeline), S_OK);
        assert_eq!(Arc::strong_count(&next), 1);
        let last = Arc::downgrade(locked_front(this).recording.as_ref().unwrap());
        drop(list); // unfinished recording
        assert!(last.upgrade().is_none());
        assert_eq!(object::add_ref(&pipeline), 1);
        object::release(&pipeline);
    }
}

#[cfg(test)]
mod chunk_tests {
    use super::*;

    #[test]
    fn fixed_writer_matches_slice_encoding_for_mixed_commands() {
        let mut front = Front::default();
        front.put([CLOSE]);
        assert!(front.words.is_empty());
        front.begin(0, std::ptr::null());
        front.words.shrink_to_fit();
        let mut reference = vec![RESET | (1 << 16), 0];
        let mut emit = |op: u64, args: &[u64]| {
            reference.push(op | (args.len() as u64) << 16);
            reference.extend_from_slice(args);
        };
        for i in 0..20 {
            front.put([TABLE, i, u64::MAX, 0]);
            emit(TABLE, &[i, u64::MAX, 0]);
            front.put([ROOT_VIEW, i << 32, 0, i]);
            emit(ROOT_VIEW, &[i << 32, 0, i]);
            front.put([BARRIER_GROUPS, i, 0]);
            emit(BARRIER_GROUPS, &[i, 0]);
        }
        front.put([CLOSE]);
        emit(CLOSE, &[]);
        assert_eq!(front.words, reference);
        assert!(commands(&front.words).eq(commands(&reference)));
    }

    #[test]
    fn fixed_commands_cross_the_chunk_boundary_as_a_unit() {
        let mut list = super::upload_tests::closed_list();
        let front = list.thin.get_mut().unwrap();
        front.begin(0, std::ptr::null());
        let recording = front.recording.clone().unwrap();
        // Inspect the stream without scheduling a translator.
        held(&recording.inner).scheduled = true;

        let this: This = (&raw mut *list).cast_const().cast();
        let mut expected = vec![RESET | (1 << 16), 0];
        while expected.len() + 2 < chunk() {
            topology(this, 4);
            expected.extend([Plain::TOPOLOGY as u64 | (1 << 16), 4]);
        }
        assert_eq!(recording.handed.load(Acquire), 0);
        draw_indexed(this, 12, 3, 5, -7, 9);
        expected.extend([
            Plain::DRAW_INDEXED as u64 | (5 << 16),
            12,
            3,
            5,
            (-7i32) as u64,
            9,
        ]);
        assert_eq!(recording.handed.load(Acquire), 1);
        graphics_view(this, 6, u64::MAX);
        locked_front(this).close();
        topology(this, 0);
        assert!(locked_front(this).words.is_empty());

        let inner = held(&recording.inner);
        assert_eq!(inner.chunks.len(), 2);
        assert_eq!(inner.chunks[0], expected);
        let decoded: Vec<_> = commands(&inner.chunks[0]).collect();
        assert_eq!(decoded[0], (RESET, &[0][..]));
        assert_eq!(decoded.last(), Some(&(Plain::DRAW_INDEXED as u64, &[12, 3, 5, (-7i32) as u64, 9][..])));
        assert!(decoded[1..decoded.len() - 1].iter().all(|&c| c == (Plain::TOPOLOGY as u64, &[4][..])));
        assert_eq!(commands(&inner.chunks[1]).last(), Some((CLOSE, &[][..])));
        assert_eq!(
            inner.chunks[1],
            [Plain::GRAPHICS_VIEW as u64 | (2 << 16), 6, u64::MAX, CLOSE]
        );
    }

    #[test]
    fn appending_during_translation_preserves_order_and_word_addresses() {
        let mut inner = Inner::default();
        inner.chunks.push(vec![0]);
        let first = inner.next_chunk().unwrap();
        let words = first.as_ptr();
        for i in 1..=128 {
            inner.chunks.push(vec![i]);
        }
        inner.finish_chunk(first);
        for i in 1..=128 {
            let next = inner.next_chunk().unwrap();
            assert_eq!(next, [i]);
            inner.finish_chunk(next);
        }
        assert!(inner.next_chunk().is_none());
        let slots = inner.chunks.as_ptr();
        let kept = inner.take_finished();
        assert_eq!(kept.as_ptr(), slots);
        assert_eq!(kept.len(), 129);
        assert_eq!(kept[0].as_ptr(), words);
        assert_eq!(kept[128], [128]);
        assert!(inner.chunks.is_empty());
        assert_eq!(inner.finished, 0);
    }

    #[test]
    fn close_recycles_only_the_completed_prefix() {
        let mut inner = Inner::default();
        inner.chunks.extend([vec![1], vec![2], vec![3]]);
        let first = inner.next_chunk().unwrap();
        inner.finish_chunk(first);
        assert_eq!(inner.take_finished(), [vec![1]]);
        let second = inner.next_chunk().unwrap();
        assert_eq!(second, [2]);
        inner.finish_chunk(second);
        inner.chunks.push(vec![4]);
        assert_eq!(inner.take_all(), [vec![3], vec![4], vec![2]]);
    }

    #[test]
    fn drop_skips_the_slot_of_a_lost_chunk() {
        let mut inner = Inner::default();
        inner.chunks.extend([vec![1], vec![2], vec![3]]);
        let first = inner.next_chunk().unwrap();
        inner.finish_chunk(first);
        drop(inner.next_chunk().unwrap());
        assert_eq!(inner.take_all(), [vec![3], vec![1]]);
    }

    #[test]
    fn hand_over_counts_nonempty_chunks_across_a_pause() {
        let mut front = Front::default();
        front.begin(0, std::ptr::null());
        let recording = front.recording.clone().unwrap();
        // Reserve the job here so no global worker races either drain.
        held(&recording.inner).scheduled = true;
        let words = front.words.as_ptr();
        front.hand_over();
        front.hand_over();
        assert_eq!(recording.handed.load(Acquire), 1);
        assert!(recording.run(true).is_none());
        assert_eq!(recording.translated.load(Acquire), 1);
        assert!(!recording.done());
        {
            let mut inner = held(&recording.inner);
            assert!(!inner.scheduled && !inner.has_pending());
            assert_eq!(inner.finished, 1);
            assert_eq!(inner.chunks[0].as_ptr(), words);
            assert_eq!(inner.chunks[0][0] & 0xffff, RESET);
            inner.scheduled = true;
        }
        front.close();
        front.close();
        assert_eq!(recording.handed.load(Acquire), 2);
        assert_eq!(recording.translated.load(Acquire), 1);
        assert!(recording.run(false).is_none());
        assert_eq!(recording.translated.load(Acquire), 2);
        assert!(recording.done());
        let inner = held(&recording.inner);
        assert!(inner.closed && !inner.scheduled);
        assert!(inner.chunks.is_empty());
        assert_eq!(inner.finished, 0);
    }
}

#[cfg(test)]
mod table_lock_tests {
    use super::*;

    /// No lock of table `i` is held for writing.
    fn free(i: usize) -> bool {
        LOCKS[i][..lanes()].iter().all(|s| s.0.try_read().is_ok())
    }

    #[test]
    fn a_rewrite_covers_the_inline_lane_and_every_worker_until_drop() {
        const TABLE: usize = 23;
        let rewrite = Rewriting::begin();
        table_writing(TABLE as u32);
        table_writing(TABLE as u32);
        assert_eq!(HELD.with_borrow(Vec::len), lanes());
        for shard in &LOCKS[TABLE][..lanes()] {
            assert!(matches!(shard.0.try_read(), Err(std::sync::TryLockError::WouldBlock)));
        }
        drop(rewrite);
        assert!(free(TABLE));
        assert!(HELD.with_borrow(Vec::is_empty));
    }

    #[test]
    fn a_rewrite_keeps_draws_from_the_tables_it_writes_and_no_others() {
        // Outside a rewrite nothing is taken.
        table_writing(6);
        assert!(free(6));
        let rewrite = Rewriting::begin();
        assert!(free(6) && free(9));
        table_writing(6);
        table_writing(6);
        assert!(!free(6) && free(9));
        // A second table of the same rewrite (a block's setter binding another).
        table_writing(9);
        assert!(!free(6) && !free(9));
        drop(rewrite);
        assert!(free(6) && free(9) && !rewriting());
    }
}

#[cfg(test)]
mod upload_tests {
    use super::super::*;

    pub(super) fn closed_list() -> Box<List> {
        let mut list = boxed(0, std::ptr::null(), Made::Front);
        list.object = Object::new(&NEWER_LIST_FUNCTIONS);
        list.thin.get_mut().unwrap().closed = true;
        list
    }

    /// A list closed (or never recorded) still gets a block, aligned and
    /// kept until its next reset, as without the deferral: the title reads
    /// through the pointer it is given.
    #[test]
    fn a_closed_list_still_gets_an_upload_block() {
        let mut list = closed_list();
        let this: This = (&raw mut *list).cast_const().cast();
        let place = super::allocate_upload(this, 100, 256);
        assert!(!place.is_null());
        assert_eq!(place as usize % 256, 0);
        // SAFETY: 100 bytes were handed out.
        unsafe { std::ptr::write_bytes(place, 0xab, 100) };
        assert_eq!(list.thin.get_mut().unwrap().unrecorded.len(), 1);
        assert!(list.thin.get_mut().unwrap().words.is_empty(), "nothing is written down on a closed list");
    }

    #[test]
    fn reset_and_drop_release_only_unhanded_uploads() {
        use super::{Front, Upload, UPLOAD, RESET};
        use std::sync::Arc;

        let owners = Arc::new(());
        let record = |front: &mut Front| {
            let upload = Box::new(Upload {
                block: vec![0; 64],
                place: 0,
                size: 64,
                _lifetime: Some(owners.clone()),
            });
            front.put([UPLOAD, Box::into_raw(upload) as u64]);
        };
        let mut front = Front::default();
        front.begin(0, std::ptr::null());
        record(&mut front);
        // A payload can look like an upload header. Only visit command boundaries.
        front.put([RESET, UPLOAD | (1 << 16), 0]);
        record(&mut front);
        assert_eq!(Arc::strong_count(&owners), 3);
        front.begin(0, std::ptr::null());
        assert_eq!(Arc::strong_count(&owners), 1);
        record(&mut front);
        drop(front);
        assert_eq!(Arc::strong_count(&owners), 1);
    }

    #[test]
    fn a_worker_still_owns_uploads_after_the_front_is_dropped() {
        let mut list = closed_list();
        list.thin.get_mut().unwrap().begin(0, std::ptr::null());
        let recording = list.thin.get_mut().unwrap().recording.clone().unwrap();
        super::held(&recording.inner).scheduled = true;
        let this: This = (&raw mut *list).cast_const().cast();
        let place = super::allocate_upload(this, 64, 16);
        assert!(!place.is_null());
        list.thin.get_mut().unwrap().hand_over();
        drop(list);
        // No worker was scheduled. Only this drain can take the upload.
        assert!(recording.run(false).is_none());
        assert_eq!(recording.translated.load(std::sync::atomic::Ordering::Acquire), 1);
        let back = recording.back();
        assert!(!back.is_null());
        let back = locked_recording(back);
        let blocks = &back.uploads;
        assert!(blocks.iter().any(|block| {
            let range = block.as_ptr_range();
            range.contains(&place.cast_const()) && range.end as usize - place as usize >= 64
        }));
    }

    #[test]
    fn deferred_recording_pins_com_objects_until_drop() {
        use std::sync::atomic::{AtomicBool, Ordering};
        #[repr(C)]
        struct Dummy {
            object: Object,
            dropped: *const AtomicBool,
        }
        impl Drop for Dummy {
            fn drop(&mut self) {
                unsafe { (*self.dropped).store(true, Ordering::SeqCst) };
            }
        }
        extern "system" fn dummy_release(this: This) -> u32 {
            object::release_boxed::<Dummy>(this)
        }
        static DUMMY_TABLE: Table<8> = {
            let mut f = object::missing_table::<{ object::PIPELINE }, 8>();
            f[2] = dummy_release as *const ();
            Table(f)
        };

        let dropped = AtomicBool::new(false);
        let dummy = Box::into_raw(Box::new(Dummy {
            object: Object::new(&DUMMY_TABLE),
            dropped: &dropped,
        }))
        .cast_const()
        .cast::<Object>();
        object::add_ref(dummy); // title's initial ref = 1

        let mut list = closed_list();
        let this: This = (&raw mut *list).cast_const().cast();
        // Closed list must not retain.
        list.thin.get_mut().unwrap().retain(dummy);
        assert!(list.thin.get_mut().unwrap().refs.is_empty());

        // Begin a recording and bind `dummy` as pipeline.
        list.thin.get_mut().unwrap().begin(0, dummy);
        // Repeated consecutive bind is deduplicated (still 1 retained ref).
        super::set_pipeline(this, dummy);
        assert_eq!(list.thin.get_mut().unwrap().refs.len(), 1);

        // Simulate title releasing its own reference while the deferred recording is still live!
        assert_eq!(dummy_release(dummy), 1);
        assert!(!dropped.load(Ordering::SeqCst), "recording must keep COM object alive");

        // Leaving/dropping the recording must release the pinned ref and free `Dummy`.
        list.thin.get_mut().unwrap().leave();
        assert!(dropped.load(Ordering::SeqCst), "pinned COM object must be released when recording ends");
    }

    #[test]
    fn backs_cache_is_tightly_bounded_well_below_whiskey() {
        // Direct + compute back-list cache stays <= 96 total (NOT Whiskey's 512)
        // so idle back-lists cannot hoard Bind/upload VRAM.
        assert!(super::BACKS_MOST <= 48);
        assert!(super::BACKS_MOST * 2 <= 96);
    }

    #[test]
    fn only_shells_that_hold_nothing_are_kept_past_the_limit() {
        let pools = Default::default();
        let retire = |back: Box<List>| {
            let mut recording = super::Recording::new(0);
            let inner = recording.inner.get_mut().unwrap();
            inner.closed = true;
            inner.back = Box::into_raw(back) as usize;
            recording.retire_back(&pools);
        };
        let kept = || super::held(&pools[usize::from(compute_for(0))]).len();
        for _ in 0..super::BACKS_MOST + 20 {
            let mut back = back_list_boxed(0);
            // Its state was used, or its tables given back.
            back.recorded.get_mut().unwrap().tables_done();
            retire(back);
        }
        assert_eq!(kept(), super::BACKS_MOST);
        for _ in 0..super::BACKS_PRISTINE_MOST {
            let mut back = back_list_boxed(0);
            // A submission took the recording and left a cleared state.
            let list = back.recorded.get_mut().unwrap();
            list.pristine = false;
            list.taken = true;
            drop(list.take_payload());
            retire(back);
        }
        assert_eq!(kept(), super::BACKS_PRISTINE_MOST);
        for addr in super::held(&pools[usize::from(compute_for(0))]).drain(..) {
            // SAFETY: the isolated pool owns each returned shell exactly once.
            unsafe { drop(Box::from_raw(addr as *mut List)) };
        }
    }

    fn drop_and_reclaim_back(back: Box<List>) -> Box<List> {
        let mut recording = super::Recording::new(0);
        let addr = Box::into_raw(back) as usize;
        recording.inner.get_mut().unwrap().back = addr;
        let pools = Default::default();
        recording.retire_back(&pools);
        let back = super::held(&pools[usize::from(compute_for(0))]).pop().unwrap();
        assert_eq!(back, addr);
        // SAFETY: this fixture owns the box again after removing it from BACKS.
        unsafe { Box::from_raw(back as *mut List) }
    }

    #[test]
    fn back_overflow_returns_every_settled_lease_before_discarding_shells() {
        let pools = Default::default();
        for _ in 0..200 {
            let mut recording = super::Recording::new(0);
            let mut back = back_list_boxed(0);
            let list = back.recorded.get_mut().unwrap();
            assert!(list.host.is_none());
            let lease = lease_tests::stub();
            list.host = Some(lease.clone());
            list.closed = true;
            // As the reset that gave it the host does.
            assert!(std::mem::take(&mut list.pristine));
            let inner = recording.inner.get_mut().unwrap();
            inner.closed = true;
            inner.back = Box::into_raw(back) as usize;
            recording.retire_back(&pools);
            // Simulate a final diagnostic borrower. Even a cached shell
            // must relinquish the lease, eligible for IDLE at last drop.
            assert_eq!(Arc::strong_count(&lease), 1);
            assert!(lease.reclaimable.load(super::Relaxed));
        }
        let mut backs = super::held(&pools[usize::from(compute_for(0))]);
        assert_eq!(backs.len(), super::BACKS_MOST);
        for addr in backs.drain(..) {
            // SAFETY: the isolated pool owns each returned shell exactly once.
            let mut shell = unsafe { Box::from_raw(addr as *mut List) };
            assert!(shell.recorded.get_mut().unwrap().host.is_none());
        }
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an isolated D3D12 device and idle pool"]
    fn back_overflow_reuses_the_same_native_list_without_an_allocator() {
        use windows::core::Interface;
        let pools = Default::default();
        let host = crate::host::host().expect("D3D12 host");
        let mut native = Box::new(host.new_closed_list_for(false).unwrap());
        let identity = native.list.as_raw();
        for _ in 0..200 {
            let mut recording = super::Recording::new(0);
            let mut back = back_list_boxed(0);
            native.open();
            let list = back.recorded.get_mut().unwrap();
            list.host = Some(HostLease::new(native));
            list.pristine = false;
            recording.inner.get_mut().unwrap().back = Box::into_raw(back) as usize;
            recording.abandoned.store(true, super::Relaxed);
            recording.retire_back(&pools);
            native = idle_list(false).expect("closed back returned to IDLE");
            assert!(native.released() && native.untouched());
            assert_eq!(native.list.as_raw(), identity);
        }
        let mut backs = super::held(&pools[0]);
        assert_eq!(backs.len(), super::BACKS_MOST);
        for addr in backs.drain(..) {
            // SAFETY: this isolated pool owns each returned shell exactly once.
            unsafe { drop(Box::from_raw(addr as *mut List)) };
        }
    }

    #[test]
    fn recording_drop_cleans_before_pooling() {
        let mut back = closed_list();
        let list = back.recorded.get_mut().unwrap();
        let part = lease_tests::stub();
        let weak = Arc::downgrade(&part);
        list.earlier.push(Part { waits: Vec::new(), host: part });
        list.uploads.push(vec![42]);
        list.gate.push(ValueWait { address: 0, comparison: 8, reference: 0, mask: None });
        let mut back = drop_and_reclaim_back(back);
        let list = back.recorded.get_mut().unwrap();
        assert!(list.earlier.is_empty() && list.uploads.is_empty() && list.gate.is_empty());
        assert!(weak.upgrade().is_none());
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "requires an isolated D3D12 device and registered upload object"]
    fn abandoned_back_releases_allocator_and_returns_constant_slab() {
        let device = crate::host::host().expect("D3D12 host");
        crate::shadow::first_upload_tests::with_object(|bytes| {
            let address = bytes.as_ptr() as u64;
            let shadow = crate::shadow::find(address, 4).unwrap();
            let mut back = closed_list();
            let host = HostLease::new(Box::new(device.new_list().unwrap()));
            let slab = host.card_constants_at(&shadow, address, 4).unwrap();
            assert!(!host.released());
            back.recorded.get_mut().unwrap().host = Some(host);
            let mut back = drop_and_reclaim_back(back);
            assert!(back.recorded.get_mut().unwrap().host.is_none());
            let next = device.new_list().unwrap();
            assert_eq!(next.card_constants_at(&shadow, address, 4).unwrap(), slab);
            next.close();
            next.release();
        });
    }

    #[test]
    fn concurrent_thin_handoff_detach_and_tables_done_share_one_recording() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let mut back = closed_list();
        let addr = (&raw mut *back) as usize;
        let mut front = closed_list();
        front.object = Object::new(&THIN_FUNCTIONS);
        let title = (&raw mut *front) as usize;
        let barrier = std::sync::Barrier::new(4);
        let transfers = AtomicUsize::new(0);
        // Reset only between submissions. The fixture owns the back across
        // generations and simulates a completed translation of each RESET.
        for generation in 0..16 {
            assert_eq!(super::list_reset(title as This, title as This, std::ptr::null()), S_OK);
            {
                let mut data = locked_recording(addr as This);
                data.uploads.push(vec![generation]);
                data.state.set_quad_mask(0x1234);
            }
            {
                let mut front = super::locked_front(title as This);
                front.words.clear();
                front.closed = true;
                let recording = front.recording.as_ref().unwrap();
                recording.back_ptr.store(addr, Ordering::Release);
                recording.done.store(true, Ordering::Release);
            }
            std::thread::scope(|scope| {
                for worker in 0..4 {
                    let barrier = &barrier;
                    let transfers = &transfers;
                    scope.spawn(move || {
                        barrier.wait();
                        for _ in 0..4 {
                            let lists = super::submitted(&[title as This, title as This]);
                            assert_eq!(lists, [addr as This; 2]);
                            assert_eq!(super::submitted_as(title as This), addr as This);
                            if worker < 2 {
                                tables_done(&lists);
                                continue;
                            }
                            if worker == 2 {
                                assert!(detach(&lists).0.is_empty());
                            } else {
                                assert!(detach_parts(&lists).is_empty());
                            }
                            // A hostless fixture cannot swap a D3D12 list. Exercise
                            // the same payload transfer under the production guard.
                            let (uploads, _state) = locked_recording(lists[0]).take_payload();
                            if !uploads.is_empty() {
                                assert_eq!(uploads, [vec![generation]]);
                                transfers.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    });
                }
            });
            assert!(super::locked_front(title as This).submitted);
            assert_eq!(transfers.load(Ordering::Relaxed), generation as usize + 1);
        }
    }

    #[test]
    fn sharded_list_counters_and_direct_translate_accumulate_draws_and_dispatches() {
        // Keep the unwind check in this test so no parallel counter drain
        // can consume its increments.
        let _ = super::super::take_counts();
        let unwound = std::panic::catch_unwind(|| {
            let _counts = ChunkCounts { draws: 7, dispatches: 3 };
            panic!("interrupted translation");
        });
        assert!(unwound.is_err());
        let (draws, dispatches) = super::super::take_counts();
        assert!(draws >= 7 && dispatches >= 3);

        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    let mut front_list = closed_list();
                    front_list.thin.get_mut().unwrap().begin(0, std::ptr::null());
                    let front_this: This = (&raw mut *front_list).cast_const().cast();
                    super::draw(front_this, 3, 1, 0, 0);
                    super::draw_indexed(front_this, 6, 1, 0, 0, 0);
                    super::dispatch_mesh(front_this, 2, 1, 1);
                    super::dispatch(front_this, 4, 1, 1);
                    super::dispatch_x(front_this, 64, 1, 1, super::super::USE_THREAD_DIMENSIONS);
                    let stream = std::mem::take(&mut front_list.thin.get_mut().unwrap().words);

                    let mut back = closed_list();
                    let back_this: This = (&raw mut *back).cast_const().cast();
                    let recording = super::Recording::new(0);

                    barrier.wait();
                    let (calls, closed) = super::translate(back_this, &stream, &recording);
                    assert_eq!(calls, 6); // RESET + 3 draws + 2 dispatches
                    assert!(!closed);
                });
            }
        });
        let (draws, dispatches) = super::super::take_counts();
        assert!(draws >= 12, "expected at least 12 sharded draws across 4 threads, got {draws}");
        assert!(dispatches >= 8, "expected at least 8 sharded dispatches across 4 threads, got {dispatches}");
    }

    #[test]
    fn stack_barrier_groups_round_trips_inline_and_spilled_batches() {
        for group_count in [1usize, 4, 8, 12] {
            let mut list = closed_list();
            list.thin.get_mut().unwrap().begin(0, std::ptr::null());
            list.thin.get_mut().unwrap().words.clear();
            let this: This = (&raw mut *list).cast_const().cast();

            let global_recs: Vec<[u32; 4]> = (0..group_count)
                .map(|i| [i as u32, (i as u32) + 1, 0x10, 0x20])
                .collect();
            let groups: Vec<super::Group> = global_recs
                .iter()
                .map(|rec| super::Group {
                    kind: 0, // global barrier (16 bytes)
                    count: 1,
                    records: rec.as_ptr().cast(),
                })
                .collect();
            super::barrier_groups(this, group_count as u32, groups.as_ptr().cast());
            let stream = std::mem::take(&mut list.thin.get_mut().unwrap().words);

            let cmds: Vec<_> = super::commands(&stream).collect();
            assert_eq!(cmds.len(), 1);
            let (op, w) = cmds[0];
            assert_eq!(op, super::BARRIER_GROUPS);
            assert_eq!(w[0], group_count as u64);
            assert_eq!(w[1], 1);
            for k in 0..group_count {
                let head = w[2 + k];
                assert_eq!(head as u32, 0);
                assert_eq!((head >> 32) as u32, 1);
            }

            // Translate on a hostless back list (verifies SmallVec decode without panic/OOB).
            let mut back = closed_list();
            let back_this: This = (&raw mut *back).cast_const().cast();
            let recording = super::Recording::new(0);
            let (calls, closed) = super::translate(back_this, &stream, &recording);
            assert_eq!(calls, 1);
            assert!(!closed);
        }
    }
}

/// Title recordings that share a host list ([`carriers`]): how they are
/// placed, held, chained and named. The recordings hold draws with no
/// pipeline bound, which record nothing, so a run is a host list of resets
/// and closes where there is a host device and none at all where there is
/// not; a test says nothing that depends on which.
#[cfg(test)]
mod carrier_tests {
    use super::carriers::{Limits, Run, Slot, plan};
    use super::*;

    /// No size in the way: only the order and what stands alone decide.
    const WIDE: Limits = Limits { small_words: CHUNK, max_words: 1 << 20, max_segments: 1024, run_words: 1 << 20 };
    const NULL: This = std::ptr::null();

    fn free(words: u64) -> Slot {
        Slot::Free { words, kind: 0 }
    }

    fn tail(words: u64) -> Slot {
        Slot::Tail { words, kind: 0 }
    }

    fn run(onto: Option<usize>, slots: &[usize]) -> Run {
        Run { onto, slots: slots.to_vec() }
    }

    /// A recording as the title's close leaves it with the switch on: reset,
    /// `draws` draws, closed, and held for its submission (8 words with one).
    fn held_recording(draws: usize) -> Arc<Recording> {
        let mut front = Front::default();
        front.begin(0, NULL);
        for _ in 0..draws {
            front.put([plain_op::DRAW, 3, 1, 0, 0]);
        }
        front.close_holding(Some(CHUNK));
        // (Submitted: the front's end does not let go of it.)
        front.submitted = true;
        let recording = front.recording.clone().unwrap();
        assert!(held(&recording.inner).held);
        recording
    }

    fn slots_of(recordings: &[Arc<Recording>]) -> Vec<Option<Arc<Recording>>> {
        recordings.iter().cloned().map(Some).collect()
    }

    /// [`Batch::place`] by the submission numbered `placer`, with no list
    /// left open anywhere (there is no host list to leave open).
    fn place(slots: &[Option<Arc<Recording>>], placer: u64, queue: &Mutex<ReadyQueue>) -> Placed {
        let no_tail = |_: This| -> bool { panic!("no list of ours is looked at") };
        Batch::place(slots, placer, &WIDE, 1, queue, |_| false, no_tail, &Order::taken())
    }

    /// The lists a submission may name now, in its order.
    fn named(slots: &[Option<Arc<Recording>>], placed: &Placed) -> Vec<This> {
        let (mut out, mut cursor) = (vec![NULL; slots.len()], Prefix::default());
        assert!(!cursor.advance(slots, placed, &mut out, false));
        out.truncate(cursor.written);
        out
    }

    #[test]
    fn plan_joins_neighbours_in_order_and_never_past_a_list_that_stands_alone() {
        // A list recorded directly, one a thread is at, one named twice, one
        // with a wait or a write a queue waits for: all `Alone`.
        let slots = [free(10), free(20), Slot::Alone, free(30), Slot::Empty, free(40), Slot::Alone, Slot::Alone, free(50)];
        let runs = plan(&slots, &WIDE, 1);
        assert_eq!(runs, [run(None, &[0, 1]), run(None, &[3, 5]), run(None, &[8])]);
        // Every free recording once, in the submission's order.
        let placed: Vec<usize> = runs.iter().flat_map(|r| r.slots.iter().copied()).collect();
        assert_eq!(placed, [0, 1, 3, 5, 8]);
        // Lists of different queues' kinds never share one.
        let compute = Slot::Free { words: 1, kind: 2 };
        assert_eq!(plan(&[free(1), compute, compute, free(1)], &WIDE, 1), [
            run(None, &[0]),
            run(None, &[1, 2]),
            run(None, &[3])
        ]);
        // Nothing free, nothing placed.
        assert!(plan(&[Slot::Alone, Slot::Empty, tail(5)], &WIDE, 4).is_empty());
        assert!(plan(&[], &WIDE, 1).is_empty());
    }

    #[test]
    fn plan_goes_on_in_an_open_list_only_right_behind_it() {
        assert_eq!(plan(&[tail(100), free(10), free(20)], &WIDE, 1), [run(Some(0), &[1, 2])]);
        // A recording that holds nothing has no list and parts nothing.
        assert_eq!(plan(&[tail(100), Slot::Empty, free(10)], &WIDE, 1), [run(Some(0), &[2])]);
        // A list between them does: the order of the lists is the submission's.
        assert_eq!(plan(&[tail(100), Slot::Alone, free(10)], &WIDE, 1), [run(None, &[2])]);
        assert_eq!(plan(&[tail(100), tail(100), free(10)], &WIDE, 1), [run(Some(1), &[2])]);
        assert_eq!(plan(&[tail(100), Slot::Free { words: 10, kind: 2 }], &WIDE, 1), [run(None, &[1])]);
        // An open list ends the run before it and takes the one after it.
        assert_eq!(plan(&[free(1), tail(9), free(2), free(3)], &WIDE, 1), [run(None, &[0]), run(Some(1), &[2, 3])]);
        // Taken once: the second run after it opens its own.
        let parted = Limits { max_segments: 2, ..WIDE };
        assert_eq!(plan(&[tail(1), free(1), free(1)], &parted, 1), [run(Some(0), &[1]), run(None, &[2])]);
    }

    #[test]
    fn plan_caps_the_words_and_recordings_of_one_host_list() {
        let capped = Limits { max_words: 1000, max_segments: 3, ..WIDE };
        assert_eq!(plan(&[free(400), free(400), free(400)], &capped, 1), [run(None, &[0, 1]), run(None, &[2])]);
        assert_eq!(plan(&[free(1); 7], &capped, 1), [run(None, &[0, 1, 2]), run(None, &[3, 4, 5]), run(None, &[6])]);
        // What an open list holds already counts, and so does its recording.
        assert_eq!(plan(&[tail(700), free(200), free(200)], &capped, 1), [run(Some(0), &[1]), run(None, &[2])]);
        assert_eq!(plan(&[tail(990), free(200)], &capped, 1), [run(None, &[1])]);
        assert_eq!(plan(&[tail(1), free(1), free(1), free(1)], &capped, 1), [run(Some(0), &[1, 2]), run(None, &[3])]);
        // One larger than a list takes still gets a list, with nothing else.
        assert_eq!(plan(&[free(5000), free(1)], &capped, 1), [run(None, &[0]), run(None, &[1])]);
        // One recording a list: none shares, none goes on in another's.
        let single = Limits { max_segments: 1, ..WIDE };
        assert_eq!(plan(&[tail(1), free(1), free(1)], &single, 1), [run(None, &[1]), run(None, &[2])]);
    }

    #[test]
    fn plan_shares_a_long_run_out_among_the_threads_by_words() {
        let slots = [free(100); 8];
        let limits = Limits { run_words: 100, ..WIDE };
        // Four threads, 800 words: 200 each, in the submission's order.
        assert_eq!(plan(&slots, &limits, 4), [
            run(None, &[0, 1]),
            run(None, &[2, 3]),
            run(None, &[4, 5]),
            run(None, &[6, 7])
        ]);
        // One thread (none counts as one): one list.
        for parts in [0, 1] {
            assert_eq!(plan(&slots, &limits, parts), [run(None, &[0, 1, 2, 3, 4, 5, 6, 7])]);
        }
        // Not shared out below what a list of its own is worth.
        let limits = Limits { run_words: 500, ..WIDE };
        assert_eq!(plan(&slots, &limits, 4), [run(None, &[0, 1, 2, 3, 4]), run(None, &[5, 6, 7])]);
        // Never more in a list than a list takes, however few the threads.
        let limits = Limits { max_words: 300, ..WIDE };
        assert_eq!(plan(&slots, &limits, 1), [run(None, &[0, 1, 2]), run(None, &[3, 4, 5]), run(None, &[6, 7])]);
    }

    #[test]
    fn limits_default_to_a_chunk_held_and_bounded_lists_and_are_clamped() {
        let asked = |pairs: &'static [(&'static str, &'static str)]| {
            Limits::from(move |name| pairs.iter().find(|(key, _)| *key == name).map(|(_, value)| (*value).to_owned()))
        };
        let defaults = asked(&[]);
        assert_eq!(defaults, Limits::DEFAULT);
        assert_eq!(defaults.small_words, CHUNK, "what the title closes before its first hand-over");
        assert!((256..=512).contains(&defaults.small_words));
        assert!(defaults.max_words >= CHUNK as u64 && defaults.max_segments > 1);
        assert_eq!(asked(&[("LARP_CARRIER_SMALL_WORDS", " 256 ")]).small_words, 256);
        // A longer recording was handed over at its first chunk: none is held past one.
        assert_eq!(asked(&[("LARP_CARRIER_SMALL_WORDS", "4096")]).small_words, CHUNK);
        assert_eq!(asked(&[("LARP_CARRIER_SMALL_WORDS", "0")]).small_words, 0);
        assert_eq!(asked(&[("LARP_CARRIER_SMALL_WORDS", "many")]).small_words, CHUNK);
        assert_eq!(asked(&[("LARP_CARRIER_MAX_WORDS", "1")]).max_words, CHUNK as u64);
        assert_eq!(asked(&[("LARP_CARRIER_MAX_WORDS", "4096")]).max_words, 4096);
        assert_eq!(asked(&[("LARP_CARRIER_MAX_WORDS", "99999999999")]).max_words, 1 << 20);
        assert_eq!(asked(&[("LARP_CARRIER_MAX_SEGMENTS", "0")]).max_segments, 1);
        assert_eq!(asked(&[("LARP_CARRIER_MAX_SEGMENTS", "8")]).max_segments, 8);
        assert_eq!(asked(&[("LARP_CARRIER_RUN_WORDS", "0")]).run_words, 1);
        assert_eq!(asked(&[("LARP_CARRIER_RUN_WORDS", "768")]).run_words, 768);
    }

    #[test]
    fn waits_setup_syncs_and_waited_value_writes_keep_a_recording_alone() {
        let never = |_: u64, _: usize| false;
        let always = |_: u64, _: usize| true;
        // A wait for a memory value (the list is cut there) and a wait for
        // earlier work (run again with the list): whatever memory they name.
        for op in [plain_op::WAIT_VALUE, plain_op::WAIT_VALUE64, plain_op::SYNC_WAIT] {
            assert!(carrier_breaker(op, &[0x1000, 0, 0, 0, 0], never), "{op}");
        }
        // A bottom-of-pipe value: only where a wait has named its memory.
        assert!(carrier_breaker(plain_op::WRITE32, &[0x1000, 7, 0, 0], |a, bytes| (a, bytes) == (0x1000, 4)));
        assert!(carrier_breaker(plain_op::WRITE64, &[0x1000, 7, 0, 0], |a, bytes| (a, bytes) == (0x1000, 8)));
        assert!(!carrier_breaker(plain_op::WRITE32, &[0x1000, 7, 0, 0], never));
        assert!(!carrier_breaker(plain_op::WRITE64, &[0x1000, 7, 0, 0], never));
        // The clocks count when their flight has run, waited for or not.
        for clock in [1, 2] {
            assert!(!carrier_breaker(plain_op::WRITE64, &[0x1000, 0, 0, clock], always));
        }
        // Nothing else: draws, copies, barriers, queries, the cache sync.
        for op in [
            plain_op::DRAW, plain_op::DRAW_INDEXED, plain_op::DISPATCH, plain_op::COPY_BUFFER, plain_op::BEGIN_QUERY,
            plain_op::EXECUTE_INDIRECT, plain_op::SYNC_CACHE, RESET, CLOSE, BARRIER, BARRIER_GROUPS, TARGETS, UPLOAD,
        ] {
            assert!(!carrier_breaker(op, &[1, 2, 3, 4, 5, 6], always), "{op}");
        }
        // The call that records one marks its recording, at the call.
        let mut front = Front::default();
        front.begin(0, NULL);
        let recording = front.recording.clone().unwrap();
        front.put([plain_op::DRAW, 3, 1, 0, 0]);
        front.put([plain_op::WRITE64, 0x1000, 0, 0, 1]);
        front.put([plain_op::WRITE32, 0, 5, 0, 0]);
        assert!(!recording.solo.load(Relaxed));
        front.put([plain_op::WAIT_VALUE, 0x1000, 3, 1, 0, 0]);
        assert!(recording.solo.load(Relaxed));
        // And the next recording of the list starts unmarked.
        front.begin(0, NULL);
        assert!(!front.recording.as_ref().unwrap().solo.load(Relaxed));
    }

    #[test]
    fn a_small_closed_recording_is_held_whole_until_it_is_needed() {
        let mut front = Front::default();
        front.begin(0, NULL);
        let recording = front.recording.clone().unwrap();
        front.put([plain_op::DRAW, 3, 1, 0, 0]);
        front.close_holding(Some(CHUNK));
        {
            let inner = held(&recording.inner);
            assert!(inner.held && !inner.scheduled && inner.back == 0);
            assert_eq!(inner.chunks.len(), 1);
        }
        assert_eq!((recording.handed.load(Acquire), recording.handed_words.load(Acquire)), (1, 8));
        assert!(!recording.done() && front.words.is_empty());
        assert!(!held(&READY).queue.iter().any(|r| Arc::ptr_eq(r, &recording)), "no thread is told");
        // The first to need it takes it, once, and translates it whole.
        assert!(recording.claim());
        assert!(!recording.claim());
        assert!(!held(&recording.inner).held && held(&recording.inner).scheduled);
        assert!(recording.run(false).is_none() && recording.done());

        // Past the size, or with nothing held: to the threads, as before.
        for hold in [None, Some(7), Some(0)] {
            let mut front = Front::default();
            front.begin(0, NULL);
            let recording = front.recording.clone().unwrap();
            // (Taken already: the hand-over queues nothing.)
            held(&recording.inner).scheduled = true;
            front.put([plain_op::DRAW, 3, 1, 0, 0]);
            front.close_holding(hold);
            assert!(!held(&recording.inner).held, "{hold:?}");
            assert_eq!(recording.handed.load(Acquire), 1);
            assert!(recording.run(false).is_none() && recording.done());
        }
        // One a thread has begun stays that thread's.
        let mut front = Front::default();
        front.begin(0, NULL);
        let recording = front.recording.clone().unwrap();
        held(&recording.inner).scheduled = true;
        front.put([plain_op::DRAW, 3, 1, 0, 0]);
        front.hand_over();
        front.put([plain_op::DRAW, 3, 1, 0, 0]);
        front.close_holding(Some(CHUNK));
        assert!(!held(&recording.inner).held);
        assert_eq!(recording.handed.load(Acquire), 2);
        assert!(recording.run(false).is_none() && recording.done());
        // One that holds nothing is left out altogether, as before.
        if !larp_tracy::ON && !crate::cardzones::times() {
            let mut front = Front::default();
            front.begin(0, NULL);
            let recording = front.recording.clone().unwrap();
            front.close_holding(Some(CHUNK));
            assert!(recording.done() && recording.back().is_null() && !held(&recording.inner).held);
        }
    }

    #[test]
    fn a_held_recording_never_submitted_gives_back_what_its_words_name() {
        let owners = Arc::new(());
        let mut front = Front::default();
        front.begin(0, NULL);
        let upload = Box::new(Upload { block: vec![0; 64], place: 0, size: 64, _lifetime: Some(owners.clone()) });
        front.put([UPLOAD, Box::into_raw(upload) as u64]);
        front.put([plain_op::DRAW, 3, 1, 0, 0]);
        front.close_holding(Some(CHUNK));
        assert_eq!(Arc::strong_count(&owners), 2);
        // The title resets the list: no thread ever took the recording.
        front.begin(0, NULL);
        assert_eq!(Arc::strong_count(&owners), 1);
        // One that is translated gives its block to the list of ours.
        let upload = Box::new(Upload { block: vec![0; 64], place: 0, size: 64, _lifetime: Some(owners.clone()) });
        front.put([UPLOAD, Box::into_raw(upload) as u64]);
        front.put([plain_op::DRAW, 3, 1, 0, 0]);
        front.close_holding(Some(CHUNK));
        let recording = front.recording.clone().unwrap();
        assert!(recording.claim() && recording.run(false).is_none());
        drop((front, recording));
        assert_eq!(Arc::strong_count(&owners), 1);
    }

    #[test]
    fn placing_chains_each_run_queues_its_first_and_leaves_the_others_alone() {
        let queue = Mutex::new(ReadyQueue::new());
        let recs: Vec<_> = (0..7).map(|_| held_recording(1)).collect();
        // A wait in it; and one the submission names twice (a repeat).
        recs[2].solo.store(true, Relaxed);
        let slots = vec![
            Some(recs[0].clone()),
            Some(recs[1].clone()),
            Some(recs[2].clone()),
            // A list recorded directly.
            None,
            Some(recs[3].clone()),
            Some(recs[4].clone()),
            Some(recs[5].clone()),
            Some(recs[5].clone()),
        ];
        let placed = place(&slots, 7, &queue);
        assert!(placed.on && placed.waits.is_empty());
        assert_eq!(placed.follows, [false, true, false, false, false, true, false, false]);
        assert_eq!(placed.free_words, 4 * 8);
        assert!(placed.seal.is_empty());
        // Each is this submission's to place, and no other's.
        assert!(recs[..6].iter().all(|r| r.placer.load(Acquire) == 7));
        // A list is whole when the last recording placed in it is translated.
        for (i, last) in [(0, 1), (1, 1), (3, 4), (4, 4)] {
            assert!(Arc::ptr_eq(&held(&recs[i].inner).group_last.upgrade().unwrap(), &recs[last]), "{i}");
            assert!(!recs[i].group_done());
        }
        assert!(recs[2].group_done() && recs[5].group_done());
        let chain = |i: usize| held(&recs[i].inner).chain.clone();
        assert!(Arc::ptr_eq(&chain(0).unwrap(), &recs[1]) && Arc::ptr_eq(&chain(3).unwrap(), &recs[4]));
        assert!([1, 2, 4, 5].iter().all(|&i| chain(i).is_none()));
        // The close of one with another behind it leaves the list open.
        let continues: Vec<bool> = recs.iter().map(|r| r.continues.load(Acquire)).collect();
        assert_eq!(continues, [true, false, false, true, false, false, false]);
        assert_eq!(recs.iter().map(|r| r.close_as() == Close::Segment).collect::<Vec<_>>(), continues);
        assert_eq!((recs[0].chain_words.load(Relaxed), recs[0].remaining_work()), (8, 16));
        assert_eq!((recs[1].chain_words.load(Relaxed), recs[1].remaining_work()), (0, 8));
        for rec in &recs[..6] {
            let inner = held(&rec.inner);
            assert!(rec.planned.load(Acquire) && !inner.held && inner.scheduled);
            // (Only a run behind a list translated before is given that one.)
            assert!(inner.carrier.is_none());
        }
        // One job a run, then the ones alone, the repeat once.
        let queued: Vec<_> = held(&queue).queue.iter().cloned().collect();
        assert_eq!(queued.len(), 4);
        for (job, i) in queued.iter().zip([0, 3, 2, 5]) {
            assert!(Arc::ptr_eq(job, &recs[i]), "{i}");
        }
        // Not of this submission: still held for its own.
        assert!(held(&recs[6].inner).held && !recs[6].planned.load(Acquire));
        assert_eq!(recs[6].placer.load(Acquire), 0);
    }

    #[test]
    fn placing_takes_back_what_no_thread_has_begun_and_leaves_what_one_has() {
        let queue = Mutex::new(ReadyQueue::new());
        // Handed to the threads at its first chunk (not held), not begun.
        let queued = held_recording(1);
        held(&queued.inner).held = false;
        held(&queued.inner).scheduled = true;
        // Another submission's, in the same queue.
        let other = held_recording(1);
        // Being translated: taken off the queue by its thread.
        let begun = held_recording(1);
        held(&begun.inner).held = false;
        held(&begun.inner).scheduled = true;
        held(&queue).queue.extend([queued.clone(), other.clone()]);
        let small = held_recording(1);
        let slots = slots_of(&[small.clone(), queued.clone(), begun.clone()]);
        let placed = place(&slots, 1, &queue);
        // The two no thread has share a list; the third is its thread's.
        assert_eq!(placed.follows, [false, true, false]);
        assert!(held(&begun.inner).chain.is_none() && !begun.continues.load(Acquire));
        let left: Vec<_> = held(&queue).queue.iter().cloned().collect();
        assert_eq!(left.len(), 2);
        assert!(Arc::ptr_eq(&left[0], &other) && Arc::ptr_eq(&left[1], &small));
        assert!(!other.planned.load(Acquire));
    }

    #[test]
    fn a_run_is_translated_in_order_into_one_list_that_its_submission_names_once() {
        let queue = Mutex::new(ReadyQueue::new());
        let recs: Vec<_> = (0..4).map(|_| held_recording(2)).collect();
        recs[3].solo.store(true, Relaxed);
        let slots = slots_of(&recs);
        let placed = place(&slots, 1, &queue);
        let first = held(&queue).queue.pop_front().unwrap();
        assert!(Arc::ptr_eq(&first, &recs[0]));
        let mut out = vec![NULL; 4];
        let mut cursor = Prefix::default();
        assert!(!cursor.advance(&slots, &placed, &mut out, true));
        assert_eq!((cursor.next, cursor.written), (0, 0));
        // One thread takes the run: each recording after the one before it.
        first.run_guarded();
        assert!(recs[..3].iter().all(|r| r.done()) && !recs[3].done());
        let back = recs[0].back();
        assert!(!back.is_null() && recs[1].back() == back && recs[2].back() == back);
        assert_eq!(recs.iter().map(|r| r.appended.load(Acquire)).collect::<Vec<_>>(), [false, true, true, false]);
        // The first owns the list; the others name it and keep it alive.
        assert_eq!(held(&recs[0].inner).back, back as usize);
        for rec in &recs[1..3] {
            let inner = held(&rec.inner);
            assert_eq!(inner.back, 0);
            assert!(Arc::ptr_eq(inner.carrier.as_ref().unwrap(), &recs[0]));
        }
        // The submission names it once, at its first recording's place.
        assert!(!cursor.advance(&slots, &placed, &mut out, true));
        assert_eq!((cursor.next, cursor.written), (3, 1));
        assert_eq!(out[0], back);
        // The one that stands alone has a list of its own, behind it.
        let alone = held(&queue).queue.pop_front().unwrap();
        assert!(Arc::ptr_eq(&alone, &recs[3]) && held(&queue).queue.is_empty());
        alone.run_guarded();
        assert!(!cursor.advance(&slots, &placed, &mut out, false));
        out.truncate(cursor.written);
        assert_eq!(out, [back, recs[3].back()]);
        assert_ne!(recs[3].back(), back);
    }

    #[test]
    fn a_carrier_is_named_only_once_all_of_it_is_translated() {
        let backs: Vec<_> = (0..3).map(|_| super::upload_tests::closed_list()).collect();
        let back = |i: usize| (&raw const *backs[i]).cast::<Object>();
        let recs: Vec<_> = (0..4).map(|_| Arc::new(Recording::new(0))).collect();
        let slots = slots_of(&recs);
        // 0 to 2 placed in one list (0's), 3 in its own.
        let placed = Placed { on: true, follows: vec![false, true, true, false], ..Placed::apart() };
        for rec in &recs[..3] {
            held(&rec.inner).group_last = Arc::downgrade(&recs[2]);
        }
        // (The fixture owns the lists: only their pointers are published.)
        let finish = |i: usize, list: This, appended: bool| {
            recs[i].back_ptr.store(list as usize, Release);
            recs[i].appended.store(appended, Release);
            recs[i].done.store(true, Release);
        };
        let mut out = vec![NULL; 4];
        let mut cursor = Prefix::default();
        // Its first recording is translated, the others are not: nothing
        // is named, for the list is still open.
        finish(0, back(0), false);
        assert!(!recs[0].group_done());
        assert!(!cursor.advance(&slots, &placed, &mut out, true));
        assert_eq!((cursor.next, cursor.written), (0, 0));
        finish(1, back(0), true);
        assert!(!cursor.advance(&slots, &placed, &mut out, true));
        assert_eq!(cursor.written, 0);
        finish(2, back(0), true);
        assert!(recs[0].group_done());
        assert!(!cursor.advance(&slots, &placed, &mut out, true));
        assert_eq!((cursor.next, cursor.written), (3, 1));
        finish(3, back(1), false);
        assert_eq!(named(&slots, &placed), [back(0), back(1)]);

        // One placed behind another that had to open its own list (the
        // carrier was parted before it) names that list, in its place.
        finish(2, back(2), false);
        assert_eq!(named(&slots, &placed), [back(0), back(2), back(1)]);

        // Every recording apart: nothing of the placing is looked at, and
        // each slot names its own list, as before.
        assert_eq!(named(&slots, &Placed::apart()), [back(0), back(0), back(2), back(1)]);
    }

    /// With nothing placed a submission takes no memory for the placing.
    #[test]
    fn a_submission_that_places_nothing_allocates_nothing_for_it() {
        let apart = Placed::apart();
        assert!(!apart.on && !apart.follows(0) && !apart.follows(usize::MAX) && !apart.waits_at(0));
        assert_eq!((apart.follows.capacity(), apart.seal.capacity(), apart.waits.capacity()), (0, 0, 0));
    }

    /// The title submits a list again while its first submission is still
    /// queued: the second leaves the first's chain and its place among the
    /// queued alone, and names the list only once the first is through.
    #[test]
    fn a_second_submission_leaves_a_queued_chain_to_the_one_that_placed_it() {
        let queue = Mutex::new(ReadyQueue::new());
        let recs: Vec<_> = (0..3).map(|_| held_recording(1)).collect();
        let first = slots_of(&recs);
        let placed = place(&first, 1, &queue);
        assert_eq!(placed.follows, [false, true, true]);
        // The head of the chain again, with one of its own.
        let own = held_recording(1);
        let second = slots_of(&[recs[0].clone(), own.clone()]);
        let mut repeat = place(&second, 2, &queue);
        assert_eq!(repeat.waits, [(0, 1)]);
        assert_eq!(repeat.follows, [false, false]);
        // Nothing of the first's changed: its owner, its chain, its place.
        assert_eq!((recs[0].placer.load(Acquire), own.placer.load(Acquire)), (1, 2));
        assert!(Arc::ptr_eq(held(&recs[0].inner).chain.as_ref().unwrap(), &recs[1]));
        assert!(Arc::ptr_eq(held(&recs[1].inner).chain.as_ref().unwrap(), &recs[2]));
        assert!(recs[0].continues.load(Acquire) && held(&own.inner).chain.is_none());
        let queued: Vec<_> = held(&queue).queue.iter().cloned().collect();
        assert_eq!(queued.len(), 2);
        assert!(Arc::ptr_eq(&queued[0], &recs[0]) && Arc::ptr_eq(&queued[1], &own));
        // The first submission's list, whole.
        held(&queue).queue.pop_front().unwrap().run_guarded();
        assert!(recs.iter().all(|r| r.done() && r.back() == recs[0].back()));
        assert_eq!(named(&first, &placed), [recs[0].back()]);
        // Translated, but the first is not through with it: not named yet.
        repeat.settle(&second);
        assert_eq!(repeat.waits, [(0, 1)]);
        assert!(named(&second, &repeat).is_empty());
        let mut placer = 1;
        release_placed(&first, &mut placer);
        assert_eq!((placer, recs[0].placer.load(Acquire)), (0, 0));
        repeat.settle(&second);
        assert!(repeat.waits.is_empty());
        assert_eq!(named(&second, &repeat), [recs[0].back()]);
        held(&queue).queue.pop_front().unwrap().run_guarded();
        assert_eq!(named(&second, &repeat), [recs[0].back(), own.back()]);
        // Letting go twice, or of another's, changes nothing.
        let mut other = 1;
        release_placed(&second, &mut other);
        assert_eq!(own.placer.load(Acquire), 2);
    }

    /// The same while a thread is in the middle of the first's chain.
    #[test]
    fn a_second_submission_waits_for_the_whole_list_of_a_follower_being_translated() {
        let queue = Mutex::new(ReadyQueue::new());
        let recs: Vec<_> = (0..3).map(|_| held_recording(1)).collect();
        let first = slots_of(&recs);
        let _placed = place(&first, 1, &queue);
        // A thread has taken the chain and is at its first recording.
        let head = held(&queue).queue.pop_front().unwrap();
        // The middle one again, and the last: neither is this one's.
        let second = slots_of(&[recs[1].clone(), recs[2].clone()]);
        let mut repeat = place(&second, 2, &queue);
        assert_eq!(repeat.waits, [(0, 1), (1, 1)]);
        assert!(held(&queue).queue.is_empty(), "nothing of it is queued a second time");
        assert!(Arc::ptr_eq(held(&recs[1].inner).chain.as_ref().unwrap(), &recs[2]));
        assert!(recs[1].continues.load(Acquire) && !recs[2].continues.load(Acquire));
        assert!(!held(&recs[1].inner).held && recs[1].placer.load(Acquire) == 1);
        // The thread goes on to the end of the chain, undisturbed.
        head.run_guarded();
        assert_eq!(recs.iter().map(|r| r.appended.load(Acquire)).collect::<Vec<_>>(), [false, true, true]);
        assert!(recs.iter().all(|r| r.back() == recs[0].back()));
        repeat.settle(&second);
        assert_eq!(repeat.waits.len(), 2);
        assert!(named(&second, &repeat).is_empty());
        // The first let go of unfinished would not be enough either: the
        // list has to be whole. Here it is, and the first is through.
        let mut placer = 1;
        release_placed(&first, &mut placer);
        repeat.settle(&second);
        assert!(repeat.waits.is_empty());
        // Each naming names the list both are in, as a repeat does.
        assert_eq!(named(&second, &repeat), [recs[0].back(), recs[0].back()]);
    }

    /// A second submission's wait, whole: with everything translated it
    /// still names nothing while the submission that placed a recording of
    /// its is not through with it, and is told when that one lets go.
    #[test]
    fn a_submission_waits_for_the_one_that_placed_its_recording_before_it_names_the_list() {
        let queue = Mutex::new(ReadyQueue::new());
        let recs: Vec<_> = (0..3).map(|_| held_recording(1)).collect();
        let first = slots_of(&recs);
        let _placed = place(&first, 1, &queue);
        // The last of the first's chain again, and one of its own.
        let own = held_recording(1);
        let second = slots_of(&[recs[2].clone(), own.clone()]);
        let repeat = place(&second, 2, &queue);
        assert_eq!(repeat.waits, [(0, 1)]);
        // Each thread translates what it took: the chain, then the other.
        while let Some(job) = { held(&queue).queue.pop_front() } {
            job.run_guarded();
        }
        assert!(recs.iter().chain([&own]).all(|r| r.done()));
        let mut batch = Batch {
            out: vec![NULL; 2],
            slots: second.clone(),
            pending: Vec::new(),
            priority: None,
            placed: repeat,
            placer: 2,
            lists: 2,
            began: std::time::Instant::now(),
            closed_us: 0,
        };
        let (named, lists) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let out = batch.finish(None::<fn(&[This])>, false);
                named.send(out.iter().map(|&list| list as usize).collect::<Vec<_>>()).unwrap();
            });
            // The first submission still has the list.
            assert!(lists.recv_timeout(std::time::Duration::from_millis(150)).is_err());
            let mut placer = 1;
            release_placed(&first, &mut placer);
            let out = lists.recv_timeout(std::time::Duration::from_secs(20)).expect("told when the first let go");
            assert_eq!(out, [recs[0].back() as usize, own.back() as usize]);
        });
        // Dropped with its thread's end, as when its lists are taken: only
        // then are its own another's to place.
        assert_eq!((own.placer.load(Acquire), recs[2].placer.load(Acquire)), (0, 0));
    }

    /// Two submissions at once that name the same two recordings, each in
    /// the other's order: one takes both and the other waits for it. Never a
    /// recording each, which neither wait would survive.
    #[test]
    fn two_submissions_at_once_never_take_a_recording_each_of_the_others() {
        // A turn is one submission's: no other places while it is held.
        {
            let turn = Order::taken();
            assert!(PLACING.try_lock().is_err());
            drop(turn);
        }
        for round in 0..48 {
            let queue = Mutex::new(ReadyQueue::new());
            let (a, b) = (held_recording(1), held_recording(1));
            let ab = slots_of(&[a.clone(), b.clone()]);
            let ba = slots_of(&[b.clone(), a.clone()]);
            let start = std::sync::Barrier::new(2);
            let (mut first, mut second) = std::thread::scope(|scope| {
                let one = scope.spawn(|| {
                    start.wait();
                    place(&ab, 1, &queue)
                });
                let two = scope.spawn(|| {
                    start.wait();
                    place(&ba, 2, &queue)
                });
                (one.join().unwrap(), two.join().unwrap())
            });
            let placer = a.placer.load(Acquire);
            assert!(placer == 1 || placer == 2, "round {round}");
            assert_eq!(b.placer.load(Acquire), placer, "round {round}: a recording each");
            let (mine, others, theirs) = if placer == 1 { (&mut first, &mut second, &ba) } else { (&mut second, &mut first, &ab) };
            // The one that has them waits for nobody, so it is finished.
            assert!(mine.waits.is_empty());
            assert_eq!(others.waits, [(0, placer), (1, placer)], "round {round}");
            // And with it the other's wait ends.
            while let Some(job) = { held(&queue).queue.pop_front() } {
                job.run_guarded();
            }
            let mut through = placer;
            release_placed(&ab, &mut through);
            others.settle(theirs);
            assert!(others.waits.is_empty());
            assert_eq!(named(theirs, others).len(), 2);
        }
    }

    /// With submissions finished one after the other on another thread, a
    /// submission keeps its turn from its placing until it is in that line.
    /// So the next one, which may wait for it, is placed and joins the line
    /// behind it, never placed second and queued first.
    #[test]
    fn a_submission_is_placed_only_once_the_one_before_it_is_in_the_line() {
        let queue = Mutex::new(ReadyQueue::new());
        let shared = held_recording(1);
        let (x, y) = (slots_of(&[shared.clone()]), slots_of(&[shared.clone()]));
        // The line of submissions, as they join it, and what happened when.
        let line = Mutex::new(Vec::new());
        let events = Mutex::new(Vec::new());
        let (at_the_door, door) = std::sync::mpsc::channel();
        let no_tail = |_: This| -> bool { panic!("no list of ours is looked at") };
        let (placed_x, placed_y) = std::thread::scope(|scope| {
            let turn = Order::taken();
            let placed_x = Batch::place(&x, 1, &WIDE, 1, &queue, |_| false, no_tail, &turn);
            held(&events).push("x placed");
            let waiter = scope.spawn(|| {
                at_the_door.send(()).unwrap();
                // Not before x is in the line.
                let turn = Order::taken();
                let placed_y = Batch::place(&y, 2, &WIDE, 1, &queue, |_| false, no_tail, &turn);
                held(&events).push("y placed");
                held(&line).push(2);
                drop(turn);
                placed_y
            });
            door.recv().unwrap();
            // The other is at the door, and gets every chance to go first.
            std::thread::sleep(std::time::Duration::from_millis(60));
            assert_eq!(*held(&events), ["x placed"]);
            held(&line).push(1);
            held(&events).push("x in the line");
            drop(turn);
            (placed_x, waiter.join().unwrap())
        });
        assert_eq!(*held(&events), ["x placed", "x in the line", "y placed"]);
        // The one that is waited for stands ahead of the one that waits.
        assert_eq!(*held(&line), [1, 2]);
        assert!(placed_x.waits.is_empty());
        assert_eq!(placed_y.waits, [(0, 1)]);
    }

    /// A submission is through with a recording when the queue has taken its
    /// list, not when the list is translated. In between, a list that goes
    /// to the queue open (`LARP_DEFER_CLOSE` keeps it so) is still its own:
    /// another submission neither looks at it nor goes on in it.
    #[test]
    fn a_list_that_goes_to_the_queue_open_is_its_submissions_until_it_is_taken() {
        let queue = Mutex::new(ReadyQueue::new());
        // Translated before its submission came, its list left open.
        let tail = held_recording(1);
        assert!(tail.claim() && tail.run(false).is_none() && tail.done());
        let first = slots_of(&[tail.clone()]);
        let never = |_: This| -> bool { panic!("the list is its submission's until the queue has taken it") };
        let placed = Batch::place(&first, 1, &WIDE, 1, &queue, |back| back == tail.back(), never, &Order::taken());
        // Nothing follows in it. It would be closed here; kept open for the
        // queue it goes out as it is (nothing closes it in this test either).
        assert_eq!(placed.seal.len(), 1);
        let mut batch = Batch {
            out: vec![NULL],
            slots: first.clone(),
            pending: Vec::new(),
            priority: None,
            placed,
            placer: 1,
            lists: 1,
            began: std::time::Instant::now(),
            closed_us: 0,
        };
        assert_eq!(batch.finish(None::<fn(&[This])>, false), [tail.back()]);
        // Named, not taken yet: the recording is still this submission's.
        let hold = Placing(batch);
        assert_eq!(tail.placer.load(Acquire), 1);
        // Another submission names it, with a recording that could go on in
        // a list left open: it is told nothing of the list, and waits.
        let late = held_recording(1);
        let second = slots_of(&[tail.clone(), late.clone()]);
        let mut repeat = Batch::place(&second, 2, &WIDE, 1, &queue, never, never, &Order::taken());
        assert_eq!(repeat.waits, [(0, 1)]);
        assert_eq!(repeat.follows, [false, false]);
        assert!(held(&late.inner).carrier.is_none(), "it opens a list of its own");
        repeat.settle(&second);
        assert_eq!(repeat.waits, [(0, 1)]);
        assert!(named(&second, &repeat).is_empty());
        // The queue takes the first's list, and only then does it let go.
        drop(hold);
        assert_eq!(tail.placer.load(Acquire), 0);
        repeat.settle(&second);
        assert!(repeat.waits.is_empty());
        held(&queue).queue.pop_front().unwrap().run_guarded();
        assert_eq!(named(&second, &repeat), [tail.back(), late.back()]);
    }

    /// The part of a submission before a wait for a memory value is sent
    /// ahead of the rest, and sending it takes the queue's order and keeps
    /// it. Not while the submission waits for another one's recording: that
    /// one needs the same order to have its lists taken and let go.
    #[test]
    fn the_part_before_a_wait_is_not_sent_while_another_submission_is_waited_for() {
        let backs: Vec<_> = (0..2).map(|_| super::upload_tests::closed_list()).collect();
        let back = |i: usize| (&raw const *backs[i]).cast::<Object>() as usize;
        let recs: Vec<_> = (0..3).map(|_| Arc::new(Recording::new(0))).collect();
        // The first is translated; the second is cut at a wait, the rest of
        // it to come; the third is translated too, and another submission's.
        for (i, list) in [(0, back(0)), (2, back(1))] {
            recs[i].back_ptr.store(list, Release);
            recs[i].done.store(true, Release);
        }
        recs[1].publish_cut();
        recs[2].placer.store(1, Release);
        let mut batch = Batch {
            out: vec![NULL; 3],
            slots: slots_of(&recs),
            pending: vec![recs[1].clone()],
            priority: None,
            placed: Placed { on: true, follows: vec![false; 3], waits: vec![(2, 1)], ..Placed::apart() },
            placer: 2,
            lists: 3,
            began: std::time::Instant::now(),
            closed_us: 0,
        };
        let (sent, sends) = std::sync::mpsc::channel();
        let (named, lists) = std::sync::mpsc::channel();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                let send = |part: &[This]| sent.send(part.iter().map(|&list| list as usize).collect::<Vec<_>>()).unwrap();
                let out = batch.finish(Some(send), false);
                named.send(out.iter().map(|&list| list as usize).collect::<Vec<_>>()).unwrap();
            });
            // The part is known, and held back: the other is not through.
            assert!(sends.recv_timeout(std::time::Duration::from_millis(150)).is_err());
            recs[2].release_placement(1);
            let long = std::time::Duration::from_secs(20);
            assert_eq!(sends.recv_timeout(long).expect("sent once nothing is waited for"), [back(0)]);
            recs[1].mark_empty_done();
            assert_eq!(lists.recv_timeout(long).unwrap(), [back(0), back(1)]);
        });
    }

    /// A list left open by a recording translated before is one submission's
    /// to take. A second one that names the recording while a run is being
    /// translated into that list neither looks at the list nor takes it.
    #[test]
    fn a_second_submission_never_looks_at_an_open_tail_another_one_took() {
        let queue = Mutex::new(ReadyQueue::new());
        // Translated before its submission came, its list left open.
        let tail = held_recording(1);
        assert!(tail.claim() && tail.run(false).is_none() && tail.done());
        let open = std::cell::Cell::new(true);
        let (looked, claimed) = (std::cell::Cell::new(0), std::cell::Cell::new(0));
        let tail_open = |back: This| {
            assert_eq!(back, tail.back());
            looked.set(looked.get() + 1);
            open.get()
        };
        let claim_tail = |back: This| {
            assert_eq!(back, tail.back());
            claimed.set(claimed.get() + 1);
            open.replace(false)
        };
        let follower = held_recording(1);
        let first = slots_of(&[tail.clone(), follower.clone()]);
        let placed = Batch::place(&first, 1, &WIDE, 1, &queue, tail_open, claim_tail, &Order::taken());
        assert_eq!(placed.follows, [false, true]);
        assert_eq!((looked.get(), claimed.get()), (1, 1));
        assert!(placed.seal.is_empty());
        assert!(Arc::ptr_eq(held(&follower.inner).carrier.as_ref().unwrap(), &tail));
        // Open again until the follower is translated.
        assert!(!tail.group_done() && tail.placer.load(Acquire) == 1);
        // The tail's list again, with a recording that could go on in it.
        let late = held_recording(1);
        let second = slots_of(&[tail.clone(), late.clone()]);
        let mut repeat = Batch::place(&second, 2, &WIDE, 1, &queue, tail_open, claim_tail, &Order::taken());
        assert_eq!((looked.get(), claimed.get()), (1, 1), "the list is the first submission's");
        assert_eq!(repeat.waits, [(0, 1)]);
        assert_eq!(repeat.follows, [false, false], "it opens a list of its own");
        assert!(held(&late.inner).carrier.is_none());
        assert!(Arc::ptr_eq(held(&follower.inner).carrier.as_ref().unwrap(), &tail));
        // The follower goes into the tail's list. (As its translation leaves
        // it: the list here was only said to be open, so nothing is
        // translated into it.)
        let job = held(&queue).queue.pop_front().unwrap();
        assert!(Arc::ptr_eq(&job, &follower));
        follower.back_ptr.store(tail.back() as usize, Release);
        follower.appended.store(true, Release);
        follower.done.store(true, Release);
        assert!(tail.group_done());
        assert_eq!(named(&first, &placed), [tail.back()]);
        // Let go of unfinished (its submission dropped), then translated:
        // a third looks at nothing until the list is whole.
        let third_tail = held_recording(1);
        assert!(third_tail.claim() && third_tail.run(false).is_none());
        let pending = held_recording(1);
        held(&third_tail.inner).group_last = Arc::downgrade(&pending);
        let third = slots_of(&[third_tail.clone()]);
        let never = |_: This| -> bool { panic!("a list a thread may be at is not looked at") };
        let mut waiting = Batch::place(&third, 3, &WIDE, 1, &queue, never, never, &Order::taken());
        assert_eq!(waiting.waits, [(0, NOBODY)]);
        assert!(named(&third, &waiting).is_empty());
        pending.done.store(true, Release);
        waiting.settle(&third);
        assert!(waiting.waits.is_empty());
        assert_eq!(named(&third, &waiting), [third_tail.back()]);
        // And the second names the first's list once that one is through.
        let mut placer = 1;
        release_placed(&first, &mut placer);
        repeat.settle(&second);
        held(&queue).queue.pop_front().unwrap().run_guarded();
        assert_eq!(named(&second, &repeat), [tail.back(), late.back()]);
    }

    #[test]
    fn a_wait_met_only_at_translation_parts_the_carrier_there() {
        let queue = Mutex::new(ReadyQueue::new());
        // The second waits for earlier work: its list is run again with it.
        let mut front = Front::default();
        front.begin(0, NULL);
        front.put([plain_op::DRAW, 3, 1, 0, 0]);
        front.put([plain_op::SYNC_WAIT, 0, 0, 0, 0]);
        front.close_holding(Some(CHUNK));
        front.submitted = true;
        let waits = front.recording.clone().unwrap();
        assert!(waits.solo.load(Relaxed));
        // As if nothing had said so when the submission was placed (a
        // write to a slot that a wait names only afterwards).
        waits.solo.store(false, Relaxed);
        let recs = [held_recording(1), waits, held_recording(1), held_recording(1)];
        let slots = slots_of(&recs);
        let placed = place(&slots, 1, &queue);
        assert_eq!(placed.follows, [false, true, true, true]);
        let first = held(&queue).queue.pop_front().unwrap();
        first.run_guarded();
        assert!(recs.iter().all(|r| r.done()));
        // The list ends with the recording that waits: the one after it
        // opens another, which the last goes on in.
        assert_eq!(recs[1].back(), recs[0].back());
        assert_ne!(recs[2].back(), recs[0].back());
        assert_eq!(recs[3].back(), recs[2].back());
        assert_eq!(recs.iter().map(|r| r.appended.load(Acquire)).collect::<Vec<_>>(), [false, true, false, true]);
        assert_eq!(held(&recs[2].inner).back, recs[2].back() as usize);
        // Both lists, in the submission's order.
        assert_eq!(named(&slots, &placed), [recs[0].back(), recs[2].back()]);
    }

    #[test]
    fn without_the_switch_every_recording_has_its_own_list_as_before() {
        if carriers::on() {
            return;
        }
        assert_eq!(carriers::hold_limit(), None);
        // The title's close hands even the smallest recording over at once.
        let mut front = Front::default();
        front.begin(0, NULL);
        let recording = front.recording.clone().unwrap();
        held(&recording.inner).scheduled = true;
        front.put([plain_op::DRAW, 3, 1, 0, 0]);
        front.close();
        assert!(!held(&recording.inner).held);
        assert_eq!(recording.handed.load(Acquire), 1);
        // Its close closes its list, with none left open behind it.
        assert_eq!(recording.close_as(), Close::Whole);
        assert!(recording.run(false).is_none() && recording.done());
        // A submission places nothing and names each recording's own list.
        let other = Arc::new(Recording::new(0));
        other.mark_empty_done();
        let mut lists: Vec<Box<List>> = Vec::new();
        for rec in [&recording, &other, &recording] {
            let mut list = super::upload_tests::closed_list();
            list.object = Object::new(&THIN_FUNCTIONS);
            list.thin.get_mut().unwrap().recording = Some(rec.clone());
            lists.push(list);
        }
        let fronts: Vec<This> = lists.iter().map(|list| (&raw const **list).cast()).collect();
        let mut batch = Batch::close(&fronts, false, &order());
        // Nothing is placed, owned or waited for, and no memory is taken.
        assert!(!batch.placed.on && batch.placer == 0 && batch.placed.free_words == 0);
        let placed = &batch.placed;
        assert_eq!((placed.follows.capacity(), placed.seal.capacity(), placed.waits.capacity()), (0, 0, 0));
        assert!(!recording.planned.load(Acquire) && !recording.continues.load(Acquire));
        assert_eq!(recording.placer.load(Acquire), 0);
        // (Named twice: twice, as a repeat is.)
        assert_eq!(batch.finish(None::<fn(&[This])>, false), [recording.back(), recording.back()]);
    }
}
