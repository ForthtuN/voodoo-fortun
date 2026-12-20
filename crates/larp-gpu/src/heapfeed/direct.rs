//! `LARP_HEAP_DIRECT` (automatic; LarpCity #5707, after Nipeno's
//! `RicerBoy/DropItLikeItsHot#289` design): the fed heap's card buffer in
//! card memory the CPU maps (GPU_UPLOAD, `Shadow::fed_copy`), and an
//! announcement written into it in place where that is as safe as the
//! queued copy it replaces.
//!
//! The queued copy (`Feed::queue`) puts the bytes up on the copy queue just
//! ahead of the next submission, and every submission waits for the copy
//! queue (`Host::behind_copies`): much of the graphics queue's idle a frame
//! is that wait. Written in place, the bytes need no copy and no wait.
//!
//! The cut. A queued copy goes with the first host submission that takes
//! the feed's copies after it was queued (`heapfeed::send`, inside
//! `Host::submit`, under the submission lock). Since submit-ahead the
//! title's `ExecuteCommandLists` usually returns before that: its calls wait
//! in submit-ahead's line or on a queue held at a wait for a memory value,
//! and `Host::submit` runs later on the submit thread. So the moment that
//! decides which submission sees a queued copy is the host submission's cut,
//! not the title's call. Writes in place are numbered by the same moment:
//! [`cut_locked`] is called in every `Host::submit` right after its last
//! take of the feed's copies, under the feed's lock, and it waits for the
//! bytes of every write in place decided before it. A write in place decided
//! before submission `n`'s cut is seen by `n` whole, exactly as a copy queued
//! then would be.
//!
//! Per [`SPAN`]-byte stripe of the heap, two marks, each a host submission
//! number:
//! - `COPY`: the submission whose cut took the newest queued copy into the
//!   stripe, or [`PENDING`] while that copy waits for a cut. Its copy has run
//!   once that submission has finished (`crate::host::finished`). Until then
//!   a write in place could be overwritten by that older copy, so the stripe
//!   is queued.
//! - `DIRECT`: the first submission that can see the stripe's newest write
//!   in place: the one after the newest cut when the write was decided. While
//!   that submission is cut and not finished, a write in place could change
//!   bytes it reads, so the stripe is queued instead, as today: its copy goes
//!   with the next cut.
//!
//! Title submissions waiting in submit-ahead's line (or held at a memory
//! wait) are not counted as in flight, on purpose: none of them is cut yet,
//! so a write in place before their cut reaches each of them whole, and the
//! queued copy that would replace it would be taken by the very same cut and
//! reach the same submission.
//!
//! Needs GPU upload heaps: Windows 11 24H2 or later with a large BAR (on
//! older releases the runtime has none, and the heap is fed through the copy
//! queue whatever the switch says).
//!
//! Announcements go through the shards ([`Marks::place`]). No lock is shared
//! by announcements of different stripes but their shard's, and that only
//! where one is queued:
//! - A range is decided once, whole: in place only where every stripe of it
//!   may be written, else as one copy. Decided stripe by stripe, a record over
//!   a stripe's bound could reach submission `n` in one half and `n + 1` in
//!   the other.
//! - The `order` locks of the range's stripes, taken from the lowest up, are
//!   held from the decision until the bytes are in the card buffer and
//!   drained, or until the queued copy is marked and numbered. So of two
//!   announcements of the same bytes the second one reads title memory after
//!   the first has landed or been queued, and the card ends with the newer
//!   bytes whichever way each one went.
//! - A writer enters the epoch on its shard's own counter ([`Lane`]), checks
//!   that the epoch did not move meanwhile, and only then reads the cut. A cut
//!   moves the number first and the epoch next, and waits for the counters of
//!   the epoch it ended. So each writer is either waited for, or it sees the
//!   cut and queues its bytes.
//! - A pending mark names the take that will carry its copy
//!   (`heapfeed::GENERATION`, which moves with every shard held). A take marks
//!   its stripes with the shards let go again, and leaves alone a mark that
//!   names a later take.
//!
//! The lock order is the stripes from the lowest up, then a shard. A take
//! holds the shards and never asks for a stripe.
//!
//! `LARP_HEAP_DIRECT_SHARDED=0` (also `LARP_OPT_FEED_UNLOCKED=0`, and the
//! check of diagnostics builds) puts every decision back under the feed's
//! lock, and the bytes under one lock for all of them ([`write_order`]).
//!
//! The write-combining drain after bytes land uses an `SFENCE` on x86-64
//! (cheaper than a full `SeqCst` fence); other architectures keep the
//! `SeqCst` fence.

use std::sync::atomic::{
    AtomicU64, AtomicUsize, Ordering::AcqRel, Ordering::Acquire, Ordering::Relaxed, Ordering::Release,
    Ordering::SeqCst,
};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Bytes of a stripe: the heap's title range is cut into stripes of this
/// size from address 0.
const SPAN: usize = 64 << 10;

/// Opt-in CPU-mapped card memory (`LARP_HEAP_DIRECT=1|on|true|auto`;
/// adapted from VGLALALA/vodka-rdna#79, @ddxsuperman). Defaults off: with
/// every decision under the feed's lock, the queued sharded path measured
/// higher mean/1%-low FPS and lower P95/P99 latency on 6C/12T CPU-bound city
/// runs, and the sharded writes in place ([`sharded`]) are not scored yet.
/// Read once.
pub(crate) fn wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::var("LARP_HEAP_DIRECT").ok().as_deref()))
}

fn requested(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1"
            || v.eq_ignore_ascii_case("auto")
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
    })
}

/// Whether writes in place are decided on the shards' path:
/// on unless `LARP_HEAP_DIRECT_SHARDED=0`. Read once.
pub(super) fn sharded() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| sharded_setting(std::env::var("LARP_HEAP_DIRECT_SHARDED").ok().as_deref()))
}

fn sharded_setting(value: Option<&str>) -> bool {
    !value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

/// Whether the fed heap may be made in CPU-mapped card memory: requires
/// D3D12 GPU upload heap support (`D3D12_FEATURE_D3D12_OPTIONS16::GPUUploadHeapSupported`).
pub(crate) fn mapped_heap_allowed(upload_heaps: bool) -> bool {
    upload_heaps
}

/// Set in a stripe's `COPY` mark while its newest queued copy waits for a
/// cut, above every submission's number. The bits below name the take that
/// will carry the copy ([`pending`]).
const PENDING: u64 = 1 << 63;

/// The mark of a copy queued for take `generation`.
fn pending(generation: usize) -> u64 {
    PENDING | generation as u64
}

/// Whether a write in place is safe for a stripe whose marks are `copy` and
/// `direct`, with submissions up to `cut` cut and up to `finished` done.
pub(crate) fn may_write(copy: u64, direct: u64, finished: u64, cut: u64) -> bool {
    let copy_landed = copy <= finished;
    let seen_in_flight = direct > finished && direct <= cut;
    copy_landed && !seen_in_flight
}

/// Why a range may not be written in place ([`Marks::check`]), in the order
/// of [`COUNTS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    InPlace,
    /// A queued copy into a stripe has not run (or not been cut).
    CopyPending,
    /// A submission in flight is the first to see a stripe's newest write in place.
    InFlight,
}

/// One stripe: its marks, and the order of what is decided for it.
#[repr(align(64))]
pub(super) struct Stripe {
    /// Held by [`Marks::place`] for each range that lies in the stripe.
    order: Mutex<()>,
    copy: AtomicU64,
    direct: AtomicU64,
}

impl Stripe {
    fn check(&self, finished: u64, cut: u64) -> Verdict {
        let (c, d) = (self.copy.load(Acquire), self.direct.load(Acquire));
        if may_write(c, d, finished, cut) {
            Verdict::InPlace
        } else if c > finished {
            Verdict::CopyPending
        } else {
            Verdict::InFlight
        }
    }

    /// A copy into the stripe was queued for take `generation`. Under the
    /// lock that the take holds too (the queue's shard, or the feed).
    pub(super) fn queued(&self, generation: usize) {
        self.copy.store(pending(generation), Release);
    }

    /// Take `taken` carried a copy into the stripe for submission `number`.
    /// A copy queued since then waits for a later take and keeps its mark.
    fn sent(&self, number: u64, taken: usize) {
        let _ = self.copy.fetch_update(AcqRel, Acquire, |mark| {
            (mark & PENDING != 0 && mark <= pending(taken)).then_some(number)
        });
    }

    /// Take `taken` carried a copy into the stripe that had no upload memory:
    /// its mark waits on, for the next take, which carries it again.
    fn lost(&self, taken: usize) {
        let _ = self.copy.fetch_update(AcqRel, Acquire, |mark| {
            (mark & PENDING != 0 && mark <= pending(taken)).then_some(pending(taken + 1))
        });
    }
}

/// One shard's writers in place, by the parity of their epoch, and its part
/// of [`COUNTS`], on cache lines of its own.
#[repr(align(128))]
struct Lane {
    writing: [AtomicUsize; 2],
    counts: [AtomicU64; 6],
}

impl Lane {
    /// Enters the epoch. Until the guard goes, a cut that ends this epoch
    /// waits; one that ended it before has its number in place already.
    fn enter(&self, epoch: &AtomicU64) -> Writing<'_> {
        loop {
            if let Some(entered) = self.enter_as(epoch, epoch.load(SeqCst)) {
                return entered;
            }
        }
    }

    /// `None` if the epoch is no longer `now`, as read before. Counted under
    /// it all the same, a writer could pass that cut's execute and still be
    /// writing at the next cut, which waits for the other parity.
    fn enter_as(&self, epoch: &AtomicU64, now: u64) -> Option<Writing<'_>> {
        let writing = &self.writing[(now & 1) as usize];
        writing.fetch_add(1, SeqCst);
        let entered = Writing(writing);
        (epoch.load(SeqCst) == now).then_some(entered)
    }

    fn count(&self, verdict: Verdict, bytes: usize) {
        let at = 2 * verdict as usize;
        self.counts[at].fetch_add(1, Relaxed);
        self.counts[at + 1].fetch_add(bytes as u64, Relaxed);
    }
}

/// A writer in its epoch. Its bytes are drained to the card before it leaves.
struct Writing<'a>(&'a AtomicUsize);

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        drain();
        super::WRITER_WAITERS.finish(self.0, crate::fence::wake_address);
    }
}

/// The numbers a write in place is decided by ([`CUT`], [`EXECUTED`]).
struct Clock<'a> {
    cut: &'a AtomicU64,
    executed: &'a AtomicU64,
}

static CLOCK: Clock<'static> = Clock { cut: &CUT, executed: &EXECUTED };

/// The marks of every stripe of the heap, and the writers in place.
struct Marks {
    stripes: Box<[Stripe]>,
    /// Where the CPU maps the heap's first byte.
    map: usize,
    /// Moved on by each cut ([`Marks::cut`]).
    epoch: AtomicU64,
    lanes: [Lane; super::SHARDS_MADE],
}

/// The widest gap between two queued writes that a copy may bridge with
/// title memory. Only the stripes of the writes themselves are marked, so
/// with writes in place no whole stripe may lie in a gap.
pub(super) fn bridge(gap: u64) -> u64 {
    if in_use() { gap.min(SPAN as u64 - 1) } else { gap }
}

impl Marks {
    /// For a heap of `heap_len` bytes mapped at `map` whose first fill is
    /// queued: every stripe waits for its cut.
    fn new(heap_len: usize, map: usize) -> Marks {
        let stripe = |_| Stripe { order: Mutex::new(()), copy: AtomicU64::new(PENDING), direct: AtomicU64::new(0) };
        Marks {
            stripes: (0..heap_len.div_ceil(SPAN)).map(stripe).collect(),
            map,
            epoch: AtomicU64::new(0),
            lanes: std::array::from_fn(|_| Lane {
                writing: [const { AtomicUsize::new(0) }; 2],
                counts: [const { AtomicU64::new(0) }; 6],
            }),
        }
    }

    /// The stripes `[from, to)` (`from < to`) lies in.
    fn stripes(&self, from: usize, to: usize) -> &[Stripe] {
        let len = self.stripes.len();
        &self.stripes[(from / SPAN).min(len)..((to - 1) / SPAN + 1).min(len)]
    }

    /// Heap offsets `[from, to)` (`from < to`) against submissions cut up to
    /// `cut` and finished up to `finished`.
    fn check(&self, from: usize, to: usize, finished: u64, cut: u64) -> Verdict {
        if to > self.stripes.len() * SPAN {
            return Verdict::CopyPending;
        }
        let mut verdict = Verdict::InPlace;
        for stripe in self.stripes(from, to) {
            match stripe.check(finished, cut) {
                Verdict::InPlace => {}
                Verdict::CopyPending => return Verdict::CopyPending,
                Verdict::InFlight => verdict = Verdict::InFlight,
            }
        }
        verdict
    }

    /// `[from, to)` written in place with submissions up to `cut` cut: the
    /// next one is the first to see it.
    fn wrote(&self, from: usize, to: usize, cut: u64) {
        for stripe in self.stripes(from, to) {
            stripe.direct.fetch_max(cut + 1, AcqRel);
        }
    }

    /// `[from, to)` queued for a copy: pending until take `generation`.
    fn queued(&self, from: usize, to: usize, generation: usize) {
        for stripe in self.stripes(from, to) {
            stripe.queued(generation);
        }
    }

    /// Take `taken` took the queued copies into `[at, at + len)` of `ranges`
    /// for submission `number`: every copy queued for it, so a stripe whose
    /// mark names no later take has its newest copy among them.
    fn sent(&self, ranges: impl Iterator<Item = (u64, u64)>, number: u64, taken: usize) {
        for (at, len) in ranges.filter(|&(_, len)| len > 0) {
            for stripe in self.stripes(at as usize, (at + len) as usize) {
                stripe.sent(number, taken);
            }
        }
    }

    /// The copies of `[at, at + len)` of `ranges` that take `taken` carried
    /// had no upload memory ([`Stripe::lost`]). Ahead of [`Marks::sent`].
    fn lost(&self, ranges: &[(u64, u64)], taken: usize) {
        for &(at, len) in ranges {
            for stripe in self.stripes(at as usize, (at + len) as usize) {
                stripe.lost(taken);
            }
        }
    }

    /// Puts heap offsets `[from, to)` on the card, all of it one way: `write`
    /// takes title memory into the mapping it is given, or, where a write in
    /// place is not safe now in every stripe of the range, `queue` queues one
    /// copy of it all and marks the stripes it is given ([`Stripe::queued`]).
    /// Either runs under the locks of those stripes and must not announce
    /// anything itself; its result is returned.
    fn place<R>(
        &self,
        lane: usize,
        clock: &Clock,
        finished: impl FnOnce() -> u64,
        (from, to): (usize, usize),
        write: impl FnOnce(*mut u8) -> R,
        queue: impl FnOnce(&[Stripe]) -> R,
    ) -> R {
        debug_assert!(from < to && to <= self.stripes.len() * SPAN);
        let stripes = self.stripes(from, to);
        let lane = &self.lanes[lane];
        // From the lowest up, as every other range does: no deadlock.
        let _order: smallvec::SmallVec<[MutexGuard<'_, ()>; 4]> =
            stripes.iter().map(|stripe| stripe.order.lock().unwrap_or_else(|e| e.into_inner())).collect();
        // Entered behind the stripes' locks, so a cut waits for copies under
        // way and not for those that still wait for their turn.
        let writing = lane.enter(&self.epoch);
        let cut = clock.cut.load(Acquire);
        // P0: between a cut and its execute, as in [`may`].
        let verdict = if clock.executed.load(Acquire) != cut {
            Verdict::InFlight
        } else {
            self.check(from, to, finished(), cut)
        };
        lane.count(verdict, to - from);
        if verdict == Verdict::InPlace {
            self.wrote(from, to, cut);
            return write((self.map + from) as *mut u8);
        }
        drop(writing);
        queue(stripes)
    }

    /// Ends the epoch, behind the new number of [`Clock::cut`]: the parity
    /// of the writers to wait for ([`Marks::writers`]).
    fn cut(&self) -> usize {
        (self.epoch.fetch_add(1, SeqCst) & 1) as usize
    }

    fn writers(&self, parity: usize) -> impl Iterator<Item = &AtomicUsize> + Clone {
        self.lanes.iter().map(move |lane| &lane.writing[parity])
    }
}

static MARKS: OnceLock<Marks> = OnceLock::new();

/// The newest host submission past its cut ([`cut_locked`]). Set under the
/// feed's lock.
static CUT: AtomicU64 = AtomicU64::new(0);

/// The newest host submission whose lists were handed to the card
/// ([`executed`], fired from `Host::submit` right after `send_groups` /
/// `send_lists`, on every path past the cut via a guard). P0 (#5707): a
/// write in place decided while `CUT > EXECUTED` would be stamped
/// `CUT + 1` ("first seen by N+1") yet land in card memory ahead of
/// submission N's GPU reads, tearing across them; while the window is open
/// every write falls back to its queued copy instead.
static EXECUTED: AtomicU64 = AtomicU64::new(0);

/// Serializes the card-buffer memcpys of writes decided in place under the
/// feed's lock, in announcement order (the shards' have their stripe's lock). P1 (#5707): concurrent `written` calls otherwise race
/// each other's write-combining stores over overlapping ranges. Taken while
/// the feed's lock is still held (so memcpy order matches decision order)
/// and released after the bytes land and drain; never the reverse order
/// (the feed's lock is never acquired while this is held).
static WRITE_ORDER: Mutex<()> = Mutex::new(());

/// Raised at each cut, under the feed's lock; writes in place decided under
/// it are counted in [`WRITING`] by its parity until their bytes are written.
static EPOCH: AtomicU64 = AtomicU64::new(0);
static WRITING: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Writes in place and bytes; announcements queued instead because of a
/// mark (copy pending, submission in flight) and bytes; since the last line.
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Whether writes in place are in use (the heap is in card memory the CPU
/// maps and was filled): one load.
pub(super) fn in_use() -> bool {
    MARKS.get().is_some()
}

/// The heap's `heap_len` bytes, mapped at `map`, went up whole by a queued
/// copy (the first fill): every stripe waits for its cut. `filled`: they were
/// written through the mapping instead, with no copy in flight, and the next
/// submission is the first to see them. Under the feed's lock.
pub(super) fn start(heap_len: usize, map: usize, filled: bool) {
    let marks = Marks::new(heap_len, map);
    if filled {
        marks.sent(std::iter::once((0, heap_len as u64)), 0, 0);
        marks.wrote(0, heap_len, CUT.load(Relaxed));
        COUNTS[0].fetch_add(1, Relaxed);
        COUNTS[1].fetch_add(heap_len as u64, Relaxed);
    }
    let _ = MARKS.set(marks);
}

/// [`Marks::place`] for shard `lane`, the heap made and in use.
pub(super) fn place<R>(
    lane: usize,
    range: (usize, usize),
    write: impl FnOnce(*mut u8) -> R,
    queue: impl FnOnce(&[Stripe]) -> R,
) -> R {
    let marks = MARKS.get().expect("the heap is written in place");
    marks.place(lane, &CLOCK, crate::host::finished, range, write, queue)
}

/// Behind [`cut_locked`]: ends the shards' epoch, whose writers the cut waits
/// for ([`wait_lanes`]). `None` while the heap is not written in place.
pub(super) fn cut_lanes() -> Option<usize> {
    MARKS.get().map(Marks::cut)
}

pub(super) fn wait_lanes(parity: usize) {
    if let Some(m) = MARKS.get() {
        super::wait_for_writers(m.writers(parity));
    }
}

/// Whether a cut submission has not been handed to the card yet (P0,
/// #5707): writes in place must fall back to their queued copies meanwhile.
pub(super) fn post_cut() -> bool {
    CUT.load(Acquire) != EXECUTED.load(Acquire)
}

/// Heap offsets `[from, to)` (`from < to`): whether they may be written in
/// place now. Under the feed's lock. Counted.
pub(super) fn may(from: usize, to: usize) -> bool {
    let Some(m) = MARKS.get() else { return false };
    // P0: decided after a cut but before its execute, a write stamped
    // `CUT + 1` would land ahead of that submission's GPU reads.
    if post_cut() {
        COUNTS[4].fetch_add(1, Relaxed);
        COUNTS[5].fetch_add((to - from) as u64, Relaxed);
        return false;
    }
    let verdict = m.check(from, to, crate::host::finished(), CUT.load(Relaxed));
    let bytes = (to - from) as u64;
    match verdict {
        Verdict::InPlace => {}
        Verdict::CopyPending => {
            COUNTS[2].fetch_add(1, Relaxed);
            COUNTS[3].fetch_add(bytes, Relaxed);
        }
        Verdict::InFlight => {
            COUNTS[4].fetch_add(1, Relaxed);
            COUNTS[5].fetch_add(bytes, Relaxed);
        }
    }
    verdict == Verdict::InPlace
}

/// Heap offsets `[from, to)` are to be written in place: marked, under the
/// feed's lock.
pub(super) fn wrote(from: usize, to: usize) {
    COUNTS[0].fetch_add(1, Relaxed);
    COUNTS[1].fetch_add((to - from) as u64, Relaxed);
    if let Some(m) = MARKS.get() {
        m.wrote(from, to, CUT.load(Relaxed));
    }
}

/// Heap offsets `[from, to)` were queued for a copy. Under the feed's lock,
/// which every take holds.
pub(super) fn queued(from: usize, to: usize) {
    if let Some(m) = MARKS.get() {
        m.queued(from, to, super::GENERATION.load(Relaxed));
    }
}

/// Submission `number`'s take `taken` of the queued copies (heap-relative
/// offsets): `ranges` have upload memory and go with it, `lost` had none. No
/// lock needed: a copy queued behind the take has a later take's mark.
pub(super) fn sent(ranges: impl Iterator<Item = (u64, u64)>, lost: &[(u64, u64)], number: u64, taken: usize) {
    if let Some(m) = MARKS.get() {
        m.lost(lost, taken);
        m.sent(ranges, number, taken);
    }
}

/// With the feed's lock held behind a take: waits for the bytes of writes in
/// place decided before it ([`write_order`]). A copy of the take may hold
/// newer bytes of the same range, and can run on the copy queue before the
/// submission's cut waits for them.
pub(super) fn landed() {
    if in_use() {
        drop(write_order());
    }
}

/// `n` writes in place decided under the feed's lock (held): counted until
/// their bytes are written ([`written`]); the epoch to give it.
pub(super) fn writing(n: usize) -> u64 {
    let epoch = EPOCH.load(Relaxed);
    WRITING[(epoch & 1) as usize].fetch_add(n as u64, Release);
    epoch
}

/// Drains the processor's write-combining buffers: an `SFENCE` on x86-64
/// (cheaper than a full `SeqCst` fence, and enough: only the CPU's WC stores
/// must land before the GPU is told), a `SeqCst` fence elsewhere.
fn drain() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: `SFENCE` only orders the CPU's own stores; no memory is
    // touched.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    };
    #[cfg(not(target_arch = "x86_64"))]
    std::sync::atomic::fence(SeqCst);
}

/// The `n` writes of `epoch` ([`writing`]) have their bytes in the card
/// buffer, drained first ([`drain`]).
pub(super) fn written(epoch: u64, n: usize) {
    drain();
    WRITING[(epoch & 1) as usize].fetch_sub(n as u64, Release);
}

/// Submission `number` is past its last take of the feed's copies, under the
/// feed's lock (held when the heap is written in place; with buffer objects'
/// writes in place alone, not needed: theirs are decided under their own
/// lock and written inside the close's call): from here on a write in place
/// is first seen by the next one. The epoch whose writes the cut waits for
/// ([`wait_written`]).
pub(super) fn cut_locked(number: u64) -> u64 {
    CUT.fetch_max(number, Relaxed);
    EPOCH.fetch_add(1, Relaxed)
}

/// The newest host submission past its cut ([`cut_locked`]).
pub(super) fn cut_now() -> u64 {
    CUT.load(Relaxed)
}

/// Submission `number`'s lists were handed to the card: from here on a write
/// decided in place is first seen by a later submission, so the post-cut
/// window closes. Fired on every path past the cut (a guard in
/// `Host::submit`); `fetch_max` so a stale fire can never move it back.
pub(super) fn executed(number: u64) {
    EXECUTED.fetch_max(number, Release);
}

/// The cut's second epoch bump, for object-direct closes: call while holding
/// `OWNED_SENDS` (`crate::shadow`), after [`cut_locked`]. Closes enter their
/// write epoch under that same lock, so one is either counted in an epoch
/// the cut waits for or enters the next one (decided after the cut, hence
/// covered by the [`post_cut`] gate). Returns the waited epoch.
pub(super) fn bump_epoch_locked() -> u64 {
    EPOCH.fetch_add(1, Relaxed)
}

/// The card-buffer memcpy order of writes decided in place (P1, #5707):
/// take while the feed's lock is still held, hold across the bytes landing
/// and draining. Never acquire the feed's lock while this is held.
pub(super) fn write_order() -> std::sync::MutexGuard<'static, ()> {
    WRITE_ORDER.lock().unwrap_or_else(|e| e.into_inner())
}

/// Waits until the writes in place of `epoch` (decided before its cut) have
/// their bytes in the card buffer: a short spin, then yields, then 1 ms sleep
/// backoff to avoid Windows priority-inversion starvation. The feed's lock is
/// not held.
pub(super) fn wait_written(epoch: u64) {
    let writing = &WRITING[(epoch & 1) as usize];
    for _ in 0..2_000 {
        if writing.load(Acquire) == 0 {
            return;
        }
        std::hint::spin_loop();
    }
    let mut yields = 0u32;
    while writing.load(Acquire) != 0 {
        if yields < 256 {
            yields += 1;
            std::thread::yield_now();
        } else {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// The meter's line (`heapfeed::line`), when in use.
pub(super) fn line(frames: f64) {
    let mut c: [u64; 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed));
    let Some(marks) = MARKS.get() else { return };
    for lane in &marks.lanes {
        for (sum, n) in c.iter_mut().zip(&lane.counts) {
            *sum += n.swap(0, Relaxed);
        }
    }
    let all = c[0] + c[2] + c[4];
    tracing::info!(
        "the fed graphics heap written in place (LARP_HEAP_DIRECT) per frame: {:.0} ranges ({:.2} MB); \
         queued instead, a copy into the stripe still pending {:.1} ({:.3} MB), \
         the stripe seen by a submission in flight {:.1} ({:.3} MB); {:.2} % in place",
        c[0] as f64 / frames,
        c[1] as f64 / 1e6 / frames,
        c[2] as f64 / frames,
        c[3] as f64 / 1e6 / frames,
        c[4] as f64 / frames,
        c[5] as f64 / 1e6 / frames,
        if all == 0 { 0.0 } else { 100.0 * c[0] as f64 / all as f64 },
    );
}

#[cfg(test)]
mod tests {
    use super::{Marks, PENDING, SPAN, Verdict, mapped_heap_allowed, may_write};

    #[test]
    fn extending_a_staged_copy_marks_the_next_stripe_until_completion() {
        let marks = Marks::new(2 * SPAN, 0);
        marks.sent([(0, (2 * SPAN) as u64)].into_iter(), 0, 0);
        let at = SPAN - 6;
        let mut len = 5u64;
        marks.queued(at, at + len as usize, 0);
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::InPlace);
        let offset = super::super::extend_staged(at as u64, &mut len, 16, (SPAN - 2) as u64, 3, |a, b| marks.queued(a, b, 0));
        assert_eq!((offset, len), (Some(4), 7));
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 4), Verdict::CopyPending);
        marks.sent([(at as u64, len)].into_iter(), 5, 0);
        assert_eq!(marks.check(SPAN, SPAN + 1, 4, 5), Verdict::CopyPending);
        assert_eq!(marks.check(SPAN, SPAN + 1, 5, 5), Verdict::InPlace);
    }

    #[test]
    fn a_pending_copy_keeps_the_stripe_queued() {
        // Copy cut by submission 10; 9 finished: not yet run.
        assert!(!may_write(10, 0, 9, 9));
        assert!(!may_write(10, 0, 9, 12));
        // 10 finished: the copy has run.
        assert!(may_write(10, 0, 10, 12));
        // Not cut yet: never landed, whatever has finished.
        assert!(!may_write(PENDING, 0, PENDING - 1, PENDING - 1));
    }

    #[test]
    fn a_submission_in_flight_that_sees_the_stripe_keeps_it_queued() {
        // Written in place for submission 7, which is cut (7) and not finished (6).
        assert!(!may_write(0, 7, 6, 7));
        // Not yet cut (waiting in submit-ahead's line, say): more writes for it are fine.
        assert!(may_write(0, 7, 6, 6));
        // Finished: fine.
        assert!(may_write(0, 7, 7, 9));
    }

    #[test]
    fn untouched_stripes_are_written_in_place() {
        assert!(may_write(0, 0, 0, 0));
        assert!(may_write(3, 2, 5, 8));
    }

    #[test]
    fn a_copy_not_cut_yet_holds_past_finished_submissions() {
        let m = Marks::new(4 * SPAN, 0);
        m.sent([(0, 4 * SPAN as u64)].into_iter(), 10, 0);
        m.queued(SPAN + 5, SPAN + 9, 0);
        assert_eq!(m.check(SPAN, SPAN + 16, 11, 11), Verdict::CopyPending);
        assert_eq!(m.check(0, 16, 11, 11), Verdict::InPlace);
        m.sent([((SPAN + 5) as u64, 4)].into_iter(), 12, 0);
        assert_eq!(m.check(SPAN, SPAN + 16, 11, 12), Verdict::CopyPending);
        assert_eq!(m.check(SPAN, SPAN + 16, 12, 12), Verdict::InPlace);
        // A range over two stripes is held by either.
        assert_eq!(m.check(SPAN - 4, SPAN + 4, 11, 12), Verdict::CopyPending);
    }

    #[test]
    fn the_first_fill_holds_every_stripe_until_it_has_run() {
        let m = Marks::new(3 * SPAN + 1, 0);
        assert_eq!(m.check(0, 1, 50, 50), Verdict::CopyPending);
        assert_eq!(m.check(3 * SPAN, 3 * SPAN + 1, 50, 50), Verdict::CopyPending);
        m.sent([(0, (3 * SPAN + 1) as u64)].into_iter(), 51, 0);
        assert_eq!(m.check(0, 3 * SPAN + 1, 50, 51), Verdict::CopyPending);
        assert_eq!(m.check(0, 3 * SPAN + 1, 51, 51), Verdict::InPlace);
        // Past the heap: not in place.
        assert_eq!(m.check(4 * SPAN, 4 * SPAN + 1, 51, 51), Verdict::CopyPending);
    }

    #[test]
    fn a_write_in_place_holds_its_stripe_while_its_first_viewer_runs() {
        let m = Marks::new(2 * SPAN, 0);
        m.sent([(0, 2 * SPAN as u64)].into_iter(), 1, 0);
        // Written with submissions cut up to 7: 8 sees it first.
        m.wrote(10, 20, 7);
        // 8 not cut (its call waits in submit-ahead's line): still in place.
        assert_eq!(m.check(0, 30, 7, 7), Verdict::InPlace);
        // 8 cut and running: queued.
        assert_eq!(m.check(0, 30, 7, 8), Verdict::InFlight);
        // The other stripe is free.
        assert_eq!(m.check(SPAN, SPAN + 30, 7, 8), Verdict::InPlace);
        // 8 finished.
        assert_eq!(m.check(0, 30, 8, 9), Verdict::InPlace);
        // A copy queued meanwhile wins over the in-flight reason.
        m.wrote(10, 20, 9);
        m.queued(0, 4, 0);
        assert_eq!(m.check(0, 30, 9, 10), Verdict::CopyPending);
    }

    #[test]
    fn the_first_viewer_is_the_queued_copys_submission_under_submit_ahead() {
        let m = Marks::new(SPAN, 0);
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let (mut cut, mut calls) = (0u64, 0u64);
        let mut line: std::collections::VecDeque<u64> = std::collections::VecDeque::new();
        let mut waiting: Vec<(u64, Option<u64>)> = Vec::new();
        let mut seen_by_waiting_call = 0;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            match x % 7 {
                0 | 1 => {
                    calls += 1;
                    line.push_back(calls);
                }
                2..=4 if !line.is_empty() || x.is_multiple_of(5) => {
                    let call = line.pop_front();
                    cut += 1;
                    for (marked, oldest) in waiting.drain(..) {
                        assert_eq!(marked, cut, "the queued copy would go with cut {cut}");
                        if oldest.is_some() {
                            assert_eq!(call, oldest, "a call made before the write gets its bytes");
                            seen_by_waiting_call += 1;
                        }
                    }
                }
                _ => {
                    m.wrote(0, 8, cut);
                    waiting.push((m.stripes[0].direct.load(std::sync::atomic::Ordering::Relaxed), line.front().copied()));
                }
            }
        }
        assert!(seen_by_waiting_call > 0);
    }

    #[test]
    fn direct_is_opt_in_by_default() {
        assert!(!super::requested(None));
        for value in ["auto", "1", "on", " TRUE "] {
            assert!(super::requested(Some(value)), "{value}");
        }
        for value in ["0", "off", " false ", "OFF", "unknown"] {
            assert!(!super::requested(Some(value)), "{value}");
        }
    }

    #[test]
    fn no_upload_heaps_falls_back_to_the_copy_queue() {
        assert!(!mapped_heap_allowed(false));
        assert!(mapped_heap_allowed(true));
    }

    #[test]
    fn post_cut_window_and_epoch_wait() {
        use std::sync::atomic::Ordering::Relaxed;
        // P0: CUT past EXECUTED reads as post-cut until the execute fires.
        // (Kept in one test so no other test can interleave on the globals.)
        let cut = super::CUT.load(Relaxed).max(super::EXECUTED.load(Relaxed)) + 1;
        super::cut_locked(cut);
        assert!(super::post_cut(), "a cut without an execute must read as post-cut");
        super::executed(cut);
        assert!(!super::post_cut(), "the execute must close the window");
        // P2: the shared epoch carries an in-flight write past a cut: the
        // cut's waited epoch is the entered one, and its wait blocks until
        // the bytes land. (This is the exact pattern `objdirect::written`
        // and `heapfeed::cut` use.)
        let epoch = super::writing(1);
        let waited = super::cut_locked(super::CUT.load(Relaxed) + 1);
        assert_eq!(waited, epoch);
        std::thread::scope(|s| {
            let waiter = s.spawn(|| super::wait_written(waited));
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!waiter.is_finished(), "the cut must wait for the entered write's bytes");
            super::written(epoch, 1);
            waiter.join().unwrap();
        });
        // Leave no trace: close the second cut's window again.
        super::executed(super::CUT.load(Relaxed));
        assert!(!super::post_cut());
    }
}

/// The shards' writes in place ([`Marks::place`]) with the submit thread, the
/// copy queue and the card modelled around them.
#[cfg(test)]
mod sharded_tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, mpsc};
    use std::time::Duration;

    use super::super::{Event, Shard, wait_for_writers};
    use super::{Clock, Marks, PENDING, SPAN, Stripe, Verdict, pending, sharded_setting};

    #[test]
    fn sharded_is_on_unless_switched_off() {
        for value in [None, Some(""), Some("1"), Some("on"), Some("auto")] {
            assert!(sharded_setting(value), "{value:?}");
        }
        for value in ["0", " 0 ", "off", "OFF", "false", "no"] {
            assert!(!sharded_setting(Some(value)), "{value}");
        }
    }

    #[test]
    fn a_take_leaves_the_mark_of_a_copy_queued_behind_it() {
        let marks = Marks::new(SPAN, 0);
        let copy = &marks.stripes[0].copy;
        marks.queued(0, 8, 3);
        // Take 3 has let the shards go, and not marked its stripes yet, when
        // another copy is queued: that one goes with take 4.
        marks.queued(8, 16, 4);
        marks.sent([(0, 8)].into_iter(), 20, 3);
        assert_eq!(copy.load(Ordering::Relaxed), pending(4));
        assert_eq!(marks.check(0, 8, 20, 20), Verdict::CopyPending);
        marks.sent([(8, 8)].into_iter(), 21, 4);
        assert_eq!(copy.load(Ordering::Relaxed), 21);
        assert_eq!(marks.check(0, 8, 20, 21), Verdict::CopyPending);
        assert_eq!(marks.check(0, 8, 21, 21), Verdict::InPlace);
        // A second range of the same take, and the first fill's mark.
        marks.sent([(0, 8)].into_iter(), 30, 9);
        assert_eq!(copy.load(Ordering::Relaxed), 21);
        copy.store(PENDING, Ordering::Relaxed);
        marks.sent([(0, 8)].into_iter(), 31, 9);
        assert_eq!(copy.load(Ordering::Relaxed), 31);
    }

    #[test]
    fn a_writer_held_up_across_a_cut_enters_the_epoch_behind_it() {
        let marks = idle(1, 0);
        let lane = &marks.lanes[0];
        let count = |parity: usize| lane.writing[parity].load(Ordering::SeqCst);
        let read = marks.epoch.load(Ordering::SeqCst);
        assert_eq!(marks.cut(), 0);
        assert!(lane.enter_as(&marks.epoch, read).is_none());
        assert_eq!((count(0), count(1)), (0, 0));
        let writing = lane.enter(&marks.epoch);
        assert_eq!((count(0), count(1)), (0, 1));
        // The next cut ends the epoch it is counted in.
        assert_eq!(marks.cut(), 1);
        assert_eq!(marks.writers(1).map(|w| w.load(Ordering::SeqCst)).sum::<usize>(), 1);
        drop(writing);
        assert_eq!((count(0), count(1)), (0, 0));
    }

    /// A heap of `stripes` stripes with no copy in flight.
    fn idle(stripes: usize, map: usize) -> Marks {
        let marks = Marks::new(stripes * SPAN, map);
        marks.sent([(0, (stripes * SPAN) as u64)].into_iter(), 0, 0);
        marks
    }

    /// One writer is held inside its stripe: every other stripe is written
    /// and queued meanwhile, from the same shard too, the stripe itself is
    /// not, and a cut waits for the bytes, but not for writers behind it.
    #[test]
    fn disjoint_stripes_never_wait_for_each_other_and_a_cut_waits_for_bytes() {
        let marks = idle(3, 0);
        let (cut, executed) = (AtomicU64::new(0), AtomicU64::new(0));
        let clock = Clock { cut: &cut, executed: &executed };
        let long = Duration::from_secs(20);
        let place = |lane, stripe: usize, write: &dyn Fn()| {
            let at = stripe * SPAN;
            let write = |_| {
                write();
                None
            };
            marks.place(lane, &clock, || 0, (at, at + 8), write, |_| Some(()))
        };
        std::thread::scope(|s| {
            let (entered, inside) = mpsc::channel();
            let (release, released) = mpsc::channel::<()>();
            let place = &place;
            s.spawn(move || {
                let wrote = place(0, 0, &|| {
                    entered.send(()).unwrap();
                    let _ = released.recv_timeout(long);
                });
                assert_eq!(wrote, None);
            });
            inside.recv_timeout(long).unwrap();
            // Another stripe, from the same shard and from another.
            let (done, others) = mpsc::channel();
            s.spawn(move || {
                for lane in [0, 1] {
                    done.send(place(lane, 1, &|| ())).unwrap();
                }
            });
            assert_eq!(others.recv_timeout(long), Ok(None));
            assert_eq!(others.recv_timeout(long), Ok(None));
            // The stripe itself.
            let (same_done, same) = mpsc::channel();
            s.spawn(move || same_done.send(place(1, 0, &|| ())).unwrap());
            assert!(same.recv_timeout(Duration::from_millis(30)).is_err(), "two writers in one stripe");
            // Submission 1's cut.
            cut.store(1, Ordering::SeqCst);
            let parity = marks.cut();
            let (cut_done, waited) = mpsc::channel();
            let marks = &marks;
            s.spawn(move || {
                wait_for_writers(marks.writers(parity));
                cut_done.send(()).unwrap();
            });
            assert!(waited.recv_timeout(Duration::from_millis(30)).is_err(), "cut before the bytes landed");
            // Behind the cut, ahead of its execute: queued, with no wait.
            assert_eq!(place(1, 2, &|| panic!("written ahead of the execute")), Some(()));
            release.send(()).unwrap();
            waited.recv_timeout(long).unwrap();
            // The waiter of stripe 0 decides behind the cut.
            assert_eq!(same.recv_timeout(long), Ok(Some(())));
            executed.store(1, Ordering::SeqCst);
            // Submission 1 is the first to see stripes 0 and 1, not 2.
            assert_eq!(place(0, 0, &|| panic!("written under submission 1")), Some(()));
            assert_eq!(place(0, 1, &|| panic!("written under submission 1")), Some(()));
            assert_eq!(place(0, 2, &|| ()), None);
        });
    }

    /// A range over a stripe's bound with one stripe free and the other not
    /// goes one way, whole, whichever of them is busy and why: no submission
    /// sees half of it.
    #[test]
    fn a_range_over_mixed_stripes_goes_up_whole_or_not_at_all() {
        #[derive(Debug, PartialEq)]
        enum Way {
            InPlace(usize),
            Queued(usize),
        }
        const CUT: u64 = 7;
        let (from, to) = (SPAN - 8, 2 * SPAN + 8);
        let clock = Clock { cut: &AtomicU64::new(CUT), executed: &AtomicU64::new(CUT) };
        for busy in 0..3 {
            for behind_copy in [true, false] {
                let marks = idle(4, 0x1000);
                let word = |s: usize| {
                    [&marks.stripes[s].copy, &marks.stripes[s].direct].map(|mark| mark.load(Ordering::Relaxed))
                };
                let at = busy * SPAN + 16;
                if behind_copy {
                    marks.queued(at, at + 8, 3);
                    marks.sent([(at as u64, 8)].into_iter(), CUT, 3);
                } else {
                    marks.wrote(at, at + 8, CUT - 1);
                }
                let before: [[u64; 2]; 4] = std::array::from_fn(word);
                let place = |finished: u64| {
                    let queue = |stripes: &[Stripe]| {
                        assert!(stripes.iter().all(|stripe| stripe.order.try_lock().is_err()), "all of them are held");
                        stripes.iter().for_each(|stripe| stripe.queued(4));
                        Way::Queued(stripes.len())
                    };
                    marks.place(0, &clock, || finished, (from, to), |dst| Way::InPlace(dst as usize), queue)
                };
                // Submission 7 is in flight: one copy, and nothing in place.
                assert_eq!(place(CUT - 1), Way::Queued(3), "stripe {busy} is busy");
                for s in 0..3 {
                    assert_eq!(word(s), [pending(4), before[s][1]], "stripe {s}, stripe {busy} is busy");
                }
                assert_eq!(word(3), before[3]);
                // Its copy waits for a take: still one way. Then all in place.
                assert_eq!(place(CUT), Way::Queued(3));
                marks.sent([(from as u64, (to - from) as u64)].into_iter(), CUT, 4);
                assert_eq!(place(CUT), Way::InPlace(0x1000 + from));
                for s in 0..3 {
                    assert_eq!(word(s), [CUT, CUT + 1]);
                }
            }
        }
    }

    /// Ranges over the same stripes, from either side, take the stripes' locks
    /// in one order.
    #[test]
    fn ranges_of_many_stripes_never_deadlock() {
        let marks = idle(6, 0);
        let clock = Clock { cut: &AtomicU64::new(0), executed: &AtomicU64::new(0) };
        let inside: [AtomicUsize; 6] = Default::default();
        let (done, all) = mpsc::channel();
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let (marks, clock, inside, done) = (&marks, &clock, &inside, done.clone());
                s.spawn(move || {
                    let mut x = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(t as u64 + 1);
                    for _ in 0..4_000 {
                        let first = next(&mut x) % 6;
                        let last = first + next(&mut x) % (6 - first);
                        let write = |_| {
                            for count in &inside[first..=last] {
                                assert_eq!(count.fetch_add(1, Ordering::Relaxed), 0, "two writers in a stripe");
                            }
                            for count in &inside[first..=last] {
                                count.fetch_sub(1, Ordering::Relaxed);
                            }
                        };
                        let range = (first * SPAN + 8, last * SPAN + 16);
                        marks.place(t, clock, || 0, range, write, |_| panic!("no stripe is busy"));
                    }
                    done.send(()).unwrap();
                });
            }
            for _ in 0..THREADS {
                if all.recv_timeout(Duration::from_secs(60)).is_err() {
                    eprintln!("the writers are stuck");
                    std::process::abort();
                }
            }
        });
    }

    #[test]
    fn a_copy_without_upload_memory_leaves_its_stripes_pending() {
        let marks = idle(3, 0);
        let copy = |s: usize| marks.stripes[s].copy.load(Ordering::Relaxed);
        // Take 5 carried copies into every stripe. Those into stripe 1, and
        // one of the two into stripe 2, had no upload memory.
        marks.queued(0, 3 * SPAN, 5);
        marks.lost(&[(SPAN as u64 + 8, 64), (2 * SPAN as u64, 8)], 5);
        marks.sent([(0, 64), (2 * SPAN as u64 + 64, 8)].into_iter(), 9, 5);
        assert_eq!([0, 1, 2].map(copy), [9, pending(6), pending(6)]);
        assert_eq!(marks.check(0, 8, 9, 9), Verdict::InPlace);
        assert_eq!(marks.check(SPAN, SPAN + 8, 9, 9), Verdict::CopyPending);
        // The next copy into it that goes up clears the mark.
        marks.sent([(SPAN as u64, 8)].into_iter(), 10, 6);
        assert_eq!(copy(1), 10);
        // A copy queued behind the take keeps its own mark.
        marks.queued(0, 8, 8);
        marks.lost(&[(0, 8)], 6);
        assert_eq!(copy(0), pending(8));
    }

    /// A frame flip hands the card a range while an announcement of it makes
    /// its upload memory, waits for a stripe, or waits for its shard: over the
    /// real ranges, marks and upload memory.
    #[test]
    #[ignore = "requires a D3D12 host for upload memory, and the process to itself"]
    fn a_flip_under_an_announcement_keeps_it_off_the_cards_range() {
        use super::super::{SMALL_MAX, cards_own, shards, stage_pieces, written_in_place};
        use super::{MARKS, cut_locked, executed, start};
        const HEAP: usize = 8 * 64 * 1024;
        const OWN: (usize, usize) = (3 * 64 * 1024 + 512, 5 * 64 * 1024);
        static START: AtomicUsize = AtomicUsize::new(0);
        static FLIPS: AtomicUsize = AtomicUsize::new(0);
        fn flip(_: bool, _: u64) {
            let start = START.load(Ordering::Relaxed);
            cards_own(&[(start + OWN.0, start + OWN.1)]);
            // What held the stripes is executed: the next try goes in place.
            executed(1);
            FLIPS.fetch_add(1, Ordering::Relaxed);
        }
        let shard = || Shard { staging: crate::staging::Staging::new("upload memory of a test", flip), ..Shard::new() };
        let (title, card) = (vec![0x5au8; HEAP], vec![0u8; HEAP]);
        let base = title.as_ptr() as usize;
        START.store(base, Ordering::Relaxed);
        // Behind a cut and ahead of its execute, so queued at first.
        cut_locked(1);
        start(HEAP, card.as_ptr() as usize, true);
        let range = (base + 16, base + HEAP - 16);
        let mine = Mutex::new(shard());
        assert_eq!(written_in_place(&mine, 0, base, range, Event::WriteBack, SMALL_MAX), OWN.1 - OWN.0);
        assert_eq!(FLIPS.load(Ordering::Relaxed), 1);
        assert!(mine.lock().unwrap().queued.is_empty());
        for (i, &byte) in card.iter().enumerate() {
            let kept = (16..HEAP - 16).contains(&i) && !(OWN.0..OWN.1).contains(&i);
            // SAFETY: a byte of `card`, written through its address above.
            let byte = unsafe { std::ptr::read_volatile(&byte) };
            assert_eq!(byte, if kept { 0x5a } else { 0 }, "byte {i}");
        }
        // In place, the flip made while the writer waits for its stripe.
        const SMALL: (usize, usize) = (4096, 8192);
        const SMALL_OWN: (usize, usize) = (5000, 6000);
        let announce = || {
            let range = (base + SMALL.0, base + SMALL.1);
            assert_eq!(written_in_place(&mine, 0, base, range, Event::WriteBack, SMALL_MAX), SMALL_OWN.1 - SMALL_OWN.0);
        };
        let flip_small = || cards_own(&[(base + SMALL_OWN.0, base + SMALL_OWN.1)]);
        let at = |i: usize| (card.as_ptr() as usize + i) as *mut u8;
        // SAFETY: bytes of `card`, which nobody writes now.
        unsafe { std::ptr::write_bytes(at(SMALL.0), 0, SMALL.1 - SMALL.0) };
        cards_own(&[]);
        let stripe = &MARKS.get().unwrap().stripes[0];
        std::thread::scope(|s| {
            let held = stripe.order.lock().unwrap();
            s.spawn(announce);
            std::thread::sleep(Duration::from_millis(50));
            flip_small();
            drop(held);
        });
        for i in SMALL.0..SMALL.1 {
            // SAFETY: a byte of `card`, whose writer has returned.
            let byte = unsafe { std::ptr::read_volatile(at(i)) };
            assert_eq!(byte, if (SMALL_OWN.0..SMALL_OWN.1).contains(&i) { 0 } else { 0x5a }, "byte {i}");
        }
        // Queued, the flip made while the writer waits for its shard.
        cut_locked(2);
        cards_own(&[]);
        std::thread::scope(|s| {
            let held = mine.lock().unwrap();
            s.spawn(announce);
            while stripe.order.try_lock().is_ok() {
                std::thread::yield_now();
            }
            flip_small();
            drop(held);
        });
        let small: Vec<_> = mine.lock().unwrap().pending_small.iter().map(|w| (w.at as usize, usize::from(w.len))).collect();
        let half = |(from, to): (usize, usize)| (from, to - from);
        assert_eq!(small, [half((SMALL.0, SMALL_OWN.0)), half((SMALL_OWN.1, SMALL.1))]);
        // The queued way, without writes in place.
        cards_own(&[]);
        let held = shards()[0].lock().unwrap();
        let held = {
            let mut held = held;
            *held = shard();
            held
        };
        assert_eq!(stage_pieces(held, 0, base, &[range], Event::WriteBack, SMALL_MAX), OWN.1 - OWN.0);
        assert_eq!(FLIPS.load(Ordering::Relaxed), 2);
        let queued = std::mem::take(&mut shards()[0].lock().unwrap().queued);
        let ranges: Vec<_> = queued.iter().map(|q| (q.at as usize, (q.at + q.len) as usize)).collect();
        assert_eq!(ranges, [(16, OWN.0), (OWN.1, HEAP - 16)]);
    }

    /// Small writes whose submission had no upload memory go up with the next
    /// one that has, under an unrelated copy into the same stripe too, and the
    /// stripe is written in place only once their bytes are there.
    #[test]
    #[ignore = "requires a D3D12 host for upload memory, and the process to itself"]
    fn small_writes_without_upload_memory_go_up_with_the_next_submission() {
        use super::super::{
            Heap, REFUSE_CHUNKS, SMALL_MAX, Shadow, cards_own, feed, queued, send, shards, written_in_place,
        };
        use super::{MARKS, cut_locked, start};
        const HEAP: usize = 2 * SPAN;
        let (mut title, card) = (vec![0u8; HEAP], vec![0u8; HEAP]);
        let base = title.as_ptr() as usize;
        let map = card.as_ptr() as usize;
        // Behind a cut that is never executed, so everything is queued.
        cut_locked(1);
        start(HEAP, map, true);
        let (buffer, _) = crate::host::host().unwrap().upload_buffer(crate::hostmem::Pool::Upload, HEAP as u64).unwrap();
        let shadow = std::sync::Arc::new(Shadow::pieces(buffer, base as u64, HEAP as u64));
        feed().heap = Some(Heap { start: base, end: base + HEAP, shadow });
        let announce = |title: &mut [u8], (from, to): (usize, usize), value: u8| {
            // SAFETY: a range of `title`; the feed reads it by its address.
            unsafe { std::ptr::write_bytes(title.as_mut_ptr().add(from), value, to - from) };
            written_in_place(&shards()[0], 0, base, (base + from, base + to), Event::WriteBack, SMALL_MAX);
        };
        // The copies of a submission, onto the card.
        let submit = |number: u64, memory: bool| {
            let mut ranges = Vec::new();
            REFUSE_CHUNKS.set(!memory);
            send(number, |copies| {
                for copy in copies {
                    let mut data = std::ptr::null_mut();
                    // SAFETY: an upload buffer that holds the range, and the
                    // range of `card`, which nobody else uses now.
                    unsafe {
                        copy.from.Map(0, None, Some(&mut data)).unwrap();
                        let from = data.cast::<u8>().add(copy.offset as usize);
                        std::ptr::copy_nonoverlapping(from, (map + copy.at as usize) as *mut u8, copy.len as usize);
                        copy.from.Unmap(0, None);
                    }
                    ranges.push((copy.at as usize, (copy.at + copy.len) as usize));
                }
            });
            ranges.sort_unstable();
            ranges
        };
        let mark = || MARKS.get().unwrap().stripes[0].copy.load(Ordering::Relaxed);
        // SAFETY: a byte of `card`, written through its address.
        let on_card = |at: usize| unsafe { std::ptr::read_volatile((map + at) as *const u8) };

        announce(&mut title, (100, 200), 1);
        announce(&mut title, (400, 500), 2);
        assert_eq!(submit(2, false), []);
        assert!(queued() && mark() & PENDING != 0);
        // Again without memory, with a newer write over a part of the first.
        // A large copy into the stripe has memory of its own and goes up: the
        // stripe waits for the small ones all the same.
        announce(&mut title, (150, 250), 3);
        announce(&mut title, (50_000, 60_000), 5);
        assert_eq!(submit(3, false), [(50_000, 60_000)]);
        assert!(queued() && mark() & PENDING != 0);
        // Now an unrelated copy into the stripe has memory. Meanwhile the
        // card was given a part of the second range.
        cards_own(&[(base + 450, base + 500)]);
        announce(&mut title, (40_000, 40_100), 4);
        let sent = submit(4, true);
        assert!(sent.iter().all(|&(from, to)| to <= 450 || from >= 500), "{sent:?}");
        for at in 0..HEAP {
            let want = if (450..500).contains(&at) { 0 } else { title[at] };
            assert_eq!(on_card(at), want, "byte {at} after {sent:?}");
        }
        assert_eq!((on_card(120), on_card(200), on_card(449), on_card(40_050)), (1, 3, 2, 4));
        assert_eq!((queued(), mark()), (false, 4));
        feed().heap = None;
    }

    const THREADS: usize = 4;
    const STRIPES: usize = 12;
    const WORDS: usize = SPAN / 8;
    /// Words on either side of a stripe's bound that are announced.
    const NEAR: usize = 48;
    /// Words on either side of every second bound that make up one record: one
    /// thread writes them, all to one value, and announces them at once.
    const HALF: usize = 2;

    /// The bounds with a record, and the thread it belongs to.
    fn record(bound: usize) -> Option<usize> {
        bound.is_multiple_of(2).then_some(bound / 2 % THREADS)
    }

    fn next(x: &mut u64) -> usize {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        (*x >> 8) as usize
    }

    /// Copies taken by a submission, in the order of their numbers.
    type Copies = Vec<(u64, usize, Vec<u8>)>;

    struct World {
        title: Vec<AtomicU64>,
        card: Vec<AtomicU64>,
        /// Per word, the newest value whose announcement has returned.
        stated: Vec<AtomicU64>,
        marks: Marks,
        cut: AtomicU64,
        executed: AtomicU64,
        finished: AtomicU64,
        generation: AtomicUsize,
        shards: [Mutex<Shard>; THREADS],
        /// The copy queue: what it has not run, and how often it ran.
        copies: Mutex<(VecDeque<(u64, Copies)>, u64)>,
    }

    /// What the card is given with a submission.
    struct Sent {
        number: u64,
        stated: Vec<u64>,
        /// The stripes it is the first to see written in place.
        first: Vec<usize>,
    }

    /// The words the announcements touch.
    fn hot() -> impl Iterator<Item = usize> {
        (1..STRIPES).flat_map(|b| b * WORDS - NEAR..b * WORDS + NEAR)
    }

    impl World {
        fn new() -> World {
            let words = || (0..STRIPES * WORDS).map(|_| AtomicU64::new(0)).collect::<Vec<_>>();
            let card = words();
            let map = card.as_ptr() as usize;
            World {
                title: words(),
                card,
                stated: words(),
                marks: idle(STRIPES, map),
                cut: AtomicU64::new(0),
                executed: AtomicU64::new(0),
                finished: AtomicU64::new(0),
                generation: AtomicUsize::new(0),
                shards: std::array::from_fn(|_| Mutex::new(Shard::new())),
                copies: Mutex::default(),
            }
        }

        fn clock(&self) -> Clock<'_> {
            Clock { cut: &self.cut, executed: &self.executed }
        }

        fn card(&self) -> Vec<u64> {
            hot().map(|w| self.card[w].load(Ordering::Acquire)).collect()
        }

        /// As `written_in_place` does it, the bytes taken word by word since
        /// other threads write them meanwhile.
        fn announce(&self, thread: usize, from: usize, words: usize, pause: bool) {
            let wait = || {
                if pause {
                    std::thread::yield_now();
                }
            };
            let title = self.title.as_ptr() as usize;
            let (at, end) = (from * 8, (from + words) * 8);
            let words = from..from + words;
            let put = || {
                self.marks.place(
                    thread,
                    &self.clock(),
                    || self.finished.load(Ordering::Acquire),
                    (at, end),
                    |dst| {
                        assert_eq!(dst as usize, self.card.as_ptr() as usize + at);
                        let taken: Vec<u64> = words.clone().map(|w| self.title[w].load(Ordering::Relaxed)).collect();
                        for (w, v) in words.clone().zip(taken) {
                            wait();
                            self.card[w].store(v, Ordering::Relaxed);
                        }
                        true
                    },
                    |stripes| {
                        let mut shard = self.shards[thread].lock().unwrap();
                        let snapshot = |scratch: &mut Vec<u8>| {
                            let off = scratch.len();
                            for w in words.clone() {
                                scratch.extend_from_slice(&self.title[w].load(Ordering::Relaxed).to_ne_bytes());
                            }
                            off
                        };
                        if !shard.snapshot_with(thread, title, title + at, end - at, Event::WriteBack, snapshot) {
                            return false;
                        }
                        wait();
                        for stripe in stripes {
                            stripe.queued(self.generation.load(Ordering::Relaxed));
                        }
                        true
                    },
                )
            };
            // False: the scratch is full until the next take. Decided anew, as
            // where upload memory has to be made first.
            while !put() {
                std::thread::yield_now();
            }
        }

        /// As `take_all` and `direct::sent` do it.
        fn take(&self, number: u64, pause: bool) {
            let mut copies = Copies::new();
            let mut held = self.shards.each_ref().map(|shard| shard.lock().unwrap());
            let taken = self.generation.fetch_add(1, Ordering::Relaxed);
            for shard in &mut held {
                let scratch = std::mem::take(&mut shard.scratch);
                copies.extend(shard.pending_small.drain(..).map(|w| {
                    let from = w.scratch_off as usize;
                    (w.seq, w.at as usize, scratch[from..from + usize::from(w.len)].to_vec())
                }));
            }
            drop(held);
            if pause {
                std::thread::yield_now();
            }
            self.marks.sent(copies.iter().map(|c| (c.1 as u64, c.2.len() as u64)), number, taken);
            copies.sort_unstable_by_key(|c| c.0);
            self.copies.lock().unwrap().0.push_back((number, copies));
        }

        /// The copy queue runs what it was sent up to submission `number`.
        fn run_copies(&self, number: u64) {
            let mut queue = self.copies.lock().unwrap();
            while queue.0.front().is_some_and(|c| c.0 <= number) {
                let (_, copies) = queue.0.pop_front().unwrap();
                queue.1 += 1;
                for (_, at, bytes) in copies {
                    for (i, word) in bytes.chunks_exact(8).enumerate() {
                        self.card[at / 8 + i].store(u64::from_ne_bytes(word.try_into().unwrap()), Ordering::Release);
                    }
                }
            }
        }

        fn submit(&self, number: u64, x: &mut u64, queue: &mpsc::SyncSender<Sent>) -> Result<(), String> {
            let stated = hot().map(|w| self.stated[w].load(Ordering::Acquire)).collect();
            if next(x).is_multiple_of(3) {
                self.take(number, false);
            }
            self.take(number, next(x).is_multiple_of(2));
            // The copy queue may run at once, beside the submissions in
            // flight and ahead of this one's cut.
            if next(x).is_multiple_of(2) {
                self.run_copies(number);
            }
            self.cut.store(number, Ordering::SeqCst);
            let parity = self.marks.cut();
            wait_for_writers(self.marks.writers(parity));
            let first = (0..STRIPES).filter(|&s| self.marks.stripes[s].direct.load(Ordering::Acquire) == number).collect();
            // What this submission sees: its copies have run, nothing else is
            // written until it is executed.
            let mut torn = None;
            if next(x).is_multiple_of(2) {
                self.run_copies(number);
                for bound in (1..STRIPES).filter(|&b| record(b).is_some()) {
                    let words = bound * WORDS - HALF..bound * WORDS + HALF;
                    let seen: Vec<u64> = words.map(|w| self.card[w].load(Ordering::Acquire)).collect();
                    if seen.iter().any(|&v| v != seen[0]) {
                        torn = Some(format!("{number} sees half a record over bound {bound}: {seen:?}"));
                    }
                }
            }
            // From the cut to the execute nothing but the copy queue writes.
            let quiet = {
                let copies = self.copies.lock().unwrap();
                let before = self.card();
                std::thread::yield_now();
                let after = self.card();
                drop(copies);
                before == after
            };
            self.executed.store(number, Ordering::SeqCst);
            queue.send(Sent { number, stated, first }).unwrap();
            if let Some(torn) = torn {
                return Err(torn);
            }
            if quiet { Ok(()) } else { Err(format!("written in place between the cut and the execute of {number}")) }
        }

        /// The card runs a submission: every announcement that returned before
        /// it was submitted is there, nothing ever goes back to older bytes,
        /// and what it is the first to see in place stays as it is.
        fn run(&self, sent: &Sent, seen: &mut Vec<u64>) -> Result<(), String> {
            self.run_copies(sent.number);
            let ran = self.copies.lock().unwrap().1;
            let start = self.card();
            let n = sent.number;
            for (i, w) in hot().enumerate() {
                if start[i] < sent.stated[i] {
                    return Err(format!("{n}: word {w} is {}, {} was stated before it", start[i], sent.stated[i]));
                }
                if start[i] < seen[i] {
                    return Err(format!("{n}: word {w} went back from {} to {}", seen[i], start[i]));
                }
            }
            std::thread::yield_now();
            let end = self.card();
            // A later submission's copies may run beside this one.
            if self.copies.lock().unwrap().1 == ran {
                for (i, w) in hot().enumerate().filter(|(_, w)| sent.first.contains(&(w / WORDS))) {
                    if start[i] != end[i] {
                        return Err(format!("{n}: word {w} was written in place while it ran"));
                    }
                }
            }
            *seen = end;
            self.finished.store(n, Ordering::Release);
            Ok(())
        }
    }

    /// Threads write title words and announce them through shards of their
    /// own, over the same bytes and over bytes of their own, within a stripe
    /// and across two, while submissions are cut, run and finish. No submission
    /// sees half of a record that lies over a stripe's bound.
    #[test]
    fn concurrent_announcements_keep_the_last_writer_and_every_cut() {
        const SUBMISSIONS: u64 = 6_000;
        /// Announcements a thread may make more at each cut and at each
        /// finish, so neither side runs dry and every moment has some. Those
        /// behind a cut are queued, and hold their stripes for a while.
        const PACE: [u64; 2] = [1, 14];
        let world = World::new();
        let left = AtomicUsize::new(THREADS);
        let stop = AtomicBool::new(false);
        // Told once every thread is done: a panic would leave others waiting.
        let errors = Mutex::new(Vec::new());
        let check = |result: Result<(), String>| {
            if let Err(e) = result {
                stop.store(true, Ordering::Relaxed);
                errors.lock().unwrap().push(e);
            }
        };
        let mut number = 0;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let (world, left, stop) = (&world, &left, &stop);
                s.spawn(move || {
                    let mut x = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(t as u64 + 1);
                    let mut made = 0;
                    while !stop.load(Ordering::Relaxed) {
                        let moments = [&world.cut, &world.finished].map(|n| n.load(Ordering::Relaxed));
                        if made > PACE[0] * moments[0] + PACE[1] * moments[1] {
                            std::thread::yield_now();
                            continue;
                        }
                        made += 1;
                        let pause = next(&mut x).is_multiple_of(16);
                        let at = 1 + next(&mut x) % (STRIPES - 1);
                        let bound = at * WORDS;
                        if record(at) == Some(t) && next(&mut x).is_multiple_of(2) {
                            let words = bound - HALF..bound + HALF;
                            let value = world.title[words.start].load(Ordering::Relaxed) + 1;
                            for w in words.clone() {
                                world.title[w].store(value, Ordering::Release);
                            }
                            world.announce(t, words.start, 2 * HALF, pause);
                            for w in words {
                                world.stated[w].fetch_max(value, Ordering::AcqRel);
                            }
                            continue;
                        }
                        let (from, words) = if record(at).is_some() {
                            // Beside the record, in either of its stripes.
                            let most = NEAR - HALF;
                            let from = next(&mut x) % most;
                            let side = [bound - NEAR, bound + HALF][next(&mut x) % 2];
                            (side + from, 1 + next(&mut x) % (most - from))
                        } else if next(&mut x).is_multiple_of(3) {
                            // Bytes of this thread's, beside the others'.
                            (bound + t * (NEAR / THREADS), 1 + next(&mut x) % (NEAR / THREADS))
                        } else {
                            let from = bound - NEAR + next(&mut x) % (2 * NEAR - 1);
                            (from, 1 + next(&mut x) % (bound + NEAR - from))
                        };
                        let written = from + next(&mut x) % words;
                        let value = world.title[written].fetch_add(1, Ordering::AcqRel) + 1;
                        world.announce(t, from, words, pause);
                        world.stated[written].fetch_max(value, Ordering::AcqRel);
                    }
                    left.fetch_sub(1, Ordering::Release);
                });
            }
            let (queue, card) = mpsc::sync_channel::<Sent>(1);
            let (world, check) = (&world, &check);
            s.spawn(move || {
                let mut seen = world.card();
                for sent in card {
                    let ran = world.run(&sent, &mut seen);
                    if ran.is_err() {
                        world.finished.store(sent.number, Ordering::Release);
                    }
                    check(ran);
                }
            });
            let mut x = 0x2545_F491_4F6C_DD1Du64;
            loop {
                let last = left.load(Ordering::Acquire) == 0;
                number += 1;
                check(world.submit(number, &mut x, &queue));
                if last {
                    break;
                }
                if number == SUBMISSIONS {
                    stop.store(true, Ordering::Relaxed);
                }
                // Also with the card idle, where the next writes go in place.
                if next(&mut x).is_multiple_of(2) {
                    while world.finished.load(Ordering::Acquire) < number {
                        std::thread::yield_now();
                    }
                    for _ in 0..next(&mut x) % 4 {
                        std::thread::yield_now();
                    }
                }
            }
        });
        let errors = errors.into_inner().unwrap();
        assert!(errors.is_empty(), "{} failures, the first: {}", errors.len(), errors[0]);
        for w in hot() {
            let (card, title) = (world.card[w].load(Ordering::Relaxed), world.title[w].load(Ordering::Relaxed));
            assert_eq!(card, title, "word {w}");
        }
        // Every way was taken, with submissions going on.
        let counts: [u64; 3] = std::array::from_fn(|v| {
            world.marks.lanes.iter().map(|l| l.counts[2 * v].load(Ordering::Relaxed)).sum()
        });
        assert!(counts.iter().all(|&n| n > 1_000), "{counts:?} over {number} submissions");
        println!("in place, behind a copy, seen in flight: {counts:?} over {number} submissions");
    }
}
