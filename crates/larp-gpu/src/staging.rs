//! Upload memory for bytes the CPU sends to buffers in the card's memory.
//! A user cuts a piece of `n` bytes, writes the bytes into it, and queues a
//! copy out of it; the submission that takes the copy marks the piece taken
//! by its number. Pieces append to unused bytes of [`ARENA`]-byte arenas.
//! An arena rewinds only once nothing waits in it and the highest submission
//! that took a piece of it has finished. A piece of more than
//! [`ARENA_PIECE_MOST`] bytes is an upload buffer of its own, which the
//! caller retires once its copy is on a queue.
//!
//! Each user keeps its own [`Staging`] behind its own lock (the buffer
//! objects' uploads, `crate::shadow`; the fed heap, `crate::heapfeed`): the
//! arenas are written only under it.
//!
//! The lock protects the arenas; the host's call that makes upload memory is
//! made with no lock held, since the submitting thread waits for the users'
//! locks. So [`Staging::cut`] never makes memory: where no arena has room
//! and none is free, or the piece is a buffer of its own, it says what is
//! wanted ([`Want`]). The user lets its lock go, has it made
//! ([`Want::make`]), takes the lock again and cuts the piece from what was
//! made ([`Staging::cut_with`]). If another thread supplied an arena
//! meanwhile, the extra one is a spare until reused or trimmed.
//!
//! What the users keep for it: a piece's bytes are read and its copy queued
//! in one section of the user's lock, the cut included, so that a later
//! copy holds later bytes whichever threads make them.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use crate::heaps::trace;

use crate::host::host;

/// Bytes of an upload arena.
const ARENA: u64 = 16 << 20;
/// An upload of more than this gets a buffer of its own.
pub(crate) const ARENA_PIECE_MOST: u64 = 4 << 20;
/// Maximum number of idle spare arenas retained per [`Staging`] after each sweep (#1403).
const MAX_IDLE_ARENAS: usize = 4;
const IDLE_MS: u64 = 5_000;

// Heapfeed only: cumulative allocation demand and outcomes, not backing
// CreateHeap calls. A staging arena installed as a spare is NOT wasted.
struct HeapfeedCounts {
    requests: AtomicU64,
    bytes: AtomicU64,
    made: AtomicU64,
    made_bytes: AtomicU64,
    failed: AtomicU64,
    inflight: AtomicU64,
    peak: AtomicU64,
    installed: AtomicU64,
    spare: AtomicU64,
    abandoned: AtomicU64,
    make_ns: AtomicU64,
    max_make_ns: AtomicU64,
}

impl HeapfeedCounts {
    const fn new() -> Self {
        Self {
            requests: AtomicU64::new(0), bytes: AtomicU64::new(0),
            made: AtomicU64::new(0), made_bytes: AtomicU64::new(0),
            failed: AtomicU64::new(0), inflight: AtomicU64::new(0),
            peak: AtomicU64::new(0), installed: AtomicU64::new(0),
            spare: AtomicU64::new(0), abandoned: AtomicU64::new(0),
            make_ns: AtomicU64::new(0), max_make_ns: AtomicU64::new(0),
        }
    }
}

static HEAPFEED_COUNTS: [HeapfeedCounts; 2] = [const { HeapfeedCounts::new() }; 2];
static HEAPFEED_INFLIGHT: AtomicU64 = AtomicU64::new(0);
static HEAPFEED_PEAK: AtomicU64 = AtomicU64::new(0);

fn elapsed_ns(since: Instant, now: Instant) -> u64 {
    now.saturating_duration_since(since).as_nanos().min(u128::from(u64::MAX)) as u64
}

// The lifetime of an installed-as-spare arena ends at its first cut or
// at trim without a cut. Reusing an already used arena is not a new spare.
struct SpareLife {
    live: AtomicU64,
    peak: AtomicU64,
    first_use: AtomicU64,
    first_use_ns: AtomicU64,
    max_first_use_ns: AtomicU64,
    never_used_trim: AtomicU64,
    never_used_trim_ns: AtomicU64,
    max_never_used_trim_ns: AtomicU64,
}

impl SpareLife {
    const fn new() -> Self {
        Self {
            live: AtomicU64::new(0), peak: AtomicU64::new(0),
            first_use: AtomicU64::new(0), first_use_ns: AtomicU64::new(0),
            max_first_use_ns: AtomicU64::new(0),
            never_used_trim: AtomicU64::new(0), never_used_trim_ns: AtomicU64::new(0),
            max_never_used_trim_ns: AtomicU64::new(0),
        }
    }

    fn installed(&self, now: Instant) -> Option<Instant> {
        let n = self.live.fetch_add(1, Relaxed) + 1;
        self.peak.fetch_max(n, Relaxed);
        Some(now)
    }

    fn finish(&self, since: &mut Option<Instant>, now: Instant, used: bool) {
        let Some(since) = since.take() else { return };
        let ns = elapsed_ns(since, now);
        let (count, sum, max) = if used {
            (&self.first_use, &self.first_use_ns, &self.max_first_use_ns)
        } else {
            (&self.never_used_trim, &self.never_used_trim_ns, &self.max_never_used_trim_ns)
        };
        count.fetch_add(1, Relaxed);
        sum.fetch_add(ns, Relaxed);
        max.fetch_max(ns, Relaxed);
        self.live.fetch_sub(1, Relaxed);
    }
}

static SPARES: SpareLife = SpareLife::new();
static ARENAS_LIVE: AtomicU64 = AtomicU64::new(0);
static ARENAS_PEAK: AtomicU64 = AtomicU64::new(0);
static ARENAS_TRIMMED: AtomicU64 = AtomicU64::new(0);

struct HeapfeedAttempt {
    counts: Option<&'static HeapfeedCounts>,
    bytes: u64,
    success: bool,
    start: Option<Instant>,
}

impl HeapfeedAttempt {
    fn begin(heapfeed: bool, own: bool, bytes: u64) -> Self {
        let counts = (heapfeed && crate::perf_flags::heap_arena_diag())
            .then(|| &HEAPFEED_COUNTS[usize::from(own)]);
        if let Some(c) = counts {
            c.requests.fetch_add(1, Relaxed);
            c.bytes.fetch_add(bytes, Relaxed);
            let n = c.inflight.fetch_add(1, Relaxed) + 1;
            c.peak.fetch_max(n, Relaxed);
            let n = HEAPFEED_INFLIGHT.fetch_add(1, Relaxed) + 1;
            HEAPFEED_PEAK.fetch_max(n, Relaxed);
        }
        Self { counts, bytes, success: false, start: counts.map(|_| Instant::now()) }
    }
}

impl Drop for HeapfeedAttempt {
    fn drop(&mut self) {
        if let Some(c) = self.counts {
            if let Some(start) = self.start {
                let ns = elapsed_ns(start, Instant::now());
                c.make_ns.fetch_add(ns, Relaxed);
                c.max_make_ns.fetch_max(ns, Relaxed);
            }
            if self.success {
                c.made.fetch_add(1, Relaxed);
                c.made_bytes.fetch_add(self.bytes, Relaxed);
            } else {
                c.failed.fetch_add(1, Relaxed);
            }
            HEAPFEED_INFLIGHT.fetch_sub(1, Relaxed);
            c.inflight.fetch_sub(1, Relaxed);
        }
    }
}

/// Called by heapfeed::line outside FEED. Snapshots can differ briefly
/// during concurrent allocations, so compare cumulative deltas.
pub(crate) fn report_heapfeed_allocations() {
    if !crate::perf_flags::heap_arena_diag() { return; }
    for (kind, c) in ["arena_16mib", "own"].into_iter().zip(&HEAPFEED_COUNTS) {
        tracing::info!(
            kind, requests = c.requests.load(Relaxed), requested_bytes = c.bytes.load(Relaxed),
            made = c.made.load(Relaxed), made_bytes = c.made_bytes.load(Relaxed),
            failed = c.failed.load(Relaxed), inflight = c.inflight.load(Relaxed),
            peak_inflight = c.peak.load(Relaxed), installed = c.installed.load(Relaxed),
            installed_as_spare = c.spare.load(Relaxed), abandoned = c.abandoned.load(Relaxed),
            all_inflight = HEAPFEED_INFLIGHT.load(Relaxed),
            all_peak_inflight = HEAPFEED_PEAK.load(Relaxed),
            make_ns = c.make_ns.load(Relaxed), max_make_ns = c.max_make_ns.load(Relaxed),
            "heapfeed staging allocation cumulative"
        );
    }
    let first_use_ns = SPARES.first_use_ns.load(Relaxed);
    let never_used_trim_ns = SPARES.never_used_trim_ns.load(Relaxed);
    let live = SPARES.live.load(Relaxed);
    let first_use = SPARES.first_use.load(Relaxed);
    let never_used_trim = SPARES.never_used_trim.load(Relaxed);
    tracing::info!(
        arenas_live = ARENAS_LIVE.load(Relaxed), arenas_peak = ARENAS_PEAK.load(Relaxed),
        arenas_trimmed = ARENAS_TRIMMED.load(Relaxed),
        spare_live = live, spare_live_bytes = live.saturating_mul(ARENA),
        spare_peak = SPARES.peak.load(Relaxed),
        first_use, first_use_bytes = first_use.saturating_mul(ARENA),
        first_use_ns, max_first_use_ns = SPARES.max_first_use_ns.load(Relaxed),
        never_used_trim, never_used_trim_bytes = never_used_trim.saturating_mul(ARENA),
        never_used_trim_ns, max_never_used_trim_ns = SPARES.max_never_used_trim_ns.load(Relaxed),
        // Completed spare lifetimes only; does not include currently live
        // spares. MiB-ms avoids byte-ns overflow at normal run durations.
        completed_spare_mib_ms = (first_use_ns.saturating_add(never_used_trim_ns) / 1_000_000)
            .saturating_mul(ARENA >> 20),
        "heapfeed spare lifecycle cumulative"
    );
}

/// Upload memory cut for one upload: the CPU writes the piece, and the
/// copy of the submission that takes it reads it.
pub(crate) struct Piece {
    pub(crate) buffer: ID3D12Resource,
    /// Where the piece begins in `buffer`.
    pub(crate) offset: u64,
    /// Where the CPU writes it (`buffer`'s mapping at `offset`).
    pub(crate) data: *mut u8,
    /// The arena it was cut from; none for a buffer of its own.
    pub(crate) arena: Option<usize>,
}

/// One arena of upload memory.
struct Arena<B = ID3D12Resource> {
    buffer: B,
    data: *mut u8,
    /// Bytes cut since it was last (re)started.
    used: u64,
    usage: Usage,
    spare_since: Option<Instant>,
    trace_id: u64,
    trace_compact: bool,
}

impl<B> Arena<B> {
    fn append(&mut self, piece: u64) -> u64 {
        let at = self.used;
        debug_assert!(at + piece <= ARENA);
        if self.spare_since.is_some() {
            SPARES.finish(&mut self.spare_since, Instant::now(), true);
        }
        self.used += piece;
        self.usage.waiting += 1;
        self.usage.idle_since = None;
        if self.trace_id != 0 && !self.trace_compact {
            trace::event(trace::Event::ArenaCut, self.trace_id, at, piece, trace::current_id(), 6);
        }
        at
    }
}

#[derive(Default)]
struct Usage {
    /// Pieces cut and not yet taken by a submission.
    waiting: u32,
    /// The highest submission that took a piece of it: it can rewind
    /// once that one has finished and nothing waits in it.
    sent_in: u64,
    idle_since: Option<u64>,
}

impl Usage {
    fn reusable(&self, finished: u64) -> bool {
        self.waiting == 0 && self.sent_in <= finished
    }

    fn expired(&mut self, finished: u64, now: u64) -> bool {
        self.reusable(finished) && now.saturating_sub(*self.idle_since.get_or_insert(now)) >= IDLE_MS
    }
}

/// A user's arenas.
pub(crate) struct Staging<B = ID3D12Resource> {
    // Keep indices stable while queued pieces still refer to them.
    arenas: Vec<Option<Arena<B>>>,
    /// The arena pieces are cut from now.
    current: Option<usize>,
    /// The name its arenas are given on the host.
    name: &'static str,
    /// Told of every upload buffer made: whether an arena, and its bytes.
    made: fn(bool, u64),
    heapfeed: bool,
}

// SAFETY: the arenas' mappings are written only by the holder of the
// `Staging` (each user keeps it behind its own lock); D3D12 objects are
// free-threaded.
unsafe impl<B: Send> Send for Staging<B> {}

impl<B> Staging<B> {
    /// Adapted from @frizzynero's Whiskey v0.1.1. When the current arena
    /// fills, prefer the tightest unused tail over restarting a free arena.
    /// A waiting or in-flight prefix is never rewound, even for an exact fit.
    fn next_arena(&mut self, piece: u64, finished: u64, tails: bool) -> Option<usize> {
        // Remember the first reusable arena during the tail search.
        // A miss should not scan the whole table twice under the upload lock.
        let mut free = None;
        let mut best = None;
        for (i, slot) in self.arenas.iter().enumerate() {
            let Some(a) = slot else { continue };
            if a.usage.reusable(finished) {
                free.get_or_insert(i);
                if !tails {
                    break;
                }
            } else if tails && a.used + piece <= ARENA && best.is_none_or(|(_, used)| a.used >= used) {
                best = Some((i, a.used));
            }
        }
        if let Some((i, _)) = best {
            return Some(i);
        }
        let i = free?;
        let a = self.arenas[i].as_mut().unwrap();
        if a.trace_id != 0 {
            trace::event(trace::Event::Fence, 1, finished, 0, 0, 0);
            let (waiting, sent_in) = if a.trace_compact {
                (u64::from(a.usage.waiting), a.usage.sent_in)
            } else { (0, 0) };
            trace::event(trace::Event::ArenaReset, a.trace_id, finished, 1, waiting, sent_in);
        }
        a.used = 0;
        Some(i)
    }

    fn has_room(&self, piece: u64) -> bool {
        self.current.is_some_and(|i| self.arenas[i].as_ref().unwrap().used + piece <= ARENA)
    }

    /// Select backing for the aligned cut. Keep the original length for
    /// a dedicated allocation if an arena cannot be made.
    fn prepare_cut(&mut self, len: u64) -> Result<u64, Want> {
        let (name, made) = (self.name, self.made);
        let heapfeed = self.heapfeed;
        let want = |own| Want { len, own, name, made, heapfeed };
        if len > ARENA_PIECE_MOST {
            return Err(want(true));
        }
        let piece = len.max(1).next_multiple_of(16);
        if !self.has_room(piece) {
            static TAILS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let tails = *TAILS
                .get_or_init(|| std::env::var_os("LARP_UPLOAD_TAILS").is_some_and(|v| v == "1"));
            let Some(i) = self.next_arena(piece, crate::host::finished(), tails) else {
                return Err(want(false));
            };
            self.current = Some(i);
        }
        Ok(piece)
    }

    /// Submission `number` takes one piece of `arena`. Only the highest
    /// submission's completion, with no waiting pieces, permits a rewind.
    pub(crate) fn taken(&mut self, arena: Option<usize>, number: u64) {
        if let Some(i) = arena {
            let a = self.arenas[i].as_mut().unwrap();
            let usage = &mut a.usage;
            usage.waiting = usage.waiting.saturating_sub(1);
            usage.sent_in = usage.sent_in.max(number);
            if a.trace_id != 0 && !a.trace_compact {
                trace::event(trace::Event::ArenaTaken, a.trace_id, 1, number, 0, 0);
            }
        }
    }

    /// Takes spare arenas beyond [`MAX_IDLE_ARENAS`] or unused for [`IDLE_MS`].
    /// Keeps the current arena ready for the next cut. The caller drops the
    /// returned buffers outside its lock.
    pub(crate) fn trim(&mut self, finished: u64, now: u64) -> Vec<B> {
        let diag = self.heapfeed && crate::perf_flags::heap_arena_diag();
        let mut idle = 0usize;
        let mut released = Vec::new();
        for (i, slot) in self.arenas.iter_mut().enumerate() {
            if Some(i) == self.current {
                continue;
            }
            let Some(arena) = slot.as_mut() else {
                continue;
            };
            if arena.usage.reusable(finished) {
                if arena.usage.expired(finished, now) || idle >= MAX_IDLE_ARENAS {
                    let mut a = slot.take().unwrap();
                    if diag {
                        ARENAS_LIVE.fetch_sub(1, Relaxed);
                        ARENAS_TRIMMED.fetch_add(1, Relaxed);
                        if a.spare_since.is_some() {
                            SPARES.finish(&mut a.spare_since, Instant::now(), false);
                        }
                    }
                    if a.trace_id != 0 {
                        trace::event(trace::Event::Fence, 1, finished, 0, 0, 0);
                        let (completed, waiting, sent_in) = if a.trace_compact {
                            (finished, u64::from(a.usage.waiting), a.usage.sent_in)
                        } else { (0, 0, 0) };
                        trace::event(trace::Event::ArenaRemove, a.trace_id, 6, completed, waiting, sent_in);
                    }
                    released.push(a.buffer);
                } else {
                    idle += 1;
                }
            }
        }
        while self.arenas.last().is_some_and(Option::is_none) {
            self.arenas.pop();
        }
        if self.arenas.is_empty() && self.arenas.capacity() > MAX_IDLE_ARENAS {
            self.arenas.shrink_to_fit();
        }
        released
    }
}

impl Staging {
    /// No arenas yet. `name`: what its arenas are called on the host;
    /// `made`: told of each upload buffer made (whether an arena, bytes).
    pub(crate) const fn new(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made, heapfeed: false }
    }

    pub(crate) const fn new_heapfeed(name: &'static str, made: fn(bool, u64)) -> Staging {
        Staging { arenas: Vec::new(), current: None, name, made, heapfeed: true }
    }

    /// Upload memory for `len` bytes: from an arena, or a buffer of its own
    /// over [`ARENA_PIECE_MOST`]. Makes nothing: where that takes upload
    /// memory not yet made, what is wanted, which the caller makes with its
    /// lock let go and cuts from with [`Staging::cut_with`].
    pub(crate) fn cut(&mut self, len: u64) -> Result<Piece, Want> {
        let piece = self.prepare_cut(len)?;
        Ok(self.cut_current(piece))
    }

    /// Upload memory for `len` bytes from `made` (a [`Want`]'s, made with
    /// no lock held): a buffer of its own is the piece; an arena is added
    /// to the arenas, becomes the current one if that has no room for the
    /// piece, and the piece is cut from the current one. `Err(made)`, with
    /// nothing changed, where `made` cannot hold the piece (an arena for a
    /// piece over [`ARENA_PIECE_MOST`], a buffer of its own shorter than
    /// `len`): never for the `len` of the [`Want`] it was made for. The
    /// caller drops it with its lock let go.
    pub(crate) fn cut_with(&mut self, len: u64, made: Made) -> Result<Piece, Made> {
        if made.own {
            if made.len < len {
                return Err(made);
            }
            if self.heapfeed && crate::perf_flags::heap_arena_diag() {
                HEAPFEED_COUNTS[1].installed.fetch_add(1, Relaxed);
            }
            return Ok(Piece { buffer: made.buffer, offset: 0, data: made.data, arena: None });
        }
        if len > ARENA_PIECE_MOST {
            return Err(made);
        }
        let trace_id = if self.heapfeed { trace::id() } else { 0 };
        let origin_demand = made.trace_origin;
        let arena = Some(Arena {
            buffer: made.buffer, data: made.data, used: 0, usage: Usage::default(),
            spare_since: None, trace_id,
            trace_compact: trace_id != 0 && crate::perf_flags::heap_v32_trace(),
        });
        let i = self.arenas.iter().position(Option::is_none).unwrap_or(self.arenas.len());
        if i == self.arenas.len() {
            self.arenas.push(arena);
        } else {
            self.arenas[i] = arena;
        }
        let piece = len.max(1).next_multiple_of(16);
        let spare = self.has_room(piece);
        if !spare {
            self.current = Some(i);
        }
        if self.heapfeed && crate::perf_flags::heap_arena_diag() {
            HEAPFEED_COUNTS[0].installed.fetch_add(1, Relaxed);
            let n = ARENAS_LIVE.fetch_add(1, Relaxed) + 1;
            ARENAS_PEAK.fetch_max(n, Relaxed);
            if spare {
                HEAPFEED_COUNTS[0].spare.fetch_add(1, Relaxed);
                self.arenas[i].as_mut().unwrap().spare_since = SPARES.installed(Instant::now());
            }
        }
        if trace_id != 0 {
            trace::event(trace::Event::ArenaInstall, trace_id, ARENA, 6, u64::from(spare), origin_demand);
        }
        Ok(self.cut_current(piece))
    }

    /// [`Staging::cut_with`] of `made` where there is some and it holds the
    /// piece, else [`Staging::cut`]. What of `made` is not used stays in it,
    /// for the caller to drop with its lock let go.
    pub(crate) fn cut_from(&mut self, len: u64, made: &mut Option<Made>) -> Result<Piece, Want> {
        match made.take().map(|m| self.cut_with(len, m)) {
            Some(Ok(piece)) => Ok(piece),
            Some(Err(m)) => {
                *made = Some(m);
                self.cut(len)
            }
            None => self.cut(len),
        }
    }

    /// A piece of `piece` bytes (on 16) from the current arena, which has
    /// room for it.
    fn cut_current(&mut self, piece: u64) -> Piece {
        let i = self.current.expect("an arena with room is current");
        let a = self.arenas[i].as_mut().unwrap();
        let at = a.append(piece);
        // SAFETY: inside the arena's mapping (`ARENA` bytes).
        Piece { buffer: a.buffer.clone(), offset: at, data: unsafe { a.data.add(at as usize) }, arena: Some(i) }
    }
}

/// Upload memory a [`Staging::cut`] wants made: an arena, or a buffer of
/// its own of `len` bytes.
pub(crate) struct Want {
    len: u64,
    own: bool,
    name: &'static str,
    made: fn(bool, u64),
    heapfeed: bool,
}

impl Want {
    pub(crate) fn is_arena(&self) -> bool { !self.own }

    fn bytes(&self) -> u64 {
        if self.own { self.len } else { ARENA }
    }

    /// A close must capture the bytes now, before the caller reuses them.
    /// If a whole arena failed, try just this piece, still outside the lock.
    pub(crate) fn make_for_close(self) -> Option<Made> {
        self.make_for_close_with(|want| {
            #[cfg(all(test, windows))]
            if !want.own && crate::shadow::first_upload_tests::refuse_close_arena() {
                return None;
            }
            want.make()
        })
    }

    fn make_for_close_with<T>(self, mut make: impl FnMut(Self) -> Option<T>) -> Option<T> {
        if self.own {
            return make(self);
        }
        let dedicated = Self { own: true, ..self };
        make(self).or_else(|| make(dedicated))
    }

    /// Makes it on the host, with no lock of the user's held (the host's
    /// call may wait). `None` if the host made no upload buffer.
    pub(crate) fn make(self) -> Option<Made> {
        let bytes = self.bytes();
        let mut scope = self.heapfeed.then(|| trace::Scope::new(
            if self.own { trace::Source::StagingOwn } else { trace::Source::StagingArena }, bytes));
        let mut attempt = HeapfeedAttempt::begin(self.heapfeed, self.own, bytes);
        let host = host()?;
        let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bytes)?;
        if !self.own {
            let name = self.name;
            crate::host::name(&buffer, || name.into());
        }
        (self.made)(!self.own, bytes);
        attempt.success = true;
        let trace_origin = if self.heapfeed { trace::current_id() } else { 0 };
        if let Some(scope) = &mut scope { scope.success(); }
        Some(Made { buffer, data, own: self.own, len: bytes, trace_origin })
    }
}

/// Upload memory made for a [`Want`], for [`Staging::cut_with`].
pub(crate) struct Made {
    buffer: ID3D12Resource,
    data: *mut u8,
    own: bool,
    len: u64,
    trace_origin: u64,
}

impl Made {
    // Called only for a heapfeed Made which is discarded without installation,
    // after FEED is unlocked. No change to ownership or resource destruction.
    pub(crate) fn note_heapfeed_abandoned(&self) {
        if crate::perf_flags::heap_arena_diag() {
            HEAPFEED_COUNTS[usize::from(self.own)].abandoned.fetch_add(1, Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arena(id: usize, left: u64, waiting: u32, sent_in: u64) -> Option<Arena<usize>> {
        Some(Arena {
            buffer: id,
            data: std::ptr::null_mut(),
            used: ARENA - left,
            usage: Usage { waiting, sent_in, idle_since: None },
            spare_since: None,
            trace_id: 0,
            trace_compact: false,
        })
    }

    #[test]
    fn tightest_busy_tail_preserves_the_prefix_and_spares_the_free_arena() {
        let mut staging = Staging {
            arenas: vec![arena(0, 0, 0, 8), None, arena(2, 128, 1, 7), arena(3, 48, 0, 10)],
            current: Some(0),
            name: "tail test",
            made: |_, _| {},
            heapfeed: false,
        };
        let i = staging.next_arena(32, 8, true).unwrap();
        assert_eq!(i, 3);
        let tail = staging.arenas[i].as_mut().unwrap();
        assert_eq!(tail.append(32), ARENA - 48);
        assert_eq!(tail.append(16), ARENA - 16);
        assert_eq!(tail.used, ARENA);
        assert_eq!(tail.usage.waiting, 2);
        assert_eq!(tail.usage.sent_in, 10);
        assert_eq!(staging.arenas[0].as_ref().unwrap().used, ARENA);
        assert_eq!(staging.next_arena(128, 8, true), Some(2));
        assert_eq!(staging.next_arena(128, 8, false), Some(0));
        assert_eq!(staging.arenas[0].as_ref().unwrap().used, 0);
    }

    #[test]
    fn tail_miss_only_rewinds_the_first_free_slot_and_ties_keep_the_last_fit() {
        let mut staging = Staging {
            arenas: vec![None, arena(1, 8, 0, 2), arena(2, 32, 0, 4), arena(3, 64, 0, 1), arena(4, 32, 1, 0)],
            current: None,
            name: "tail selection",
            made: |_, _| {},
            heapfeed: false,
        };
        assert_eq!(staging.next_arena(32, 2, true), Some(4));
        assert_eq!(staging.arenas[1].as_ref().unwrap().used, ARENA - 8);
        assert_eq!(staging.next_arena(48, 2, true), Some(1));
        assert_eq!(staging.arenas[1].as_ref().unwrap().used, 0);
        for (i, left) in [(2, 32), (3, 64), (4, 32)] {
            assert_eq!(staging.arenas[i].as_ref().unwrap().used, ARENA - left);
        }
    }

    #[test]
    fn tail_waits_for_all_cuts_and_the_highest_fence_before_rewind_or_trim() {
        let mut staging = Staging {
            arenas: vec![arena(0, 32, 1, 12)],
            current: None,
            name: "tail test",
            made: |_, _| {},
            heapfeed: false,
        };
        assert_eq!(staging.next_arena(32, 12, true), Some(0));
        assert_eq!(staging.arenas[0].as_mut().unwrap().append(32), ARENA - 32);
        staging.taken(Some(0), 16);
        assert_eq!(staging.next_arena(16, 12, true), None);
        assert!(staging.trim(12, 0).is_empty());
        staging.taken(Some(0), 14);
        assert_eq!(staging.next_arena(16, 15, true), None);
        assert!(staging.trim(15, IDLE_MS).is_empty());
        assert_eq!(staging.arenas[0].as_ref().unwrap().used, ARENA);
        assert_eq!(staging.next_arena(16, 16, true), Some(0));
        let a = staging.arenas[0].as_mut().unwrap();
        assert_eq!(a.append(16), 0);
        staging.taken(Some(0), 17);
        assert!(staging.trim(17, IDLE_MS).is_empty());
        assert_eq!(staging.trim(17, 2 * IDLE_MS), [0]);
    }

    #[test]
    fn busy_short_tail_and_failed_arena_retry_only_the_unpadded_bytes() {
        let mut staging = Staging {
            arenas: vec![arena(0, 0, 1, 0), arena(1, 16, 1, 0)],
            current: Some(0),
            name: "tail test",
            made: |_, _| {},
            heapfeed: false,
        };
        let want = staging.prepare_cut(17).unwrap_err();
        let mut attempts = Vec::new();
        let size = want.make_for_close_with(|request| {
            attempts.push(request.bytes());
            request.own.then_some(request.bytes())
        });
        assert_eq!(attempts, [ARENA, 17]);
        assert_eq!(size, Some(17));
        assert_eq!(staging.current, Some(0));
        assert_eq!(staging.arenas[1].as_ref().unwrap().used, ARENA - 16);
    }

    #[test]
    fn close_upload_retries_only_a_failed_arena_at_exact_size() {
        const SMALL: u64 = 4099;
        const LARGE: u64 = ARENA_PIECE_MOST + 1;
        for (len, succeeds_on, expected) in [
            (SMALL, Some(1), &[(false, ARENA)][..]),
            (SMALL, Some(2), &[(false, ARENA), (true, SMALL)][..]),
            (SMALL, None, &[(false, ARENA), (true, SMALL)][..]),
            (LARGE, Some(1), &[(true, LARGE)][..]),
            (LARGE, None, &[(true, LARGE)][..]),
        ] {
            let mut staging = Staging::new("close test", |_, _| {});
            let Err(want) = staging.cut(len) else {
                panic!("empty staging needs backing");
            };
            let mut attempts = Vec::new();
            let made = want.make_for_close_with(|request| {
                attempts.push((request.own, request.bytes()));
                (Some(attempts.len()) == succeeds_on).then_some(request.bytes())
            });
            assert_eq!(attempts, expected);
            assert_eq!(made, succeeds_on.map(|i| expected[i - 1].1));
        }
    }

    #[test]
    fn a_spare_waits_for_every_piece_and_its_last_submission() {
        let mut usage = Usage { waiting: 1, sent_in: 12, idle_since: None };
        assert!(!usage.expired(12, 0));
        usage.waiting = 0;
        assert!(!usage.expired(11, 0));
        assert!(!usage.expired(12, 100));
        assert!(!usage.expired(12, 100 + IDLE_MS - 1));
        assert!(usage.expired(12, 100 + IDLE_MS));
    }

    #[test]
    fn trim_evicts_excess_idle_arenas_and_pops_trailing_none() {
        let make_arena = |id: usize, waiting: u32, sent_in: u64, idle_since: Option<u64>| {
            Some(Arena {
                buffer: id,
                data: std::ptr::null_mut(),
                used: ARENA,
                usage: Usage { waiting, sent_in, idle_since },
                spare_since: None,
                trace_id: 0,
                trace_compact: false,
            })
        };
        let mut staging = Staging {
            arenas: vec![
                None,
                make_arena(1, 1, 5, Some(0)),
                make_arena(2, 0, 11, Some(0)),
                make_arena(3, 0, 5, Some(0)),
                make_arena(4, 0, 5, Some(0)),
                make_arena(5, 0, 5, Some(IDLE_MS)),
                make_arena(6, 0, 5, Some(IDLE_MS)),
                make_arena(7, 0, 5, Some(IDLE_MS)),
                make_arena(8, 0, 5, Some(IDLE_MS)),
                make_arena(9, 0, 5, Some(IDLE_MS)),
                make_arena(10, 0, 5, Some(IDLE_MS)),
                None,
            ],
            current: Some(3),
            name: "test upload",
            made: |_, _| {},
            heapfeed: false,
        };
        let released = staging.trim(10, IDLE_MS + 1);
        assert_eq!(released, vec![4, 9, 10]);
        assert_eq!(staging.arenas.len(), 9);
        assert!(staging.arenas[0].is_none());
        assert!(staging.arenas[4].is_none());
    }
}
