//! Heap V3.4.1 backing, selected only for upload allocations by Vodka's heaps module.
//! Source: ForthtuN/larp 12a24535251b401ab62cfa182b2a156a067d37fd.
//! Native non-upload and fixed tile pools remain in heaps.rs.
//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. The opt-in V2.7 upload policy can retain one additional empty
//! upload heap while host RAM permits. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no pool lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;

/// The piece a buffer of `size` bytes takes (whole 64 KiB steps); `None`
/// where it is larger than [`MOST`] (the caller commits it).
fn piece_len(size: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    (len <= MOST).then_some(len)
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }
}

struct Heap {
    heap: ID3D12Heap,
    size: u64,
    free: Free,
    empty_since_ms: Option<u64>,
    // Nonzero only for a heap published by V3.2 optional growth. Unlike
    // slot indices this identity cannot be reused by later mandatory heaps.
    join_generation: u64,
    predicted_unused: bool,
}

impl Heap {
    fn empty(&self) -> bool {
        self.free.empty(self.size)
    }

    fn note_reuse(&mut self, kind: Kind) {
        if kind == Kind::Upload {
            if self.predicted_unused {
                self.predicted_unused = false;
                PREDICTED_REUSED.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(born) = self.empty_since_ms.take() {
                if reserve_tracking() {
                    reserve_v30::reserve_reused(reserve_now_ms(), born, self.size, 0, 0);
                }
            }
        }
    }

    fn note_empty(&mut self, kind: usize) {
        if kind == Kind::Upload as usize && self.empty() {
            self.empty_since_ms = Some(reserve_now_ms());
        }
    }

    fn note_trim(&self, kind: usize) {
        if kind == Kind::Upload as usize {
            if self.predicted_unused {
                PREDICTED_UNUSED_TRIM.fetch_add(1, Ordering::Relaxed);
            }
            if reserve_tracking() && let Some(born) = self.empty_since_ms {
                reserve_v30::reserve_trimmed(reserve_now_ms(), born, self.size);
            }
        }
    }
}

/// A heap's free pieces, apart from the heap (no device needed to test them).
struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > len {
            pieces.insert(len, size - len);
        }
        Free {
            pieces,
            bytes: size - len,
        }
    }

    /// The first suitable free piece (RC4), or best fit when explicitly enabled.
    fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.fit_policy(len, crate::perf_flags::heap_tuning())
    }

    // Existence checks never need the tightest hole or its address.
    fn has_fit(&self, len: u64) -> bool {
        self.bytes >= len && self.pieces.values().any(|&n| n >= len)
    }

    // Every free piece is STEP-aligned. Sum only complete arena-sized fits,
    // not fragmented tails which cannot satisfy an arena allocation.
    fn arena_capacity_until(&self, len: u64, limit: u64) -> u64 {
        if self.bytes < len { return 0; }
        let mut capacity = 0;
        for &n in self.pieces.values() {
            capacity += n / len * len;
            if capacity >= limit { break; }
        }
        capacity
    }

    #[cfg(test)]
    fn arena_capacity(&self, len: u64) -> u64 {
        self.arena_capacity_until(len, u64::MAX)
    }

    fn fit_policy(&self, len: u64, best_fit: bool) -> Option<(u64, u64)> {
        self.fit_policy_counted::<false>(len, best_fit, &mut SearchWork::default())
    }

    fn fit_policy_counted<const COUNT: bool>(&self, len: u64, best_fit: bool, work: &mut SearchWork) -> Option<(u64, u64)> {
        let mut pieces = self.pieces.iter().inspect(|_| {
            if COUNT { work.holes += 1; }
        });
        let piece = if best_fit {
            pieces.filter(|&(_, &n)| n >= len).min_by_key(|&(_, &n)| n)
        } else {
            pieces.find(|&(_, &n)| n >= len)
        };
        piece.map(|(&at, &n)| (at, n))
    }

    // Same first/best-fit choice, including the first offset on ties.
    // An exact-size hole is already optimal; no reason to scan the rest.
    fn fit_fast(&self, len: u64, best_fit: bool) -> Option<(u64, u64)> {
        self.fit_fast_counted::<false>(len, best_fit, &mut SearchWork::default())
    }

    fn fit_fast_counted<const COUNT: bool>(&self, len: u64, best_fit: bool, work: &mut SearchWork) -> Option<(u64, u64)> {
        if self.bytes < len { return None; }
        let mut best: Option<(u64, u64)> = None;
        for (&at, &n) in &self.pieces {
            if COUNT { work.holes += 1; }
            if n < len { continue; }
            if !best_fit || n == len { return Some((at, n)); }
            if best.is_none_or(|(_, size)| n < size) {
                best = Some((at, n));
            }
        }
        best
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at` ([`Free::fit`]'s).
    fn take(&mut self, at: u64, n: u64, len: u64) {
        self.pieces.remove(&at);
        if n > len {
            self.pieces.insert(at + len, n - len);
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &n)) = self.pieces.range(..at).next_back()
            && before + n == at
        {
            self.pieces.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = self.pieces.get(&(at + len)) {
            self.pieces.remove(&(at + len));
            len += n;
        }
        self.pieces.insert(at, len);
    }

    /// Every piece of a heap of `size` bytes is free.
    fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }
}

// Skip heaps which cannot fit, or cannot beat the fullest fitting heap
// already found. Input is in stable slot order, preserving tie behavior.
fn fullest_fit_fast<'a>(
    heaps: impl Iterator<Item = (usize, &'a Free)>,
    len: u64,
    best_fit: bool,
) -> Option<(u64, usize, u64, u64)> {
    fullest_fit_fast_counted::<false>(heaps, len, best_fit, &mut SearchWork::default())
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
struct SearchWork {
    heaps: u64,
    holes: u64,
}

type SearchChoice = Option<(u64, usize, u64, u64)>;

fn fullest_fit_fast_counted<'a, const COUNT: bool>(
    heaps: impl Iterator<Item = (usize, &'a Free)>,
    len: u64,
    best_fit: bool,
    work: &mut SearchWork,
) -> SearchChoice {
    let mut best: Option<(u64, usize, u64, u64)> = None;
    for (i, free) in heaps {
        if COUNT { work.heaps += 1; }
        if free.bytes < len || best.is_some_and(|(bytes, ..)| free.bytes >= bytes) {
            continue;
        }
        let fit = if COUNT {
            free.fit_fast_counted::<true>(len, best_fit, work)
        } else {
            free.fit_fast(len, best_fit)
        };
        if let Some((at, n)) = fit {
            best = Some((free.bytes, i, at, n));
            if free.bytes == len { break; }
        }
    }
    best
}

// Same stable slot order and hole-selection rule as the V2.8 probe.
fn fullest_fit_legacy<'a, const COUNT: bool>(
    heaps: impl Iterator<Item = (usize, &'a Free)>,
    len: u64,
    best_fit: bool,
    work: &mut SearchWork,
) -> SearchChoice {
    heaps.filter_map(|(i, free)| {
        if COUNT { work.heaps += 1; }
        let (at, n) = free.fit_policy_counted::<COUNT>(len, best_fit, work)?;
        Some((free.bytes, i, at, n))
    }).min_by_key(|&(free, ..)| free)
}

#[path = "heap_search_diag.rs"]
mod search_diag;
#[path = "heap_pool_lock.rs"]
mod pool_lock;
#[path = "heap_trace.rs"]
pub(crate) mod trace;
#[path = "heap_reserve_v30.rs"]
pub(crate) mod reserve_v30;
#[path = "heap_growth_v33.rs"]
pub(crate) mod growth_v33;

pub(crate) fn reserve_now_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_millis().min(u128::from(u64::MAX)) as u64
}

fn reserve_tracking() -> bool {
    crate::perf_flags::heap_v30_adaptive() || crate::perf_flags::heap_v30_diag()
}

// Only evidence from the existing standby worker/texture arena consumption.
// The flag is initialized outside the pool lock.
static PREDICTED_DEMAND_MS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_predicted_demand() {
    PREDICTED_DEMAND_MS.store(reserve_now_ms().saturating_add(1), Ordering::Relaxed);
}

fn predicted_demand(now: u64) -> bool {
    let stamp = PREDICTED_DEMAND_MS.load(Ordering::Relaxed);
    stamp != 0 && now.saturating_sub(stamp - 1) <= 2000
}

#[derive(Default)]
struct Pool {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
    // Vodka treats out-of-memory as a one-second retry, not permanent refusal.
    retry_after_ms: Option<u64>,
    /// Optional second empty upload heap, enabled by the periodic RAM sample.
    keep_extra_empty: bool,
    /// One speculative empty heap being made, counted against the spare cap.
    precreate_reserved: bool,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

static POOLS: Mutex<[Pool; 4]> = Mutex::new([
    Pool { heaps: Vec::new(), refused: false, retry_after_ms: None, keep_extra_empty: false, precreate_reserved: false },
    Pool { heaps: Vec::new(), refused: false, retry_after_ms: None, keep_extra_empty: false, precreate_reserved: false },
    Pool { heaps: Vec::new(), refused: false, retry_after_ms: None, keep_extra_empty: false, precreate_reserved: false },
    Pool { heaps: Vec::new(), refused: false, retry_after_ms: None, keep_extra_empty: false, precreate_reserved: false },
]);

/// Buffers placed, buffers given back, and heaps released.
static COUNT: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

// Mandatory upload growth misses take this gate; optional precreation only
// tries it. Never acquire it with POOLS held; existing allocations, piece
// returns and trimming do not take it.
static UPLOAD_GROWTH: crate::refill::Refill = crate::refill::Refill::new();
const UPLOAD_WAIT: std::time::Duration = std::time::Duration::from_secs(2);
// In the opt-in experiment the optional creator may release the mandatory
// gate after reserving capacity. It retains this independent gate and the
// reservation until installation or discard, bounding concurrency to 1+1.
static OPTIONAL_GROWTH: crate::refill::Refill = crate::refill::Refill::new();
static MANDATORY_PENDING: AtomicU32 = AtomicU32::new(0);
static OPTIONAL_IN_FLIGHT: AtomicU32 = AtomicU32::new(0);
// Deferred optional starts, mandatory overlap, redundant mandatory makes,
// failed mandatory makes recovered from capacity that appeared meanwhile.
static PRIORITY_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

// V3.1 diagnostics are independent of priority scheduling. Measure the same
// slow requests and driver calls with priority enabled and disabled.
struct GrowthLatency {
    count: AtomicU64,
    total_us: AtomicU64,
    max_us: AtomicU64,
    // Upper bounds in microseconds, plus a final overflow bucket.
    buckets: [AtomicU64; 8],
}

impl GrowthLatency {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total_us: AtomicU64::new(0),
            max_us: AtomicU64::new(0),
            buckets: [const { AtomicU64::new(0) }; 8],
        }
    }

    fn record(&self, us: u64) {
        let bucket = [100, 500, 1000, 2000, 5000, 10000, 50000]
            .iter().position(|&bound| us <= bound).unwrap_or(7);
        self.buckets[bucket].fetch_add(1, Ordering::Relaxed);
        self.total_us.fetch_add(us, Ordering::Relaxed);
        self.max_us.fetch_max(us, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    fn report(&self, operation: &str) {
        tracing::info!(
            operation,
            count = self.count.load(Ordering::Relaxed),
            total_us = self.total_us.load(Ordering::Relaxed),
            max_us = self.max_us.load(Ordering::Relaxed),
            buckets_us_100_500_1000_2000_5000_10000_50000_over =
                ?self.buckets.each_ref().map(|n| n.load(Ordering::Relaxed)),
            "heap V3.1 growth latency cumulative"
        );
    }
}

static V31_REQUEST_LATENCY: [GrowthLatency; 2] = [const { GrowthLatency::new() }; 2];
static V31_DRIVER_LATENCY: [GrowthLatency; 2] = [const { GrowthLatency::new() }; 2];
static V31_DRIVER_ACTIVE: AtomicU32 = AtomicU32::new(0);
static V31_DRIVER_PEAK: AtomicU32 = AtomicU32::new(0);
static V31_DRIVER_OVERLAP: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static V31_OPTIONAL_AVOIDED: AtomicU64 = AtomicU64::new(0);
static V31_OPTIONAL_REDUNDANT_BYTES: AtomicU64 = AtomicU64::new(0);
static OPTIONAL_DISCARDED_BYTES: AtomicU64 = AtomicU64::new(0);
static MANDATORY_REDUNDANT_BYTES: AtomicU64 = AtomicU64::new(0);

// V3.2 uses the existing UPLOAD_GROWTH mutex for both creators. An optional
// completion is published before that mutex is released, including all early
// exits. The low two bits encode the outcome; the upper bits are a generation.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
enum OptionalOutcome {
    Cancelled = 0,
    Failed = 1,
    Published = 2,
}

static V32_OPTIONAL_COMPLETION: AtomicU64 = AtomicU64::new(0);
// Rows: cancelled, failed, published; columns: actual optional heap hit,
// other fit, miss (extra create), refused. A miss after failure is a retry.
static V32_JOIN_OUTCOMES: [[AtomicU64; 4]; 3] =
    [const { [const { AtomicU64::new(0) }; 4] }; 3];
static V32_GATE_WAIT: [GrowthLatency; 2] = [const { GrowthLatency::new() }; 2];

struct OptionalCompletion<'a> {
    state: &'a AtomicU64,
    generation: u64,
    outcome: OptionalOutcome,
}

impl<'a> OptionalCompletion<'a> {
    fn new(state: &'a AtomicU64) -> Self {
        Self {
            state,
            generation: (state.load(Ordering::Relaxed) & !3).wrapping_add(4),
            outcome: OptionalOutcome::Cancelled,
        }
    }
}

impl Drop for OptionalCompletion<'_> {
    fn drop(&mut self) {
        // Only the owner of the common growth gate can publish this state.
        self.state.store(self.generation | self.outcome as u64, Ordering::Release);
    }
}

fn record_join<T>(before: u64, after: u64, origin: u64, result: &Probe<T>, counts: &[[AtomicU64; 4]; 3]) {
    if before == after { return; }
    let outcome = (after & 3) as usize;
    let result = match result {
        Probe::Fit(_) if outcome == OptionalOutcome::Published as usize && origin == (after & !3) => 0,
        Probe::Fit(_) => 1,
        Probe::Miss => 2,
        Probe::Refused => 3,
    };
    counts[outcome][result].fetch_add(1, Ordering::Relaxed);
}

fn growth_elapsed_us(start: std::time::Instant) -> u64 {
    start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

// Counts overlapping CreateHeap calls in this allocator, not concurrency
// inside the driver. Its implementation can still serialize these calls.
struct DriverActivity<'a> {
    active: &'a AtomicU32,
    latency: &'a GrowthLatency,
    started: std::time::Instant,
}

impl<'a> DriverActivity<'a> {
    fn begin(active: &'a AtomicU32, peak: &AtomicU32, overlap: &[AtomicU64; 2],
        latency: &'a [GrowthLatency; 2], optional: bool) -> Self {
        let role = usize::from(optional);
        let previous = active.fetch_add(1, Ordering::SeqCst);
        peak.fetch_max(previous + 1, Ordering::Relaxed);
        if previous != 0 { overlap[role].fetch_add(1, Ordering::Relaxed); }
        Self { active, latency: &latency[role], started: std::time::Instant::now() }
    }
}

impl Drop for DriverActivity<'_> {
    fn drop(&mut self) {
        let us = growth_elapsed_us(self.started);
        self.active.fetch_sub(1, Ordering::SeqCst);
        self.latency.record(us);
    }
}
// Logical placed Upload bytes, including reservations before resource
// creation. This is not the physical working set or committed fallback.
static UPLOAD_LIVE: AtomicU64 = AtomicU64::new(0);
static UPLOAD_PEAK: AtomicU64 = AtomicU64::new(0);

fn upload_taken(kind: Kind, len: u64) {
    if kind == Kind::Upload && crate::perf_flags::heap_arena_diag() {
        let live = UPLOAD_LIVE.fetch_add(len, Ordering::Relaxed) + len;
        UPLOAD_PEAK.fetch_max(live, Ordering::Relaxed);
    }
}

struct PendingMandatory<'a>(Option<&'a AtomicU32>);
impl<'a> PendingMandatory<'a> {
    fn new(counter: &'a AtomicU32, enabled: bool) -> Self {
        if enabled {
            counter.fetch_add(1, Ordering::SeqCst);
            Self(Some(counter))
        } else { Self(None) }
    }
}
impl Drop for PendingMandatory<'_> {
    fn drop(&mut self) {
        if let Some(counter) = self.0 { counter.fetch_sub(1, Ordering::SeqCst); }
    }
}

fn priority_ram_ok(available: Option<u64>, before: bool, priority: bool) -> bool {
    if !priority { return precreate_ram_ok(available, before); }
    let floor = EXTRA_UPLOAD_RAM_FLOOR + (if before { HEAP } else { 0 }) + HEAP;
    available.is_some_and(|bytes| bytes >= floor)
}

fn optional_deferred(priority: bool) -> bool {
    if priority && MANDATORY_PENDING.load(Ordering::SeqCst) != 0 {
        PRIORITY_STATS[0].fetch_add(1, Ordering::Relaxed);
        true
    } else { false }
}

// Best-effort owner at the instant a waiter first encounters contention,
// not a claim that the same thread held the gate throughout the wait.
static GROWTH_OWNER: AtomicU64 = AtomicU64::new(0);
static GROWTH_WAIT_BY_OWNER: [[AtomicU64; 3]; 3] =
    [const { [const { AtomicU64::new(0) }; 3] }; 3];
static GROWTH_LOG_BUDGET: AtomicU32 = AtomicU32::new(16);

struct GrowthGuard<'a> {
    guard: Option<crate::refill::Permit<'a>>,
    tracking: bool,
    waited: Option<(u64, u64, u32)>,
}

impl<'a> GrowthGuard<'a> {
    fn new(guard: crate::refill::Permit<'a>, tracking: bool, optional: bool, waited: Option<(u64, u64, u32)>) -> Self {
        if tracking {
            // SAFETY: reads the current thread identifier.
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            let role = if optional { 2u64 } else { 1u64 };
            GROWTH_OWNER.store((role << 32) | u64::from(tid), Ordering::Release);
        }
        Self { guard: Some(guard), tracking, waited }
    }
}

impl Drop for GrowthGuard<'_> {
    fn drop(&mut self) {
        if self.tracking { GROWTH_OWNER.store(0, Ordering::Release); }
        drop(self.guard.take());
        if let Some((owner, us, waiter)) = self.waited {
            let role = ((owner >> 32) as usize).min(2);
            let s = &GROWTH_WAIT_BY_OWNER[role];
            s[0].fetch_add(1, Ordering::Relaxed);
            s[1].fetch_add(us, Ordering::Relaxed);
            s[2].fetch_max(us, Ordering::Relaxed);
            if us >= 2000 && GROWTH_LOG_BUDGET.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(1)).is_ok() {
                tracing::info!(initial_owner_role = role, initial_owner_thread = owner as u32,
                    waiter_thread = waiter, wait_us = us, "heap growth gate contention");
            }
        }
    }
}

#[derive(Default)]
struct GrowthStats {
    misses: AtomicU64,
    contended: AtomicU64,
    wait_us: AtomicU64,
    max_wait_us: AtomicU64,
    recheck_hits: AtomicU64,
    recheck_refused: AtomicU64,
    creates: AtomicU64,
    failed: AtomicU64,
}

static UPLOAD_GROWTH_STATS: GrowthStats = GrowthStats {
    misses: AtomicU64::new(0),
    contended: AtomicU64::new(0),
    wait_us: AtomicU64::new(0),
    max_wait_us: AtomicU64::new(0),
    recheck_hits: AtomicU64::new(0),
    recheck_refused: AtomicU64::new(0),
    creates: AtomicU64::new(0),
    failed: AtomicU64::new(0),
};

// Cumulative: actual CreateHeap attempts, installs, successful makes discarded,
// driver failures, busy gate, refused, RAM pressure, cap, and already fit.
static PRECREATE_STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static PREDICTED_STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];
static PREDICTED_REUSED: AtomicU64 = AtomicU64::new(0);
static PREDICTED_UNUSED_TRIM: AtomicU64 = AtomicU64::new(0);
// Fixed source IDs (unknown plus 13 current source classes). Each observation
// is an actual mandatory gate wait, not elapsed time in a rendered frame.
static MANDATORY_WAIT_BY_SOURCE: [GrowthLatency; 14] = [const { GrowthLatency::new() }; 14];
// Bounded thread attribution even when source tracing is disabled. Overflow
// is explicit rather than conflating waits from different named threads.
static MANDATORY_WAIT_THREADS: [AtomicU32; 16] = [const { AtomicU32::new(0) }; 16];
static MANDATORY_WAIT_BY_THREAD: [GrowthLatency; 17] = [const { GrowthLatency::new() }; 17];

fn record_mandatory_wait(tid: u32, us: u64) {
    let index = MANDATORY_WAIT_THREADS.iter().position(|slot| {
        let current = slot.load(Ordering::Acquire);
        current == tid || (current == 0 &&
            slot.compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire)
                .map_or_else(|existing| existing == tid, |_| true))
    }).unwrap_or(MANDATORY_WAIT_THREADS.len());
    MANDATORY_WAIT_BY_THREAD[index].record(us);
    // Unknown (0) when source tracing and source diagnostics are both off.
    let source = trace::source() as usize;
    MANDATORY_WAIT_BY_SOURCE.get(source).unwrap_or(&MANDATORY_WAIT_BY_SOURCE[0]).record(us);
}
const PRE_ATTEMPT: usize = 0;
const PRE_INSTALLED: usize = 1;
const PRE_DISCARDED: usize = 2;
const PRE_FAILED: usize = 3;
const PRE_BUSY: usize = 4;
const PRE_REFUSED: usize = 5;
const PRE_PRESSURE: usize = 6;
const PRE_CAP: usize = 7;
const PRE_FIT: usize = 8;

fn pre_count(index: usize) {
    PRECREATE_STATS[index].fetch_add(1, Ordering::Relaxed);
}

fn joined_upload_growth() -> bool {
    crate::perf_flags::heap_v32_join_growth()
}

fn mandatory_wait_diagnostics(join: bool) -> bool {
    join || crate::perf_flags::heap_v31_growth_diag()
}

/// Cumulative bounded counters, read without the growth or pool locks.
pub(crate) fn report_upload_growth() {
    search_diag::report();
    pool_lock::report();
    trace::report();
    growth_v33::report();
    if reserve_tracking() { reserve_v30::report(); }
    if crate::perf_flags::heap_arena_diag() {
        tracing::info!(live_placed_bytes = UPLOAD_LIVE.load(Ordering::Relaxed),
            peak_placed_bytes = UPLOAD_PEAK.load(Ordering::Relaxed), "heap upload piece capacity cumulative");
    }
    let join = joined_upload_growth();
    if crate::perf_flags::heap_lock_diag() || join {
        GROWTH_LOG_BUDGET.store(16, Ordering::Relaxed);
        for (role, s) in GROWTH_WAIT_BY_OWNER.iter().enumerate() {
            let [waits, wait_us, max_wait_us] = s.each_ref().map(|n| n.load(Ordering::Relaxed));
            if waits != 0 {
                tracing::info!(initial_owner_role = role, waits, wait_us, max_wait_us,
                    "heap growth gate owner cumulative");
            }
        }
    }
    if crate::perf_flags::heap_priority_growth() || crate::perf_flags::heap_v30_predict() || join {
        let [deferred, mandatory_overlap, redundant_makes, failure_reused, failure_not_latched] =
            PRIORITY_STATS.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(deferred, mandatory_overlap, redundant_makes, failure_reused, failure_not_latched,
            "heap priority growth cumulative");
    }
    if crate::perf_flags::heap_v31_growth_diag() || join {
        V31_REQUEST_LATENCY[0].report("upload piece request: growth miss, no piece");
        V31_REQUEST_LATENCY[1].report("upload piece request: growth miss, piece returned");
        V31_DRIVER_LATENCY[0].report("upload CreateHeap: mandatory");
        V31_DRIVER_LATENCY[1].report("upload CreateHeap: optional");
        let [mandatory_overlap, optional_overlap] =
            V31_DRIVER_OVERLAP.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(
            active = V31_DRIVER_ACTIVE.load(Ordering::Relaxed),
            peak = V31_DRIVER_PEAK.load(Ordering::Relaxed),
            mandatory_overlap, optional_overlap,
            optional_avoided = V31_OPTIONAL_AVOIDED.load(Ordering::Relaxed),
            optional_redundant_bytes = V31_OPTIONAL_REDUNDANT_BYTES.load(Ordering::Relaxed),
            optional_discarded_bytes = OPTIONAL_DISCARDED_BYTES.load(Ordering::Relaxed),
            mandatory_redundant_bytes = MANDATORY_REDUNDANT_BYTES.load(Ordering::Relaxed),
            "heap V3.1 growth concurrency and redundancy cumulative"
        );
    }
    if join {
        for (outcome, counts) in ["cancelled", "driver_failed", "published"].into_iter().zip(&V32_JOIN_OUTCOMES) {
            let [joined_hit, other_fit, extra_create, refused] = counts.each_ref().map(|n| n.load(Ordering::Relaxed));
            tracing::info!(outcome, joined_hit, other_fit, extra_create, refused, "heap V3.2 optional completion recheck cumulative");
        }
        V32_GATE_WAIT[0].report("V3.2 gate wait without optional completion");
        V32_GATE_WAIT[1].report("V3.2 gate wait spanning optional completion");
    }
    if !crate::perf_flags::heap_v28() { return; }
    let s = &UPLOAD_GROWTH_STATS;
    tracing::info!(
        misses = s.misses.load(Ordering::Relaxed),
        contended = s.contended.load(Ordering::Relaxed),
        wait_us = s.wait_us.load(Ordering::Relaxed),
        max_wait_us = s.max_wait_us.load(Ordering::Relaxed),
        recheck_hits = s.recheck_hits.load(Ordering::Relaxed),
        recheck_refused = s.recheck_refused.load(Ordering::Relaxed),
        creates = s.creates.load(Ordering::Relaxed),
        failed = s.failed.load(Ordering::Relaxed),
        "heap V2.8: upload growth cumulative"
    );
    if crate::perf_flags::heap_v28_precreate() {
        let [attempted, installed, discarded, failed, busy, refused, pressure, cap, already_fit] =
            PRECREATE_STATS.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(
            attempted, installed, discarded, failed, busy, refused, pressure, cap, already_fit,
            "heap V2.8: optional upload heap precreation cumulative"
        );
    }
    if crate::perf_flags::heap_v341_precreate() != 0 {
        let [attempted, installed, discarded, failed, busy, refused, pressure, cap, already_fit] =
            PREDICTED_STATS.each_ref().map(|n| n.load(Ordering::Relaxed));
        tracing::info!(attempted, installed, discarded, failed, busy, refused, pressure, cap, already_fit,
            reused = PREDICTED_REUSED.load(Ordering::Relaxed),
            trimmed_unused = PREDICTED_UNUSED_TRIM.load(Ordering::Relaxed),
            "heap V3.4.1 predicted Upload precreation cumulative");
    }
    if mandatory_wait_diagnostics(join) {
        for (source, s) in MANDATORY_WAIT_BY_SOURCE.iter().enumerate() {
            if s.count.load(Ordering::Relaxed) != 0 {
                tracing::info!(source, waits = s.count.load(Ordering::Relaxed),
                    total_wait_us = s.total_us.load(Ordering::Relaxed),
                    max_wait_us = s.max_us.load(Ordering::Relaxed),
                    buckets_us_100_500_1000_2000_5000_10000_50000_over =
                        ?s.buckets.each_ref().map(|n| n.load(Ordering::Relaxed)),
                    "heap Upload mandatory gate wait by source cumulative");
            }
        }
        for (slot, s) in MANDATORY_WAIT_BY_THREAD.iter().enumerate() {
            if s.count.load(Ordering::Relaxed) != 0 {
                let thread = MANDATORY_WAIT_THREADS.get(slot).map(|id| id.load(Ordering::Acquire)).unwrap_or(0);
                tracing::info!(thread, overflow = slot == MANDATORY_WAIT_THREADS.len(),
                    waits = s.count.load(Ordering::Relaxed),
                    total_wait_us = s.total_us.load(Ordering::Relaxed),
                    max_wait_us = s.max_us.load(Ordering::Relaxed),
                    buckets_us_100_500_1000_2000_5000_10000_50000_over =
                        ?s.buckets.each_ref().map(|n| n.load(Ordering::Relaxed)),
                    "heap Upload mandatory gate wait by thread cumulative");
            }
        }
    }
}

enum Probe<T> {
    Fit(T),
    Refused,
    Miss,
}

enum GrowthPermit<'a, T> {
    Fit(T),
    Refused,
    Create(GrowthGuard<'a>),
}

/// A slow-path caller rechecks after acquiring the gate. The creator must
/// publish its reserved piece before returning; the gate is then dropped
/// before its caller places/maps a resource.
fn singleflight<'a, T>(
    gate: &'a crate::refill::Refill,
    stats: &GrowthStats,
    probe: impl FnOnce(bool) -> Probe<T>,
) -> GrowthPermit<'a, T> {
    stats.misses.fetch_add(1, Ordering::Relaxed);
    let production = std::ptr::eq(stats, &UPLOAD_GROWTH_STATS);
    let join = production && joined_upload_growth();
    let tracking = production && (join || crate::perf_flags::heap_lock_diag());
    let wait_diag = production && mandatory_wait_diagnostics(join);
    let optional_before = join.then(|| V32_OPTIONAL_COMPLETION.load(Ordering::Acquire));
    let mut waited = None;
    let guard = match gate.begin(std::time::Duration::ZERO) {
        Some(guard) => Some(guard),
        None => {
            stats.contended.fetch_add(1, Ordering::Relaxed);
            let owner = if tracking { GROWTH_OWNER.load(Ordering::Acquire) } else { 0 };
            let began = std::time::Instant::now();
            let _diag = BackingTiming::new("heaps.upload_growth_wait");
            let guard = gate.begin(UPLOAD_WAIT);
            let us = began.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
            stats.wait_us.fetch_add(us, Ordering::Relaxed);
            stats.max_wait_us.fetch_max(us, Ordering::Relaxed);
            if let Some(before) = optional_before {
                let completed = before != V32_OPTIONAL_COMPLETION.load(Ordering::Acquire);
                // This is the entire gate wait, possibly including time
                // queued behind another mandatory creator after publication.
                V32_GATE_WAIT[usize::from(completed)].record(us);
            }
            trace::wait(us.saturating_mul(1000));
            if tracking || wait_diag {
                // SAFETY: current thread identifier.
                let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
                if wait_diag { record_mandatory_wait(tid, us); }
                if tracking { waited = Some((owner, us, tid)); }
            }
            guard
        }
    };
    let guard = guard.map(|guard| GrowthGuard::new(guard, tracking, false, waited));
    match probe(guard.is_some()) {
        Probe::Fit(piece) => {
            stats.recheck_hits.fetch_add(1, Ordering::Relaxed);
            GrowthPermit::Fit(piece)
        }
        Probe::Refused => {
            stats.recheck_refused.fetch_add(1, Ordering::Relaxed);
            GrowthPermit::Refused
        }
        Probe::Miss => {
            // A timed-out or reentrant caller may fall back but never race a
            // second driver allocation. This is not a permanent pool refusal.
            if let Some(guard) = guard {
                stats.creates.fetch_add(1, Ordering::Relaxed);
                GrowthPermit::Create(guard)
            } else {
                GrowthPermit::Refused
            }
        }
    }
}

fn measured_pool(kind: usize, op: pool_lock::Op) -> pool_lock::Guard {
    pool_lock::lock(kind, op)
}

// Vodka has no source-branch stream_diag. Keep these timing probes opt-in
// while the full V3.4.1 growth, trace and pool-lock counters remain intact.
struct BackingTiming {
    name: &'static str,
    start: Option<std::time::Instant>,
}

impl BackingTiming {
    fn new(name: &'static str) -> Self {
        Self { name, start: (crate::perf_flags::heap_lock_diag()
            || crate::perf_flags::heap_v31_growth_diag()).then(std::time::Instant::now) }
    }
}

impl Drop for BackingTiming {
    fn drop(&mut self) {
        if let Some(start) = self.start {
            let us = growth_elapsed_us(start);
            if us >= 2000 {
                tracing::debug!(operation = self.name, elapsed_us = us, "heap backing latency");
            }
        }
    }
}

const EXTRA_UPLOAD_RAM_FLOOR: u64 = 2 << 30;

fn extra_upload_spare(available: Option<u64>) -> bool {
    available.is_some_and(|bytes| bytes >= EXTRA_UPLOAD_RAM_FLOOR)
}

fn empty_limit(kind: usize, keep_extra: bool, over_target: bool) -> usize {
    if over_target && kind == Kind::Card as usize {
        0
    } else if kind == Kind::Upload as usize && keep_extra {
        2
    } else {
        1
    }
}

const UPLOAD_EMPTY_CAP: usize = 2;

fn retained_empty_limit(limit: usize, reserved: bool) -> usize {
    // On low RAM the legacy one-spare limit is already at most this value.
    limit.min(UPLOAD_EMPTY_CAP - usize::from(reserved))
}

// V341 keeps its own one/two-spare policy with healthy memory. The upstream
// pressure sample may lower that policy, but must never increase it.
fn pressured_empty_limit(limit: usize, pressure_limit: usize) -> usize {
    limit.min(pressure_limit)
}

fn precreate_ram_ok(available: Option<u64>, before: bool) -> bool {
    let floor = EXTRA_UPLOAD_RAM_FLOOR + if before { HEAP } else { 0 };
    available.is_some_and(|bytes| bytes >= floor)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrecreateDecision {
    Fit,
    Refused,
    Cap,
    NotEarly,
    Make,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PriorityFailure {
    Deferred,
    AlreadyRefused,
    RefusedNow,
    RetryAfterOom,
}

fn precreate_decision(fit: bool, refused: bool, empty: usize, limit: usize, reserved: bool) -> PrecreateDecision {
    if fit {
        PrecreateDecision::Fit
    } else if refused {
        PrecreateDecision::Refused
    } else if reserved || empty >= limit.min(UPLOAD_EMPTY_CAP) {
        PrecreateDecision::Cap
    } else {
        PrecreateDecision::Make
    }
}

#[derive(Clone, Copy)]
struct PrecreatePrediction {
    threshold: u64,
    demand: u64,
}

impl PrecreatePrediction {
    // Only scan until the decision is determined. A zero/expired demand
    // still requires distinguishing true NoFit from positive capacity.
    fn capacity_limit(self) -> u64 {
        self.threshold.saturating_add(1).min(self.demand.max(1))
    }

    fn refreshed(self, fresh: Option<u64>, mandatory_pending: bool) -> Self {
        let demand = if mandatory_pending {
            self.demand
        } else {
            fresh.unwrap_or(0).min(self.demand)
        };
        Self { demand, ..self }
    }
}

fn refresh_backing_demand() -> Option<u64> {
    reserve_v30::backing_forecast(reserve_now_ms())
        .map(|demand| demand.saturating_sub(crate::texevents::v341_backing_credit()))
}

fn pool_arena_capacity_until<'a>(heaps: impl Iterator<Item = &'a Free>, len: u64, limit: u64) -> u64 {
    let mut capacity = 0u64;
    for free in heaps {
        capacity = capacity.saturating_add(free.arena_capacity_until(len, limit - capacity));
        if capacity >= limit { break; }
    }
    capacity
}

fn predicted_precreate_decision(capacity: u64, prediction: PrecreatePrediction, initial: bool,
    refused: bool, empty: usize, limit: usize, reserved: bool) -> PrecreateDecision {
    // The initial admission must still have a real arena fit; actual NoFit
    // recovery belongs to the existing API. After reservation, demand may
    // consume the last fit; don't discard a useful new heap for that reason.
    if prediction.threshold == 0 || (initial && capacity == 0) {
        return PrecreateDecision::NotEarly;
    }
    // Authoritative NoFit at recheck/publication takes precedence over an
    // expired prediction, even when a waiter has not incremented pending yet.
    if capacity == 0 {
        return precreate_decision(false, refused, empty, limit, reserved);
    }
    if refused { return PrecreateDecision::Refused; }
    if prediction.demand == 0 { return PrecreateDecision::NotEarly; }
    if capacity > prediction.threshold || capacity >= prediction.demand {
        return PrecreateDecision::Fit;
    }
    precreate_decision(false, false, empty, limit, reserved)
}

impl Pool {
    fn blocked(&self) -> bool {
        self.refused || self.retry_after_ms.is_some_and(|deadline| crate::host::now_ms() < deadline)
    }

    // Called with the same pool lock that protects reservation publication.
    fn record_failure(&mut self, error: Option<HRESULT>) -> PriorityFailure {
        if self.precreate_reserved {
            PriorityFailure::Deferred
        } else if self.refused {
            PriorityFailure::AlreadyRefused
        } else if error == Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            self.retry_after_ms = Some(crate::host::now_ms().saturating_add(1000));
            PriorityFailure::RetryAfterOom
        } else {
            self.refused = true;
            PriorityFailure::RefusedNow
        }
    }

    #[cfg(test)]
    fn priority_failure(&mut self) -> PriorityFailure {
        self.record_failure(None)
    }

    fn precreate_decision(&self, len: u64, reserved: bool) -> PrecreateDecision {
        let fast_exists = crate::perf_flags::heap_fast_exists();
        let fit = self.heaps.iter().flatten().any(|h| {
            if fast_exists { h.free.has_fit(len) } else { h.free.fit(len).is_some() }
        });
        let empty = self.heaps.iter().flatten().filter(|h| h.empty()).count();
        precreate_decision(fit, self.blocked(), empty,
            empty_limit(Kind::Upload as usize, self.keep_extra_empty, false), reserved)
    }

    fn preparation_decision(&self, len: u64, reserved: bool, prediction: Option<PrecreatePrediction>,
        initial: bool) -> PrecreateDecision {
        let Some(prediction) = prediction else { return self.precreate_decision(len, reserved); };
        let capacity = pool_arena_capacity_until(self.heaps.iter().flatten().map(|h| &h.free),
            len, prediction.capacity_limit());
        let limit = empty_limit(Kind::Upload as usize, self.keep_extra_empty, false);
        // Most sufficient-capacity/cancelled decisions need no empty count.
        let decision = predicted_precreate_decision(capacity, prediction, initial, self.blocked(), 0,
            limit, reserved);
        if decision != PrecreateDecision::Make { return decision; }
        let empty = self.heaps.iter().flatten().filter(|h| h.empty()).take(limit.min(UPLOAD_EMPTY_CAP)).count();
        predicted_precreate_decision(capacity, prediction, initial, self.blocked(), empty, limit, reserved)
    }

    fn install(&mut self, made: Heap) -> usize {
        self.retry_after_ms = None;
        match self.heaps.iter().position(Option::is_none) {
            Some(i) => {
                self.heaps[i] = Some(made);
                i
            }
            None => {
                self.heaps.push(Some(made));
                self.heaps.len() - 1
            }
        }
    }
}

/// Reservation is set under POOLS before the driver call; returns/trim see
/// it until the new heap is installed or discarded outside POOLS. Dropping
/// it on failure/unwind leaves the mandatory allocator usable.
struct PrecreateReservation(bool);

impl PrecreateReservation {
    fn complete(&mut self, pool: &mut Pool) {
        debug_assert!(self.0 && pool.precreate_reserved);
        pool.precreate_reserved = false;
        trace::event(trace::Event::ReserveEnd,1,1,0,0,0);
        self.0 = false;
    }
}

impl Drop for PrecreateReservation {
    fn drop(&mut self) {
        if self.0 {
            let mut pool=pool_lock::lock(Kind::Upload as usize, pool_lock::Op::ReleaseReservation);
            pool.precreate_reserved = false;
            trace::event(trace::Event::ReserveEnd,1,0,0,0,0);
        }
    }
}

fn try_precreate_gate(gate: &crate::refill::Refill) -> Option<crate::refill::Permit<'_>> {
    gate.begin(std::time::Duration::ZERO)
}

/// Remove only completely empty slots beyond the spare limit. Live slots
/// and their indices are untouched. The caller drops returned heaps unlocked.
fn trim_spares<T>(slots: &mut [Option<T>], keep: usize, empty: impl Fn(&T) -> bool) -> Vec<T> {
    slots.iter_mut().filter(|h| h.as_ref().is_some_and(&empty))
        .skip(keep).filter_map(Option::take).collect()
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no pool lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. V2.8 serializes mandatory upload growth and rechecks
/// room under POOLS, while other kinds and V2.7 keep the previous behavior.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    take_with_growth(device, kind, len, true)
}

#[track_caller]
fn take_with_growth(device: &ID3D12Device, kind: Kind, len: u64, grow: bool) -> Option<(ID3D12Heap, usize, u64)> {
    let join = grow && kind == Kind::Upload && joined_upload_growth();
    let before = join.then(|| V32_OPTIONAL_COMPLETION.load(Ordering::Acquire));
    // Start before the initial probe; record only actual growth misses.
    let started = (grow && kind == Kind::Upload && (join || crate::perf_flags::heap_v31_growth_diag()))
        .then(std::time::Instant::now);
    // Resolve diagnostics/policy flags before the first pool acquisition.
    if kind == Kind::Upload && reserve_tracking() { let _ = reserve_now_ms(); }
    match probe_piece(kind, len) {
        Probe::Fit(piece) => return Some(piece),
        Probe::Refused => return None,
        Probe::Miss if !grow => return None,
        Probe::Miss => {}
    }
    let result = if kind == Kind::Upload && (join || crate::perf_flags::heap_v28() || crate::perf_flags::heap_grow_one()) {
        let _pending = PendingMandatory::new(&MANDATORY_PENDING, join || crate::perf_flags::heap_priority_growth()
            || crate::perf_flags::heap_v30_predict());
        match singleflight(
            &UPLOAD_GROWTH,
            &UPLOAD_GROWTH_STATS,
            |held| {
                let mut origin = 0;
                let result = if before.is_some() {
                    probe_piece_with_origin(kind, len, false, Some(&mut origin))
                } else {
                    probe_piece_inner(kind, len, false)
                };
                if let Some(before) = before.filter(|_| held) {
                    // The gate excludes new optional completions during the
                    // recheck. This includes a completion racing the first
                    // probe, even if acquiring the gate did not block.
                    record_join(before, V32_OPTIONAL_COMPLETION.load(Ordering::Acquire),
                        origin, &result, &V32_JOIN_OUTCOMES);
                }
                result
            },
        ) {
            GrowthPermit::Fit(piece) => Some(piece),
            GrowthPermit::Refused => None,
            GrowthPermit::Create(guard) => {
                let made = create_heap_piece(device, kind, len);
                drop(guard);
                if made.is_none() {
                    UPLOAD_GROWTH_STATS.failed.fetch_add(1, Ordering::Relaxed);
                }
                made
            }
        }
    } else {
        create_heap_piece(device, kind, len)
    };
    if let Some(started) = started {
        V31_REQUEST_LATENCY[usize::from(result.is_some())].record(growth_elapsed_us(started));
    }
    result
}

#[inline]
fn choose_piece(pool: &Pool, len: u64, fast_fit: bool) -> SearchChoice {
    if fast_fit {
        fullest_fit_fast(
            pool.heaps.iter().enumerate().filter_map(|(i, h)| Some((i, &h.as_ref()?.free))),
            len,
            crate::perf_flags::heap_tuning(),
        )
    } else { pool
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let h = h.as_ref()?;
            let (at, n) = h.free.fit(len)?;
            Some((h.free.bytes, i, at, n))
        })
        .min_by_key(|&(free, ..)| free) }
}

fn probe_piece(kind: Kind, len: u64) -> Probe<(ID3D12Heap, usize, u64)> {
    probe_piece_inner(kind, len, true)
}

fn probe_piece_inner(kind: Kind, len: u64, allow_sample: bool) -> Probe<(ID3D12Heap, usize, u64)> {
    probe_piece_with_origin(kind, len, allow_sample, None)
}

fn probe_piece_with_origin(kind: Kind, len: u64, allow_sample: bool, origin: Option<&mut u64>) -> Probe<(ID3D12Heap, usize, u64)> {
    let fast_fit = crate::perf_flags::heap_v29_fast_fit();
    let sample = if allow_sample { search_diag::sample(kind) } else { None };
    // Allocate scratch only on sampled requests and before taking a pool lock.
    let mut snapshot = sample.map(|_| search_diag::Snapshot::new());
    let wait = sample.map(|_| std::time::Instant::now());
    let mut pool = measured_pool(kind as usize, pool_lock::Op::Probe);
    let wait_ns = wait.map(|at| search_diag::ns(at.elapsed())).unwrap_or(0);
    let capture_ns = snapshot.as_mut().map_or(0, |snapshot| {
        let start = std::time::Instant::now();
        snapshot.capture(&pool);
        search_diag::ns(start.elapsed())
    });
    // The real search is authoritative and runs exactly once under the lock.
    let fullest = choose_piece(&pool, len, fast_fit);
    let outcome = if fullest.is_some() { 1 } else if pool.refused { 2 } else { 0 };
    let (heap_id, offset) = fullest.map_or((0,0), |(_, i, at, _)| (trace::heap_id(kind as usize,i),at));
    trace::event(trace::Event::Probe,kind as u64,len,outcome,heap_id,offset);
    let result = if let Some((_, i, at, n)) = fullest
        && let Some(h) = pool.heaps[i].as_mut()
    {
        if let Some(origin) = origin { *origin = h.join_generation; }
        h.note_reuse(kind);
        h.free.take(at, n, len);
        trace::event(trace::Event::Alloc,heap_id,at,len,trace::current_id(),0);
        upload_taken(kind, len);
        Probe::Fit((h.heap.clone(), i, at))
    } else if pool.blocked() {
        if !pool.refused { trace::miss(); }
        Probe::Refused
    } else {
        trace::miss();
        Probe::Miss
    };
    drop(pool);
    // Never replay during the singleflight recheck, which owns the growth gate.
    if let (Some(order), Some(snapshot)) = (sample, snapshot) {
        let measured = search_diag::compare_snapshot(snapshot, len, order, fast_fit, fullest, wait_ns, capture_ns);
        search_diag::record(kind, order, measured);
    }
    result
}

#[track_caller]
fn create_heap_piece(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let priority = kind == Kind::Upload && crate::perf_flags::heap_priority_growth();
    let join = kind == Kind::Upload && joined_upload_growth();
    if priority && OPTIONAL_IN_FLIGHT.load(Ordering::SeqCst) != 0 {
        PRIORITY_STATS[1].fetch_add(1, Ordering::Relaxed);
    }
    let (mut created, error) = match make_heap(device, kind) {
        Ok(heap) => (Some(heap), None),
        Err(error) => (None, error),
    };
    // V3.1 parallel growth may publish a speculative heap during this
    // call; in V3.2 only a return to existing capacity can create a fit.
    if priority || join {
        let (result, reused, warn) = {
            let mut pool = measured_pool(kind as usize, pool_lock::Op::Install);
            let choice = choose_piece(&pool, len, crate::perf_flags::heap_v29_fast_fit());
            // Record the actual post-driver recheck before any allocation or
            // refusal changes the state. Replay can verify the exact fit.
            let outcome = if choice.is_some() { 1 } else if pool.refused { 2 } else { 0 };
            let (heap_id, offset) = choice.map_or((0, 0), |(_, i, at, _)| (trace::heap_id(kind as usize, i), at));
            trace::event(trace::Event::Probe, kind as u64, len, outcome, heap_id, offset);
            if outcome == 0 { trace::miss(); }
            if let Some((_, i, at, n)) = choice
                && let Some(h) = pool.heaps[i].as_mut()
            {
                h.note_reuse(kind);
                h.free.take(at, n, len);
                trace::event(trace::Event::Alloc,trace::heap_id(kind as usize,i),at,len,trace::current_id(),0);
                upload_taken(kind, len);
                (Some((h.heap.clone(), i, at)), true, false)
            } else if let Some((heap, size)) = created.take() {
                let number = pool.install(Heap { heap: heap.clone(), size, free: Free::first_taken(size, len), empty_since_ms: None, join_generation: 0, predicted_unused: false });
                trace::event(trace::Event::HeapInstall,trace::heap_id(kind as usize,number),size,kind as u64,0,0);
                trace::event(trace::Event::Alloc,trace::heap_id(kind as usize,number),0,len,trace::current_id(),1);
                upload_taken(kind, len);
                (Some((heap, number, 0)), false, false)
            } else {
                // A failed mandatory create must not permanently refuse the
                // pool while a reserved optional heap may still be published,
                // including the interval before its driver call.
                let failure = pool.record_failure(error);
                if failure == PriorityFailure::Deferred {
                    PRIORITY_STATS[4].fetch_add(1, Ordering::Relaxed);
                }
                let warn = failure == PriorityFailure::RefusedNow;
                if warn { trace::event(trace::Event::Refused,kind as u64,0,0,0,0); }
                (None, false, warn || failure == PriorityFailure::RetryAfterOom)
            }
        };
        // The fit decision and installation/refusal above are atomic with
        // respect to optional publication. Never release a driver heap locked.
        if warn {
            tracing::warn!(kind = kind as usize, ?error, "heap growth failed; falling back to committed buffers");
        }
        if reused {
            if let Some((heap, size)) = created {
                PRIORITY_STATS[2].fetch_add(1, Ordering::Relaxed);
                MANDATORY_REDUNDANT_BYTES.fetch_add(size, Ordering::Relaxed);
                crate::hostmem::heap_of_pieces_gone(kind.place(), size);
                COUNT[2].fetch_add(1, Ordering::Relaxed);
                let _diag = BackingTiming::new("heaps.upload_release_redundant");
                drop(heap);
            } else {
                PRIORITY_STATS[3].fetch_add(1, Ordering::Relaxed);
            }
        }
        return result;
    }
    let Some((heap, size)) = created else {
        let warn = {
            let mut pool = measured_pool(kind as usize, pool_lock::Op::Install);
            let failure = pool.record_failure(error);
            if failure == PriorityFailure::RefusedNow {
                trace::event(trace::Event::Refused,kind as u64,0,0,0,0);
            }
            matches!(failure, PriorityFailure::RefusedNow | PriorityFailure::RetryAfterOom)
        };
        if warn {
            tracing::warn!(kind = kind as usize, ?error, "heap growth failed; falling back to committed buffers");
        }
        return None;
    };
    let made = Heap {
        heap: heap.clone(),
        size,
        free: Free::first_taken(size, len),
        empty_since_ms: None,
        join_generation: 0,
        predicted_unused: false,
    };
    let number = {
        let mut pool = measured_pool(kind as usize, pool_lock::Op::Install);
        let number = pool.install(made);
        trace::event(trace::Event::HeapInstall,trace::heap_id(kind as usize,number),size,kind as u64,0,0);
        trace::event(trace::Event::Alloc,trace::heap_id(kind as usize,number),0,len,trace::current_id(),1);
        upload_taken(kind, len);
        number
    };
    Some((heap, number, 0))
}

/// Driver creation, accounting and residency are shared by mandatory and
/// optional paths. Only the mandatory caller can set the refusal latch.
#[track_caller]
fn make_heap(device: &ID3D12Device, kind: Kind) -> Result<(ID3D12Heap, u64), Option<HRESULT>> {
    make_heap_with_origin(device, kind, false)
}

#[track_caller]
fn make_heap_with_origin(device: &ID3D12Device, kind: Kind, optional: bool) -> Result<(ID3D12Heap, u64), Option<HRESULT>> {
    let size = super::heap_size();
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: size,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = {
        let _diag = (kind == Kind::Upload).then(|| BackingTiming::new("heaps.upload_create_heap"));
        let _origin = crate::perf_flags::heap_lock_diag().then(|| BackingTiming::new(
            if optional { "heaps.create_optional" } else { "heaps.create_mandatory" }
        ));
        let forecast = kind == Kind::Upload && (crate::perf_flags::heap_v30_predict() || crate::perf_flags::heap_v30_standby());
        let began = (crate::perf_flags::heap_search_diag() || crate::perf_flags::heap_lock_diag() || forecast).then(std::time::Instant::now);
        let driver_id = trace::id();
        trace::growth();
        trace::event(trace::Event::DriverBegin,driver_id,kind as u64,size,u64::from(optional),trace::current_id());
        let activity = (kind == Kind::Upload && (crate::perf_flags::heap_v31_growth_diag()
            || joined_upload_growth()))
            .then(|| DriverActivity::begin(&V31_DRIVER_ACTIVE, &V31_DRIVER_PEAK, &V31_DRIVER_OVERLAP,
                &V31_DRIVER_LATENCY, optional));
        let result = unsafe { device.CreateHeap(&desc, &mut heap) };
        drop(activity);
        let ok = result.is_ok() && heap.is_some();
        trace::event(trace::Event::DriverEnd,driver_id,kind as u64,size,u64::from(optional),u64::from(ok));
        if let Some(began) = began {
            let elapsed = began.elapsed();
            search_diag::driver_create(kind, optional, search_diag::ns(elapsed), ok);
            if forecast && ok {
                reserve_v30::observe_create(reserve_now_ms(),elapsed.as_millis().min(u128::from(u64::MAX)) as u64);
            }
        }
        result
    };
    let error = made.as_ref().err().map(|e| e.code());
    let heap = made.ok().and(heap).ok_or(error)?;
    crate::made::at("heap of placed buffers", size);
    crate::hostmem::heap_of_pieces(kind.place(), size);
    // Vodka's placed-resource residency policy does not use a priority setter.
    crate::host::name(&heap, || "a heap of placed buffers".into());
    Ok((heap, size))
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let over_target = crate::perf_flags::heap_tuning() && kind == Kind::Card as usize
        && crate::cardmem::figures().is_some_and(|f| f.used > f.target());
    let released = {
        let mut pool = measured_pool(kind, pool_lock::Op::Return);
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free.give_back(at, len);
        trace::event(trace::Event::Free,trace::heap_id(kind,heap),at,len,0,0);
        h.note_empty(kind);
        if kind == Kind::Upload as usize && crate::perf_flags::heap_arena_diag() {
            UPLOAD_LIVE.fetch_sub(len, Ordering::Relaxed);
        }
        let limit = retained_empty_limit(empty_limit(kind, pool.keep_extra_empty, over_target), pool.precreate_reserved);
        let pressure_limit = super::UPLOAD_SPARES.load(Ordering::Relaxed);
        let retire = if pool.heaps[heap].as_ref().is_some_and(Heap::empty) {
            let others = pool.heaps.iter().enumerate().filter_map(|(i, h)| {
                (i != heap && h.as_ref().is_some_and(Heap::empty)).then_some(i)
            });
            if kind == Kind::Upload as usize && pressure_limit < super::UPLOAD_LIMIT {
                super::retire_on_return(pressured_empty_limit(limit, pressure_limit), heap, others)
            } else if others.take(limit).count() >= limit {
                Some(heap)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(retire) = retire {
            let removed = pool.heaps[retire].take();
            if let Some(h) = &removed { h.note_trim(kind); }
            trace::event(trace::Event::HeapRemove,trace::heap_id(kind,retire),kind as u64,0,0,0);
            removed
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    if let Some(h) = released {
        if kind == Kind::Upload as usize {
            retire_uploads(vec![h]);
            return;
        }
        let place = if kind == Kind::Card as usize { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
        crate::hostmem::heap_of_pieces_gone(place, h.size);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// Periodically refresh the optional upload spare policy. Sample RAM before
/// taking POOLS and release only fully empty surplus heaps after unlocking.
/// A failed memory query conservatively restores the legacy one-spare rule.
pub(super) fn trim_upload_spares() {
    let pressure_limit = super::UPLOAD_SPARES.load(Ordering::Relaxed);
    let pressure = pressure_limit < super::UPLOAD_LIMIT;
    let retain = crate::perf_flags::heap_v27();
    if !retain && !pressure { return; }
    let available = crate::host::available_physical_ram();
    trace::event(trace::Event::Ram,available.unwrap_or(u64::MAX),0,0,0,0);
    let adaptive = crate::perf_flags::heap_v30_adaptive();
    let now = reserve_now_ms();
    let (released, changed, kept_empty, keep_extra) = {
        let mut pool = pool_lock::lock(Kind::Upload as usize, pool_lock::Op::Trim);
        let keep_extra = if pressure || !retain {
            false
        } else if adaptive {
            reserve_v30::reserve_limit(reserve_v30::AdaptiveInput {
                available_ram: available, previous_limit: if pool.keep_extra_empty {2} else {1},
                recently_reused: reserve_v30::recently_reused(now), predicted_demand: predicted_demand(now),
            }) == 2
        } else { extra_upload_spare(available) };
        let changed = pool.keep_extra_empty != keep_extra;
        pool.keep_extra_empty = keep_extra;
        let limit = pressured_empty_limit(empty_limit(Kind::Upload as usize, keep_extra, false), pressure_limit);
        trace::event(trace::Event::ReserveLimit,1,limit as u64,u64::from(pool.precreate_reserved),available.unwrap_or(u64::MAX),0);
        let limit = retained_empty_limit(limit, pool.precreate_reserved);
        let newest = if pressure && limit == 1 {
            pool.heaps.iter().enumerate().filter_map(|(i, slot)| {
                slot.as_ref().filter(|h| h.empty()).map(|h| (i, h.empty_since_ms))
            }).max_by_key(|&(_, since)| since).map(|(i, _)| i)
        } else { None };
        let mut released = Vec::new();
        let mut retained = 0;
        for (i, slot) in pool.heaps.iter_mut().enumerate() {
            if !slot.as_ref().is_some_and(Heap::empty) { continue; }
            if pressure {
                if !super::trim_upload(1, slot.as_ref().and_then(|h| h.empty_since_ms), now, limit, newest == Some(i)) {
                    continue;
                }
            } else if retained < limit { retained += 1; continue; }
            if let Some(h) = slot.take() {
                h.note_trim(Kind::Upload as usize);
                trace::event(trace::Event::HeapRemove,trace::heap_id(Kind::Upload as usize,i),Kind::Upload as u64,0,0,0);
                released.push(h);
            }
        }
        let kept_empty = pool.heaps.iter().flatten().filter(|h| h.empty()).count();
        (released, changed, kept_empty, keep_extra)
    };
    if changed || kept_empty > 1 || !released.is_empty() {
        tracing::info!(
            keep_extra,
            kept_empty,
            available_mib = ?available.map(|bytes| bytes >> 20),
            released = released.len(),
            "heap V2.7: optional second empty upload heap"
        );
    }
    if !released.is_empty() {
        retire_uploads(released);
    }
}

// Use the shared upstream byte budget on return and periodic paths. Driver
// release can block; pool removal and tracing have already completed.
// Optional precreate discards remain synchronous until their reservation ends.
struct UploadReleaseBatch {
    heaps: Vec<Heap>,
    reservation: Option<super::DeferredBytes<'static>>,
}

impl Drop for UploadReleaseBatch {
    fn drop(&mut self) {
        for h in self.heaps.drain(..) {
            crate::hostmem::heap_of_pieces_gone(crate::hostmem::Place::Pc, h.size);
            COUNT[2].fetch_add(1, Ordering::Relaxed);
            let _diag = BackingTiming::new("heaps.upload_release_heap");
            drop(h);
        }
        // The reservation is released only after all driver destruction.
    }
}

fn retire_uploads(heaps: Vec<Heap>) {
    use std::sync::{OnceLock, mpsc};
    static REAPER: OnceLock<Option<mpsc::SyncSender<UploadReleaseBatch>>> = OnceLock::new();
    let bytes = heaps.iter().map(|h| h.size).sum();
    let batch = UploadReleaseBatch { heaps, reservation: super::reserve_heap_release(bytes) };
    if batch.reservation.is_none() { return; }
    let worker = REAPER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel(8);
        std::thread::Builder::new().name("larp-upload-release-v341".into())
            .spawn(move || {
                // SAFETY: lower only this background reaper thread's priority.
                unsafe {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                rx.into_iter().for_each(drop);
            }).ok().map(|_| tx)
    });
    if let Some(tx) = worker {
        let _ = tx.try_send(batch);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    buffer_with_growth(device, kind, pool, size, state, flags, true)
}

/// Speculative upload staging may use existing free pieces only. A miss
/// never creates a heap, changes the refusal latch, or commits a buffer.
#[track_caller]
pub(crate) fn upload_existing(
    device: &ID3D12Device,
    pool: crate::hostmem::Pool,
    size: u64,
) -> Option<ID3D12Resource> {
    buffer_with_growth(
        device,
        Kind::Upload,
        pool,
        size,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_FLAG_NONE,
        false,
    )
}

/// Distinguish an authoritative no-fit from an actual driver failure or
/// permanent growth refusal (neither of which should trigger short retries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UploadAheadError {
    NoFit,
    Failed,
}

/// The outcome of this preparation only, including a driver attempt that
/// failed, was discarded, or used the genuine NoFit fallback.
pub(crate) struct UploadPreparationResult {
    pub(crate) result: Result<(), UploadAheadError>,
    pub(crate) driver_started: bool,
}

pub(crate) struct UploadPreparationAttempt {
    driver_started: bool,
}

impl UploadPreparationResult {
    pub(crate) fn track(prepare: impl FnOnce(&mut UploadPreparationAttempt) -> Result<(), UploadAheadError>) -> Self {
        let mut attempt = UploadPreparationAttempt { driver_started: false };
        let result = prepare(&mut attempt);
        Self { result, driver_started: attempt.driver_started }
    }
}

impl UploadPreparationAttempt {
    // Keep the marker immediately adjacent to the actual driver entry.
    // No other call or global telemetry can change this call's marker.
    pub(crate) fn run_driver<T>(&mut self, make: impl FnOnce() -> T) -> T {
        self.driver_started = true;
        make()
    }
}

/// Prepare capacity without taking a piece. Only the single ahead worker
/// calls this after an existing-only miss; mandatory growth never calls it.
pub(crate) fn prepare_upload_heap(device: &ID3D12Device, size: u64) -> Result<(), UploadAheadError> {
    if !crate::perf_flags::heap_v28_precreate() { return Err(UploadAheadError::Failed); }
    UploadPreparationResult::track(|attempt| prepare_upload_heap_inner(device, size, None, attempt)).result
}

/// Forecast-only creation while usable arena capacity still exists.
pub(crate) fn prepare_upload_heap_predicted(device: &ID3D12Device, size: u64, demand_bytes: u64)
    -> UploadPreparationResult {
    UploadPreparationResult::track(|attempt| {
        let threshold = crate::perf_flags::heap_v341_precreate();
        if threshold == 0 || size != MOST || demand_bytes == 0 { return Err(UploadAheadError::NoFit); }
        prepare_upload_heap_inner(device, size, Some(PrecreatePrediction { threshold, demand: demand_bytes }), attempt)
    })
}

fn prepare_upload_heap_inner(device: &ID3D12Device, size: u64, mut prediction: Option<PrecreatePrediction>,
    attempt: &mut UploadPreparationAttempt)
    -> Result<(), UploadAheadError> {
    use UploadAheadError::{Failed, NoFit};
    if size > MOST {
        return Err(Failed);
    }
    let predicted_request = std::cell::Cell::new(prediction.is_some());
    let count = |index: usize| {
        pre_count(index);
        if predicted_request.get() { PREDICTED_STATS[index].fetch_add(1, Ordering::Relaxed); }
    };
    let len = piece_len(size).ok_or(Failed)?;
    let mut trace_scope = trace::Scope::with_flags(trace::Source::Precreate,len,Kind::Upload as u64);
    // Existing ahead caller treats NoFit as a retryable miss with a cooldown.
    // Do not wait, spin, or bypass the real upload gate/RAM/reservation checks.
    if growth_v33::defer_optional_early() { return Err(NoFit); }
    let priority = crate::perf_flags::heap_priority_growth();
    let join = joined_upload_growth();
    let parallel = priority && !join;
    let growth_diag = join || crate::perf_flags::heap_v31_growth_diag();
    let defer = join || priority || crate::perf_flags::heap_v30_predict();
    let _ = crate::perf_flags::heap_fast_exists();
    // Only the V3.1 parallel route requires a separate optional gate.
    let _optional = if parallel {
        let Some(guard) = try_precreate_gate(&OPTIONAL_GROWTH) else {
            count(PRE_BUSY);
            return Err(NoFit);
        };
        Some(guard)
    } else { None };
    if optional_deferred(defer) { return Err(NoFit); }
    let Some(raw_gate) = try_precreate_gate(&UPLOAD_GROWTH) else {
        count(PRE_BUSY);
        return Err(NoFit);
    };
    let mut gate = Some(GrowthGuard::new(raw_gate, join || crate::perf_flags::heap_lock_diag(), true, None));
    // Drop before the gate and after the reservation, on every return path.
    // No optional worker can barge ahead of an already pending demand.
    let mut completion = join.then(|| OptionalCompletion::new(&V32_OPTIONAL_COMPLETION));
    if optional_deferred(defer) { return Err(NoFit); }
    let available = crate::host::available_physical_ram();
    trace::event(trace::Event::Ram,available.unwrap_or(u64::MAX),0,0,0,0);
    if !super::upload_growth_allowed() || !priority_ram_ok(available, true, priority) {
        count(PRE_PRESSURE);
        return Err(Failed);
    }
    {
        let mut pool = measured_pool(Kind::Upload as usize, pool_lock::Op::Reserve);
        if !super::upload_growth_allowed() {
            count(PRE_PRESSURE);
            return Err(Failed);
        }
        let decision = match pool.preparation_decision(len, pool.precreate_reserved, prediction, true) {
            // Genuine NoFit still uses the original policy, in this same
            // reservation attempt. Never issue a second speculative create.
            PrecreateDecision::NotEarly if prediction.is_some() => {
                prediction = None;
                predicted_request.set(false);
                pool.precreate_decision(len, pool.precreate_reserved)
            }
            other => other,
        };
        match decision {
            PrecreateDecision::Fit => { count(PRE_FIT); trace_scope.success(); return Ok(()); }
            PrecreateDecision::Refused => { count(PRE_REFUSED); return Err(Failed); }
            PrecreateDecision::Cap => { count(PRE_CAP); return Err(NoFit); }
            PrecreateDecision::NotEarly => return Err(NoFit),
            PrecreateDecision::Make => {
                pool.precreate_reserved = true;
                trace::event(trace::Event::ReserveBegin,1,1,if pool.keep_extra_empty {2}else{1},0,0);
            }
        }
    }
    // Keep the reservation until installation or the unlocked driver release.
    // Declared outside any POOLS guard, so failure cannot recursively lock it.
    let mut reservation = PrecreateReservation(true);
    // The table lock may have been contended; sample again just before
    // entering the driver, without holding POOLS.
    if parallel { drop(gate.take()); }
    let available = crate::host::available_physical_ram();
    trace::event(trace::Event::Ram,available.unwrap_or(u64::MAX),0,0,0,0);
    if !super::upload_growth_allowed() || !priority_ram_ok(available, true, priority) {
        count(PRE_PRESSURE);
        return Err(Failed);
    }
    if optional_deferred(defer) { return Err(NoFit); }
    if let Some(p) = &mut prediction {
        // Refresh the caller's backing demand without taking AHEAD/QUEUE.
        // Even if it expires, the authoritative recheck below may find a
        // genuine NoFit and proceed under the original recovery policy.
        *p = p.refreshed(refresh_backing_demand(), false);
    }
    // In join mode a mandatory miss waits for publication or cancellation,
    // then rechecks under the shared gate. It never races a second create.
    if priority || join {
        // Capacity or the spare policy may have changed during the fresh
        // RAM query. Never hold POOLS during the driver call.
        let pool = measured_pool(Kind::Upload as usize, pool_lock::Op::Reserve);
        match pool.preparation_decision(len, false, prediction, false) {
            PrecreateDecision::Fit => {
                count(PRE_FIT);
                if growth_diag {
                    V31_OPTIONAL_AVOIDED.fetch_add(1, Ordering::Relaxed);
                }
                trace_scope.success();
                return Ok(());
            }
            PrecreateDecision::Refused => { count(PRE_REFUSED); return Err(Failed); }
            PrecreateDecision::Cap => { count(PRE_CAP); return Err(NoFit); }
            PrecreateDecision::NotEarly => return Err(NoFit),
            PrecreateDecision::Make => {}
        }
    }
    if optional_deferred(priority || join) { return Err(NoFit); }
    if !super::upload_growth_allowed() {
        count(PRE_PRESSURE);
        return Err(Failed);
    }
    // Linearize cross-family admission as late as possible. A texture request
    // arriving afterwards may proceed immediately; never wait for this guard.
    let Some(cross_growth) = growth_v33::try_optional_growth() else { return Err(NoFit); };
    let _in_flight = PendingMandatory::new(&OPTIONAL_IN_FLIGHT, parallel);
    count(PRE_ATTEMPT);
    let made = attempt.run_driver(|| make_heap_with_origin(device, Kind::Upload, true));
    drop(cross_growth);
    let Ok((heap, size)) = made else {
        count(PRE_FAILED);
        if let Some(completion) = &mut completion { completion.outcome = OptionalOutcome::Failed; }
        return Err(Failed);
    };
    let available = crate::host::available_physical_ram();
    trace::event(trace::Event::Ram,available.unwrap_or(u64::MAX),0,0,0,0);
    let result = {
        let mut pool = measured_pool(Kind::Upload as usize, pool_lock::Op::Install);
        if !super::upload_growth_allowed() || !priority_ram_ok(available, false, priority) {
            count(PRE_PRESSURE);
            Err(Failed)
        } else {
            // Observe pending and refresh the bounded hint inside the
            // authoritative install decision. A genuine NoFit still wins
            // if a producer misses before it can advertise pending.
            if let Some(p) = &mut prediction {
                let pending = MANDATORY_PENDING.load(Ordering::SeqCst) != 0;
                *p = p.refreshed(if pending { None } else { refresh_backing_demand() }, pending);
            }
            // Exclude our own reservation: this would replace it, not add
            // another empty heap. Recheck current spare policy and capacity.
            match pool.preparation_decision(len, false, prediction, false) {
                PrecreateDecision::Fit => {
                    count(PRE_FIT);
                    if growth_diag {
                        V31_OPTIONAL_REDUNDANT_BYTES.fetch_add(size, Ordering::Relaxed);
                    }
                    Ok(())
                }
                PrecreateDecision::Refused => { count(PRE_REFUSED); Err(Failed) }
                PrecreateDecision::Cap => { count(PRE_CAP); Err(NoFit) }
                PrecreateDecision::NotEarly => Err(NoFit),
                PrecreateDecision::Make => {
                    let number = pool.install(Heap { heap, size, free: Free::first_taken(size, 0),
                        empty_since_ms: Some(reserve_now_ms()),
                        join_generation: completion.as_ref().map_or(0, |c| c.generation),
                        predicted_unused: prediction.is_some() });
                    trace::event(trace::Event::HeapInstall,trace::heap_id(Kind::Upload as usize,number),size,Kind::Upload as u64,1,0);
                    reservation.complete(&mut pool);
                    if let Some(completion) = &mut completion { completion.outcome = OptionalOutcome::Published; }
                    count(PRE_INSTALLED);
                    trace_scope.success();
                    return Ok(());
                }
            }
        }
    };
    count(PRE_DISCARDED);
    OPTIONAL_DISCARDED_BYTES.fetch_add(size, Ordering::Relaxed);
    crate::hostmem::heap_of_pieces_gone(Kind::Upload.place(), size);
    COUNT[2].fetch_add(1, Ordering::Relaxed);
    {
        let _diag = BackingTiming::new("heaps.upload_release_heap");
        drop(heap);
    }
    // Reservation drops before the remaining gate(s), after driver release.
    if result.is_ok() { trace_scope.success(); }
    result
}

/// Like upload_existing, but classify the miss under the same POOLS lock
/// that searches and reserves pieces. No mandatory growth or refusal latch.
#[track_caller]
pub(crate) fn upload_existing_v28(
    device: &ID3D12Device,
    pool: crate::hostmem::Pool,
    size: u64,
) -> Result<ID3D12Resource, UploadAheadError> {
    if size > MOST {
        return Err(UploadAheadError::Failed);
    }
    let len = piece_len(size).ok_or(UploadAheadError::Failed)?;
    if reserve_tracking() { let _ = reserve_now_ms(); }
    let mut trace_scope = trace::Scope::with_flags(trace::Source::Physical,len,Kind::Upload as u64);
    let piece = match probe_piece(Kind::Upload, len) {
        Probe::Fit(piece) => piece,
        Probe::Miss => return Err(UploadAheadError::NoFit),
        Probe::Refused => return Err(UploadAheadError::Failed),
    };
    let result = place_piece(
        device,
        Kind::Upload,
        pool,
        size,
        D3D12_RESOURCE_STATE_GENERIC_READ,
        D3D12_RESOURCE_FLAG_NONE,
        false,
        len,
        piece,
    ).ok_or(UploadAheadError::Failed);
    if result.is_ok() { trace_scope.success(); }
    result
}

#[track_caller]
fn buffer_with_growth(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    grow: bool,
) -> Option<ID3D12Resource> {
    let len = piece_len(size)?;
    let mut trace_scope = trace::Scope::with_flags(trace::Source::Physical,len,kind as u64 | (u64::from(grow)<<8));
    let piece = take_with_growth(device, kind, len, grow)?;
    let result = place_piece(device, kind, pool, size, state, flags, grow, len, piece);
    if result.is_some() { trace_scope.success(); }
    result
}

#[track_caller]
fn place_piece(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
    grow: bool,
    len: u64,
    (heap, number, at): (ID3D12Heap, usize, u64),
) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = {
        let _diag = (kind == Kind::Upload).then(|| BackingTiming::new("heaps.upload_create_placed"));
        unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) }
    };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        if grow {
            SAID.call_once(|| {
                tracing::warn!(
                    error = ?placed.err(),
                    size,
                    kind = kind as usize,
                    "a buffer could not be placed in a heap of ours: committed instead (said once)"
                );
            });
        }
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // Piece::release balances the counters even on attachment failure,
    // just as in the upstream RC2 backing path.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    // SAFETY: the live buffer takes a reference it releases on destruction.
    if let Err(error) = unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) } {
        // Destroy the unpublished buffer before its range becomes reusable.
        drop(buffer);
        drop(unknown);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::warn!(%error, kind = kind as usize, size, "upload buffer refused its heap piece, falling back to committed buffers"));
        return None;
    }
    Some(buffer)
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    // One guard at a time: legacy mode shares one mutex across kinds.
    let heaps = (0..4).map(|kind| {
        pool_lock::lock(kind, pool_lock::Op::Count).heaps.iter().flatten().count() as u64
    }).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        0, // Retain the lost-piece field for existing diagnostics.
        heaps,
        COUNT[2].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v341_precreate_threshold_and_forecast_both_required() {
        use PrecreateDecision::*;
        for threshold in [MOST, 2 * MOST, 3 * MOST] {
            let prediction = PrecreatePrediction { threshold, demand: threshold + MOST };
            let decision = |capacity, initial| predicted_precreate_decision(
                capacity, prediction, initial, false, 0, 2, false);
            assert_eq!(decision(0, true), NotEarly);
            assert_eq!(decision(0, false), Make);
            assert_eq!(decision(threshold, true), Make);
            assert_eq!(decision(threshold + MOST, true), Fit);
            assert_eq!(predicted_precreate_decision(threshold, PrecreatePrediction {
                threshold, demand: threshold }, true, false, 0, 2, false), Fit);
            assert_eq!(predicted_precreate_decision(threshold, PrecreatePrediction {
                threshold: 0, demand: HEAP }, true, false, 0, 2, false), NotEarly);
        }
    }

    #[test]
    fn v341_precreate_fragmented_capacity_counts_only_whole_arenas() {
        let half = MOST / 2;
        // Two separate 16 MiB holes cannot supply even one arena.
        let mut free = Free { pieces: BTreeMap::from([(0, half), (MOST, half)]), bytes: MOST };
        assert_eq!(free.arena_capacity(MOST), 0);
        // A 64 KiB-aligned returned piece merges both holes into one fit.
        free.give_back(half, half);
        assert_eq!(free.arena_capacity(MOST), MOST);
        let (at, n) = free.fit_policy(MOST, false).unwrap();
        free.take(at, n, MOST);
        assert_eq!(free.arena_capacity(MOST), 0);
        free.give_back(at, MOST);
        assert_eq!(free.arena_capacity(MOST), MOST);
        let mut full = Free::first_taken(HEAP, 0);
        assert_eq!(full.arena_capacity(MOST), HEAP);
        full.take(0, HEAP, STEP);
        assert_eq!(full.arena_capacity(MOST), HEAP - MOST);
    }

    #[test]
    fn v341_precreate_racing_return_rechecks_capacity_and_cap() {
        use PrecreateDecision::*;
        let prediction = PrecreatePrediction { threshold: 2 * MOST, demand: 3 * MOST };
        let pool = Mutex::new(Free::first_taken(HEAP, 3 * MOST));
        let started = std::sync::Barrier::new(2);
        let returned = std::sync::Barrier::new(2);
        let decision = |free: &Free, initial, reserved, refused, empty, limit| {
            predicted_precreate_decision(free.arena_capacity(MOST), prediction,
                initial, refused, empty, limit, reserved)
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                assert_eq!(decision(&pool.lock().unwrap(), true, false, false, 0, 2), Make);
                started.wait();
                returned.wait();
                // A returned arena-sized span satisfies all predicted demand.
                // The driver result is redundant and must not be published.
                assert_eq!(decision(&pool.lock().unwrap(), false, false, false, 0, 2), Fit);
            });
            scope.spawn(|| {
                started.wait();
                pool.lock().unwrap().give_back(MOST, 2 * MOST);
                returned.wait();
            });
        });
        let free = Free::first_taken(HEAP, 3 * MOST);
        assert_eq!(decision(&free, true, true, false, 0, 2), Cap);
        assert_eq!(decision(&free, false, false, false, 1, 1), Cap);
        assert_eq!(decision(&free, false, false, false, 2, 2), Cap);
        assert_eq!(decision(&free, false, false, true, 0, 2), Refused);
        assert_eq!(retained_empty_limit(2, true), 1);
    }

    #[test]
    fn v341_precreate_disabled_preserves_legacy_nofit_policy() {
        for refused in [false, true] {
            for reserved in [false, true] {
                let pool = Pool { refused, precreate_reserved: reserved, ..Pool::default() };
                assert_eq!(pool.preparation_decision(MOST, reserved, None, true),
                    pool.precreate_decision(MOST, reserved));
                assert_eq!(pool.preparation_decision(MOST, reserved, None, false),
                    pool.precreate_decision(MOST, reserved));
            }
        }
    }

    #[test]
    fn v341_publication_expiry_and_late_nofit_use_authoritative_capacity() {
        use PrecreateDecision::*;
        let admitted = PrecreatePrediction { threshold: 2 * MOST, demand: 3 * MOST };
        let expired = admitted.refreshed(None, false);
        assert_eq!(expired.demand, 0);
        let pool = Mutex::new(Free::first_taken(HEAP, 3 * MOST));
        let pending = AtomicU32::new(0);
        let started = std::sync::Barrier::new(2);
        let consumed = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                // Optional creation was admitted with one whole arena left.
                assert_eq!(predicted_precreate_decision(pool.lock().unwrap().arena_capacity(MOST),
                    admitted, true, false, 0, 2, false), Make);
                assert_eq!(pending.load(Ordering::SeqCst), 0);
                // The old implementation could expire the hint here, outside
                // the pool lock, just before a mandatory caller consumes the fit.
                started.wait();
                consumed.wait();
                let free = pool.lock().unwrap();
                let capacity = free.arena_capacity(MOST);
                assert_eq!(capacity, 0);
                // NoFit wins even before pending is incremented, or if an
                // expired snapshot raced with a real waiter.
                assert_eq!(predicted_precreate_decision(capacity, expired, false,
                    false, 0, 2, false), Make);
                let refreshed = admitted.refreshed(None, pending.load(Ordering::SeqCst) != 0);
                assert_eq!(refreshed.demand, admitted.demand);
                assert_eq!(predicted_precreate_decision(capacity, refreshed, false,
                    false, 0, 2, false), Make);
            });
            scope.spawn(|| {
                started.wait();
                let mut free = pool.lock().unwrap();
                let (at, n) = free.fit_policy(MOST, false).unwrap();
                free.take(at, n, MOST);
                assert!(!free.has_fit(MOST));
                drop(free);
                pending.fetch_add(1, Ordering::SeqCst);
                consumed.wait();
            });
        });
        // Expiry with available capacity means cancellation, not sufficient
        // predicted capacity. Authoritative refusal and cap still win.
        assert_eq!(predicted_precreate_decision(MOST, expired, false, false, 0, 2, false), NotEarly);
        assert_eq!(predicted_precreate_decision(0, expired, false, true, 0, 2, false), Refused);
        assert_eq!(predicted_precreate_decision(0, expired, false, false, 1, 1, false), Cap);
        assert_eq!(predicted_precreate_decision(0, expired, false, false, 0, 2, true), Cap);
        assert_eq!(predicted_precreate_decision(0, expired, true, false, 0, 2, false), NotEarly);
    }

    #[test]
    fn v341_publication_refresh_never_expands_admitted_demand() {
        let admitted = PrecreatePrediction { threshold: 2 * MOST, demand: 3 * MOST };
        assert_eq!(admitted.refreshed(Some(HEAP * 2), false).demand, 3 * MOST);
        let smaller = admitted.refreshed(Some(MOST), false);
        assert_eq!(smaller.demand, MOST);
        assert_eq!(smaller.refreshed(Some(HEAP * 2), false).demand, MOST);
        assert_eq!(smaller.refreshed(None, true).demand, MOST);
        assert_eq!(smaller.refreshed(Some(HEAP * 2), true).demand, MOST);
        assert_eq!(smaller.refreshed(Some(0), false).demand, 0);
    }

    #[test]
    fn v341_capacity_scan_stops_at_decision_without_counting_fragments() {
        let holes = Free {
            pieces: BTreeMap::from([(0, MOST), (MOST + STEP, MOST), (3 * MOST, MOST / 2)]),
            bytes: 2 * MOST + MOST / 2,
        };
        let fragmented = Free {
            pieces: BTreeMap::from([(0, MOST / 2), (MOST, MOST / 2)]), bytes: MOST,
        };
        assert_eq!(holes.arena_capacity_until(MOST, 1), MOST);
        assert_eq!(holes.arena_capacity_until(MOST, MOST + 1), 2 * MOST);
        assert_eq!(fragmented.arena_capacity_until(MOST, 1), 0);
        // A proven fit never visits a later heap.
        let iter = std::iter::once(&holes).chain(std::iter::once_with(|| panic!("unnecessary scan")));
        assert_eq!(pool_arena_capacity_until(iter, MOST, 1), MOST);
        let full = Free::first_taken(HEAP, 0);
        for threshold in [MOST, 2 * MOST, 3 * MOST] {
            for demand in [0, 1, MOST, MOST + 1, 2 * MOST, HEAP, 2 * HEAP] {
                let prediction = PrecreatePrediction { threshold, demand };
                for heaps in [vec![&fragmented], vec![&fragmented, &holes], vec![&holes, &full]] {
                    let exact = heaps.iter().map(|free| free.arena_capacity(MOST)).sum();
                    let bounded = pool_arena_capacity_until(heaps.iter().copied(), MOST, prediction.capacity_limit());
                    assert_eq!(bounded == 0, exact == 0);
                    for initial in [false, true] {
                        assert_eq!(predicted_precreate_decision(bounded, prediction, initial, false, 0, 2, false),
                            predicted_precreate_decision(exact, prediction, initial, false, 0, 2, false));
                    }
                }
            }
        }
    }

    // Uses the production counters and therefore runs alone in the two
    // CI processes with identical diagnostic flags and PRECREATE off/on.
    #[test]
    #[ignore = "CI-only isolated production counter comparison"]
    fn v341_wait_telemetry_independent_of_precreate() {
        assert!(mandatory_wait_diagnostics(joined_upload_growth()));
        assert!(crate::perf_flags::heap_v31_diag());
        let source = trace::Source::HostUpload as usize;
        let before_source = MANDATORY_WAIT_BY_SOURCE[source].count.load(Ordering::Relaxed);
        let thread_count = || MANDATORY_WAIT_BY_THREAD.iter().map(|s| s.count.load(Ordering::Relaxed)).sum::<u64>();
        let before_threads = thread_count();
        let before_contended = UPLOAD_GROWTH_STATS.contended.load(Ordering::Relaxed);
        let gate = crate::refill::Refill::new();
        let held = gate.begin(UPLOAD_WAIT).unwrap();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut trace = trace::Scope::new(trace::Source::HostUpload, MOST);
                assert_eq!(trace::source(), source as u64);
                assert!(matches!(singleflight(&gate, &UPLOAD_GROWTH_STATS, |_| Probe::Fit(7)),
                    GrowthPermit::Fit(7)));
                trace.success();
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while UPLOAD_GROWTH_STATS.contended.load(Ordering::Relaxed) == before_contended {
                assert!(std::time::Instant::now() < deadline, "mandatory waiter did not contend");
                std::thread::yield_now();
            }
            drop(held);
        });
        assert_eq!(MANDATORY_WAIT_BY_SOURCE[source].count.load(Ordering::Relaxed), before_source + 1);
        assert_eq!(thread_count(), before_threads + 1);
        println!("precreate={} mandatory_source_waits=1 mandatory_thread_waits=1",
            crate::perf_flags::heap_v341_precreate());
    }

    #[test]
    fn v29_pruned_search_preserves_fullest_fit_and_ties() {
        let heaps = [
            Free { pieces: BTreeMap::from([(0, STEP), (2 * STEP, STEP)]), bytes: 2 * STEP },
            Free { pieces: BTreeMap::from([(0, 4 * STEP), (5 * STEP, 2 * STEP)]), bytes: 6 * STEP },
            Free { pieces: BTreeMap::from([(0, 2 * STEP), (3 * STEP, 4 * STEP)]), bytes: 6 * STEP },
        ];
        let scan = |best_fit| fullest_fit_fast(heaps.iter().enumerate(), 2 * STEP, best_fit);
        assert_eq!(scan(true), Some((6 * STEP, 1, 5 * STEP, 2 * STEP)));
        assert_eq!(scan(false), Some((6 * STEP, 1, 0, 4 * STEP)));
        let tight = Free { pieces: BTreeMap::from([(0, 2 * STEP)]), bytes: 2 * STEP };
        assert_eq!(
            fullest_fit_fast(heaps.iter().chain(std::iter::once(&tight)).enumerate(), 2 * STEP, true),
            Some((2 * STEP, 3, 0, 2 * STEP))
        );
    }

    #[test]
    fn existence_check_preserves_first_and_best_fit_truth() {
        let mut free = Free::first_taken(HEAP, 0);
        for len in [STEP, 2 * STEP, MOST, HEAP, HEAP + STEP] {
            assert_eq!(free.has_fit(len), free.fit_policy(len, false).is_some());
            assert_eq!(free.has_fit(len), free.fit_policy(len, true).is_some());
        }
        free = Free { pieces: BTreeMap::from([(0, STEP), (2 * STEP, STEP)]), bytes: 2 * STEP };
        assert!(!free.has_fit(2 * STEP));
        assert!(free.has_fit(STEP));
    }

    fn v33_lab_heaps() -> Vec<Free> {
        // Deterministic fragmented heaps, stable slot order and ties.
        // Holes never touch; all offsets and sizes are 64KiB aligned.
        (0..24).map(|i| {
            let pieces: BTreeMap<u64,u64> = (0..32).map(|j| {
                (j * 32 * STEP, (1 + (i * 3 + j * 7) % 16) * STEP)
            }).collect();
            let bytes = pieces.values().sum();
            Free { pieces, bytes }
        }).collect()
    }

    #[test]
    fn v33_search_return_equivalence_on_fragmented_heaps() {
        for best_fit in [false, true] {
            let mut heaps = v33_lab_heaps();
            let mut legacy_work = SearchWork::default();
            let mut fast_work = SearchWork::default();
            for steps in 1..=20 {
                let len = steps * STEP;
                let legacy = fullest_fit_legacy::<true>(heaps.iter().enumerate(), len, best_fit, &mut legacy_work);
                let fast = fullest_fit_fast_counted::<true>(heaps.iter().enumerate(), len, best_fit, &mut fast_work);
                assert_eq!(legacy, fast);
                if let Some((_, i, at, n)) = fast {
                    let before = heaps[i].pieces.clone();
                    let bytes = heaps[i].bytes;
                    heaps[i].take(at, n, len);
                    heaps[i].give_back(at, len);
                    assert_eq!(heaps[i].pieces, before);
                    assert_eq!(heaps[i].bytes, bytes);
                }
            }
            assert!(fast_work.holes <= legacy_work.holes);
            assert!(fast_work.heaps <= legacy_work.heaps);
            println!("best_fit={best_fit} legacy={legacy_work:?} fast={fast_work:?}");
        }
    }

    // Same physical search and Free mutation functions as production. No
    // device, pool contention, COM lifetime or frame-time claim. Run fresh
    // processes with V30_DIAG/V31_DIAG off/legacy/sampled; recorder disabled.
    #[test]
    #[ignore = "CI-only release search/return and source diagnostics microbench"]
    fn v33_search_return_cost() {
        use std::{hint::black_box, time::Instant};
        assert!(!crate::perf_flags::heap_v30_trace()
            && !crate::perf_flags::heap_v31_trace() && !crate::perf_flags::heap_v32_trace());
        for best_fit in [false, true] {
            let mut expected = None;
            for fast in [false, true, true, false] {
                let mut heaps = v33_lab_heaps();
                let count = 20_000u64;
                let began = Instant::now();
                let mut checksum = 0u64;
                for i in 0..count {
                    let len = black_box((1 + i % 20) * STEP);
                    let mut scope = trace::Scope::with_flags(trace::Source::Physical, len, Kind::Upload as u64);
                    let choice = if fast {
                        fullest_fit_fast(heaps.iter().enumerate(), len, best_fit)
                    } else {
                        fullest_fit_legacy::<false>(heaps.iter().enumerate(), len, best_fit, &mut SearchWork::default())
                    };
                    if let Some((_, index, at, n)) = choice {
                        heaps[index].take(at, n, len);
                        checksum = checksum.wrapping_add(black_box(index as u64 ^ at));
                        scope.success();
                        heaps[index].give_back(at, len);
                    } else {
                        trace::miss();
                    }
                }
                let elapsed = began.elapsed().as_nanos();
                let _ = black_box(&heaps);
                assert_eq!(checksum, *expected.get_or_insert(checksum));
                println!("v33_search_return best_fit={best_fit} fast={fast} v30_diag={} v31_diag={} requests={count} ns_per_request={:.2} checksum={checksum}",
                    crate::perf_flags::heap_v30_diag(), crate::perf_flags::heap_v31_diag(), elapsed as f64 / count as f64);
            }
        }
    }

    #[test]
    fn priority_reservation_margin_and_pending_lifetime() {
        assert!(!priority_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR + HEAP), true, true));
        assert!(priority_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR + 2 * HEAP), true, true));
        let counter = AtomicU32::new(0);
        {
            let _a = PendingMandatory::new(&counter, true);
            let _b = PendingMandatory::new(&counter, true);
            let _off = PendingMandatory::new(&counter, false);
            assert_eq!(counter.load(Ordering::SeqCst), 2);
        }
        assert_eq!(counter.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn v31_priority_failure_cannot_latch_during_reserved_capacity() {
        let pool = Mutex::new(Pool::default());
        let reserved = std::sync::Barrier::new(2);
        let failed = std::sync::Barrier::new(2);
        let released = std::sync::Barrier::new(2);
        let (initial, during, after) = std::thread::scope(|scope| {
            let optional = scope.spawn(|| {
                let initial = {
                    let mut pool = pool.lock().unwrap();
                    let decision = pool.precreate_decision(MOST, false);
                    pool.precreate_reserved = true;
                    decision
                };
                reserved.wait();
                failed.wait();
                // Optional work aborts before CreateHeap or discards its
                // result. The next actual mandatory failure may latch.
                pool.lock().unwrap().precreate_reserved = false;
                released.wait();
                initial
            });
            let mandatory = scope.spawn(|| {
                reserved.wait();
                let during = {
                    let mut pool = pool.lock().unwrap();
                    (pool.priority_failure(), pool.refused, pool.precreate_decision(MOST, true))
                };
                failed.wait();
                released.wait();
                let mut pool = pool.lock().unwrap();
                let after = (pool.priority_failure(), pool.priority_failure(),
                    pool.precreate_decision(MOST, false));
                (during, after)
            });
            let (during, after) = mandatory.join().unwrap();
            (optional.join().unwrap(), during, after)
        });
        assert_eq!(initial, PrecreateDecision::Make);
        assert_eq!(during, (PriorityFailure::Deferred, false, PrecreateDecision::Cap));
        assert_eq!(after, (PriorityFailure::RefusedNow, PriorityFailure::AlreadyRefused,
            PrecreateDecision::Refused));
    }

    #[test]
    fn v31_driver_overlap_counts_only_concurrent_call_entries() {
        let active = AtomicU32::new(0);
        let peak = AtomicU32::new(0);
        let overlap = [const { AtomicU64::new(0) }; 2];
        let latency = [const { GrowthLatency::new() }; 2];
        let optional_entered = std::sync::Barrier::new(2);
        let mandatory_entered = std::sync::Barrier::new(2);
        let concurrent = std::thread::scope(|scope| {
            scope.spawn(|| {
                let _driver = DriverActivity::begin(&active, &peak, &overlap, &latency, true);
                optional_entered.wait();
                mandatory_entered.wait();
            });
            let mandatory = scope.spawn(|| {
                optional_entered.wait();
                let _driver = DriverActivity::begin(&active, &peak, &overlap, &latency, false);
                let concurrent = active.load(Ordering::SeqCst);
                mandatory_entered.wait();
                concurrent
            });
            mandatory.join().unwrap()
        });
        assert_eq!(concurrent, 2);
        assert_eq!(active.load(Ordering::SeqCst), 0);
        assert_eq!(peak.load(Ordering::Relaxed), 2);
        assert_eq!(overlap[0].load(Ordering::Relaxed), 1);
        assert_eq!(overlap[1].load(Ordering::Relaxed), 0);
        for stats in &latency {
            assert_eq!(stats.count.load(Ordering::Relaxed), 1);
            assert_eq!(stats.buckets.iter().map(|n| n.load(Ordering::Relaxed)).sum::<u64>(), 1);
        }
        drop(DriverActivity::begin(&active, &peak, &overlap, &latency, false));
        assert_eq!(overlap[0].load(Ordering::Relaxed), 1);
        assert_eq!(latency[0].count.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn v32_join_rechecks_publication_or_retries_after_optional_failure() {
        // The two observed slow overlap schedules have the same ordering:
        // optional starts, mandatory misses, optional publishes, mandatory
        // takes a piece. Barriers enforce this ordering without sleeps or
        // dependence on CI scheduler timing. Model the driver with Free.
        // Also cover exhausted publication, unrelated fit, failure, cancel.
        for (outcome, used, unrelated_fit, expected_offset, expected_creates, expected_column) in [
            (OptionalOutcome::Published, MOST, false, MOST, 1, 0),
            (OptionalOutcome::Published, HEAP, false, 0, 2, 2),
            (OptionalOutcome::Published, HEAP, true, 0, 1, 1),
            (OptionalOutcome::Failed, 0, false, 0, 2, 2),
            (OptionalOutcome::Cancelled, 0, false, 0, 1, 2),
        ] {
            let gate = crate::refill::Refill::new();
            let stats = GrowthStats::default();
            let pending = AtomicU32::new(0);
            let completion_state = AtomicU64::new(0);
            let counts = [const { [const { AtomicU64::new(0) }; 4] }; 3];
            let creates = AtomicU64::new(0);
            let pool = Mutex::new(Vec::<(u64, Free)>::new());
            let started = std::sync::Barrier::new(2);
            let arrived = std::sync::Barrier::new(2);

            let (busy, offset) = std::thread::scope(|scope| {
                scope.spawn(|| {
                    let _gate = gate.begin(UPLOAD_WAIT).unwrap();
                    let mut completion = OptionalCompletion::new(&completion_state);
                    if outcome != OptionalOutcome::Cancelled {
                        creates.fetch_add(1, Ordering::Relaxed);
                    }
                    started.wait();
                    arrived.wait();
                    if outcome == OptionalOutcome::Published {
                        let mut pool = pool.lock().unwrap();
                        // Other fast-path users may already have cut a piece
                        // from the publication before a waiter gets the gate.
                        pool.push((completion.generation, Free::first_taken(HEAP, used)));
                        if unrelated_fit {
                            pool.push((0, Free::first_taken(HEAP, 0)));
                        }
                    }
                    completion.outcome = outcome;
                    // completion then gate drop, exactly as in precreation.
                });
                let mandatory = scope.spawn(|| {
                    started.wait();
                    let before = completion_state.load(Ordering::Acquire);
                    let _pending = PendingMandatory::new(&pending, true);
                    let busy = try_precreate_gate(&gate).is_none();
                    arrived.wait();
                    let offset = match singleflight(&gate, &stats, |_| {
                        let mut pool = pool.lock().unwrap();
                        let mut origin = 0;
                        let mut result = Probe::Miss;
                        for (generation, free) in &mut *pool {
                            if let Some((at, n)) = free.fit_policy(MOST, false) {
                                free.take(at, n, MOST);
                                origin = *generation;
                                result = Probe::Fit(at);
                                break;
                            }
                        }
                        record_join(before, completion_state.load(Ordering::Acquire),
                            origin, &result, &counts);
                        result
                    }) {
                        GrowthPermit::Fit(at) => at,
                        GrowthPermit::Create(_guard) => {
                            creates.fetch_add(1, Ordering::Relaxed);
                            pool.lock().unwrap().push((0, Free::first_taken(HEAP, MOST)));
                            0
                        }
                        GrowthPermit::Refused => panic!("optional completion must not latch refusal"),
                    };
                    (busy, offset)
                });
                mandatory.join().unwrap()
            });
            assert!(busy);
            assert_eq!(offset, expected_offset);
            assert_eq!(creates.load(Ordering::Relaxed), expected_creates);
            assert_eq!(counts[outcome as usize][expected_column].load(Ordering::Relaxed), 1);
            assert_eq!(pending.load(Ordering::SeqCst), 0);
            assert!(try_precreate_gate(&gate).is_some());
        }
    }

    #[test]
    fn optional_precreation_rechecks_fit_refusal_and_cap() {
        use PrecreateDecision::*;
        assert_eq!(precreate_decision(true, false, 0, 2, false), Fit);
        assert_eq!(precreate_decision(false, true, 0, 2, false), Refused);
        assert_eq!(precreate_decision(false, false, 2, 2, false), Cap);
        assert_eq!(precreate_decision(false, false, 1, 1, false), Cap);
        assert_eq!(precreate_decision(false, false, 0, 2, true), Cap);
        assert_eq!(precreate_decision(false, false, 0, 2, false), Make);
        let mut free = Free::first_taken(HEAP, 0);
        assert!(free.empty(HEAP));
        assert_eq!(free.fit_policy(MOST, false), Some((0, HEAP)));
        free.take(0, HEAP, MOST);
        assert!(!free.empty(HEAP));
    }

    #[test]
    fn optional_precreation_ram_reservation_and_busy_gate_are_bounded() {
        assert!(!precreate_ram_ok(None, true));
        assert!(!precreate_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR + HEAP - 1), true));
        assert!(precreate_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR + HEAP), true));
        assert!(!precreate_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR - 1), false));
        assert!(precreate_ram_ok(Some(EXTRA_UPLOAD_RAM_FLOOR), false));
        assert_eq!(retained_empty_limit(2, true), 1);
        assert_eq!(retained_empty_limit(2, false), 2);
        assert_eq!(retained_empty_limit(1, true), 1);
        let mut slots = [Some(0), Some(1), Some(0)];
        assert_eq!(trim_spares(&mut slots, retained_empty_limit(2, true), |n| *n == 0), vec![0]);
        assert_eq!(slots, [Some(0), Some(1), None]);
        let gate = crate::refill::Refill::new();
        let held = gate.begin(UPLOAD_WAIT).unwrap();
        assert!(try_precreate_gate(&gate).is_none());
        drop(held);
        assert!(try_precreate_gate(&gate).is_some());
    }

    #[test]
    fn growth_recheck_reuses_fit_and_respects_refusal() {
        let gate = crate::refill::Refill::new();
        let stats = GrowthStats::default();
        assert!(matches!(singleflight(&gate, &stats, |_| Probe::Fit(7)), GrowthPermit::Fit(7)));
        assert!(try_precreate_gate(&gate).is_some());
        assert!(matches!(singleflight::<u64>(&gate, &stats, |_| Probe::Refused), GrowthPermit::Refused));
        assert!(try_precreate_gate(&gate).is_some());
        assert_eq!(stats.misses.load(Ordering::Relaxed), 2);
        assert_eq!(stats.recheck_hits.load(Ordering::Relaxed), 1);
        assert_eq!(stats.recheck_refused.load(Ordering::Relaxed), 1);
        assert_eq!(stats.creates.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn simultaneous_growth_misses_share_new_capacity() {
        // All eleven callers have already missed before entering the gate.
        // Model the real free-piece bookkeeping without a D3D12 device.
        let gate = crate::refill::Refill::new();
        let stats = GrowthStats::default();
        let pool = Mutex::new(Vec::<Free>::new());
        let barrier = std::sync::Barrier::new(11);
        let results = std::thread::scope(|scope| {
            let mut workers = Vec::new();
            for _ in 0..11 {
                workers.push(scope.spawn(|| {
                    barrier.wait();
                    match singleflight(&gate, &stats, |_| {
                        let mut heaps = pool.lock().unwrap();
                        for (i, free) in heaps.iter_mut().enumerate() {
                            if let Some((at, n)) = free.fit_policy(MOST, false) {
                                free.take(at, n, MOST);
                                return Probe::Fit((i, at));
                            }
                        }
                        Probe::Miss
                    }) {
                        GrowthPermit::Fit(piece) => piece,
                        GrowthPermit::Refused => unreachable!(),
                        GrowthPermit::Create(guard) => {
                            assert!(try_precreate_gate(&gate).is_none());
                            let i = {
                                let mut heaps = pool.lock().unwrap();
                                let i = heaps.len();
                                heaps.push(Free::first_taken(HEAP, MOST));
                                i
                            };
                            drop(guard);
                            (i, 0)
                        }
                    }
                }));
            }
            workers.into_iter().map(|worker| worker.join().unwrap()).collect::<Vec<_>>()
        });
        assert_eq!(pool.lock().unwrap().len(), 3);
        assert_eq!(stats.misses.load(Ordering::Relaxed), 11);
        assert_eq!(stats.creates.load(Ordering::Relaxed), 3);
        assert_eq!(stats.recheck_hits.load(Ordering::Relaxed), 8);
        assert_eq!(results.iter().copied().collect::<std::collections::BTreeSet<_>>().len(), 11);
        assert!(results.iter().all(|&(_, at)| at.is_multiple_of(MOST) && at + MOST <= HEAP));
        assert!(try_precreate_gate(&gate).is_some());
    }

    #[test]
    fn growth_permit_keeps_gate_only_until_creation_returns() {
        let gate = crate::refill::Refill::new();
        let stats = GrowthStats::default();
        let GrowthPermit::Create(guard) = singleflight::<u64>(&gate, &stats, |_| Probe::Miss) else {
            panic!("missing capacity must allow mandatory growth");
        };
        assert!(try_precreate_gate(&gate).is_none());
        // Failure publishes the refusal under the pool lock before releasing
        // the growth gate; a later waiter must not create another heap.
        drop(guard);
        assert!(try_precreate_gate(&gate).is_some());
        assert!(matches!(singleflight::<u64>(&gate, &stats, |_| Probe::Refused), GrowthPermit::Refused));
        assert_eq!(stats.creates.load(Ordering::Relaxed), 1);
        assert_eq!(stats.recheck_refused.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn extra_upload_spare_requires_ram_and_is_bounded() {
        assert!(!extra_upload_spare(None));
        assert!(!extra_upload_spare(Some(EXTRA_UPLOAD_RAM_FLOOR - 1)));
        assert!(extra_upload_spare(Some(EXTRA_UPLOAD_RAM_FLOOR)));
        assert_eq!(empty_limit(Kind::Upload as usize, false, false), 1);
        assert_eq!(empty_limit(Kind::Upload as usize, true, false), 2);
        for kind in [Kind::Card, Kind::ReadBack, Kind::Shared] {
            assert_eq!(empty_limit(kind as usize, true, false), 1);
        }
        assert_eq!(empty_limit(Kind::Card as usize, true, true), 0);
    }

    #[test]
    fn trimming_upload_spares_preserves_live_slots_and_one_spare() {
        let mut slots = [Some(0), Some(1), None, Some(0), Some(2), Some(0)];
        assert_eq!(trim_spares(&mut slots, 2, |n| *n == 0), vec![0]);
        assert_eq!(slots, [Some(0), Some(1), None, Some(0), Some(2), None]);
        assert_eq!(trim_spares(&mut slots, 1, |n| *n == 0), vec![0]);
        assert_eq!(slots, [Some(0), Some(1), None, None, Some(2), None]);
        assert!(trim_spares(&mut slots, 1, |n| *n == 0).is_empty());
    }

    #[test]
    fn a_piece_is_whole_steps_up_to_the_largest() {
        assert_eq!(piece_len(0), Some(STEP));
        assert_eq!(piece_len(STEP + 1), Some(2 * STEP));
        assert_eq!(piece_len(MOST - 1), Some(MOST));
        assert_eq!(piece_len(MOST), Some(MOST));
        // Larger buffers are committed, not placed.
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// A heap as large as its largest piece: that piece fills it and
    /// leaves no free piece behind.
    #[test]
    fn a_heap_filled_by_one_piece_is_empty_once_it_is_back() {
        let mut free = Free::first_taken(MOST, MOST);
        assert!(free.pieces.is_empty());
        assert!(!free.empty(MOST));
        assert_eq!(free.fit(STEP), None);
        free.give_back(0, MOST);
        assert!(free.empty(MOST));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &MOST)]);
    }

    #[test]
    fn a_heap_is_empty_only_after_its_last_piece_is_back() {
        let mut free = Free::first_taken(HEAP, STEP);
        let mut taken = vec![(0, STEP)];
        for len in [3 * STEP, 8 * STEP, 100 * STEP] {
            let (at, n) = free.fit(len).expect("room");
            free.take(at, n, len);
            taken.push((at, len));
        }
        // The rest of the heap, so that no byte is free.
        let (at, n) = free.fit(STEP).expect("room");
        free.take(at, n, n);
        taken.push((at, n));
        assert_eq!(free.bytes, 0);
        // Back out of order, the last one between two free pieces.
        for &i in &[0, 2, 4, 1] {
            let (at, len) = taken[i];
            free.give_back(at, len);
            assert!(!free.empty(HEAP));
        }
        let (at, len) = taken[3];
        free.give_back(at, len);
        assert!(free.empty(HEAP));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP)]);
    }

    #[test]
    fn best_fit_picks_tightest_hole_over_earlier_larger_hole() {
        let free = Free {
            pieces: BTreeMap::from([(0, 10 * STEP), (20 * STEP, 4 * STEP), (40 * STEP, 20 * STEP)]),
            bytes: 34 * STEP,
        };
        let (at, n) = free.fit_policy(3 * STEP, true).expect("room");
        assert_eq!((at, n), (20 * STEP, 4 * STEP));
        assert_eq!(free.fit_policy(3 * STEP, false), Some((0, 10 * STEP)));
    }
}
