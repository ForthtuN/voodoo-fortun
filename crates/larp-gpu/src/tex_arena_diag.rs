//! Aggregate texture upload allocation diagnostics. No diagnostic mutex,
//! allocation or logging in the event path, including calls under QUEUE.
//! Counts are cumulative; snapshots during concurrent work are approximate.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(super) enum Kind {
    Arena,
    Own,
    Ahead,
}

impl Kind {
    const ALL: [Self; 3] = [Self::Arena, Self::Own, Self::Ahead];

    fn name(self) -> &'static str {
        match self {
            Self::Arena => "inline_arena",
            Self::Own => "inline_own",
            Self::Ahead => "ahead",
        }
    }

    #[inline]
    fn counters(self) -> Option<&'static Counters> {
        crate::perf_flags::heap_arena_diag().then(|| &COUNTERS[self as usize])
    }
}

struct InFlight {
    current: AtomicU64,
    peak: AtomicU64,
}

impl InFlight {
    const fn new() -> Self {
        Self { current: AtomicU64::new(0), peak: AtomicU64::new(0) }
    }

    fn enter(&self) {
        let n = self.current.fetch_add(1, Relaxed) + 1;
        self.peak.fetch_max(n, Relaxed);
    }

    fn leave(&self) {
        self.current.fetch_sub(1, Relaxed);
    }
}

struct Counters {
    requests: AtomicU64,
    requested_bytes: AtomicU64,
    attempts: AtomicU64,
    attempted_bytes: AtomicU64,
    in_flight: InFlight,
    made: AtomicU64,
    made_bytes: AtomicU64,
    failed: AtomicU64,
    installed: AtomicU64,
    redundant: AtomicU64,
    may_rejected: AtomicU64,
    may_rejected_after_make: AtomicU64,
    payload_cuts: AtomicU64,
    payload_bytes: AtomicU64,
}

impl Counters {
    const fn new() -> Self {
        Self {
            requests: AtomicU64::new(0),
            requested_bytes: AtomicU64::new(0),
            attempts: AtomicU64::new(0),
            attempted_bytes: AtomicU64::new(0),
            in_flight: InFlight::new(),
            made: AtomicU64::new(0),
            made_bytes: AtomicU64::new(0),
            failed: AtomicU64::new(0),
            installed: AtomicU64::new(0),
            redundant: AtomicU64::new(0),
            may_rejected: AtomicU64::new(0),
            may_rejected_after_make: AtomicU64::new(0),
            payload_cuts: AtomicU64::new(0),
            payload_bytes: AtomicU64::new(0),
        }
    }

    fn request(&self, bytes: u64) {
        self.requests.fetch_add(1, Relaxed);
        self.requested_bytes.fetch_add(bytes, Relaxed);
    }

    fn begin<'a>(&'a self, bytes: u64, total: &'a InFlight) -> Attempt<'a> {
        self.attempts.fetch_add(1, Relaxed);
        self.attempted_bytes.fetch_add(bytes, Relaxed);
        total.enter();
        self.in_flight.enter();
        Attempt { counters: Some((self, total)), bytes, success: false }
    }

    fn may_rejected(&self, after_make: bool) {
        self.may_rejected.fetch_add(1, Relaxed);
        if after_make {
            self.may_rejected_after_make.fetch_add(1, Relaxed);
        }
    }
}

static COUNTERS: [Counters; 3] = [const { Counters::new() }; 3];
static ALL_IN_FLIGHT: InFlight = InFlight::new();
static GATE_ACQUIRES: AtomicU64 = AtomicU64::new(0);
static GATE_CONTENDED: AtomicU64 = AtomicU64::new(0);
static GATE_CONTENDED_NS: AtomicU64 = AtomicU64::new(0);
static GATE_HOLD_NS: AtomicU64 = AtomicU64::new(0);
static GATE_MAX_HOLD_NS: AtomicU64 = AtomicU64::new(0);
static GATE_DENIED: AtomicU64 = AtomicU64::new(0);
static GATE_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static GATE_MAX_WAIT_NS: AtomicU64 = AtomicU64::new(0);
static GATE_REUSE_CURRENT: AtomicU64 = AtomicU64::new(0);
static GATE_REUSE_STANDBY: AtomicU64 = AtomicU64::new(0);
static AHEAD_READY: AtomicU64 = AtomicU64::new(0);
static AHEAD_PRESSURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Logical allocation demand, once per miss before any growth gate; use the
/// requested allocation capacity (ARENA or dedicated length), not payload.
#[inline]
pub(super) fn request(kind: Kind, bytes: u64) {
    if let Some(c) = kind.counters() {
        c.request(bytes);
    }
}

/// A real allocation attempt, separate from a demand that may be satisfied by
/// a recheck. Wrap only the make call, not waiting for QUEUE or the gate.
/// Mark successful creation before dropping; every other exit counts failed.
/// For ahead, wrap each actual host allocation if counting pressure-rejected
/// successful creations; wrapping the whole make function counts its outcome.
#[must_use]
pub(super) struct Attempt<'a> {
    counters: Option<(&'a Counters, &'a InFlight)>,
    bytes: u64,
    success: bool,
}

impl Attempt<'_> {
    #[inline]
    pub(super) fn finish(mut self, success: bool) {
        self.success = success;
    }
}

impl Drop for Attempt<'_> {
    #[inline]
    fn drop(&mut self) {
        let Some((c, total)) = self.counters else { return };
        if self.success {
            c.made.fetch_add(1, Relaxed);
            c.made_bytes.fetch_add(self.bytes, Relaxed);
        } else {
            c.failed.fetch_add(1, Relaxed);
        }
        c.in_flight.leave();
        total.leave();
    }
}

#[inline]
pub(super) fn begin(kind: Kind, bytes: u64) -> Attempt<'static> {
    match kind.counters() {
        Some(c) => c.begin(bytes, &ALL_IN_FLIGHT),
        None => Attempt { counters: None, bytes: 0, success: false },
    }
}

/// The newly made allocation was actually used by a cut. For Ahead this
/// means the standby was consumed, not just published into the ready slot.
#[inline]
pub(super) fn installed(kind: Kind) {
    if let Some(c) = kind.counters() {
        c.installed.fetch_add(1, Relaxed);
    }
}

/// A fresh allocation was never cut because another arena now fits.
/// Do NOT count a previously used arena returned by self.arena.replace().
/// Do NOT count may-rejected or pressure-dropped allocations here; those
/// have separate counters.
#[inline]
pub(super) fn redundant(kind: Kind) {
    if let Some(c) = kind.counters() {
        c.redundant.fetch_add(1, Relaxed);
    }
}

/// One may() rejection, classified by intended allocation kind. after_make
/// means a newly made successful allocation is now discarded unconsumed.
#[inline]
pub(super) fn may_rejected(kind: Kind, after_make: bool) {
    if let Some(c) = kind.counters() {
        c.may_rejected(after_make);
    }
}

/// Count successful cut payload before placement padding, once per cut.
/// Classify by actual source: Arena for current arena, Own for dedicated,
/// Ahead for the first cut that consumes a standby. Sum kinds for total.
#[inline]
pub(super) fn payload(kind: Kind, bytes: u64) {
    if let Some(c) = kind.counters() {
        c.payload_cuts.fetch_add(1, Relaxed);
        c.payload_bytes.fetch_add(bytes, Relaxed);
    }
}

/// Start immediately before acquiring the growth gate; no clock when off.
#[inline]
pub(super) fn gate_start() -> Option<Instant> {
    crate::perf_flags::heap_arena_diag().then(Instant::now)
}

#[inline]
pub(super) fn gate_end(start: Option<Instant>, contended: bool) {
    if let Some(start) = start {
        let ns = start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
        GATE_ACQUIRES.fetch_add(1, Relaxed);
        GATE_WAIT_NS.fetch_add(ns, Relaxed);
        GATE_MAX_WAIT_NS.fetch_max(ns, Relaxed);
        if contended {
            GATE_CONTENDED.fetch_add(1, Relaxed);
            GATE_CONTENDED_NS.fetch_add(ns, Relaxed);
        }
    }
}

pub(super) fn gate_hold(ns: Option<u64>) {
    if let Some(ns) = ns {
        GATE_HOLD_NS.fetch_add(ns, Relaxed);
        GATE_MAX_HOLD_NS.fetch_max(ns, Relaxed);
    }
}

pub(super) fn gate_denied() {
    if crate::perf_flags::heap_arena_diag() {
        GATE_DENIED.fetch_add(1, Relaxed);
    }
}

/// A growth-gate recheck avoided a new inline allocation.
#[inline]
pub(super) fn recheck_reuse(standby: bool) {
    if crate::perf_flags::heap_arena_diag() {
        let count = if standby { &GATE_REUSE_STANDBY } else { &GATE_REUSE_CURRENT };
        count.fetch_add(1, Relaxed);
    }
}

#[inline]
pub(super) fn ahead_ready() {
    if crate::perf_flags::heap_arena_diag() {
        AHEAD_READY.fetch_add(1, Relaxed);
    }
}

/// A successfully made but unconsumed ahead arena dropped due to pressure,
/// either before publishing Ready or from the ready slot.
#[inline]
pub(super) fn ahead_pressure_drop() {
    if crate::perf_flags::heap_arena_diag() {
        AHEAD_PRESSURE_DROP.fetch_add(1, Relaxed);
    }
}

/// Periodic report only, called outside QUEUE/AHEAD/growth locks. No resets:
/// in-flight operations may make individual fields briefly inconsistent.
pub(super) fn report() {
    if !crate::perf_flags::heap_arena_diag() {
        return;
    }
    for kind in Kind::ALL {
        let c = &COUNTERS[kind as usize];
        tracing::info!(
            kind = kind.name(),
            requests = c.requests.load(Relaxed),
            requested_bytes = c.requested_bytes.load(Relaxed),
            attempts = c.attempts.load(Relaxed),
            attempted_bytes = c.attempted_bytes.load(Relaxed),
            inflight = c.in_flight.current.load(Relaxed),
            peak_inflight = c.in_flight.peak.load(Relaxed),
            made = c.made.load(Relaxed),
            made_bytes = c.made_bytes.load(Relaxed),
            failed = c.failed.load(Relaxed),
            installed = c.installed.load(Relaxed),
            redundant = c.redundant.load(Relaxed),
            may_rejected = c.may_rejected.load(Relaxed),
            may_rejected_after_make = c.may_rejected_after_make.load(Relaxed),
            payload_cuts = c.payload_cuts.load(Relaxed),
            payload_bytes = c.payload_bytes.load(Relaxed),
            "tex arena allocation cumulative"
        );
    }
    tracing::info!(
        inflight = ALL_IN_FLIGHT.current.load(Relaxed),
        peak_inflight = ALL_IN_FLIGHT.peak.load(Relaxed),
        gate_acquires = GATE_ACQUIRES.load(Relaxed),
        gate_contended = GATE_CONTENDED.load(Relaxed),
        gate_contended_ns = GATE_CONTENDED_NS.load(Relaxed),
        gate_hold_ns = GATE_HOLD_NS.load(Relaxed),
        gate_max_hold_ns = GATE_MAX_HOLD_NS.load(Relaxed),
        gate_denied = GATE_DENIED.load(Relaxed),
        gate_wait_ns = GATE_WAIT_NS.load(Relaxed),
        gate_max_wait_ns = GATE_MAX_WAIT_NS.load(Relaxed),
        gate_reuse_current = GATE_REUSE_CURRENT.load(Relaxed),
        gate_reuse_standby = GATE_REUSE_STANDBY.load(Relaxed),
        ahead_ready = AHEAD_READY.load(Relaxed),
        ahead_pressure_drop = AHEAD_PRESSURE_DROP.load(Relaxed),
        "tex arena allocation gate and ahead cumulative"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_attempts_track_peak_and_all_exit_paths() {
        let c = Counters::new();
        let other = Counters::new();
        let total = InFlight::new();
        let a = c.begin(32, &total);
        let b = c.begin(32, &total);
        let d = other.begin(8, &total);
        assert_eq!(c.in_flight.current.load(Relaxed), 2);
        assert_eq!(total.peak.load(Relaxed), 3);
        a.finish(true);
        b.finish(false);
        drop(d); // early return / ? path
        assert_eq!(c.in_flight.current.load(Relaxed), 0);
        assert_eq!(total.current.load(Relaxed), 0);
        assert_eq!(c.in_flight.peak.load(Relaxed), 2);
        assert_eq!(c.attempts.load(Relaxed), 2);
        assert_eq!(c.attempted_bytes.load(Relaxed), 64);
        assert_eq!(c.made.load(Relaxed), 1);
        assert_eq!(c.made_bytes.load(Relaxed), 32);
        assert_eq!(c.failed.load(Relaxed), 1);
        assert_eq!(other.failed.load(Relaxed), 1);
    }

    #[test]
    fn demand_reuse_and_may_rejection_are_not_failed_allocations() {
        let c = Counters::new();
        c.request(32);
        c.may_rejected(false);
        assert_eq!(c.requests.load(Relaxed), 1);
        assert_eq!(c.requested_bytes.load(Relaxed), 32);
        assert_eq!(c.attempts.load(Relaxed), 0);
        assert_eq!(c.failed.load(Relaxed), 0);
        let total = InFlight::new();
        c.begin(32, &total).finish(true);
        c.may_rejected(true);
        assert_eq!(c.made.load(Relaxed), 1);
        assert_eq!(c.may_rejected.load(Relaxed), 2);
        assert_eq!(c.may_rejected_after_make.load(Relaxed), 1);
        assert_eq!(c.redundant.load(Relaxed), 0);
        assert_eq!(c.failed.load(Relaxed), 0);
    }
}
