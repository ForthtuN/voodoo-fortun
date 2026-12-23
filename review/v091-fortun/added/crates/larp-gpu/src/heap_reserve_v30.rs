//! V3.0 upload reserve policy. No driver calls, timers, locks, heap scans,
//! or worker ownership here. The caller supplies process-relative monotonic
//! milliseconds, authoritative pool state and fence information.
//! The existing standby worker remains the sole optional creator.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

pub(crate) const ARENA_BYTES: u64 = 32 << 20;
pub(crate) const HEAP_BYTES: u64 = 128 << 20;
pub(crate) const EMPTY_CAP: usize = 2;
const RAM_FLOOR: u64 = 2 << 30;
const RAM_RECOVER: u64 = RAM_FLOOR + (512 << 20);
const REUSE_RECENT_MS: u64 = 2_000;
const WINDOW_MS: u64 = 32;
// Driver creation latency remains useful much longer than consumption
// rate. Only the rate from the immediately preceding 32 ms window is used.
const LATENCY_RECENT_MS: u64 = 120_000;
const MAX_LEAD_MS: u64 = 100;
const LEAD_MARGIN_MS: u64 = 4;
// An expired/missing driver sample must not disable predictions forever.
// Use a bounded conservative estimate, not the last (possibly extreme)
// sample. 64 ms + margin is a compromise for renewed bursts; real recent
// samples up to the existing 100 ms lead cap still take precedence.
const FALLBACK_CREATE_MS: u64 = 64;
// Preserve the useful slow tail across fast samples without perpetuating
// an isolated expensive creation. Only the extra lead above the latest
// fast estimate (or the fallback) survives for this short interval.
const SLOW_HOLD_MS: u64 = 1_000;
const SLOW_EXPIRE_MS: u64 = 2_000;
const SLOW_BANDS: usize = 3;
const MAX_USEFUL_CREATE_MS: u64 = MAX_LEAD_MS - LEAD_MARGIN_MS;
const MAX_BACKING_DEMAND: u64 = HEAP_BYTES * EMPTY_CAP as u64;

#[derive(Clone, Copy, Debug)]
pub(crate) struct PredictionInput {
    /// Successfully consumed, placement-aligned arena bytes in a completed
    /// recent window. Dedicated buffers and failed requests are excluded.
    pub(crate) consumed_bytes: u64,
    pub(crate) window_ms: u64,
    /// Recent successful allocation latency (including driver/map work).
    pub(crate) create_ms: u64,
    /// Usable space in the current arena, not the size of the whole heap.
    pub(crate) remaining_bytes: u64,
}

/// Forecast crossing the end of the current arena during allocation lead
/// time. Never ask for more than one 32 MiB standby. This is a hint, not a
/// reservation, and cannot authorize heap creation or GPU memory reuse.
pub(crate) fn predict(input: PredictionInput) -> bool {
    projected_bytes(input, ARENA_BYTES).is_some_and(|expected| expected >= input.remaining_bytes)
}

fn projected_bytes(input: PredictionInput, cap: u64) -> Option<u64> {
    if input.window_ms == 0 || input.consumed_bytes == 0 { return None; }
    let lead_ms = input.create_ms.max(1).saturating_add(LEAD_MARGIN_MS).min(MAX_LEAD_MS);
    Some((u128::from(input.consumed_bytes) * u128::from(lead_ms))
        .div_ceil(u128::from(input.window_ms))
        .min(u128::from(cap)) as u64)
}

// Total forecast consumption, before crediting any already available arena
// capacity. Never convert aggregate demand into a single allocation size.
fn predict_backing(input: PredictionInput) -> Option<u64> {
    projected_bytes(input, MAX_BACKING_DEMAND)
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AdaptiveInput {
    pub(crate) available_ram: Option<u64>,
    /// Last authoritative empty-heap retention policy, not current occupancy.
    pub(crate) previous_limit: usize,
    pub(crate) recently_reused: bool,
    pub(crate) predicted_demand: bool,
}

/// The second empty heap is optional. Unknown/low RAM always restores one.
/// Re-enter the two-heap state only above the higher recovery threshold.
/// Recent proven use or forecast demand is required to enter the state.
/// Once established, do not cold-trim just because a burst ended.
pub(crate) fn reserve_limit(input: AdaptiveInput) -> usize {
    let Some(ram) = input.available_ram else { return 1 };
    if input.previous_limit < EMPTY_CAP && !input.recently_reused && !input.predicted_demand {
        return 1;
    }
    let floor = if input.previous_limit >= EMPTY_CAP { RAM_FLOOR } else { RAM_RECOVER };
    if ram >= floor { EMPTY_CAP } else { 1 }
}

/// The cap includes a speculative creation in flight. Existing trim code
/// must still remove only fully empty heaps and leave live slots untouched.
pub(crate) fn retained_limit(limit: usize, reserved: bool) -> usize {
    limit.min(EMPTY_CAP - usize::from(reserved))
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct AdmissionInput {
    /// Sampled immediately before optional driver work. Unknown fails closed.
    pub(crate) available_ram: Option<u64>,
    pub(crate) empty_heaps: usize,
    pub(crate) reserved: bool,
    pub(crate) limit: usize,
    pub(crate) fits: bool,
    pub(crate) refused: bool,
    pub(crate) mandatory_pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admission {
    Make,
    AlreadyFit,
    Refused,
    Busy,
    Pressure,
    Cap,
}

/// Optional admission only. Caller must hold the existing try-only growth
/// gate for its authoritative decision/reservation, and repeat the existing
/// RAM/fit/refusal/cap checks before publication. No sleep or quiet period.
/// `reserved` excludes this caller's own reservation on publication recheck.
pub(crate) fn admission(input: AdmissionInput) -> Admission {
    if input.fits { return Admission::AlreadyFit; }
    if input.refused { return Admission::Refused; }
    if input.mandatory_pending { return Admission::Busy; }
    if !input.available_ram.is_some_and(|ram| ram >= RAM_FLOOR + HEAP_BYTES) {
        return Admission::Pressure;
    }
    if input.reserved || input.empty_heaps >= input.limit.min(EMPTY_CAP) {
        return Admission::Cap;
    }
    Admission::Make
}

/// A required fence may be credited only after its completion. This is
/// advisory evidence, never authority to return a live piece to the pool.
/// Pass (0,0) for already-authoritative empty heaps where no fence is needed.
#[inline]
pub(crate) fn fence_ready(completed: u64, required: u64) -> bool {
    completed >= required
}

// Fixed-size atomic observations. Each rate word is (window index + 1,
// bytes), with a 32-bit saturating byte count. One recent COMPLETE window
// is published when a producer crosses a boundary. No work on idle timers.
struct Observations {
    current: AtomicU64,
    previous: AtomicU64,
    latency: AtomicU64,
    // Each band holds the newest (exact timestamp, capped latency). A fast
    // creation cannot overwrite slow evidence, nor can a very old maximum
    // conceal later samples. Within a band the newest sample wins; the
    // high band spans only 90..=96 ms. No history allocation or lock.
    slow_latency: [AtomicU64; SLOW_BANDS],
    last_reuse: AtomicU64,
}

impl Observations {
    const fn new() -> Self {
        Self {
            current: AtomicU64::new(0),
            previous: AtomicU64::new(0),
            latency: AtomicU64::new(0),
            slow_latency: [const { AtomicU64::new(0) }; SLOW_BANDS],
            last_reuse: AtomicU64::new(0),
        }
    }

    fn observe_cut(&self, now_ms: u64, bytes: u64) {
        let Some(epoch) = epoch(now_ms) else { return };
        let bytes = bytes.min(u64::from(u32::MAX)) as u32;
        if bytes == 0 { return; }
        let mut old = self.current.load(Relaxed);
        // Bounded retry: concurrent observational loss is acceptable. The
        // real allocator never waits or depends on these counters.
        for _ in 0..4 {
            let (old_epoch, old_bytes) = unpack(old);
            if old_epoch > epoch { return; }
            let new = pack(epoch, if old_epoch == epoch {
                old_bytes.saturating_add(bytes)
            } else { bytes });
            match self.current.compare_exchange_weak(old, new, Relaxed, Relaxed) {
                Ok(_) => {
                    // A long gap invalidates the old rate; forecast also
                    // checks the exact epoch before using any published data.
                    if old_epoch != 0 && old_epoch.checked_add(1) == Some(epoch) {
                        self.previous.fetch_max(old, Relaxed);
                    }
                    return;
                }
                Err(next) => old = next,
            }
        }
    }

    fn observe_create(&self, now_ms: u64, latency_ms: u64, stable: bool) {
        // Use process-relative time. Fail closed if its 32-bit representation
        // is exhausted (~49 days); a future observation cannot wrap to fresh.
        let Some(stamp) = stamp(now_ms) else { return };
        let latency = latency_ms.max(1).min(u64::from(u32::MAX)) as u32;
        self.latency.fetch_max(pack(stamp, latency), Relaxed);
        if stable && latency_ms > FALLBACK_CREATE_MS {
            let slow = latency_ms.min(MAX_USEFUL_CREATE_MS);
            let band = if slow >= 90 { 2 } else if slow >= 80 { 1 } else { 0 };
            self.slow_latency[band].fetch_max(pack(stamp, slow as u32), Relaxed);
        }
    }

    fn latency_estimate(&self, now_ms: u64, stable: bool) -> Option<u64> {
        let (stamp, latency) = unpack(self.latency.load(Relaxed));
        let age = if stamp == 0 { None } else {
            // Future observations must not be used, even as a fallback.
            Some(now_ms.checked_sub(u64::from(stamp - 1))?)
        };
        let latest = age.filter(|&age| age <= LATENCY_RECENT_MS).map(|_| u64::from(latency));
        if !stable { return latest; } // exact legacy behavior

        // A slow sample alone must not keep the extra lead alive for the
        // full legacy 120s interval. The short tail owns that extra lead.
        // A valid latest fast sample is still useful until legacy expiry.
        let base = latest.unwrap_or(FALLBACK_CREATE_MS).min(FALLBACK_CREATE_MS);
        let mut estimate = base;
        // Include latest too: a reader may run between publication of
        // latest and its band. Independent snapshots are advisory.
        if let Some(age) = age {
            estimate = estimate.max(decayed_slow(u64::from(latency), age, base));
        }
        for sample in &self.slow_latency {
            let (stamp, slow) = unpack(sample.load(Relaxed));
            if stamp == 0 { continue; }
            let age = now_ms.checked_sub(u64::from(stamp - 1))?;
            estimate = estimate.max(decayed_slow(u64::from(slow), age, base));
        }
        Some(estimate)
    }

    fn forecast_input(&self, now_ms: u64, remaining_bytes: u64, latency_fallback: bool) -> Option<PredictionInput> {
        let epoch = epoch(now_ms)?;
        let (previous_epoch, bytes) = unpack(self.previous.load(Relaxed));
        if previous_epoch == 0 || previous_epoch.checked_add(1) != Some(epoch) {
            return None;
        }
        let create_ms = self.latency_estimate(now_ms, latency_fallback)?;
        Some(PredictionInput {
            consumed_bytes: u64::from(bytes),
            window_ms: WINDOW_MS,
            create_ms,
            remaining_bytes,
        })
    }

    fn forecast(&self, now_ms: u64, remaining_bytes: u64, latency_fallback: bool) -> Option<bool> {
        self.forecast_input(now_ms, remaining_bytes, latency_fallback).map(predict)
    }

    fn backing_forecast(&self, now_ms: u64, latency_fallback: bool) -> Option<u64> {
        self.forecast_input(now_ms, 0, latency_fallback).and_then(predict_backing)
    }

    fn note_reuse(&self, now_ms: u64) {
        self.last_reuse.fetch_max(now_ms.saturating_add(1), Relaxed);
    }

    fn recently_reused(&self, now_ms: u64) -> bool {
        let last = self.last_reuse.load(Relaxed);
        last != 0 && now_ms.checked_sub(last - 1).is_some_and(|age| age <= REUSE_RECENT_MS)
    }
}

// Exact bounded age, not observation count: a burst of fast creations
// neither destroys the tail nor extends its lifetime. Clamp before the
// arithmetic to keep even an extreme driver sample bounded.
fn decayed_slow(latency: u64, age: u64, base: u64) -> u64 {
    if latency <= FALLBACK_CREATE_MS || age >= SLOW_EXPIRE_MS { return base; }
    let excess = latency.min(MAX_USEFUL_CREATE_MS).saturating_sub(base);
    if age <= SLOW_HOLD_MS { return base + excess; }
    base + (excess * (SLOW_EXPIRE_MS - age)).div_ceil(SLOW_EXPIRE_MS - SLOW_HOLD_MS)
}

fn stamp(now_ms: u64) -> Option<u32> {
    u32::try_from(now_ms).ok()?.checked_add(1)
}

fn epoch(now_ms: u64) -> Option<u32> {
    stamp(now_ms / WINDOW_MS)
}

fn pack(stamp: u32, value: u32) -> u64 {
    (u64::from(stamp) << 32) | u64::from(value)
}

fn unpack(word: u64) -> (u32, u32) {
    ((word >> 32) as u32, word as u32)
}

static OBS: Observations = Observations::new();

/// Call after a successful arena cut, using actual aligned consumption.
/// Caller gates observation with heap_v30_predict().
#[inline]
pub(crate) fn observe_cut(now_ms: u64, bytes: u64) {
    OBS.observe_cut(now_ms, bytes);
}

/// Call after successful measured creation, including relevant driver/map
/// work. Caller gates with heap_v30_predict(). Do not sample failed/no-fit
/// host attempts or time spent waiting for unrelated queue locks.
#[inline]
pub(crate) fn observe_create(now_ms: u64, latency_ms: u64) {
    OBS.observe_create(now_ms, latency_ms, crate::perf_flags::heap_v341_latency());
}

/// None means stale/missing data: preserve the caller's existing refill
/// threshold. Some(true) permits an earlier request via the standby worker.
/// Some(false) is not a reason to suppress mandatory demand/recovery.
#[inline]
pub(crate) fn forecast(now_ms: u64, remaining_bytes: u64) -> Option<bool> {
    OBS.forecast(now_ms, remaining_bytes, crate::perf_flags::heap_v341_latency())
}

/// Bounded aggregate demand over the same lead window as the arena forecast.
/// The caller must credit its ready arena and the pool must recheck fit,
/// pressure and spare limits; this number is advisory only.
#[inline]
pub(crate) fn backing_forecast(now_ms: u64) -> Option<u64> {
    OBS.backing_forecast(now_ms, crate::perf_flags::heap_v341_latency())
}

#[inline]
pub(crate) fn recently_reused(now_ms: u64) -> bool {
    OBS.recently_reused(now_ms)
}

struct Lifecycle {
    count: AtomicU64,
    bytes: AtomicU64,
    age_ms: AtomicU64,
    max_age_ms: AtomicU64,
    byte_ms: AtomicU64,
}

impl Lifecycle {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            age_ms: AtomicU64::new(0),
            max_age_ms: AtomicU64::new(0),
            byte_ms: AtomicU64::new(0),
        }
    }

    fn record(&self, now_ms: u64, born_ms: u64, bytes: u64) {
        let age = now_ms.saturating_sub(born_ms);
        self.count.fetch_add(1, Relaxed);
        self.bytes.fetch_add(bytes, Relaxed);
        self.age_ms.fetch_add(age, Relaxed);
        self.max_age_ms.fetch_max(age, Relaxed);
        self.byte_ms.fetch_add(bytes.saturating_mul(age), Relaxed);
    }
}

static REUSED: Lifecycle = Lifecycle::new();
static TRIMMED: Lifecycle = Lifecycle::new();

/// First useful cut from an empty retained/precreated heap; count once per
/// empty interval. born_ms is the start of that empty interval, not when
/// a previously used heap was originally created. Fences are caller-owned.
pub(crate) fn reserve_reused(
    now_ms: u64, born_ms: u64, bytes: u64, completed_fence: u64, required_fence: u64,
) {
    if bytes == 0 || now_ms < born_ms || !fence_ready(completed_fence, required_fence) {
        return;
    }
    OBS.note_reuse(now_ms);
    REUSED.record(now_ms, born_ms, bytes);
}

/// An empty reserve interval ended unused; normal replacement of a live
/// arena does not qualify. Only call after authoritative removal.
pub(crate) fn reserve_trimmed(now_ms: u64, born_ms: u64, bytes: u64) {
    if bytes != 0 && now_ms >= born_ms {
        TRIMMED.record(now_ms, born_ms, bytes);
    }
}

/// Periodic report outside allocator locks. byte_ms accounts for completed
/// empty intervals only; currently live intervals are not included. Counters
/// are relaxed cumulative snapshots; rare u64 overflow wraps.
pub(crate) fn report() {
    for (outcome, stats) in [("reused", &REUSED), ("trimmed_unused", &TRIMMED)] {
        tracing::info!(
            outcome,
            count = stats.count.load(Relaxed),
            bytes = stats.bytes.load(Relaxed),
            age_ms = stats.age_ms.load(Relaxed),
            max_age_ms = stats.max_age_ms.load(Relaxed),
            byte_ms = stats.byte_ms.load(Relaxed),
            "heap V3.0 reserve empty intervals cumulative"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_next_arena_from_real_consumption_and_latency() {
        let input = PredictionInput {
            consumed_bytes: 16 << 20, window_ms: 32, create_ms: 20,
            remaining_bytes: 12 << 20,
        };
        assert!(predict(input)); // 16 MiB/32 ms * 24 ms
        assert!(!predict(PredictionInput { remaining_bytes: 13 << 20, ..input }));
        assert!(!predict(PredictionInput { create_ms: 2, ..input }));
        assert!(!predict(PredictionInput { consumed_bytes: 0, ..input }));
        assert!(!predict(PredictionInput { window_ms: 0, ..input }));
        assert!(predict(PredictionInput { consumed_bytes: u64::MAX, create_ms: u64::MAX, remaining_bytes: ARENA_BYTES, ..input }));
    }

    #[test]
    fn observation_burst_then_idle_falls_back_without_stale_rate() {
        let obs = Observations::new();
        assert_eq!(obs.forecast(0, 0, false), None);
        obs.observe_create(0, 20, false);
        obs.observe_cut(1, 8 << 20);
        obs.observe_cut(20, 8 << 20);
        assert_eq!(obs.forecast(31, 1 << 20, false), None);
        obs.observe_cut(32, 1 << 20);
        assert_eq!(obs.forecast(32, 12 << 20, false), Some(true));
        assert_eq!(obs.forecast(32, 13 << 20, false), Some(false));
        assert_eq!(obs.forecast(64, 0, false), None);
        obs.observe_cut(96, 1 << 20);
        assert_eq!(obs.forecast(96, 0, false), None); // skipped a window
        obs.observe_cut(120_000, 1 << 20);
        obs.observe_cut(120_032, 1 << 20);
        assert_eq!(obs.forecast(120_032, 0, false), None); // latency stale
    }

    #[test]
    fn v341_latency_fallback_requires_fresh_rate_and_replaces_expired_extreme() {
        let obs = Observations::new();
        obs.observe_create(0, u64::MAX, true);
        // Even a long-expired extreme measurement may not revive old rate.
        obs.observe_cut(1, 16 << 20);
        obs.observe_cut(32, 1 << 20);
        assert_eq!(obs.backing_forecast(32, true), Some(50 << 20));
        assert_eq!(obs.backing_forecast(120_000, true), None);
        obs.observe_cut(120_000, 16 << 20);
        assert_eq!(obs.backing_forecast(120_000, true), None);
        obs.observe_cut(120_032, 1 << 20);
        assert_eq!(obs.backing_forecast(120_032, false), None);
        assert_eq!(obs.backing_forecast(120_032, true), Some(34 << 20));
        assert_eq!(obs.forecast(120_032, ARENA_BYTES, true), Some(true));
        // A new successful measurement takes precedence immediately.
        obs.observe_create(120_033, 8, true);
        assert_eq!(obs.backing_forecast(120_033, true), Some(6 << 20));
        // Never consume an observation that is ahead of the query time.
        assert_eq!(obs.backing_forecast(120_032, true), None);
        assert_eq!(obs.backing_forecast(120_064, true), None);
    }

    #[test]
    fn v341_missing_latency_weak_burst_and_fresh_90_to_100ms_samples() {
        let obs = Observations::new();
        obs.observe_cut(1, 1 << 20);
        obs.observe_cut(32, 16 << 20);
        assert_eq!(obs.forecast(32, ARENA_BYTES, false), None);
        assert_eq!(obs.forecast(32, 3 << 20, true), Some(false));
        assert_eq!(obs.backing_forecast(32, true), Some(17 << 17)); // 2.125 MiB
        obs.observe_cut(64, 1 << 20);
        obs.observe_create(64, 90, true);
        assert_eq!(obs.backing_forecast(64, true), Some(47 << 20));
        obs.observe_create(65, 100, true);
        assert_eq!(obs.backing_forecast(65, true), Some(50 << 20));
        // Legacy latest expiry is inclusive at 120 seconds. The opt-in
        // slow tail has already expired and uses the 64 ms estimate.
        obs.observe_create(96, 90, true);
        obs.observe_cut(120_064, 1 << 20);
        obs.observe_cut(120_096, 1 << 20);
        assert_eq!(obs.backing_forecast(120_096, false), Some(47 << 16)); // 2.9375 MiB
        assert_eq!(obs.backing_forecast(120_096, true), Some(17 << 17));
        assert_eq!(obs.backing_forecast(120_097, false), None);
        assert_eq!(obs.backing_forecast(120_097, true), Some(17 << 17));
    }

    #[test]
    fn v341_backing_forecast_has_separate_cap_and_no_overflow() {
        let input = PredictionInput {
            consumed_bytes: 64 << 20, window_ms: 32, create_ms: 96,
            remaining_bytes: ARENA_BYTES + 1,
        };
        assert!(!predict(input));
        assert_eq!(predict_backing(input), Some(200 << 20));
        assert_eq!(predict_backing(PredictionInput {
            consumed_bytes: u64::MAX, create_ms: u64::MAX, window_ms: 1, ..input
        }), Some(MAX_BACKING_DEMAND));
        assert_eq!(predict_backing(PredictionInput { consumed_bytes: 0, ..input }), None);
        assert_eq!(predict_backing(PredictionInput { window_ms: 0, ..input }), None);
        // A previous-window timestamp from the future must not be used.
        let obs = Observations::new();
        obs.observe_cut(64, 1 << 20);
        obs.observe_cut(96, 1 << 20);
        assert_eq!(obs.backing_forecast(32, true), None);
    }

    #[test]
    fn v341_latency_fast_sample_preserves_recent_tail_then_decays() {
        let obs = Observations::new();
        obs.observe_create(100, 98, true);
        obs.observe_create(101, 2, true);
        assert_eq!(obs.latency_estimate(101, false), Some(2));
        assert_eq!(obs.latency_estimate(101, true), Some(96));
        obs.observe_cut(96, 16 << 20);
        obs.observe_cut(128, 1 << 20);
        assert_eq!(obs.backing_forecast(128, false), Some(3 << 20));
        assert_eq!(obs.backing_forecast(128, true), Some(50 << 20));
        assert_eq!(obs.latency_estimate(1100, true), Some(96));
        assert_eq!(obs.latency_estimate(1600, true), Some(49));
        assert_eq!(obs.latency_estimate(2100, true), Some(2));
        // A fresh fast sample must not refresh an old slow observation.
        obs.observe_create(2100, 3, true);
        assert_eq!(obs.latency_estimate(2100, true), Some(3));
        assert_eq!(obs.backing_forecast(2100, true), None);
        // If latest itself remains slow, only the bounded tail is lost.
        obs.observe_create(2200, u64::MAX, true);
        assert_eq!(obs.latency_estimate(2200, true), Some(96));
        assert_eq!(obs.latency_estimate(4200, true), Some(64));
        assert_eq!(obs.latency_estimate(4200, false), Some(u64::from(u32::MAX)));
        assert_eq!(obs.latency_estimate(122_201, true), Some(64));
        assert_eq!(obs.latency_estimate(122_201, false), None);
    }

    #[test]
    fn v341_latency_mixed_slow_bands_refresh_independently() {
        let obs = Observations::new();
        obs.observe_create(100, 98, true);
        obs.observe_create(900, 90, true);
        obs.observe_create(901, 2, true);
        // The newer same-band sample supersedes the older extreme.
        assert_eq!(obs.latency_estimate(901, true), Some(90));
        obs.observe_create(1800, 85, true);
        obs.observe_create(1801, 3, true);
        assert_eq!(obs.latency_estimate(1801, true), Some(90));
        assert_eq!(obs.latency_estimate(2900, true), Some(77));
        assert_eq!(obs.latency_estimate(3800, true), Some(3));
        // A delayed older writer cannot overwrite a more recent band.
        obs.observe_create(100, 100, true);
        assert_eq!(obs.latency_estimate(3800, true), Some(3));
    }

    #[test]
    fn v341_latency_future_stamps_rollover_and_no_wrap() {
        let obs = Observations::new();
        obs.observe_create(63, 98, true);
        obs.observe_cut(31, 16 << 20);
        obs.observe_cut(32, 1 << 20);
        assert_eq!(obs.backing_forecast(32, true), None); // latency from future
        assert_eq!(obs.backing_forecast(63, true), Some(50 << 20));
        assert_eq!(obs.backing_forecast(64, true), None); // rate rollover
        obs.observe_cut(64, 1 << 20);
        assert_eq!(obs.backing_forecast(64, true), Some(25 << 17));
        assert_eq!(obs.backing_forecast(96, true), None);
        // Exact old stamp at the representation limit; no wrap/revival.
        let last = u64::from(u32::MAX) - 1;
        obs.observe_create(last, 98, true);
        obs.observe_create(last + 1, 2, true);
        assert_eq!(stamp(last + 1), None);
        assert_eq!(obs.latency_estimate(last + 1, true), Some(96));
        assert_eq!(obs.latency_estimate(last + SLOW_EXPIRE_MS, true), Some(64));
        assert_eq!(obs.latency_estimate(last + LATENCY_RECENT_MS + 1, false), None);
        // Model the reader racing a publication with a future band stamp
        // even though its latest snapshot is older.
        let race = Observations::new();
        race.observe_create(10, 2, true);
        race.slow_latency[2].store(pack(stamp(20).unwrap(), 96), Relaxed);
        assert_eq!(race.latency_estimate(19, true), None);
        assert_eq!(race.latency_estimate(19, false), Some(2));
    }

    #[test]
    fn v341_latency_concurrent_observation_is_bounded_and_monotonic_per_band() {
        let obs = Observations::new();
        std::thread::scope(|s| {
            for worker in 0..8u64 {
                let obs = &obs;
                s.spawn(move || {
                    for i in 0..100u64 {
                        let at = 100 + worker * 100 + i;
                        let latency = [2, 72, 85, 98][worker as usize % 4];
                        obs.observe_create(at, latency, true);
                        let estimate = obs.latency_estimate(900, true).unwrap();
                        assert!((1..=96).contains(&estimate));
                    }
                });
            }
        });
        assert_eq!(unpack(obs.latency.load(Relaxed)), (stamp(899).unwrap(), 98));
        assert_eq!(unpack(obs.slow_latency[0].load(Relaxed)), (stamp(699).unwrap(), 72));
        assert_eq!(unpack(obs.slow_latency[1].load(Relaxed)), (stamp(799).unwrap(), 85));
        assert_eq!(unpack(obs.slow_latency[2].load(Relaxed)), (stamp(899).unwrap(), 96));
        obs.observe_create(900, 2, true);
        assert_eq!(obs.latency_estimate(900, true), Some(96));
        assert_eq!(obs.latency_estimate(2898, true), Some(3));
        assert_eq!(obs.latency_estimate(2899, true), Some(2));
        // OFF observation does not update slow bands.
        let off = Observations::new();
        off.observe_create(100, 98, false);
        off.observe_create(101, 2, false);
        assert!(off.slow_latency.iter().all(|word| word.load(Relaxed) == 0));
        assert_eq!(off.latency_estimate(101, false), Some(2));
    }

    #[test]
    fn v341_latency_concurrent_rate_rollover_is_fresh_and_capped() {
        let obs = Observations::new();
        obs.observe_create(1, 98, true);
        std::thread::scope(|s| {
            for _ in 0..8 {
                let obs = &obs;
                s.spawn(move || {
                    for _ in 0..64 {
                        obs.observe_cut(31, 1 << 20);
                        obs.observe_create(31, 2, true);
                    }
                });
            }
        });
        assert_eq!(obs.backing_forecast(31, true), None);
        obs.observe_cut(32, 1 << 20);
        let input = obs.forecast_input(32, 0, true).unwrap();
        // Contended rate observations may lose bounded CAS attempts;
        // they may never invent additional bytes or a future window.
        assert!(((1u64 << 20)..=(512u64 << 20)).contains(&input.consumed_bytes));
        assert_eq!(input.create_ms, 96);
        assert!(predict_backing(input).unwrap() <= MAX_BACKING_DEMAND);
        assert_eq!(obs.backing_forecast(64, true), None);
        obs.observe_cut(64, 1 << 20);
        assert_eq!(obs.backing_forecast(64, true), Some(25 << 17));
        obs.observe_cut(31, 1 << 20); // delayed old observation ignored
        assert_eq!(obs.backing_forecast(64, true), Some(25 << 17));
    }

    // Controlled comparison of hints, NOT a replay or GPU timing test.
    // Use identical rate, ready credit, whole fit capacity and threshold
    // for all policies; "truth" is the supplied next creation latency.
    // The allocator's real fit, RAM, gates and reservation are not modeled.
    #[test]
    fn v341_latency_forecast_opportunity_matrix() {
        const MIB: u64 = 1 << 20;
        #[derive(Default)]
        struct Counts {
            tp: u32,
            fp: u32,
            tn: u32,
            missed: u32,
        }
        impl Counts {
            fn record(&mut self, predicted: bool, needed: bool) {
                match (predicted, needed) {
                    (true, true) => self.tp += 1,
                    (true, false) => self.fp += 1,
                    (false, true) => self.missed += 1,
                    (false, false) => self.tn += 1,
                }
            }
        }
        let opportunity = |input: PredictionInput, capacity: u64, threshold: u64| {
            capacity != 0 && capacity <= threshold &&
                predict_backing(input).unwrap().saturating_sub(ARENA_BYTES) > capacity
        };
        let scenarios: &[(&str, &[(u64, u64)], u64, u64)] = &[
            ("fast_only", &[(100, 2)], 128, 2),
            ("tail98_then_fast_next98", &[(100, 98), (101, 2)], 128, 98),
            ("tail98_then_fast_next2", &[(100, 98), (101, 2)], 128, 2),
            ("tail90_then_fast_next90", &[(100, 90), (101, 2)], 128, 90),
            ("tail100_then_fast_next100", &[(100, 100), (101, 2)], 128, 100),
            ("mixed_slow_bands", &[(100, 98), (110, 85), (120, 2)], 128, 90),
            ("decaying_tail_next90", &[(100, 98), (101, 2)], 1600, 90),
            ("decaying_tail_next2", &[(100, 98), (101, 2)], 1600, 2),
            ("expired_tail_fast_latest", &[(100, 98), (2001, 2)], 2112, 2),
            ("expired_tail_slow_latest", &[(100, 98)], 2112, 64),
            ("missing_latency", &[], 128, 64),
            ("stale_extreme", &[(0, u64::MAX)], 120_032, 64),
        ];
        let policies = ["old_latest_or_64", "fixed64", "stable"];
        let mut totals: [Counts; 3] = std::array::from_fn(|_| Counts::default());
        for &(name, samples, now, actual) in scenarios {
            let obs = Observations::new();
            for &(at, latency) in samples {
                obs.observe_create(at, latency, true);
            }
            let estimates = [
                obs.latency_estimate(now, false).unwrap_or(FALLBACK_CREATE_MS),
                FALLBACK_CREATE_MS,
                obs.latency_estimate(now, true).unwrap(),
            ];
            let mut rows: [Counts; 3] = std::array::from_fn(|_| Counts::default());
            for rate in [1, 8, 16, 24, 32, 40, 64, 96, 128] {
                let input = PredictionInput {
                    consumed_bytes: rate * MIB, window_ms: WINDOW_MS,
                    create_ms: actual, remaining_bytes: 0,
                };
                for threshold in [32, 64, 96] {
                    for capacity in [32, 64, 96] {
                        if capacity > threshold { continue; }
                        let needed = opportunity(input, capacity * MIB, threshold * MIB);
                        for (i, create_ms) in estimates.into_iter().enumerate() {
                            let predicted = opportunity(PredictionInput { create_ms, ..input },
                                capacity * MIB, threshold * MIB);
                            rows[i].record(predicted, needed);
                            totals[i].record(predicted, needed);
                            if name.starts_with("expired_tail") || name == "stale_extreme" {
                                assert!(estimates[2] <= FALLBACK_CREATE_MS);
                            }
                        }
                    }
                }
            }
            for (i, row) in rows.iter().enumerate() {
                println!("latency_matrix case={name} policy={} estimate_ms={} actual_ms={actual} tp={} fp={} tn={} missed={}",
                    policies[i], estimates[i], row.tp, row.fp, row.tn, row.missed);
            }
        }
        for (i, row) in totals.iter().enumerate() {
            println!("latency_matrix_total policy={} tp={} fp={} tn={} missed={}",
                policies[i], row.tp, row.fp, row.tn, row.missed);
        }
        // Explicit high-load cost: when the next call is actually fast,
        // the retained slow tail CAN make an unnecessary early hint.
        let obs = Observations::new();
        obs.observe_create(100, 98, true);
        obs.observe_create(101, 2, true);
        let base = PredictionInput { consumed_bytes: 40 * MIB, window_ms: WINDOW_MS,
            create_ms: 2, remaining_bytes: 0 };
        let at64 = |create_ms| opportunity(PredictionInput { create_ms, ..base }, 64 * MIB, 64 * MIB);
        assert!(!at64(2));
        assert!(!at64(64));
        assert!(at64(obs.latency_estimate(128, true).unwrap()));
        assert!(at64(98)); // the same hint is useful if the next call is slow
        assert!(!at64(obs.latency_estimate(2100, true).unwrap()));
        // No fresh rate means no hint irrespective of history.
        assert_eq!(obs.backing_forecast(128, true), None);
    }

    #[test]
    fn ram_and_reuse_hysteresis_preserves_hard_floor() {
        let input = AdaptiveInput {
            available_ram: Some(RAM_RECOVER), previous_limit: 1,
            recently_reused: true, predicted_demand: false,
        };
        assert_eq!(reserve_limit(input), 2);
        let middle = Some(RAM_FLOOR + HEAP_BYTES);
        assert_eq!(reserve_limit(AdaptiveInput { available_ram: middle, ..input }), 1);
        assert_eq!(reserve_limit(AdaptiveInput { available_ram: middle, previous_limit: 2, ..input }), 2);
        assert_eq!(reserve_limit(AdaptiveInput { available_ram: Some(RAM_FLOOR - 1), previous_limit: 2, ..input }), 1);
        assert_eq!(reserve_limit(AdaptiveInput { available_ram: None, previous_limit: 2, ..input }), 1);
        assert_eq!(reserve_limit(AdaptiveInput { recently_reused: false, ..input }), 1);
        assert_eq!(reserve_limit(AdaptiveInput { recently_reused: false, previous_limit: 2, ..input }), 2);
        assert_eq!(reserve_limit(AdaptiveInput { recently_reused: false, predicted_demand: true, ..input }), 2);
        let obs = Observations::new();
        assert!(!obs.recently_reused(0));
        obs.note_reuse(100);
        assert!(obs.recently_reused(100 + REUSE_RECENT_MS));
        assert!(!obs.recently_reused(101 + REUSE_RECENT_MS));
    }

    #[test]
    fn admission_never_exceeds_two_including_reservation() {
        let input = AdmissionInput {
            available_ram: Some(RAM_FLOOR + HEAP_BYTES), empty_heaps: 1,
            reserved: false, limit: 2, fits: false, refused: false, mandatory_pending: false,
        };
        assert_eq!(admission(input), Admission::Make);
        assert_eq!(admission(AdmissionInput { empty_heaps: 2, limit: usize::MAX, ..input }), Admission::Cap);
        assert_eq!(admission(AdmissionInput { reserved: true, ..input }), Admission::Cap);
        assert_eq!(admission(AdmissionInput { limit: 1, ..input }), Admission::Cap);
        assert_eq!(admission(AdmissionInput { available_ram: None, ..input }), Admission::Pressure);
        assert_eq!(admission(AdmissionInput { available_ram: Some(RAM_FLOOR + HEAP_BYTES - 1), ..input }), Admission::Pressure);
        assert_eq!(admission(AdmissionInput { mandatory_pending: true, ..input }), Admission::Busy);
        assert_eq!(admission(AdmissionInput { refused: true, ..input }), Admission::Refused);
        assert_eq!(admission(AdmissionInput { fits: true, ..input }), Admission::AlreadyFit);
        assert_eq!(retained_limit(2, true), 1);
        assert_eq!(retained_limit(2, false), 2);
        assert_eq!(retained_limit(1, true), 1);
    }

    #[test]
    fn fence_and_empty_interval_cost() {
        assert!(!fence_ready(9, 10));
        assert!(fence_ready(10, 10));
        assert!(fence_ready(11, 10));
        let life = Lifecycle::new();
        life.record(20, 10, HEAP_BYTES);
        life.record(40, 20, HEAP_BYTES);
        assert_eq!(life.count.load(Relaxed), 2);
        assert_eq!(life.bytes.load(Relaxed), 2 * HEAP_BYTES);
        assert_eq!(life.age_ms.load(Relaxed), 30);
        assert_eq!(life.max_age_ms.load(Relaxed), 20);
        assert_eq!(life.byte_ms.load(Relaxed), 30 * HEAP_BYTES);
    }
}
