//! Optional cross-family growth admission. This is a pressure hint, not a
//! device-wide scheduler. Mandatory texture calls never wait for upload work.
use std::sync::{OnceLock, atomic::{AtomicU64, Ordering}};
use std::time::Instant;

const OPTIONAL: u64 = 1 << 63;
const PRESSURE: u64 = OPTIONAL - 1;

struct Pressure {
    // The high bit admits one optional upload growth. Low bits count live
    // mandatory texture requests. Atomic admission has a linearization point:
    // pre-existing mandatory pressure wins; later mandatory arrivals never wait.
    state: AtomicU64,
    texture_requests: AtomicU64,
    texture_arrived_during_optional: AtomicU64,
    texture_total_us: AtomicU64,
    texture_max_us: AtomicU64,
    optional_admitted: AtomicU64,
    optional_deferred_pressure: AtomicU64,
    optional_deferred_busy: AtomicU64,
    optional_total_us: AtomicU64,
    optional_max_us: AtomicU64,
    optional_completed_with_pressure: AtomicU64,
}

impl Pressure {
    const fn new() -> Self {
        Self {
            state: AtomicU64::new(0),
            texture_requests: AtomicU64::new(0),
            texture_arrived_during_optional: AtomicU64::new(0),
            texture_total_us: AtomicU64::new(0),
            texture_max_us: AtomicU64::new(0),
            optional_admitted: AtomicU64::new(0),
            optional_deferred_pressure: AtomicU64::new(0),
            optional_deferred_busy: AtomicU64::new(0),
            optional_total_us: AtomicU64::new(0),
            optional_max_us: AtomicU64::new(0),
            optional_completed_with_pressure: AtomicU64::new(0),
        }
    }

    fn announce_texture(&self) {
        let before = self.state.fetch_add(1, Ordering::SeqCst);
        debug_assert_ne!(before & PRESSURE, PRESSURE);
        self.texture_requests.fetch_add(1, Ordering::Relaxed);
        if before & OPTIONAL != 0 {
            self.texture_arrived_during_optional.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn finish_texture(&self, us: u64) {
        self.state.fetch_sub(1, Ordering::SeqCst);
        self.texture_total_us.fetch_add(us, Ordering::Relaxed);
        self.texture_max_us.fetch_max(us, Ordering::Relaxed);
    }

    #[cfg(test)]
    fn texture(&self) -> TexturePressure<'_> {
        self.announce_texture();
        TexturePressure { active: Some((self, Instant::now())) }
    }

    fn try_optional(&self) -> Option<OptionalGrowth<'_>> {
        match self.state.compare_exchange(0, OPTIONAL, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => {
                self.optional_admitted.fetch_add(1, Ordering::Relaxed);
                Some(OptionalGrowth { active: Some((self, Instant::now())) })
            }
            Err(state) => {
                if state & PRESSURE != 0 {
                    self.optional_deferred_pressure.fetch_add(1, Ordering::Relaxed);
                } else {
                    self.optional_deferred_busy.fetch_add(1, Ordering::Relaxed);
                }
                None
            }
        }
    }
}

static CROSS: Pressure = Pressure::new();

#[cfg(test)]
#[path = "heap_growth_lookahead_lab.rs"]
mod lookahead_lab;

fn elapsed_us(start: Instant) -> u64 {
    start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
}

// The C++ RAII guard carries a nonzero timestamp token. No heap allocation,
// TLS stack or Rust object crosses FFI. Begin/end must be paired exactly once
// by the native caller, including every early return.
fn token_clock() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    elapsed_us(*START.get_or_init(Instant::now)).saturating_add(1)
}

pub(crate) fn texture_begin_token() -> u64 {
    if !crate::perf_flags::heap_v33_cross_growth() { return 0; }
    CROSS.announce_texture();
    token_clock()
}

/// Caller must pass only a token from texture_begin_token, exactly once.
pub(crate) fn texture_end_token(token: u64) {
    if token != 0 {
        CROSS.finish_texture(token_clock().saturating_sub(token));
    }
}

#[cfg(test)]
#[must_use]
struct TexturePressure<'a> {
    active: Option<(&'a Pressure, Instant)>,
}

#[cfg(test)]
impl Drop for TexturePressure<'_> {
    fn drop(&mut self) {
        if let Some((pressure, start)) = self.active.take() {
            pressure.finish_texture(elapsed_us(start));
        }
    }
}

#[must_use]
pub(super) struct OptionalGrowth<'a> {
    active: Option<(&'a Pressure, Instant)>,
}

impl Drop for OptionalGrowth<'_> {
    fn drop(&mut self) {
        if let Some((pressure, start)) = self.active.take() {
            let before = pressure.state.fetch_and(!OPTIONAL, Ordering::SeqCst);
            debug_assert_ne!(before & OPTIONAL, 0);
            if before & PRESSURE != 0 {
                pressure.optional_completed_with_pressure.fetch_add(1, Ordering::Relaxed);
            }
            let us = elapsed_us(start);
            pressure.optional_total_us.fetch_add(us, Ordering::Relaxed);
            pressure.optional_max_us.fetch_max(us, Ordering::Relaxed);
        }
    }
}

/// Optional-only admission, called immediately before creation with no pool
/// lock. The disabled policy permits legacy behavior without touching state.
pub(super) fn try_optional_growth() -> Option<OptionalGrowth<'static>> {
    if crate::perf_flags::heap_v33_cross_growth() {
        CROSS.try_optional()
    } else {
        Some(OptionalGrowth { active: None })
    }
}

/// Cheap early rejection before acquiring the upload gate or sampling RAM.
/// The final CAS still decides admission; this check is only an optimization.
pub(super) fn defer_optional_early() -> bool {
    if !crate::perf_flags::heap_v33_cross_growth() { return false; }
    if CROSS.state.load(Ordering::SeqCst) & PRESSURE == 0 { return false; }
    CROSS.optional_deferred_pressure.fetch_add(1, Ordering::Relaxed);
    true
}

pub(super) fn report() {
    if !crate::perf_flags::heap_v33_cross_growth() { return; }
    let state = CROSS.state.load(Ordering::Relaxed);
    tracing::info!(
        texture_active = state & PRESSURE,
        optional_active = state & OPTIONAL != 0,
        texture_requests = CROSS.texture_requests.load(Ordering::Relaxed),
        texture_arrived_during_optional = CROSS.texture_arrived_during_optional.load(Ordering::Relaxed),
        texture_total_us = CROSS.texture_total_us.load(Ordering::Relaxed),
        texture_max_us = CROSS.texture_max_us.load(Ordering::Relaxed),
        optional_admitted = CROSS.optional_admitted.load(Ordering::Relaxed),
        optional_deferred_pressure = CROSS.optional_deferred_pressure.load(Ordering::Relaxed),
        optional_deferred_busy = CROSS.optional_deferred_busy.load(Ordering::Relaxed),
        optional_total_us = CROSS.optional_total_us.load(Ordering::Relaxed),
        optional_max_us = CROSS.optional_max_us.load(Ordering::Relaxed),
        optional_completed_with_pressure = CROSS.optional_completed_with_pressure.load(Ordering::Relaxed),
        "heap V3.3 cross-family growth cumulative"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v33_cross_growth_mandatory_never_waits_and_optional_recovers() {
        let pressure = Pressure::new();
        let first = pressure.texture();
        let second = pressure.texture();
        assert!(pressure.try_optional().is_none());
        drop(first);
        assert!(pressure.try_optional().is_none());
        drop(second);

        let optional = pressure.try_optional().expect("pressure cleared");
        assert!(pressure.try_optional().is_none());
        // A mandatory request can enter even while an optional call owns the
        // token. No mutex, sleep, handoff, or optional cancellation.
        let later = pressure.texture();
        assert_eq!(pressure.state.load(Ordering::SeqCst), OPTIONAL | 1);
        drop(optional);
        assert!(pressure.try_optional().is_none());
        drop(later);
        assert!(pressure.try_optional().is_some());
        assert_eq!(pressure.state.load(Ordering::SeqCst), 0);
        assert_eq!(pressure.texture_arrived_during_optional.load(Ordering::Relaxed), 1);
        assert_eq!(pressure.optional_completed_with_pressure.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn v33_cross_growth_concurrent_texture_entry_and_release() {
        let pressure = Pressure::new();
        let entered = std::sync::Barrier::new(2);
        let released = std::sync::Barrier::new(2);
        let result = std::thread::scope(|s| {
            let optional = pressure.try_optional().unwrap();
            let mandatory = s.spawn(|| {
                let texture = pressure.texture();
                entered.wait();
                released.wait();
                drop(texture);
            });
            entered.wait();
            let simultaneous = pressure.state.load(Ordering::SeqCst);
            drop(optional);
            let rejected = pressure.try_optional().is_none();
            released.wait();
            mandatory.join().unwrap();
            (simultaneous, rejected)
        });
        assert_eq!(result, (OPTIONAL | 1, true));
        assert!(pressure.try_optional().is_some());
    }

    // Deterministic open-loop lab: driver service lengths are assumptions,
    // not measured standalone service times. Request readiness includes an
    // explicit post-driver placement/publication cost. Never infer causal
    // driver serialization from overlap in a trace.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Policy {
        Independent,
        MandatoryPriority,
        OptionalDeferral,
        BoundedOptional,
    }

    #[derive(Clone, Copy)]
    struct Request {
        arrival: u64,
        driver: u64,
        publish: u64,
        optional: bool,
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct Timing {
        admitted: Option<u64>,
        driver_start: Option<u64>,
        driver_end: Option<u64>,
        usable: Option<u64>,
    }

    fn simulate(requests: &[Request], policy: Policy, serial_driver: bool) -> Vec<Timing> {
        let mut timings = vec![Timing::default(); requests.len()];
        for now in 0..10_000 {
            // Mandatory callers announce before optional admission and do
            // not wait on an optional application-level gate.
            for (r, t) in requests.iter().zip(&mut timings) {
                if !r.optional && r.arrival <= now && t.admitted.is_none() {
                    t.admitted = Some(now);
                }
            }
            let mandatory_pressure = requests.iter().zip(&timings).any(|(r,t)| {
                !r.optional && t.admitted.is_some() && t.usable.is_none_or(|u| u > now)
            });
            let mut active_optional = requests.iter().zip(&timings).filter(|(r,t)| {
                r.optional && t.admitted.is_some() && t.usable.is_none_or(|u| u > now)
            }).count();
            for (r, t) in requests.iter().zip(&mut timings) {
                if !r.optional || r.arrival > now || t.admitted.is_some() { continue; }
                let defer = matches!(policy, Policy::OptionalDeferral | Policy::BoundedOptional)
                    && mandatory_pressure;
                let bounded = policy == Policy::BoundedOptional && active_optional != 0;
                // V2.8 NoFit cooldown is 100ms. This open-loop model assumes
                // a new demand immediately at each eligible retry boundary.
                if !defer && !bounded && (now-r.arrival).is_multiple_of(100) {
                    t.admitted = Some(now);
                    active_optional += 1;
                }
            }
            let driver_busy = timings.iter().any(|t| t.driver_end.is_some_and(|end| end > now));
            if !serial_driver {
                for (r,t) in requests.iter().zip(&mut timings) {
                    if t.admitted.is_some() && t.driver_start.is_none() {
                        t.driver_start = Some(now);
                        t.driver_end = Some(now+r.driver);
                        t.usable = Some(now+r.driver+r.publish);
                    }
                }
            } else if !driver_busy {
                let next = requests.iter().zip(&timings).enumerate()
                    .filter(|(_,(_,t))| t.admitted.is_some() && t.driver_start.is_none())
                    .min_by_key(|(i,(r,t))| {
                        let priority = matches!(policy, Policy::MandatoryPriority) && r.optional;
                        (priority, t.admitted.unwrap(), *i)
                    }).map(|(i,_)| i);
                if let Some(i) = next {
                    let r = requests[i];
                    timings[i].driver_start = Some(now);
                    timings[i].driver_end = Some(now+r.driver);
                    timings[i].usable = Some(now+r.driver+r.publish);
                }
            }
            if timings.iter().all(|t| t.usable.is_some_and(|u| u <= now)) {
                return timings;
            }
        }
        panic!("synthetic requests did not complete");
    }

    fn max_mandatory_latency(requests: &[Request], timings: &[Timing]) -> u64 {
        requests.iter().zip(timings).filter(|(r,_)| !r.optional)
            .map(|(r,t)| t.usable.unwrap()-r.arrival).max().unwrap()
    }

    fn admitted_overlap(requests: &[Request], timings: &[Timing]) -> u64 {
        let mut overlap = 0;
        for (_,t) in requests.iter().zip(timings).filter(|(r,_)| r.optional) {
            for (_, m) in requests.iter().zip(timings).filter(|(r,_)| !r.optional) {
                let start = t.admitted.unwrap().max(m.admitted.unwrap());
                let end = t.usable.unwrap().min(m.usable.unwrap());
                overlap += end.saturating_sub(start);
            }
        }
        overlap // pairwise overlap, not union of time or causal delay
    }

    #[test]
    fn v33_growth_policy_lab_overlap_is_not_causality() {
        // Frame3883-inspired service lengths, synthetic arrivals/publication.
        // The second optional represents an independent optional source in
        // this model; real V32 serializes optional Upload creation already.
        let requests = [
            Request { arrival: 0, driver: 100, publish: 3, optional: true },
            Request { arrival: 10, driver: 54, publish: 2, optional: false },
            Request { arrival: 15, driver: 94, publish: 3, optional: true },
            Request { arrival: 64, driver: 78, publish: 2, optional: false },
        ];
        let mut serial_max = Vec::new();
        for policy in [Policy::Independent, Policy::MandatoryPriority,
            Policy::OptionalDeferral, Policy::BoundedOptional] {
            for serial_driver in [false, true] {
                let times = simulate(&requests, policy, serial_driver);
                let max = max_mandatory_latency(&requests, &times);
                let overlap = admitted_overlap(&requests, &times);
                let latency: Vec<_> = requests.iter().zip(&times)
                    .map(|(r,t)| t.usable.unwrap()-r.arrival).collect();
                println!("policy={policy:?} serial_driver={serial_driver} max_mandatory_ms={max} pairwise_admission_overlap_ms={overlap} request_to_usable_ms={latency:?}");
                if serial_driver {
                    serial_max.push(max);
                } else {
                    // Same mandatory duration even with overlapping calls.
                    assert_eq!(max, 80);
                    if policy == Policy::Independent {
                        assert!(overlap > 0);
                    }
                }
                assert!(times.iter().all(|t| t.usable.is_some()));
            }
        }
        // Priority at the synthetic driver queue cannot preempt work that
        // has already started. Admission deferral also cannot preempt it.
        assert!(serial_max[0] > serial_max[1]);
        assert!(serial_max[0] > serial_max[2]);
        assert_eq!(serial_max[2], serial_max[3]);
        assert!(serial_max[2] > 80);
    }
}
