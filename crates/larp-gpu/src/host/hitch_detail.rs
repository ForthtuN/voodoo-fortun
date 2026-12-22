//! Optional breakdown of long frames. Like HITCH_US, sample all submissions
//! between presents. Different workers can contribute to the same interval.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(super) struct Totals {
    phases: [AtomicU64; 5],
    synchronous_us: AtomicU64,
    relay_us: [AtomicU64; 11],
}

pub(super) struct Sample {
    pub phases: [f64; 5],
    pub synchronous_ms: f64,
    pub relay_ms: f64,
    pub largest_reason: &'static str,
    pub largest_ms: f64,
}

pub(super) fn enabled() -> Option<&'static Totals> {
    static DETAIL: OnceLock<Option<Totals>> = OnceLock::new();
    DETAIL.get_or_init(|| {
        (super::hitch_threshold_us() != 0
            && std::env::var("LARP_LOG_HITCH_DETAIL").as_deref() == Ok("1"))
            .then(Totals::default)
    }).as_ref()
}

impl Totals {
    pub(super) fn locked(&self, elapsed: Duration) {
        self.add(0, elapsed);
    }

    // Both checkpoints carry the cumulative time spent settling earlier
    // flights. Only asynchronous submissions subtract it from prep_ms.
    pub(super) fn preparation(
        &self,
        start: Instant,
        (setup, first): (Instant, Duration),
        (refresh, total): (Instant, Duration),
        ready: Instant,
        late: bool,
    ) {
        let (first, total) = if late { (first, total) } else { (Duration::ZERO, Duration::ZERO) };
        self.add(1, (setup - start).saturating_sub(first));
        self.add(2, (refresh - setup).saturating_sub(total.saturating_sub(first)));
        self.add(3, ready - refresh);
    }

    // Time on the CPU from preparation through the asynchronous queue call.
    pub(super) fn sent(&self, elapsed: Duration) {
        self.add(4, elapsed);
    }

    fn add(&self, slot: usize, elapsed: Duration) {
        self.phases[slot].fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
    }

    // gpu_wait_ms includes both the synchronous submission path and CPU
    // waits for outstanding flights. Reuse those timers, not GPU timestamps.
    pub(super) fn synchronous(&self, us: u64) {
        self.synchronous_us.fetch_add(us, Ordering::Relaxed);
    }

    pub(super) fn relay(&self, why: usize, us: u64) {
        self.relay_us.get(why).unwrap_or(&self.relay_us[0]).fetch_add(us, Ordering::Relaxed);
    }

    pub(super) fn take(&self) -> Sample {
        let waits = self.relay_us.each_ref().map(|v| v.swap(0, Ordering::Relaxed));
        let (why, &largest) = waits.iter().enumerate().max_by_key(|(_, us)| **us).unwrap();
        let reason = match why {
            _ if largest == 0 => "none",
            super::WHY_SYNC => "sync",
            super::WHY_VALUE => "memory_value",
            super::WHY_STALE => "stale",
            super::WHY_READ => "read",
            super::WHY_RUN => "step",
            super::WHY_MOST => "list_limit",
            super::WHY_FENCE => "fence",
            _ => "other",
        };
        Sample {
            phases: self.phases.each_ref().map(|v| v.swap(0, Ordering::Relaxed) as f64 / 1e6),
            synchronous_ms: self.synchronous_us.swap(0, Ordering::Relaxed) as f64 / 1e3,
            relay_ms: waits.iter().map(|&v| v as f64).sum::<f64>() / 1e3,
            largest_reason: reason,
            largest_ms: largest as f64 / 1e3,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_wait_sources_per_interval_and_rank_accumulated_reasons() {
        let totals = Totals::default();
        totals.synchronous(1_250);
        totals.relay(super::super::WHY_READ, 700);
        totals.relay(super::super::WHY_MOST, 1_000);
        totals.relay(super::super::WHY_READ, 800);
        let sample = totals.take();
        assert_eq!((sample.synchronous_ms, sample.relay_ms), (1.25, 2.5));
        assert_eq!((sample.largest_reason, sample.largest_ms), ("read", 1.5));
        let empty = totals.take();
        assert_eq!((empty.synchronous_ms, empty.relay_ms, empty.largest_reason), (0., 0., "none"));
        totals.relay(usize::MAX, 1_000);
        assert_eq!(totals.take().largest_reason, "other");
    }

    #[test]
    fn separate_lock_and_queue_and_exclude_each_async_wait_once() {
        let sample = Totals::default();
        let start = Instant::now();
        let ms = Duration::from_millis;
        let setup = (start + ms(10), ms(3));
        let refresh = (start + ms(30), ms(8));
        let ready = start + ms(34);
        sample.locked(ms(5));
        sample.preparation(start, setup, refresh, ready, true);
        sample.sent(ms(6));
        assert_eq!(sample.take().phases, [5., 7., 15., 4., 6.]);
        assert_eq!(sample.take().phases, [0.; 5]);
        sample.preparation(start, setup, refresh, ready, false);
        sample.preparation(start, setup, refresh, ready, true);
        assert_eq!(sample.take().phases, [0., 17., 35., 8., 0.]);
    }
}
