//! Review extraction of FortuN Heap's actual growth-admission code.
//! The policy and memory ordering are kept intact; only runtime wiring is excluded.
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

#[cfg(test)]
#[path = "heap_growth_lookahead_lab.rs"]
mod lookahead_lab;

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

fn elapsed_us(start: Instant) -> u64 {
    start.elapsed().as_micros().min(u128::from(u64::MAX)) as u64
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
struct OptionalGrowth<'a> {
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

}
