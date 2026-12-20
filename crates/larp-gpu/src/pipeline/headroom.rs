//! One Windows memory sample shared by everything that admits pipeline work.
//!
//! Admission is asked far more often than free memory changes, so a sample
//! serves every caller for a short while. Whoever frees a lot of memory at
//! once (`crate::drivercache`) calls [`invalidate`]: the generation tells a
//! paused consumer to look again now, not at its next interval.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How old a sample admission may use.
pub(crate) const MAX_AGE: Duration = Duration::from_millis(100);

/// Available commit, available physical RAM (bytes) and the generation the
/// sample belongs to.
pub(crate) type Sample = (u64, u64, u64);

struct Sampler {
    generation: AtomicU64,
    last: Mutex<Option<(Instant, Sample)>>,
}

impl Sampler {
    const fn new() -> Self {
        Self { generation: AtomicU64::new(0), last: Mutex::new(None) }
    }

    fn sample(
        &self,
        max_age: Duration,
        now: Instant,
        query: impl FnOnce() -> Option<(u64, u64)>,
    ) -> Option<Sample> {
        let mut last = self.last.lock().unwrap_or_else(|e| e.into_inner());
        // Read before the query. A sample that raced with an invalidation
        // keeps the old generation, so it is neither reused nor mistaken for
        // one taken after the memory was freed.
        let generation = self.generation.load(Ordering::Acquire);
        if let Some((at, sample)) = *last
            && sample.2 == generation
            && now.saturating_duration_since(at) < max_age
        {
            return Some(sample);
        }
        let sample = query().map(|(commit, phys)| (commit, phys, generation));
        *last = sample.map(|sample| (now, sample));
        sample
    }

    /// The new generation alone disowns the kept sample. This takes no lock,
    /// so it never waits for a query in progress.
    fn invalidate(&self) {
        self.generation.fetch_add(1, Ordering::Release);
    }
}

static SAMPLER: Sampler = Sampler::new();

/// Commit and physical headroom, at most `max_age` old and never from before
/// the last [`invalidate`]. `None` if Windows does not say.
pub(crate) fn sample(max_age: Duration) -> Option<Sample> {
    SAMPLER.sample(max_age, Instant::now(), super::make::avail_memory_headroom)
}

pub(crate) fn generation() -> u64 {
    SAMPLER.generation.load(Ordering::Acquire)
}

/// A lot of memory was just freed: the next [`sample`] asks Windows again.
pub(crate) fn invalidate() {
    SAMPLER.invalidate();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_query_serves_every_caller_until_it_is_too_old() {
        let sampler = Sampler::new();
        let start = Instant::now();
        assert_eq!(sampler.sample(MAX_AGE, start, || Some((7, 5))), Some((7, 5, 0)));
        let within = start + MAX_AGE - Duration::from_millis(1);
        assert_eq!(sampler.sample(MAX_AGE, within, || panic!("still fresh")), Some((7, 5, 0)));
        assert_eq!(sampler.sample(MAX_AGE, start + MAX_AGE, || Some((6, 4))), Some((6, 4, 0)));
        assert_eq!(sampler.sample(Duration::ZERO, start + MAX_AGE, || Some((3, 2))), Some((3, 2, 0)));
    }

    #[test]
    fn invalidation_drops_the_sample_and_starts_a_generation() {
        let sampler = Sampler::new();
        let now = Instant::now();
        assert_eq!(sampler.sample(MAX_AGE, now, || Some((9, 1))), Some((9, 1, 0)));
        sampler.invalidate();
        assert_eq!(sampler.sample(MAX_AGE, now, || Some((9, 8))), Some((9, 8, 1)));
        assert_eq!(sampler.sample(MAX_AGE, now, || panic!("fresh again")), Some((9, 8, 1)));
    }

    #[test]
    fn a_sample_that_raced_with_a_trim_is_not_reused_as_the_trimmed_one() {
        let sampler = Sampler::new();
        let now = Instant::now();
        let raced = sampler.sample(MAX_AGE, now, || {
            sampler.invalidate();
            Some((9, 1))
        });
        assert_eq!(raced, Some((9, 1, 0)));
        assert_eq!(sampler.sample(MAX_AGE, now, || Some((9, 8))), Some((9, 8, 1)));
    }

    #[test]
    fn an_unknown_headroom_is_asked_for_again() {
        let sampler = Sampler::new();
        let now = Instant::now();
        assert_eq!(sampler.sample(MAX_AGE, now, || None), None);
        assert_eq!(sampler.sample(MAX_AGE, now, || Some((2, 1))), Some((2, 1, 0)));
    }
}
