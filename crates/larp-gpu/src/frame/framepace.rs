//! Adaptive blocking-flip controller adapted from @MiB119's VODKA PR #2566
//! (a310a04f, GPL-3.0-or-later). Enabled unless `LARP_FRAME_PACING` opts out.
//!
//! Until the median gap between releases outgrows the title's interval, leave
//! the clock alone. Then start at the observed mean plus 3% and estimate spare
//! capacity from when frames arrive relative to the last release. Repeated
//! late arrivals raise the interval, sustained slack shortens it, and a switch
//! to much quicker frames (e.g. a menu) ends the hold.
//!
//! The frame clock owns one controller per effective cap. A late frame gives
//! no catch-up credit. Small sleep overshoots stay on the intended schedule
//! so timer error doesn't accumulate.

use std::collections::VecDeque;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Only the current flip controller may publish. An old wait can outlive a cap change.
pub(super) static ADAPTIVE_HOLDING: AtomicBool = AtomicBool::new(false);

pub(super) fn parse(value: Option<&str>) -> bool {
    match value.map(str::trim) {
        None | Some("") => true,
        Some(v) => !(v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("no")),
    }
}

/// The variable decides until the settings are loaded ([`set`]), and on
/// paths that never load them.
static ENABLED: LazyLock<AtomicBool> =
    LazyLock::new(|| AtomicBool::new(parse(std::env::var("LARP_FRAME_PACING").ok().as_deref())));

pub(super) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Read by the next flip. One already waiting keeps its own deadline and
/// controller, so a change never has to wait for it.
pub(super) fn set(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
    tracing::info!(on, "frame pacer: adaptive blocking flip");
}

// Seed with 3% slack. Subsequent increases use 2% steps.
const SPREAD_PERCENT: u32 = 3;
const MARGIN_MILLI: u32 = 20;

// Retain the last 90 arrival times. Reconsider engagement every 15
// unheld frames once we have 30 intervals between actual releases.
const NATURAL: usize = 90;
const GAPS: usize = 30;
const LOOK: u32 = 15;

// Three late frames in twenty warrant a rise. At ten or more, estimate
// throughput from the last ten releases and give it 1% slack.
const RECENT: usize = 20;
const LATES: usize = 3;
const FALL_LATES: usize = 2;
const STARVED: usize = 10;
const STARVED_GAPS: usize = 10;
const OVER_MILLI: u32 = 10;

// Ignore an isolated arrival more than half an interval late.
const SPIKE_MILLI: u32 = 500;
const SPIKE_APART: u32 = 45;

// The sixth shortest arrival time in 24 estimates submit work when a
// frame is ready. The count of slower arrivals controls the rate of fall.
const WINDOW: usize = 24;
const USUAL: usize = 5;
const FAR: usize = 2;
const NEAR: usize = 5;

// Per-frame decreases in parts per million. Speed up the two slower
// rates every 15 frames without a late arrival, up to FAR_PARTS.
const FAST: u32 = 10_000;
const FAR_PARTS: u32 = 4_000;
const NEAR_PARTS: u32 = 1_200;
const SLOW: u32 = 500;
const QUICKEN: u32 = 15;

// Six slow arrivals in a row expose the producer's cadence. Raise the
// target by at most 3% if production takes 15% longer than the target
// (10% when other frames have already missed their deadlines).
const RUN: u32 = 6;
const BEHIND_MILLI: u32 = 150;
const BEHIND_LATE_MILLI: u32 = 100;
const BEHIND_MOST_MILLI: u32 = 30;

// Treat nearby rises as one burst. Reaching the same limit repeatedly
// postpones fast decreases. A 25% drop in submit work ends that delay.
const BURST: u32 = 45;
const REST: u32 = 45;
const REST_MOST: u32 = 90;
const LIGHTER_MILLI: u32 = 250;

// Detect a switch to a menu by comparing twelve consecutive arrivals
// with the lower tenth of earlier arrival times.
const QUICK_FRAMES: usize = 12;
const READY_IN: usize = 10;

const MOST_US: u32 = 50_000;
const HITCH_US: u64 = 250_000;
const LATE_US: u64 = 1_000;

/// Copy the bounded window onto the stack so selection leaves its time
/// order intact. The largest window is NATURAL (90 samples).
fn ranked(samples: &[u32], index: usize) -> u32 {
    let mut scratch = [0; NATURAL];
    let window = &mut scratch[..samples.len()];
    window.copy_from_slice(samples);
    *window.select_nth_unstable(index).1
}

/// Leave the title in control until the median gap exceeds its interval
/// by 6%. Bound the mean by 120% of the median to limit the influence of
/// a few slow frames on the initial target.
fn engage(gaps: &[u32], title_us: u32) -> Option<u32> {
    if gaps.is_empty() {
        return None;
    }
    let median = f64::from(ranked(gaps, gaps.len() / 2));
    if median <= f64::from(title_us) * 1.06 {
        return None;
    }
    let mean = gaps.iter().map(|&us| f64::from(us)).sum::<f64>() / gaps.len() as f64;
    Some(((mean.min(median * 1.2) * (1.0 + f64::from(SPREAD_PERCENT) / 100.0)) as u32).min(MOST_US))
}

/// Use the larger of one step and the measured producer interval with slack.
fn rise(now: u32, starved: Option<u32>) -> u32 {
    let stepped = f64::from(now) * (1.0 + f64::from(MARGIN_MILLI) / 1000.0);
    let kept = starved.map_or(0.0, |us| {
        f64::from(us) * (1.0 + f64::from(OVER_MILLI) / 1000.0)
    });
    (stepped.max(kept) as u32).min(MOST_US)
}

/// Median spacing of consecutive slow arrivals estimates producer throughput.
fn chain_keeps(came: &[u32]) -> Option<u32> {
    Some(ranked(came, came.len().checked_sub(1)? / 2))
}

/// Decrease the interval by `parts` per million.
fn fall(now: u32, parts: u32) -> u32 {
    (f64::from(now) * (1.0 - f64::from(parts) / 1e6)) as u32
}

/// Increase the rate of fall after a stretch of on-time frames.
fn even_quickened(parts: u32, quiet: u32) -> u32 {
    parts.saturating_mul(1 + quiet / QUICKEN).min(FAR_PARTS)
}

/// Estimate the submit thread's own work on a frame already waiting for it.
fn usual_time(natural: &[u32]) -> Option<u32> {
    Some(ranked(
        &natural[natural.len().checked_sub(WINDOW)?..],
        USUAL,
    ))
}

/// Follow decreases immediately. Limit increases to 0.3% per frame so a
/// temporary lack of ready frames cannot distort the baseline too quickly.
fn usual_next(was: u32, usual: u32) -> u32 {
    if was == 0 {
        usual
    } else {
        usual.min(was + (was * 3 / 1000).max(1))
    }
}

/// Count arrivals exceeding the baseline by at least 25% and 3 ms.
/// Also report whether the latest arrival crossed that threshold.
fn after_usual(natural: &[u32], usual: u32) -> (usize, bool) {
    let after = usual + (usual / 4).max(3_000);
    let window = &natural[natural.len().saturating_sub(WINDOW)..];
    (
        window.iter().filter(|&&us| us > after).count(),
        window.last().is_some_and(|&us| us > after),
    )
}

/// Release when all twelve recent frames took less than half the time
/// of even the quicker frames in the previous scene.
fn let_go(natural: &[u32]) -> bool {
    if natural.len() < QUICK_FRAMES * 3 {
        return false;
    }
    let (before, last) = natural.split_at(natural.len() - QUICK_FRAMES);
    let slowest = last.iter().copied().max().unwrap_or(0);
    f64::from(slowest) < f64::from(ranked(before, before.len() / READY_IN)) * 0.5
}

/// Hand control back to the title within 2% of its interval.
fn holds(interval_us: u32, title_us: u32) -> bool {
    f64::from(interval_us) > f64::from(title_us) * 1.02
}

/// Return the remaining wait and lateness in microseconds.
fn due(since_us: u64, interval_us: u32) -> (u64, u64) {
    let interval = u64::from(interval_us);
    (
        interval.saturating_sub(since_us),
        since_us.saturating_sub(interval),
    )
}

pub(super) struct Pacer {
    /// Current adaptive interval in microseconds, or zero while learning.
    interval_us: u32,
    /// Scheduled release for small overshoots, actual release otherwise.
    anchor: Option<Instant>,
    target: Option<Instant>,
    /// Actual releases and gaps between them, in microseconds.
    went: Option<Instant>,
    gaps: VecDeque<u32>,
    /// Microseconds from the previous release anchor to each arrival.
    natural: VecDeque<u32>,
    /// Arrivals and gaps between them, in microseconds.
    came: Option<Instant>,
    between: VecDeque<u32>,
    /// Consecutive arrivals slower than the usual submit work.
    run: u32,
    recent: VecDeque<bool>,
    since_look: u32,
    /// Late arrivals since the last rise or clean window.
    lates: u32,
    since_rise: u32,
    quiet: u32,
    since_spike: u32,
    /// Estimated lower bound at the last rise, used to detect repeat visits.
    known_us: u32,
    /// Baseline submit work now and at the last rise.
    usual_us: u32,
    edge_usual_us: u32,
    /// Minimum frames after a rise before fast decreases resume.
    wait: u32,
    // Summarize the controller's choices separately from measured frame waits.
    logged: Option<Instant>,
    frames: u32,
    held_frames: u32,
    late_frames: u32,
}

impl Default for Pacer {
    fn default() -> Self {
        Self {
            interval_us: 0,
            anchor: None,
            target: None,
            went: None,
            gaps: VecDeque::with_capacity(GAPS),
            natural: VecDeque::with_capacity(NATURAL),
            came: None,
            between: VecDeque::with_capacity(RUN as usize),
            run: 0,
            recent: VecDeque::with_capacity(RECENT),
            since_look: 0,
            lates: 0,
            since_rise: u32::MAX,
            quiet: 0,
            since_spike: u32::MAX,
            known_us: 0,
            usual_us: 0,
            edge_usual_us: 0,
            wait: REST,
            logged: None,
            frames: 0,
            held_frames: 0,
            late_frames: 0,
        }
    }
}

impl Pacer {
    pub(super) fn holding(&self) -> bool {
        self.interval_us != 0
    }

    /// Resume learning from unheld releases.
    fn stop(&mut self) {
        self.interval_us = 0;
        self.gaps.clear();
        self.recent.clear();
        self.run = 0;
        self.since_look = 0;
    }

    fn reset_adaptation(&mut self) {
        self.lates = 0;
        self.quiet = 0;
        self.since_rise = u32::MAX;
        self.known_us = 0;
        self.usual_us = 0;
        self.edge_usual_us = 0;
        self.wait = REST;
    }

    /// Periodically check whether the title still keeps its own cap.
    fn unheld(&mut self, title_us: u32) {
        self.since_look = self.since_look.saturating_add(1);
        if self.since_look < LOOK || self.gaps.len() < GAPS {
            return;
        }
        self.since_look = 0;
        if let Some(interval) = engage(self.gaps.make_contiguous(), title_us)
            && holds(interval, title_us)
        {
            self.interval_us = interval;
            // Estimate submit work afresh once the producer has some slack.
            self.natural.clear();
            self.recent.clear();
            self.reset_adaptation();
            tracing::debug!(
                interval_us = interval,
                "frame pacer: the title's frames are held"
            );
        }
    }

    /// Update the target using this arrival. Return false when holding stops.
    fn held(&mut self, late_us: u64, title_us: u32) -> bool {
        if let_go(self.natural.make_contiguous()) {
            let keep = self.natural.len() - QUICK_FRAMES;
            self.natural.drain(..keep);
            tracing::debug!(
                was_us = self.interval_us,
                "frame pacer: the frames are much quicker, let go at once"
            );
            self.stop();
            return false;
        }
        self.since_spike = self.since_spike.saturating_add(1);
        let spike = late_us * 1_000 > u64::from(self.interval_us) * u64::from(SPIKE_MILLI);
        let alone = spike && self.since_spike > SPIKE_APART;
        if spike {
            self.since_spike = 0;
        }
        let late = late_us > LATE_US && !alone;
        self.quiet = if late {
            0
        } else {
            self.quiet.saturating_add(1)
        };
        if self.recent.len() == RECENT {
            self.recent.pop_front();
        }
        self.recent.push_back(late);
        self.since_rise = self.since_rise.saturating_add(1);
        let lates = self.recent.iter().filter(|&&l| l).count();
        let natural = self.natural.make_contiguous();
        let usual = usual_time(natural).map(|usual| usual_next(self.usual_us, usual));
        self.usual_us = usual.unwrap_or(0);
        let (afters, after) = usual.map_or((0, false), |usual| after_usual(natural, usual));
        self.run = if after { self.run.saturating_add(1) } else { 0 };
        // Estimate production time from consecutive slow arrivals. Skip
        // the first gap because the preceding frame was ready early.
        let keeps = (self.run >= RUN && self.between.len() == RUN as usize)
            .then(|| chain_keeps(&self.between.make_contiguous()[1..]))
            .flatten();
        let behind = if lates > 0 {
            BEHIND_LATE_MILLI
        } else {
            BEHIND_MILLI
        };
        if let Some(keeps) = keeps.filter(|&us| {
            f64::from(us) > f64::from(self.interval_us) * (1.0 + f64::from(behind) / 1000.0)
        }) {
            // Limit speculative rises until missed deadlines confirm the slowdown.
            let most = (f64::from(self.interval_us) * (1.0 + f64::from(BEHIND_MOST_MILLI) / 1000.0))
                as u32;
            self.rose(rise(keeps, None).min(most));
            return true;
        }
        if late {
            self.lates += 1;
            // Require three misses both in the recent window and since the last rise.
            if lates < LATES || self.lates < LATES as u32 {
                return true;
            }
            // The fourth shortest gap of ten discounts hitches.
            let starved = (lates >= STARVED && self.gaps.len() >= STARVED_GAPS).then(|| {
                let first = self.gaps.len() - STARVED_GAPS;
                ranked(&self.gaps.make_contiguous()[first..], 3)
            });
            self.rose(rise(self.interval_us, starved));
            return true;
        }
        if lates > FALL_LATES {
            return true;
        }
        if lates == 0 {
            self.lates = 0;
        }
        let Some(usual) = usual else { return true };
        if f64::from(usual)
            < f64::from(self.edge_usual_us) * (1.0 - f64::from(LIGHTER_MILLI) / 1000.0)
        {
            // A lighter scene invalidates the old lower bound.
            self.known_us = 0;
            self.edge_usual_us = 0;
            self.wait = REST;
            self.since_rise = u32::MAX;
        }
        // Few slow arrivals indicate spare capacity. After a recent rise,
        // ease back down to avoid oscillating around the same limit.
        let parts = if afters <= FAR && self.since_rise >= self.wait {
            FAST
        } else if afters <= FAR {
            FAR_PARTS
        } else if afters <= NEAR {
            even_quickened(NEAR_PARTS, self.quiet)
        } else {
            even_quickened(SLOW, self.quiet)
        };
        self.interval_us = fall(self.interval_us, parts);
        if !holds(self.interval_us, title_us) {
            self.stop();
            return false;
        }
        true
    }

    /// Remember the lower bound implied by the new target.
    fn rose(&mut self, to: u32) {
        let to = to.max(self.interval_us);
        let least = (f64::from(to) / (1.0 + f64::from(MARGIN_MILLI) / 1000.0)) as u32;
        // A return to the same lower bound delays the next fast decrease.
        // Group consecutive rises so only distinct visits double the delay.
        if self.since_rise > BURST {
            let near = self.known_us != 0
                && (0.8..1.05).contains(&(f64::from(least) / f64::from(self.known_us)));
            self.wait = if near {
                (self.wait * 2).min(REST_MOST)
            } else {
                REST
            };
        }
        tracing::debug!(
            interval_us = to,
            was_us = self.interval_us,
            least_us = least,
            "frame pacer: the chain fell behind, the interval rose"
        );
        self.interval_us = to;
        self.edge_usual_us = self.usual_us;
        self.known_us = least;
        self.lates = 0;
        self.run = 0;
        self.since_rise = 0;
    }

    fn report(&mut self, now: Instant, title_us: u32) {
        let logged = self.logged.get_or_insert(now);
        if now.saturating_duration_since(*logged) >= Duration::from_secs(5) {
            tracing::info!(
                title_us,
                interval_us = self.interval_us,
                frames = self.frames,
                held = self.held_frames,
                late = self.late_frames,
                "frame pacer: blocking flips"
            );
            *logged = now;
            self.frames = 0;
            self.held_frames = 0;
            self.late_frames = 0;
        }
        self.frames += 1;
    }

    /// Sample one successful blocking flip. Return the requested time to
    /// hold it from arrival, before the clock applies the caller's limit.
    pub(super) fn arrived(&mut self, now: Instant, title_us: u32) -> Option<Duration> {
        self.report(now, title_us);
        self.target = None;
        let anchor = self.anchor?;
        let since = now.saturating_duration_since(anchor).as_micros() as u64;
        if since > HITCH_US {
            // A loading gap ends the scene even while learning. Forget both
            // clocks so release anchors the next full window of fresh gaps.
            self.stop();
            self.anchor = None;
            self.went = None;
            self.came = None;
            self.natural.clear();
            self.between.clear();
            self.since_spike = u32::MAX;
            self.reset_adaptation();
            return None;
        }
        let between = self
            .came
            .replace(now)
            .map(|came| now.saturating_duration_since(came).as_micros() as u64);
        if self.natural.len() == NATURAL {
            self.natural.pop_front();
        }
        self.natural.push_back(since as u32);
        if self.between.len() == RUN as usize {
            self.between.pop_front();
        }
        self.between
            .push_back(between.unwrap_or(since).min(HITCH_US) as u32);
        if !holds(self.interval_us, title_us) {
            self.unheld(title_us);
            // A new target first applies to the next frame.
            return None;
        }
        if !self.held(due(since, self.interval_us).1, title_us) {
            return None;
        }
        let interval = self.interval_us;
        if !holds(interval, title_us) {
            return None;
        }
        let (hold, late) = due(since, interval);
        if hold > 0 {
            self.held_frames += 1;
            let target = anchor.checked_add(Duration::from_micros(u64::from(interval)))?;
            self.target = Some(target);
            return Some(target.saturating_duration_since(now));
        } else if late > LATE_US {
            self.late_frames += 1;
        }
        Some(Duration::ZERO)
    }

    /// Anchor to the actual release after a hitch or a truncated wait.
    pub(super) fn released(&mut self, now: Instant) {
        if let Some(went) = self.went.replace(now) {
            let gap = now.saturating_duration_since(went).as_micros() as u64;
            if gap <= HITCH_US {
                if self.gaps.len() == GAPS {
                    self.gaps.pop_front();
                }
                self.gaps.push_back(gap as u32);
            }
        }
        self.anchor = Some(match self.target.take() {
            Some(target) if now >= target && now - target < Duration::from_millis(2) => target,
            _ => now,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pacing_defaults_on_unless_explicitly_disabled() {
        for text in ["on", " ON ", "1", "true", "TrUe", "", "invalid"] {
            assert!(parse(Some(text)), "{text}");
        }
        assert!(parse(None));
        for text in ["off", "Off", "0", "false", "no"] {
            assert!(!parse(Some(text)), "{text}");
        }
    }

    fn cross_loading_gap(active: bool) {
        let mut pacer = Pacer::default();
        let mut now = Instant::now();
        let us = Duration::from_micros;
        pacer.released(now);
        // Stop just before engagement, or keep going into an active 50 ms cap.
        for _ in 0..GAPS + if active { 6 } else { 0 } {
            now += us(60_000);
            pacer.arrived(now, 16_667);
            pacer.released(now);
        }
        assert_eq!(pacer.gaps.len(), GAPS);
        assert_eq!(pacer.interval_us, if active { MOST_US } else { 0 });
        assert_eq!(pacer.holding(), active);
        now += us(HITCH_US + 1);
        assert_eq!(pacer.arrived(now, 16_667), None);
        assert_eq!((pacer.interval_us, pacer.since_look, pacer.run), (0, 0, 0));
        assert!(!pacer.holding());
        assert!(pacer.natural.is_empty() && pacer.between.is_empty() && pacer.recent.is_empty());
        assert_eq!((pacer.lates, pacer.known_us, pacer.usual_us), (0, 0, 0));
        now += us(500);
        pacer.released(now);
        assert_eq!(pacer.anchor, Some(now));
        assert!(pacer.gaps.is_empty());

        for _ in 0..GAPS {
            now += us(20_000);
            assert_eq!(pacer.arrived(now, 16_667), None);
            assert_eq!(pacer.interval_us, 0);
            pacer.released(now);
        }
        now += us(20_000);
        assert_eq!(pacer.arrived(now, 16_667), None);
        assert_eq!(pacer.interval_us, 20_600);
        pacer.released(now);
        assert_eq!(pacer.arrived(now + us(20_000), 16_667), Some(us(600)));
    }

    #[test]
    fn loading_gap_releases_active_hold_and_relearns() {
        cross_loading_gap(true);
    }

    #[test]
    fn loading_gap_cannot_engage_from_stale_learning_samples() {
        cross_loading_gap(false);
    }

    #[test]
    fn small_overshoots_keep_phase_but_truncation_and_long_delays_reanchor() {
        let start = Instant::now();
        let us = Duration::from_micros;
        for (actual, anchor) in [(17_000, 17_000), (24_100, 24_000), (26_000, 26_000)] {
            let mut pacer = Pacer {
                interval_us: 24_000,
                anchor: Some(start),
                ..Pacer::default()
            };
            let now = start + us(2_000) + Duration::from_nanos(500);
            assert_eq!(
                now + pacer.arrived(now, 16_667).unwrap(),
                start + us(24_000)
            );
            pacer.released(start + us(actual));
            assert_eq!(pacer.anchor, Some(start + us(anchor)));
            assert_eq!(pacer.went, Some(start + us(actual)));
            assert_eq!(
                pacer.arrived(start + us(anchor + 18_000), 16_667),
                Some(us(6_000))
            );
        }
    }

    #[test]
    fn holding_starts_only_where_the_titles_own_wait_does_not_pace() {
        // An unpaced chain at the title's 16.7 ms: late frames and the queued ones behind them, mean 31 ms.
        // Held at the mean and 3 %, not at the 45 ms of its slow end.
        let swing: Vec<u32> = (0..30).map(|i| [45_000, 17_000, 31_000][i % 3]).collect();
        assert_eq!(engage(&swing, 16_667), Some(31_930));
        // A menu at 60 and a cutscene at 30: the title's own wait paces them.
        assert_eq!(engage(&[16_700; 30], 16_667), None);
        assert_eq!(engage(&[33_400; 30], 33_333), None);
        // A loading screen: frames on the title's interval and a few slow ones.
        let mut load = vec![16_700; 24];
        load.extend([200_000; 6]);
        assert_eq!(engage(&load, 16_667), None);
        // Mostly slow frames with a few very slow ones: no more than a fifth over the median.
        let mut uneven = vec![30_000; 24];
        uneven.extend([200_000; 6]);
        assert_eq!(engage(&uneven, 16_667), Some(37_080));
        // Never slower than 20 frames a second; nothing from no frames.
        assert_eq!(engage(&[90_000; 30], 16_667), Some(50_000));
        assert_eq!(engage(&[], 16_667), None);
    }

    #[test]
    fn the_interval_rises_a_step_or_to_what_the_chain_keeps_and_falls_every_frame() {
        // Late frames: the margin over the interval.
        assert_eq!(rise(32_000, None), 32_640);
        // Half the frames late (the scene got heavier): a little over what the chain keeps, if that is more.
        assert_eq!(rise(32_000, Some(40_000)), 40_400);
        assert_eq!(rise(32_000, Some(29_000)), 32_640);
        assert_eq!(rise(49_500, Some(60_000)), 50_000);
        // A frame on time: down a hundredth where the scene is far lighter, less where it is not.
        assert_eq!(fall(32_000, FAST), 31_680);
        assert_eq!(fall(32_000, NEAR_PARTS), 31_961);
        assert_eq!(fall(32_000, SLOW), 31_984);
        // The lesser rates grow while no frame is late, up to the one after a rise.
        assert_eq!(
            [0, 14, 15, 45].map(|quiet| even_quickened(SLOW, quiet)),
            [500, 500, 1_000, 2_000]
        );
        assert_eq!(
            [0, 15, 1_000].map(|quiet| even_quickened(NEAR_PARTS, quiet)),
            [1_200, 2_400, 4_000]
        );
        // 45 ms to 25 in two seconds of frames.
        assert!((0..59).fold(45_000, |us, _| fall(us, FAST)) < 25_000);
    }

    #[test]
    fn frames_after_their_usual_time_are_told_from_the_rest() {
        // Too few frames to tell.
        assert_eq!(usual_time(&[16_000; 23]), None);
        // A chain with slack: the submit thread's own time, a little uneven.
        let mut natural: Vec<u32> = (0..24)
            .map(|i| 16_000 + [0, 900, 0, 1_800][i % 4])
            .collect();
        assert_eq!(usual_time(&natural), Some(16_000));
        assert_eq!(after_usual(&natural, 16_000), (0, false));
        // One frame the chain had not ready (it came when it was made), then two more: a quarter over the usual.
        natural.push(27_000);
        assert_eq!(after_usual(&natural, 16_000), (1, true));
        natural.extend([20_100, 16_500]);
        assert_eq!(
            (usual_time(&natural), after_usual(&natural, 16_000)),
            (Some(16_000), (2, false))
        );
        // Short own times: 3 ms over at least.
        assert_eq!(after_usual(&[6_000, 8_900], 6_000), (0, false));
        assert_eq!(after_usual(&[6_000, 9_100], 6_000), (1, true));
        // A chain held at just what it keeps: every frame ready late, all about as late. Their usual time is
        // theirs; the one they are told by comes down to a window's at once and goes up to it slowly.
        assert_eq!(usual_time(&[26_000; 24]), Some(26_000));
        assert_eq!(usual_next(0, 26_000), 26_000);
        assert_eq!(usual_next(16_000, 26_000), 16_048);
        assert_eq!(usual_next(16_000, 12_000), 12_000);
        assert_eq!(after_usual(&[26_000; 24], 16_048), (24, true));
        // 100 frames of it (three seconds): a third up. A scene with more for the submit thread to do is known
        // for one in that time.
        assert!((21_400..21_700).contains(&(0..100).fold(16_000, |us, _| usual_next(us, 26_000))));
    }

    #[test]
    fn no_credit_is_given_and_the_titles_own_wait_is_left_alone() {
        // On time: held for the rest of the interval. Late: not held, and late by the rest.
        assert_eq!(due(30_000, 33_000), (3_000, 0));
        assert_eq!(due(33_000, 33_000), (0, 0));
        assert_eq!(due(45_000, 33_000), (0, 12_000));
        // The frame after a late one counts from when the late one went: one that comes 21 ms later is held 12
        // ms, where a schedule with credit let it go at once.
        assert_eq!(due(21_000, 33_000).0, 12_000);
        // The title's own interval binds (a menu at 60, a cutscene at 30): nothing held.
        assert!(!holds(0, 16_667));
        assert!(!holds(16_900, 16_667));
        assert!(!holds(31_000, 33_333));
        assert!(holds(33_800, 16_667));
    }

    #[test]
    fn held_frames_are_let_go_when_they_come_much_quicker() {
        // The world's frames come to the wait after 16 ms; a menu's after 2.
        let mut natural = vec![16_000; 60];
        assert!(!let_go(&natural));
        natural.extend([2_000; 11]);
        assert!(!let_go(&natural));
        natural.push(2_500);
        assert!(let_go(&natural));
        // One of the world's among them, or too few frames to tell: held.
        natural.push(15_000);
        assert!(!let_go(&natural));
        assert!(!let_go(&[2_000; 20]));
        // The world's own swing (13 to 45 ms about a median of 25) is not that.
        let swing: Vec<u32> = (0..90)
            .map(|i| [25_000, 13_000, 45_000, 26_000, 24_000][i % 5])
            .collect();
        assert!(!let_go(&swing));
        // Near what the chain keeps most frames come as it makes them, and a lighter scene's as the submit thread
        // works: no menu. A menu's after that are.
        let mut near = vec![36_000; 66];
        near.extend([16_000; 12]);
        near.extend([13_000; 12]);
        assert!(!let_go(&near));
        near.extend([2_500; 12]);
        assert!(let_go(&near[12..]));
    }

    /// Model the title's chain of threads. The threads
    /// before the submit thread start on a frame when the submit thread takes the one before, make it in `make`
    /// and hand it on; the submit thread takes a frame when the last one went, or when it is handed on if that
    /// is later (the frame comes after its usual time then), works `own` on it and comes to the wait. So a
    /// frame made in more than the interval comes after its usual time and the next starts that much behind;
    /// one made in less wins it back; a frame is late when the chain is behind by the whole of the submit
    /// thread's slack. Times in microseconds from `start`.
    struct Chain {
        start: Instant,
        /// The frames go as without the pacing.
        unheld: bool,
        /// When the frame now made was handed on, when the submit thread took the last one, when that went.
        handed: f64,
        took: f64,
        went: f64,
        seed: u64,
        /// The times between the frames let go, the interval at each, and whether each was late.
        gaps: Vec<f64>,
        intervals: Vec<u32>,
        lates: Vec<bool>,
    }

    impl Chain {
        fn new() -> Chain {
            Chain {
                start: Instant::now(),
                unheld: false,
                handed: 0.0,
                took: 0.0,
                went: 0.0,
                seed: 0x2545_F491_4F6C_DD1D,
                gaps: Vec::new(),
                intervals: Vec::new(),
                lates: Vec::new(),
            }
        }

        /// A number from -1 to 1, the same ones every run.
        fn noise(&mut self) -> f64 {
            self.seed = self
                .seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.seed >> 33) as f64 / (1u64 << 31) as f64) * 2.0 - 1.0
        }

        /// One frame through `e`: made in `make`, the submit thread's own work `own`, the title's interval 16.67 ms.
        fn frame(&mut self, e: &mut Pacer, make: f64, own: f64) {
            let at = |us: f64| self.start + Duration::from_micros(us.round() as u64);
            self.handed = self.took + make;
            self.took = self.went.max(self.handed);
            let came = self.took + own;
            let held = if self.unheld {
                None
            } else {
                e.arrived(at(came), 16_667)
            };
            let interval = if held.is_some() { e.interval_us } else { 0 };
            let goes = match held {
                Some(held) => came + held.as_micros() as f64,
                // Not held: the title's own wait.
                None => came.max(self.went + 16_667.0),
            };
            e.released(at(goes));
            self.lates
                .push(interval != 0 && came > self.went + f64::from(interval) + LATE_US as f64);
            self.gaps.push(goes - self.went);
            self.intervals.push(interval);
            self.went = goes;
        }

        /// `frames` frames of a scene whose chain keeps `keeps` (each frame's making within `swing` of it, as a
        /// share), the submit thread's own work `own`, and every `hitch_every`th frame (0: none) `hitch` longer.
        fn scene(
            &mut self,
            e: &mut Pacer,
            frames: usize,
            keeps: f64,
            swing: f64,
            own: f64,
            hitch_every: usize,
            hitch: f64,
        ) {
            for i in 0..frames {
                let make = keeps * (1.0 + swing * self.noise())
                    + if hitch_every != 0 && i % hitch_every == hitch_every - 1 {
                        hitch
                    } else {
                        0.0
                    };
                let own = own * (1.0 + 0.1 * self.noise());
                self.frame(e, make, own);
            }
        }

        /// The mean time between the last `frames` frames let go, and the 95th percentile of its change from one
        /// frame to the next.
        fn last(&self, frames: usize) -> (f64, f64) {
            let gaps = &self.gaps[self.gaps.len() - frames..];
            let mut steps: Vec<f64> = gaps.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
            steps.sort_by(f64::total_cmp);
            (
                gaps.iter().sum::<f64>() / frames as f64,
                steps[steps.len() * 95 / 100],
            )
        }
    }

    /// The scenes of the tests below: what the chain keeps, how far a frame's making swings about it, and the
    /// submit thread's own work on a frame.
    const SCENES: [(f64, f64, f64); 4] = [
        (31_000.0, 0.05, 16_800.0),
        (31_000.0, 0.2, 16_800.0),
        (22_000.0, 0.1, 16_000.0),
        (27_000.0, 0.15, 6_000.0),
    ];

    #[test]
    fn the_pacer_finds_the_interval_a_scene_keeps_and_follows_it() {
        let mut c = Chain::new();
        let mut e = Pacer::default();
        // Holding starts within 45 frames, at 3 % over the mean.
        c.scene(&mut e, 45, 31_000.0, 0.05, 16_800.0, 0, 0.0);
        assert_eq!(c.intervals[28], 0);
        assert!(
            (31_000..=33_000).contains(&e.interval_us),
            "{}",
            e.interval_us
        );
        // It comes to what the scene keeps and stays about it: the frames go at the chain's own rate.
        c.scene(&mut e, 1_500, 31_000.0, 0.05, 16_800.0, 0, 0.0);
        assert!(
            c.intervals[600..]
                .iter()
                .all(|&us| (26_000..=31_000 * 110 / 100).contains(&us)),
            "{:?}",
            c.intervals[600..].iter().max()
        );
        assert!(
            (30_500.0..31_000.0 * 1.03).contains(&c.last(900).0),
            "{}",
            c.last(900).0
        );
        // The scene gets heavier (40 ms): up within a second of frames, and no further than a tenth over it.
        c.scene(&mut e, 30, 40_000.0, 0.05, 18_000.0, 0, 0.0);
        assert!(
            (39_000..=44_000).contains(&e.interval_us),
            "{}",
            e.interval_us
        );
        // Lighter again (25 ms, and less for the submit thread to do): down within three seconds of frames, held
        // all the way.
        c.scene(&mut e, 100, 25_000.0, 0.05, 13_000.0, 0, 0.0);
        assert!(e.interval_us < 27_000, "{}", e.interval_us);
        assert!(c.intervals[1_575..].iter().all(|&us| us != 0));
        let world = c.intervals.len();
        // A menu over the world (2 ms frames, the title's own interval binds): let go at once, and not held again.
        c.scene(&mut e, 120, 2_000.0, 0.0, 2_000.0, 0, 0.0);
        let menu = &c.intervals[world..];
        assert!(
            menu[QUICK_FRAMES + 1..].iter().all(|&us| us == 0),
            "{:?}",
            &menu[..20]
        );
    }

    /// The session that showed the fault: a scene that gets heavier, with hitches, then much lighter. The
    /// pacer before this one (two late frames in ten raised the interval 3 % or to 8 % over the mean of the
    /// last times, hitches among them; it fell 0.5 to 1.5 % every 15 frames, after 150 to 600 frames without)
    /// held this chain's heavier scene to 42.2 ms a frame where it keeps 39.6, and its lighter scene to 42.9 ms
    /// over its frames 60 to 120, 40.2 over 120 to 240 and 33.6 over 240 to 480, where the chain keeps 22; in
    /// the session itself late frames kept it there for minutes.
    #[test]
    fn a_scene_that_gets_lighter_is_followed_within_seconds() {
        for (own, by) in [(11_500.0, 90), (16_000.0, 240)] {
            let mut c = Chain::new();
            let mut e = Pacer::default();
            c.scene(&mut e, 300, 24_000.0, 0.15, 14_000.0, 0, 0.0);
            // Heavier, and a hitch of 70 ms every 45 frames: the frames go at the chain's rate (the hitches are
            // 1.6 ms of every frame's 39.6), not at one the hitches left behind.
            c.scene(&mut e, 900, 38_000.0, 0.15, 16_000.0, 45, 70_000.0);
            assert!(c.last(450).0 < 39_556.0 * 1.04, "{}", c.last(450).0);
            // Much lighter. With less for the submit thread to do as well (fewer draws), the interval is down
            // within 90 frames; with the same (the fast fall waits out the last rise), within 240.
            c.scene(&mut e, by + 240, 22_000.0, 0.15, own, 0, 0.0);
            let after = c.last(240).0;
            assert!(after < 22_000.0 * 1.05, "own {own}: {after}");
            assert!(
                *c.intervals[c.intervals.len() - 240..].iter().max().unwrap() < 26_000,
                "own {own}"
            );
        }
    }

    #[test]
    fn a_steady_scene_is_held_evenly_at_the_rate_it_keeps() {
        // Unheld, this chain's frames are 10 ms apart from one time between them to the next (95th percentile);
        // held, under 3 ms where the chain's frames swing little and under 4 where more, at no more than 5 %
        // under the rate the chain keeps, with one late frame in six at most.
        for (keeps, swing, own) in SCENES {
            let mut c = Chain::new();
            let mut e = Pacer::default();
            c.scene(&mut e, 2_400, keeps, swing, own, 0, 0.0);
            let (mean, step) = c.last(1_200);
            let lates = c.lates[1_200..].iter().filter(|&&late| late).count();
            assert!(mean < keeps * 1.05, "{keeps} {swing} {own}: mean {mean}");
            // (Late frames are the price of the rate the chain keeps: they are late by little.)
            let (even, few) = if swing <= 0.05 {
                (3_000.0, 17)
            } else {
                (4_000.0, 15)
            };
            assert!(step < even, "{keeps} {swing} {own}: step {step}");
            assert!(
                lates <= 1_200 * few / 100,
                "{keeps} {swing} {own}: {lates} late"
            );
        }
        let mut c = Chain::new();
        for _ in 0..600 {
            let (make, own) = (
                31_000.0 * (1.0 + 0.2 * c.noise()),
                16_800.0 * (1.0 + 0.1 * c.noise()),
            );
            c.handed = c.took + make;
            c.took = c.went.max(c.handed);
            let goes = (c.took + own).max(c.went + 16_667.0);
            c.gaps.push(goes - c.went);
            c.went = goes;
        }
        assert!(c.last(500).1 > 8_000.0, "{}", c.last(500).1);
    }

    #[test]
    fn one_hitch_does_not_raise_the_interval_for_long() {
        for (keeps, swing, own) in SCENES {
            let mut c = Chain::new();
            let mut e = Pacer::default();
            c.scene(&mut e, 2_400, keeps, swing, own, 0, 0.0);
            // A frame 90 ms longer in the making, and three frames 30 ms longer each: the frames go at the rate
            // they did within 150 frames.
            for hitch in [[90_000.0, 0.0, 0.0], [30_000.0; 3]] {
                let before = c.intervals[c.intervals.len() - 300..].iter().sum::<u32>() / 300;
                let rate = c.last(300).0;
                let from = c.intervals.len();
                for hitch in hitch {
                    c.frame(&mut e, keeps + hitch, own);
                }
                c.scene(&mut e, 450, keeps, swing, own, 0, 0.0);
                let most = *c.intervals[from..from + 300].iter().max().unwrap();
                let after = c.last(300).0;
                // (A fifth: what a chain whose frames swing by a fifth is taken to keep, from two of them.)
                assert!(
                    f64::from(most) < f64::from(before) * 1.2,
                    "{keeps} {swing} {own}: {before} to {most}"
                );
                assert!(
                    after < rate * 1.03,
                    "{keeps} {swing} {own}: {rate}, {after} after"
                );
            }
        }
    }

    /// A busy scene shaped by a session's lines (the frames' own time median 19 ms and 90th percentile 29): the
    /// chain makes a frame in 27 ms, give or take up to a third, drifting by some hundredths over seconds, one in
    /// twelve up to 26 ms longer. With `level`, the scene is another every 200 frames, up to that share lighter
    /// or heavier, and has a hitch of 120 ms every 500. Returns the mean time a frame was made in.
    fn busy(c: &mut Chain, e: &mut Pacer, frames: usize, level: f64) -> f64 {
        let (mut drift, mut now, mut made) = (0.0, 0.0, 0.0);
        for i in 0..frames {
            drift = drift * 0.995 + 0.012 * c.noise();
            if i % 200 == 0 {
                now = level * c.noise();
            }
            let slow = if c.noise() > 1.0 - 2.0 / 12.0 {
                13_000.0 * (1.0 + c.noise())
            } else {
                0.0
            };
            let hitch = if level != 0.0 && i % 500 == 499 {
                120_000.0
            } else {
                0.0
            };
            let make = 27_000.0 * (1.0 + now) * (1.0 + drift + 0.18 * (c.noise() + c.noise()))
                + slow
                + hitch;
            let own = 17_000.0 * (1.0 + 0.15 * c.noise()) * (1.0 + now);
            made += make;
            c.frame(e, make, own);
        }
        made / frames as f64
    }

    /// Steady: 28.6 ms a frame unheld, changing by 18.8 ms (95th percentile); held 29.8, 8.9, 12 frames in 100
    /// late. Changing: 28.7 and 19.7; held 30.1, 9.5 and 13.
    #[test]
    fn a_busy_scene_is_held_near_the_rate_it_keeps_and_far_more_evenly() {
        for level in [0.0, 0.2] {
            let [unheld, held] = [true, false].map(|unheld| {
                let mut c = Chain { unheld, ..Chain::new() };
                let mut e = Pacer::default();
                let keeps = busy(&mut c, &mut e, 24_000, level);
                let (mean, step) = c.last(23_000);
                let lates = c.lates[1_000..].iter().filter(|&&late| late).count() as f64 / 230.0;
                // How far the interval wanders within 150 frames (about 5 seconds), on average.
                let wander = c.intervals[1_000..].chunks(150).map(|w| f64::from(w.iter().max().unwrap() - w.iter().min().unwrap())).sum::<f64>() / 154.0;
                println!("level {level}, unheld {unheld}: made in {keeps:.0}, a frame {mean:.0}, step p95 {step:.0}, {lates:.1} % late, wander {wander:.0}");
                (mean, step, lates, wander)
            });
            assert!(held.0 < unheld.0 * 1.06, "{} of {}", held.0, unheld.0);
            assert!(held.1 < unheld.1 * 0.55, "{} of {}", held.1, unheld.1);
            assert!(held.2 < 14.0, "{}", held.2);
            // The interval does not go up and down by itself: a tenth where the scene is steady.
            assert!(
                held.3 < if level == 0.0 { 3_500.0 } else { 5_500.0 },
                "{}",
                held.3
            );
        }
    }

    #[test]
    fn the_interval_comes_down_within_seconds_of_a_heavy_scene() {
        for (to, own) in [
            (22_000.0, 11_500.0),
            (22_000.0, 16_000.0),
            (25_000.0, 14_000.0),
        ] {
            let mut c = Chain::new();
            let mut e = Pacer::default();
            c.scene(&mut e, 900, 38_000.0, 0.2, 17_000.0, 0, 0.0);
            c.scene(&mut e, 600, to, 0.2, own, 0, 0.0);
            let down = c.intervals[900..]
                .iter()
                .position(|&us| f64::from(us) < to * 1.08)
                .unwrap();
            assert!(down < 75, "{to} {own}: {down}");
            // It stays there, held all the way.
            assert!(c.last(300).0 < to * 1.08, "{to} {own}: {}", c.last(300).0);
            assert!(c.intervals[900..].iter().all(|&us| us != 0), "{to} {own}");
        }
    }

    #[test]
    fn one_spike_does_not_hold_the_interval_up() {
        // The spike alone: no late frame is counted, and the interval does not rise.
        let mut e = Pacer {
            interval_us: 24_000,
            since_spike: 200,
            natural: vec![13_000; 60].into(),
            ..Pacer::default()
        };
        assert!(e.held(139_000, 16_667));
        assert!(e.interval_us < 24_000 && e.quiet == 1 && e.recent.iter().all(|&late| !late));
        // Another soon after it is the scene's.
        assert!(e.held(40_000, 16_667));
        assert_eq!(
            (e.quiet, e.recent.iter().filter(|&&late| late).count()),
            (0, 1)
        );
        // In a scene, 163 ms and two slow frames after it, thirty times: two seconds after it the interval is where
        // it was.
        let mut c = Chain::new();
        let mut e = Pacer::default();
        c.scene(&mut e, 900, 24_000.0, 0.2, 13_000.0, 0, 0.0);
        let (mut before, mut after) = (0.0, 0.0);
        let mean = |us: &[u32]| us.iter().map(|&us| f64::from(us)).sum::<f64>() / us.len() as f64;
        for _ in 0..30 {
            before += mean(&c.intervals[c.intervals.len() - 40..]);
            for make in [163_000.0, 34_000.0, 34_000.0] {
                c.frame(&mut e, make, 13_000.0);
            }
            c.scene(&mut e, 80, 24_000.0, 0.2, 13_000.0, 0, 0.0);
            after += mean(&c.intervals[c.intervals.len() - 10..]);
            c.scene(&mut e, 200, 24_000.0, 0.2, 13_000.0, 0, 0.0);
        }
        assert!(after < before * 1.03, "{before} {after}");
    }
}
