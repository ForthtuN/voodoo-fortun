//! Shared scratch/copy placement ledger, Heap V3.4.1 / #5496.
//! The existing Vodka look lock protects the snapshot across admission.
//! Only enabled through the master flag. Pending allocations survive refresh.

use super::{Figures, Mutex};
use std::sync::OnceLock;

pub(super) fn with_look<R>(read: impl FnOnce(Option<Figures>, u64) -> R) -> R {
    let mut look = super::LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    super::refresh_look(&mut look);
    // Texture heaps and newly published/in-flight copy slabs can grow after the sample.
    let figures = look.figures.map(|mut f| {
        f.used = f.used.saturating_add(look.backing_growth());
        f
    });
    read(figures, look.heaps)
}

pub(crate) fn perf_5496_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let enabled = crate::perf_flags::heap_tuning()
            && std::env::var("LARP_PERF_5496").is_ok_and(|v| v.trim() == "1");
        tracing::info!(enabled, "scratch VRAM budget experiment (LARP_PERF_5496)");
        enabled
    })
}

pub(super) fn refresh() {
    PLACEMENTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).refresh();
}

pub(super) fn total() -> u64 {
    PLACEMENTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner).total()
}

pub(super) fn admit_copy(figures: Figures, bytes: u64, ceiling: u64) -> bool {
    PLACEMENTS.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
        .admit_committed(figures.used, bytes, ceiling)
}

/// The experimental ledger separates allocations still in progress from
/// bytes admitted since the last DXGI snapshot. Always lock LOOK before
/// PLACEMENTS if both are needed. Neither guard completion nor rollback
/// acquires LOOK, and no allocation or driver query holds PLACEMENTS.
struct PlacementState {
    committed: u64,
    pending: u64,
}

impl PlacementState {
    const fn new() -> Self {
        Self { committed: 0, pending: 0 }
    }

    fn total(&self) -> u64 {
        self.committed.saturating_add(self.pending)
    }

    fn fits(&self, used: u64, bytes: u64, ceiling: u64) -> bool {
        used.saturating_add(self.total()).saturating_add(bytes) <= ceiling
    }

    fn admit_committed(&mut self, used: u64, bytes: u64, ceiling: u64) -> bool {
        if !self.fits(used, bytes, ceiling) {
            return false;
        }
        self.committed = self.committed.saturating_add(bytes);
        true
    }

    fn refresh(&mut self) {
        self.committed = 0;
    }
}

static PLACEMENTS: Mutex<PlacementState> = Mutex::new(PlacementState::new());

/// RAII reservation against the shared placement ledger that rolls back
/// pending bytes on drop unless [`PlacedGuard::commit`] is called. Prevents failed D3D12
/// allocations from leaving a phantom reservation or subtracting bytes
/// belonging to a newer reservation after a [`look`] reset.
pub(crate) struct PlacedGuard<'a> {
    placed: &'a Mutex<PlacementState>,
    bytes: u64,
}

impl PlacedGuard<'_> {
    /// Commits the reservation so dropping the guard retains the accounted bytes.
    pub(crate) fn commit(mut self) {
        if self.bytes > 0 {
            let mut placed = self.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            placed.pending -= self.bytes;
            placed.committed = placed.committed.saturating_add(self.bytes);
        }
        self.bytes = 0;
    }
}

impl Drop for PlacedGuard<'_> {
    fn drop(&mut self) {
        if self.bytes > 0 {
            let mut placed = self.placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            placed.pending -= self.bytes;
        }
    }
}

/// Pure predicate for [`over_target`]: whether `figures` reports usage past
/// [`Figures::target`]. `false` when no figures are reported.
fn is_over_target(figures: Option<Figures>) -> bool {
    figures.is_some_and(|f| f.used > f.target())
}

/// Pure non-mutating check of whether `bytes` fits within
/// `figures.target() - margin` given the placement ledger.
#[cfg(test)]
fn fits_target(figures: Option<Figures>, placed: &PlacementState, bytes: u64, margin: u64) -> bool {
    let Some(f) = figures else { return true };
    let ceiling = f.target().saturating_sub(margin);
    placed.fits(f.used, bytes, ceiling)
}

/// Attempts to reserve `bytes` in the placement ledger within
/// `figures.target() - margin`. Returns `Some(PlacedGuard)` if admitted (which
/// automatically rolls back on drop unless committed), or `None` if denied.
fn reserve_under_target_in<'a>(
    figures: Option<Figures>,
    placed: &'a Mutex<PlacementState>,
    bytes: u64,
    margin: u64,
) -> Option<PlacedGuard<'a>> {
    let Some(f) = figures else {
        return Some(PlacedGuard { placed, bytes: 0 });
    };
    let ceiling = f.target().saturating_sub(margin);
    let mut state = placed.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if !state.fits(f.used, bytes, ceiling) {
        return None;
    }
    state.pending = state.pending.checked_add(bytes)?;
    Some(PlacedGuard { placed, bytes })
}

/// Reserves `bytes` for a transient card-resident buffer (`crate::host` list
/// scratch chunks) if card memory use stays within [`Figures::target`] with
/// `margin` bytes of hysteresis below it. Unlike [`may_place`] (80% of budget),
/// this keeps hot per-draw scratch buffers in card memory whenever VRAM has
/// headroom below target, only spilling to PC upload memory near/over target.
/// Call [`PlacedGuard::commit`] once the allocation succeeds; dropping the
/// guard rolls back the reservation on allocation failure.
pub(crate) fn reserve_under_target(bytes: u64, margin: u64) -> Option<PlacedGuard<'static>> {
    if !perf_5496_enabled() { return None; }
    with_look(|figures, _| reserve_under_target_in(figures, &PLACEMENTS, bytes, margin))
}

/// Scratch pressure recovery requires a reported budget before admission.
/// Same snapshot, margin and placement ledger as the ordinary reservation.
pub(crate) fn reserve_under_target_known(bytes: u64, margin: u64) -> Option<PlacedGuard<'static>> {
    if !perf_5496_enabled() { return None; }
    with_look(|figures, _| {
        reserve_under_target_known_in(figures, &PLACEMENTS, bytes, margin)
    })
}

fn reserve_under_target_known_in<'a>(
    figures: Option<Figures>, placed: &'a Mutex<PlacementState>, bytes: u64, margin: u64,
) -> Option<PlacedGuard<'a>> {
    reserve_under_target_in(Some(figures?), placed, bytes, margin)
}

/// Whether the card's memory use is currently past [`Figures::target`].
/// `false` when the system reports no figures.
pub(crate) fn over_target() -> bool {
    is_over_target(super::figures())
}

#[cfg(test)]
mod tests {
    use super::*;
    const MIB: u64 = 1 << 20;
    fn sample() -> Figures { Figures { budget: 8192*MIB, system: 8192*MIB, used: 7000*MIB } }
    fn count(ledger: &Mutex<PlacementState>) -> u64 { ledger.lock().unwrap().total() }

    #[test]
    fn pending_survives_refresh_and_commit_then_refresh_reconciles() {
        let ledger = Mutex::new(PlacementState::new());
        let guard = reserve_under_target_in(Some(sample()), &ledger, 128*MIB, 64*MIB).unwrap();
        ledger.lock().unwrap().refresh();
        assert_eq!(count(&ledger),128*MIB);
        guard.commit();
        assert_eq!(count(&ledger),128*MIB);
        ledger.lock().unwrap().refresh();
        assert_eq!(count(&ledger),0);
    }

    #[test]
    fn shared_admission_does_not_double_spend() {
        let ledger = Mutex::new(PlacementState::new());
        let f = sample();
        let ceiling = f.used + 100*MIB;
        let margin = f.target() - ceiling;
        let guard = reserve_under_target_in(Some(f), &ledger,60*MIB,margin).unwrap();
        assert!(!ledger.lock().unwrap().admit_committed(f.used,60*MIB,ceiling));
        drop(guard);
        assert!(ledger.lock().unwrap().admit_committed(f.used,60*MIB,ceiling));
        assert!(reserve_under_target_in(Some(f), &ledger,60*MIB,margin).is_none());
    }

    #[test]
    fn recovery_needs_known_budget_and_failed_allocations_rollback() {
        let ledger = Mutex::new(PlacementState::new());
        assert!(reserve_under_target_known_in(None, &ledger,4*MIB,64*MIB).is_none());
        let held = reserve_under_target_known_in(Some(sample()), &ledger,4*MIB,64*MIB).unwrap();
        assert_eq!(count(&ledger),4*MIB);
        drop(held);
        assert_eq!(count(&ledger),0);
    }
}
