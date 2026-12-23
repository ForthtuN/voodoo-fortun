//! Opt-in #5496 scratch budget adapted to Vodka's split-size LIFO pool.
//! Keep PC chunks, shed only unused card chunks under pressure, and release
//! every COM object outside SPARE. No change to native scratch ownership.

use super::{Spare, SCRATCH_FIRST, SCRATCH_CHUNK};
use std::sync::{Mutex, atomic::{AtomicU64, Ordering}};
use std::time::Instant;

const MARGIN: u64 = 64 << 20;
static EVENTS: [[AtomicU64; 2]; 4] = [const { [const { AtomicU64::new(0) }; 2] }; 4];
static LAST_SHED: AtomicU64 = AtomicU64::new(0);
static RECOVERED: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    (START.get_or_init(Instant::now).elapsed().as_millis() as u64).saturating_add(1)
}

pub(super) fn note(event: usize, count: u64, bytes: u64) {
    EVENTS[event][0].fetch_add(count, Ordering::Relaxed);
    EVENTS[event][1].fetch_add(bytes, Ordering::Relaxed);
}

pub(super) fn report() {
    let sample = EVENTS.each_ref().map(|e| e.each_ref().map(|v| v.swap(0, Ordering::Relaxed)));
    // A concurrent note can split its count and bytes across adjacent reports.
    if has_sample(&sample) {
        let [card, pc, denied, shed] = sample;
        tracing::info!(
            card_count=card[0], card_bytes=card[1], pc_count=pc[0], pc_bytes=pc[1],
            denied_count=denied[0], denied_bytes=denied[1], shed_count=shed[0], shed_bytes=shed[1],
            "Heap scratch VRAM budget"
        );
    }
}

fn has_sample(sample: &[[u64; 2]; 4]) -> bool {
    sample.iter().flatten().any(|&value| value != 0)
}

fn hold_has_ram(available: Option<u64>, size: u64) -> bool {
    available.is_some_and(|ram| ram >= (2u64 << 30).saturating_add(128 << 20).saturating_add(size))
}

pub(super) fn reserve(size: u64) -> Option<crate::cardmem::PlacedGuard<'static>> {
    let hold = crate::perf_flags::heap_scratch_pressure_hold_ms();
    if hold == 0 {
        return crate::cardmem::reserve_under_target(size, MARGIN);
    }
    let shed = LAST_SHED.load(Ordering::Acquire);
    let recovering = shed > RECOVERED.load(Ordering::Acquire);
    let guard = if recovering {
        crate::cardmem::reserve_under_target_known(size, MARGIN)
    } else {
        crate::cardmem::reserve_under_target(size, MARGIN)
    }?;
    if recovering {
        if now_ms().saturating_sub(shed) < hold {
            if hold_has_ram(super::available_physical_ram(), size) {
                return None; // rollback by Drop
            }
        } else {
            RECOVERED.fetch_max(shed, Ordering::Release);
        }
    }
    Some(guard)
}

pub(super) fn give<T: Send + 'static>(
    chunks: &mut Vec<(T, u64)>, pool: &Mutex<Spare<T>>, alive: &[AtomicU64; 8],
    is_card: impl Fn(&T) -> bool, query: impl FnOnce() -> bool, fast: bool,
) {
    // When the optional fast path is selected, keep the same lock through
    // the no-card check and insertion; no other return can invalidate it.
    // The full path never queries DXGI while holding the spare mutex.
    let mut skipped = false;
    let (mut spare, release_card) = if fast && !chunks.iter().any(|(chunk, _)| is_card(chunk)) {
        let guard = pool.lock().unwrap_or_else(|e| e.into_inner());
        if guard.surplus.card_bytes == 0 && !guard.first.iter().chain(&guard.full).any(&is_card) {
            skipped = true;
            (guard, false)
        } else {
            drop(guard);
            let over = query();
            (pool.lock().unwrap_or_else(|e| e.into_inner()), over)
        }
    } else {
        let over = query();
        (pool.lock().unwrap_or_else(|e| e.into_inner()), over)
    };
    let mut evicted = Vec::new();
    if release_card {
        evicted.extend(spare.first.extract_if(.., |c| is_card(c)).map(|c| (c, SCRATCH_FIRST)));
        evicted.extend(spare.full.extract_if(.., |c| is_card(c)).map(|c| (c, SCRATCH_CHUNK)));
        let bytes: u64 = evicted.iter().map(|(_, size)| *size).sum();
        spare.bytes -= bytes;
        // Maintain the upstream cold-trim counters for removed card chunks.
        for (chunk, size) in &evicted {
            if (spare.is_card)(chunk) {
                let bin = usize::from(*size == SCRATCH_CHUNK);
                spare.card_bytes -= *size;
                spare.unused[bin] -= 1;
                spare.min_unused[bin] = spare.min_unused[bin].min(spare.unused[bin]);
                spare.prev_min[bin] = spare.prev_min[bin].min(spare.unused[bin]);
            }
        }
        let parked = spare.surplus.card_bytes;
        if parked != 0 {
            evicted.extend(spare.surplus.parked.extract_if(.., |p| p.card).map(|p| (p.buffer, p.size)));
            spare.surplus.bytes -= parked;
            spare.surplus.card_bytes = 0;
        }
        alive[3].fetch_sub(evicted.len() as u64, Ordering::Relaxed);
        alive[4].fetch_sub(bytes + parked, Ordering::Relaxed);
    }

    let frame = crate::frame::current();
    let aged = spare.surplus.sweep(frame, super::SURPLUS_GRACE);
    let aged_bytes: u64 = aged.iter().map(|(_, size)| size).sum();
    alive[3].fetch_sub(aged.len() as u64, Ordering::Relaxed);
    alive[4].fetch_sub(aged_bytes, Ordering::Relaxed);
    let (count, bytes) = (chunks.len(), spare.bytes + spare.surplus.bytes);
    spare.give_filtered(chunks, |chunk| release_card && is_card(chunk));
    let mut pressured = Vec::new();
    if release_card {
        pressured.extend(chunks.extract_if(.., |(chunk, _)| is_card(chunk)));
    }
    spare.surplus.park(chunks, frame, |size| matches!(size, SCRATCH_FIRST | SCRATCH_CHUNK), &is_card);
    let retained = count - chunks.len() - pressured.len();
    if retained != 0 {
        alive[3].fetch_add(retained as u64, Ordering::Relaxed);
        alive[4].fetch_add(spare.bytes + spare.surplus.bytes - bytes, Ordering::Relaxed);
    }
    super::SPARE_CARD_BYTES.store(spare.card_bytes, Ordering::Relaxed);
    super::SPARE_PARKED_CARD_BYTES.store(spare.surplus.card_bytes, Ordering::Relaxed);
    drop(spare);
    if release_card {
        let (count, bytes) = evicted.iter().chain(pressured.iter()).filter(|(c, _)| is_card(c))
            .fold((0u64, 0u64), |(n, b), (_, size)| (n + 1, b.saturating_add(*size)));
        if count != 0 {
            note(3, count, bytes);
            if crate::perf_flags::heap_scratch_pressure_hold_ms() != 0 {
                LAST_SHED.fetch_max(now_ms(), Ordering::Release);
            }
        }
    }
    let _ = skipped;
    let mut gone = aged;
    gone.append(&mut evicted);
    gone.append(&mut pressured);
    if chunks.capacity() > 4 {
        gone.append(&mut std::mem::take(chunks));
    } else {
        gone.append(chunks);
    }
    if !gone.is_empty() {
        let bytes = gone.iter().fold(0u64, |sum, c| sum.wrapping_add(c.1));
        alive[1].fetch_sub(gone.len() as u64, Ordering::Relaxed);
        alive[2].fetch_sub(bytes, Ordering::Relaxed);
        super::release_later(gone, bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pressure_sheds_card_only_preserving_lifo_and_accounting() {
        let pool = Mutex::new(Spare::with_card(|c: &(bool, i32)| c.0));
        let alive = [const { AtomicU64::new(0) }; 8];
        let mut chunks = vec![((true, 1), SCRATCH_FIRST), ((false, 2), SCRATCH_CHUNK)];
        alive[1].store(2, Ordering::Relaxed);
        alive[2].store(SCRATCH_FIRST + SCRATCH_CHUNK, Ordering::Relaxed);
        give(&mut chunks, &pool, &alive, |c| c.0, || false, false);
        {
            let p = pool.lock().unwrap();
            assert_eq!(p.card_bytes, SCRATCH_FIRST);
            assert_eq!(p.unused, [1, 0]);
        }
        chunks.extend([((true, 3), SCRATCH_CHUNK), ((false, 4), SCRATCH_CHUNK)]);
        alive[1].fetch_add(2, Ordering::Relaxed);
        alive[2].fetch_add(2*SCRATCH_CHUNK, Ordering::Relaxed);
        give(&mut chunks, &pool, &alive, |c| c.0, || true, false);
        assert!(chunks.is_empty());
        for i in [1,3] { assert_eq!(alive[i].load(Ordering::Relaxed), 2); }
        for i in [2,4] { assert_eq!(alive[i].load(Ordering::Relaxed), 2*SCRATCH_CHUNK); }
        let mut p = pool.lock().unwrap();
        assert_eq!(p.card_bytes, 0);
        assert_eq!(p.unused, [0, 0]);
        assert_eq!(p.min_unused, [0, 0]);
        assert_eq!(p.prev_min, [0, 0]);
        assert_eq!(p.take(SCRATCH_FIRST), None);
        assert_eq!(p.take(SCRATCH_CHUNK), Some((false,4)));
        assert_eq!(p.take(SCRATCH_CHUNK), Some((false,2)));
    }

    #[test]
    fn report_keeps_both_halves_of_a_split_scratch_event() {
        assert!(!has_sample(&[[0; 2]; 4]));
        assert!(has_sample(&[[0,0], [1,0], [0,0], [0,0]]));
        assert!(has_sample(&[[0,0], [0,32], [0,0], [0,0]]));
    }

    #[test]
    fn fast_pressure_evicts_parked_card_only() {
        let pool = Mutex::new(Spare::with_card(|c: &bool| *c));
        let alive = [const { AtomicU64::new(0) }; 8];
        let mut parked = vec![(true, SCRATCH_FIRST), (false, SCRATCH_FIRST)];
        let frame = crate::frame::current();
        pool.lock().unwrap().surplus.park(&mut parked, frame, |_| true, |card| *card);
        for i in [1,3] { alive[i].store(2, Ordering::Relaxed); }
        for i in [2,4] { alive[i].store(2*SCRATCH_FIRST, Ordering::Relaxed); }
        give(&mut Vec::new(), &pool, &alive, |c| *c, || true, true);
        let mut spare = pool.lock().unwrap();
        assert_eq!(spare.surplus.card_bytes, 0);
        assert_eq!(spare.surplus.bytes, SCRATCH_FIRST);
        assert_eq!(spare.surplus.take(SCRATCH_FIRST), Some(false));
        for i in [1,3] { assert_eq!(alive[i].load(Ordering::Relaxed), 1); }
        for i in [2,4] { assert_eq!(alive[i].load(Ordering::Relaxed), SCRATCH_FIRST); }
    }

    #[test]
    fn empty_card_fastpath_skips_query_only_when_no_card_chunks() {
        let pool = Mutex::new(Spare::new());
        let alive = [const { AtomicU64::new(0) }; 8];
        let mut chunks = vec![(false, SCRATCH_FIRST)];
        alive[1].store(1, Ordering::Relaxed);
        alive[2].store(SCRATCH_FIRST, Ordering::Relaxed);
        give(&mut chunks, &pool, &alive, |c| *c, || panic!("unexpected query"), true);
        assert_eq!(pool.lock().unwrap().bytes, SCRATCH_FIRST);
    }
}
