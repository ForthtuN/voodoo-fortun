//! Optional independent pool locks and opt-in wall-clock contention diagnostics.
//! All pool accesses must use this module; the storage choice is fixed for the
//! lifetime of the process. Do not nest guards, even for different kinds:
//! legacy mode uses one mutex for all four pools.
use super::{Pool, POOLS};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::Instant;

const KINDS: usize = 4;
const KIND_NAMES: [&str; KINDS] = ["card", "upload", "readback", "shared"];

static SPLIT: OnceLock<bool> = OnceLock::new();
static SPLIT_POOLS: [Mutex<Pool>; KINDS] = [const {
    Mutex::new(Pool {
        heaps: Vec::new(),
        refused: false,
        retry_after_ms: None,
        keep_extra_empty: false,
        precreate_reserved: false,
    })
}; KINDS];

#[inline]
fn split() -> bool {
    *SPLIT.get_or_init(crate::perf_flags::heap_split_pools)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Op {
    Probe,
    Install,
    Return,
    Trim,
    Reserve,
    ReleaseReservation,
    Count,
}

impl Op {
    const ALL: [Self; 7] = [
        Self::Probe,
        Self::Install,
        Self::Return,
        Self::Trim,
        Self::Reserve,
        Self::ReleaseReservation,
        Self::Count,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::Probe => "probe",
            Self::Install => "install",
            Self::Return => "return",
            Self::Trim => "trim",
            Self::Reserve => "reserve",
            Self::ReleaseReservation => "release_reservation",
            Self::Count => "count",
        }
    }
}

const OPS: usize = Op::ALL.len();

// One atomic owner per actual mutex, not per requested kind in legacy mode.
// Pack all fields together so a waiter cannot observe a mixed owner record.
static LEGACY_OWNER: AtomicU64 = AtomicU64::new(0);
static SPLIT_OWNERS: [AtomicU64; KINDS] = [const { AtomicU64::new(0) }; KINDS];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Owner {
    kind: usize,
    op: Op,
    thread: u32,
}

impl Owner {
    fn packed(self) -> u64 {
        (u64::from(self.thread) << 8) | ((self.kind as u64) << 4) | self.op as u64
    }

    fn unpack(raw: u64) -> Option<Self> {
        let thread = (raw >> 8) as u32;
        let kind = ((raw >> 4) & 15) as usize;
        if thread == 0 || kind >= KINDS {
            return None;
        }
        let op = *Op::ALL.get((raw & 15) as usize)?;
        Some(Self { kind, op, thread })
    }
}

enum Inner {
    Legacy(MutexGuard<'static, [Pool; KINDS]>),
    Split(MutexGuard<'static, Pool>),
}

struct Measured {
    owner: &'static AtomicU64,
    who: Owner,
    blocker: Option<Owner>,
    contended: bool,
    acquired: Instant,
    wait_ns: u64,
}

pub(super) struct Guard {
    inner: Option<Inner>,
    kind: usize,
    measured: Option<Measured>,
}

impl Deref for Guard {
    type Target = Pool;

    fn deref(&self) -> &Pool {
        match self.inner.as_ref().expect("live pool guard") {
            Inner::Legacy(pools) => &pools[self.kind],
            Inner::Split(pool) => pool,
        }
    }
}

impl DerefMut for Guard {
    fn deref_mut(&mut self) -> &mut Pool {
        match self.inner.as_mut().expect("live pool guard") {
            Inner::Legacy(pools) => &mut pools[self.kind],
            Inner::Split(pool) => pool,
        }
    }
}

fn nanos(duration: std::time::Duration) -> u64 {
    duration.as_nanos().min(u128::from(u64::MAX)) as u64
}

#[inline]
fn acquire<T>(
    mutex: &'static Mutex<T>,
    owner: &'static AtomicU64,
    kind: usize,
    op: Op,
    enabled: bool,
) -> (MutexGuard<'static, T>, Option<Measured>) {
    if !enabled {
        return (mutex.lock().unwrap_or_else(|e| e.into_inner()), None);
    }
    // SAFETY: reads the calling OS thread identifier; does not open a handle.
    let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let who = Owner { kind, op, thread };
    let start = Instant::now();
    let (guard, contended, blocker) = match mutex.try_lock() {
        Ok(guard) => (guard, false, None),
        Err(TryLockError::Poisoned(e)) => (e.into_inner(), false, None),
        Err(TryLockError::WouldBlock) => {
            // Observe the actual mutex's owner immediately on the failed try,
            // not after waiting. This is best effort: the old owner may have
            // cleared its record, or a new owner may already have acquired.
            let blocker = Owner::unpack(owner.load(Ordering::Acquire));
            (mutex.lock().unwrap_or_else(|e| e.into_inner()), true, blocker)
        }
    };
    let acquired = Instant::now();
    owner.store(who.packed(), Ordering::Release);
    (
        guard,
        Some(Measured {
            owner,
            who,
            blocker,
            contended,
            acquired,
            wait_ns: nanos(acquired.saturating_duration_since(start)),
        }),
    )
}

#[inline]
pub(super) fn lock(kind: usize, op: Op) -> Guard {
    let enabled = crate::perf_flags::heap_lock_diag();
    let (inner, measured) = if split() {
        let (guard, measured) = acquire(&SPLIT_POOLS[kind], &SPLIT_OWNERS[kind], kind, op, enabled);
        (Inner::Split(guard), measured)
    } else {
        let (guard, measured) = acquire(&POOLS, &LEGACY_OWNER, kind, op, enabled);
        (Inner::Legacy(guard), measured)
    };
    Guard { inner: Some(inner), kind, measured }
}

impl Drop for Guard {
    #[inline]
    fn drop(&mut self) {
        let Some(measured) = self.measured.take() else {
            // Normal field drop unlocks; no clocks, owner atomics or stats.
            return;
        };
        let ended = Instant::now();
        let hold_ns = nanos(ended.saturating_duration_since(measured.acquired));
        // Clear under the lock: clearing after unlock could erase a successor.
        measured.owner.store(0, Ordering::Release);
        drop(self.inner.take());
        // No pool mutex is held by this guard while updating stats or queuing
        // events. Hold time stops just before unlock (excludes reporting).
        record(measured, hold_ns, ended);
    }
}

struct Stats {
    calls: AtomicU64,
    contended: AtomicU64,
    wait_ns: AtomicU64,
    contended_wait_ns: AtomicU64,
    max_wait_ns: AtomicU64,
    hold_ns: AtomicU64,
    max_hold_ns: AtomicU64,
    unknown_blocker: AtomicU64,
}

impl Stats {
    const fn new() -> Self {
        Self {
            calls: AtomicU64::new(0),
            contended: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
            contended_wait_ns: AtomicU64::new(0),
            max_wait_ns: AtomicU64::new(0),
            hold_ns: AtomicU64::new(0),
            max_hold_ns: AtomicU64::new(0),
            unknown_blocker: AtomicU64::new(0),
        }
    }
}

static STATS: [[Stats; OPS]; KINDS] = [const { [const { Stats::new() }; OPS] }; KINDS];

// A fixed-size queue of slow events per report period. Neither the allocator
// nor the periodic reporter waits on this auxiliary lock. When full/busy,
// aggregate counters remain available and dropped detail is counted.
const SLOW_NS: u64 = 1_000_000;
const CAPACITY: usize = 64;

#[derive(Clone, Copy)]
struct Event {
    who: Owner,
    blocker: Option<Owner>,
    contended: bool,
    wait_ns: u64,
    hold_ns: u64,
    ended: Instant,
}

struct Events {
    items: [Option<Event>; CAPACITY],
    len: usize,
}

impl Events {
    const fn new() -> Self {
        Self { items: [None; CAPACITY], len: 0 }
    }

    fn push(&mut self, event: Event) -> bool {
        if self.len == CAPACITY {
            return false;
        }
        self.items[self.len] = Some(event);
        self.len += 1;
        true
    }
}

static EVENTS: Mutex<Events> = Mutex::new(Events::new());
static LOST: AtomicU64 = AtomicU64::new(0);

fn record(measured: Measured, hold_ns: u64, ended: Instant) {
    use Ordering::Relaxed;
    let stats = &STATS[measured.who.kind][measured.who.op as usize];
    if measured.contended {
        stats.contended.fetch_add(1, Relaxed);
        stats.contended_wait_ns.fetch_add(measured.wait_ns, Relaxed);
        if measured.blocker.is_none() {
            stats.unknown_blocker.fetch_add(1, Relaxed);
        }
    }
    stats.wait_ns.fetch_add(measured.wait_ns, Relaxed);
    stats.max_wait_ns.fetch_max(measured.wait_ns, Relaxed);
    stats.hold_ns.fetch_add(hold_ns, Relaxed);
    stats.max_hold_ns.fetch_max(hold_ns, Relaxed);
    stats.calls.fetch_add(1, Relaxed);
    if measured.wait_ns < SLOW_NS && hold_ns < SLOW_NS {
        return;
    }
    let event = Event {
        who: measured.who,
        blocker: measured.blocker,
        contended: measured.contended,
        wait_ns: measured.wait_ns,
        hold_ns,
        ended,
    };
    let queued = EVENTS.try_lock().is_ok_and(|mut events| events.push(event));
    if !queued {
        LOST.fetch_add(1, Relaxed);
    }
}

/// Call periodically with no pool guards held. Counts and nanoseconds are
/// cumulative; concurrent relaxed loads are an approximate snapshot. Slow
/// events are capped per report and include only best-effort initial owners,
/// which need not be the owner responsible for the entire wait.
pub(super) fn report() {
    use Ordering::Relaxed;
    if !crate::perf_flags::heap_lock_diag() {
        return;
    }
    for (kind, stats) in STATS.iter().enumerate() {
        for op in Op::ALL {
            let stats = &stats[op as usize];
            let calls = stats.calls.load(Relaxed);
            if calls == 0 {
                continue;
            }
            tracing::info!(
                split = split(),
                kind = KIND_NAMES[kind],
                op = op.name(),
                calls,
                contended = stats.contended.load(Relaxed),
                wait_ns = stats.wait_ns.load(Relaxed),
                contended_wait_ns = stats.contended_wait_ns.load(Relaxed),
                max_wait_ns = stats.max_wait_ns.load(Relaxed),
                hold_ns = stats.hold_ns.load(Relaxed),
                max_hold_ns = stats.max_hold_ns.load(Relaxed),
                unknown_blocker = stats.unknown_blocker.load(Relaxed),
                "heap pool lock: cumulative wall time"
            );
        }
    }
    let batch = match EVENTS.try_lock() {
        Ok(mut events) => std::mem::replace(&mut *events, Events::new()),
        Err(_) => return,
    };
    let lost = LOST.swap(0, Relaxed);
    if batch.len == 0 && lost == 0 {
        return;
    }
    let now = Instant::now();
    tracing::info!(split = split(), events = batch.len, lost, slow_ns = SLOW_NS,
        "heap pool lock: slow events (initial owner best effort; ages relative to report)");
    for event in batch.items[..batch.len].iter().flatten() {
        tracing::info!(
            kind = KIND_NAMES[event.who.kind],
            op = event.who.op.name(),
            waiter_thread = event.who.thread,
            contended = event.contended,
            initial_owner_thread = ?event.blocker.map(|b| b.thread),
            initial_owner_kind = ?event.blocker.map(|b| KIND_NAMES[b.kind]),
            initial_owner_op = ?event.blocker.map(|b| b.op.name()),
            wait_ns = event.wait_ns,
            hold_ns = event.hold_ns,
            end_age_ns = nanos(now.saturating_duration_since(event.ended)),
            "heap pool lock: slow event"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_storage_blocks_same_kind_but_only_legacy_blocks_other_kinds() {
        let guard = lock(1, Op::Probe);
        if split() {
            assert!(matches!(SPLIT_POOLS[1].try_lock(), Err(TryLockError::WouldBlock)));
            let other = SPLIT_POOLS[0].try_lock().expect("independent card pool");
            drop(other);
        } else {
            assert!(matches!(POOLS.try_lock(), Err(TryLockError::WouldBlock)));
        }
        drop(guard);
        // Verify that the actual guard's Drop releases the selected lock.
        if split() {
            assert!(SPLIT_POOLS[1].try_lock().is_ok());
        } else {
            assert!(POOLS.try_lock().is_ok());
        }
    }

    #[test]
    fn owner_round_trip_preserves_thread_kind_and_op() {
        for kind in 0..KINDS {
            for op in Op::ALL {
                for thread in [1, 12345, u32::MAX] {
                    let owner = Owner { kind, op, thread };
                    assert_eq!(Owner::unpack(owner.packed()), Some(owner));
                }
            }
        }
        assert_eq!(Owner::unpack(0), None);
        assert_eq!(Owner::unpack((1 << 8) | (4 << 4)), None);
        assert_eq!(Owner::unpack((1 << 8) | 15), None);
    }
}
