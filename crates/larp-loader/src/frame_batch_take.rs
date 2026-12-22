//! Frame batch recovery from @switchboy (#1428), re-hosted by @BigBungus1234 (#3402).
//! A hitch can leave every frame-job context in use even with the larger pool.
//! Resume the +0x8f65b0 take at its own free-list reload, so competing
//! waiters still arbitrate through the title's compare-and-swap. Never skip
//! the breakpoint or allocate a context from the exception handler.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, GetLastError, SetLastError};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};
use windows_sys::Win32::System::Threading::Sleep;

use crate::crash::diagnostic_bytes;

/// The image this recovery is written for.
const TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The image's pointer to the pool, and in the pool the free list's head
/// (`u64`, changed with `lock cmpxchg`): the first free context's index in the
/// [`FREE_INDEX`] bits, [`FREE_NONE`] there when none is free.
const POOL_POINTER: usize = 0x99a_ad38;
const FREE_HEAD: usize = 0x20;
const FREE_INDEX: u64 = 0x1_ffff;
const FREE_NONE: u64 = 0x1_fffe;

/// The take's test of the head, and the `int3` it jumps to when the head
/// reads empty.
const RETEST_RVA: usize = 0x8f_6607;
const RETEST_CODE: [u8; 22] = [
    0x48, 0x8b, 0x0d, 0x2a, 0x47, 0x0b, 0x09, 0x48, 0x8b, 0x41, 0x20, 0x3d, 0xfe, 0xff, 0x01, 0x00,
    0x0f, 0x84, 0xca, 0x01, 0x00, 0x00,
];
const BREAK_RVA: usize = 0x8f_67e7;

/// `rsi` on the way from the test: `movabs rsi, 0xFFFFFFFF00000000` at
/// `+0x8f65d6`. The take's other jump to the same `int3` (no storage, after a
/// context was taken) has 0 and is left alone.
const EMPTY_RSI: u64 = 0xffff_ffff_0000_0000;

/// Leave a stuck pool to the normal crash reporter after a bounded wait.
const WAIT_MOST: Duration = Duration::from_secs(5);

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);

static RECOVERS: AtomicU64 = AtomicU64::new(0);
static WAIT_US: AtomicU64 = AtomicU64::new(0);

fn take_stats() -> (u64, u64) {
    (
        RECOVERS.swap(0, Ordering::Relaxed),
        WAIT_US.swap(0, Ordering::Relaxed),
    )
}

// The interrupted thread could hold a logger or allocator lock. Prestart a
// parked reporter and only publish integers and signal it from the handler.
// Coalesce simultaneous notices to the longest wait. Hitch totals count all.
const WARN_AFTER: Duration = Duration::from_millis(50);
static REPORTER: OnceLock<Option<std::thread::Thread>> = OnceLock::new();
static WAITING_US: AtomicU64 = AtomicU64::new(0);
static FINISHED_US: AtomicU64 = AtomicU64::new(0);

fn start_reporter() -> Option<std::thread::Thread> {
    match std::thread::Builder::new()
        .name("frame batch warnings".into())
        .spawn(|| loop {
            std::thread::park();
            for (wait, ongoing) in [(&WAITING_US, true), (&FINISHED_US, false)] {
                let us = wait.swap(0, Ordering::Relaxed);
                if us != 0 {
                    tracing::warn!(
                        batch_recovers = 1,
                        batch_wait_ms = us as f64 / 1e3,
                        ongoing,
                        "frame batch recovery wait"
                    );
                }
            }
        }) {
        Ok(handle) => Some(handle.thread().clone()),
        Err(error) => {
            tracing::warn!(%error, "frame batch warnings unavailable outside hitch reports");
            None
        }
    }
}

fn warn_wait(slot: &AtomicU64, elapsed: Duration) {
    if let Some(Some(thread)) = REPORTER.get() {
        slot.fetch_max(elapsed.as_micros() as u64, Ordering::Relaxed);
        thread.unpark();
    }
}

/// Enables recovery and returns a callback draining the count of empty
/// takes and total wait in microseconds, including timeouts. A zero base
/// disables recovery. Call before running title code with the original
/// title hash and the mapped base.
pub fn enable_frame_batch_take(hash: &str, base: usize) -> Option<fn() -> (u64, u64)> {
    let enabled = hash == TITLE_HASH && matches_image(base);
    TITLE_BASE.store(if enabled { base } else { 0 }, Ordering::Relaxed);
    if !enabled {
        return None;
    }
    REPORTER.get_or_init(start_reporter);
    Some(take_stats)
}

fn matches_image(base: usize) -> bool {
    base != 0
        && base.checked_add(RETEST_RVA).and_then(diagnostic_bytes) == Some(RETEST_CODE)
        && base.checked_add(BREAK_RVA).and_then(diagnostic_bytes) == Some([0xcc])
}

fn free(base: usize) -> Option<bool> {
    let pool = usize::from_le_bytes(diagnostic_bytes(base.checked_add(POOL_POINTER)?)?);
    if pool == 0 {
        return None;
    }
    let head = u64::from_le_bytes(diagnostic_bytes(pool.checked_add(FREE_HEAD)?)?);
    Some(head & FREE_INDEX != FREE_NONE)
}

pub(crate) fn recover(fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let base = TITLE_BASE.load(Ordering::Relaxed);
    base != 0
        && recover_within(base, fault, ctx, WAIT_MOST, || {
            // SAFETY: Sleep takes a timeout in milliseconds and no pointers.
            unsafe { Sleep(1) };
        })
}

fn recover_within(
    base: usize,
    fault: &EXCEPTION_RECORD,
    ctx: &mut CONTEXT,
    most: Duration,
    mut pause: impl FnMut(),
) -> bool {
    // Windows and Wine can report the int3 itself or the following byte.
    let at_break = |pc: usize| matches!(pc.checked_sub(base), Some(rva) if rva == BREAK_RVA || rva == BREAK_RVA + 1);
    if fault.ExceptionCode != EXCEPTION_BREAKPOINT
        || fault.ExceptionFlags != 0
        || !at_break(fault.ExceptionAddress as usize)
        || !at_break(ctx.Rip as usize)
        // The actual branch compares all of eax, ignoring only the upper tag in rax.
        || ctx.Rax as u32 != FREE_NONE as u32
        || ctx.Rsi != EMPTY_RSI
    {
        return false;
    }

    // Save before the first ReadProcessMemory, including the code checks.
    // Avoid logging or allocating while the exception interrupts a title thread.
    // SAFETY: read and restore only this thread's last error.
    let last = unsafe { GetLastError() };
    let retry = matches_image(base) && {
        let start = Instant::now();
        let mut paused = false;
        let mut warned = false;
        let retry = loop {
            match free(base) {
                Some(true) => break true,
                Some(false) if start.elapsed() < most => {
                    paused = true;
                    pause();
                    // Warn before a timeout can hand off to the crash reporter.
                    if !warned && start.elapsed() >= WARN_AFTER {
                        warn_wait(&WAITING_US, start.elapsed());
                        warned = true;
                    }
                }
                _ => break false,
            }
        };
        if paused || retry {
            RECOVERS.fetch_add(1, Ordering::Relaxed);
            if paused {
                let elapsed = start.elapsed();
                WAIT_US.fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
                if elapsed >= WARN_AFTER {
                    warn_wait(&FINISHED_US, elapsed);
                }
            }
        }
        retry
    };
    // SAFETY: restore the value captured above even on a read failure or timeout.
    unsafe { SetLastError(last) };
    if retry {
        ctx.Rip = (base + RETEST_RVA) as u64;
    }
    retry
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reload_and_empty_branch_target_the_guarded_addresses() {
        let displacement =
            |at| i32::from_le_bytes(RETEST_CODE[at..at + 4].try_into().unwrap()) as isize;
        assert_eq!(
            (RETEST_RVA + 7).wrapping_add_signed(displacement(3)),
            POOL_POINTER
        );
        assert_eq!(RETEST_CODE[10] as usize, FREE_HEAD);
        assert_eq!(displacement(12) as u64, FREE_NONE);
        assert_eq!(
            (RETEST_RVA + RETEST_CODE.len()).wrapping_add_signed(displacement(18)),
            BREAK_RVA
        );
    }

    #[test]
    fn recovers_only_the_empty_frame_batch_take() {
        let mut image = vec![0u8; POOL_POINTER + size_of::<usize>()];
        let base = image.as_mut_ptr() as usize;
        image[RETEST_RVA..RETEST_RVA + RETEST_CODE.len()].copy_from_slice(&RETEST_CODE);
        assert!(enable_frame_batch_take(TITLE_HASH, base).is_none()); // missing int3
        image[BREAK_RVA] = 0xcc;
        image[RETEST_RVA] ^= 1;
        assert!(enable_frame_batch_take(TITLE_HASH, base).is_none());
        image[RETEST_RVA] ^= 1;
        assert!(enable_frame_batch_take("different build", base).is_none());
        assert!(enable_frame_batch_take(TITLE_HASH, usize::MAX).is_none());
        let stats = enable_frame_batch_take(TITLE_HASH, base).unwrap();
        assert_eq!(stats(), (0, 0));

        // SAFETY: the Windows records contain only integers, pointers and byte arrays.
        let (mut ctx, mut fault): (CONTEXT, EXCEPTION_RECORD) = unsafe { std::mem::zeroed() };
        let pc = base + BREAK_RVA;
        ctx.Rip = pc as u64;
        ctx.Rax = FREE_NONE | 0x1234_5678_0000_0000;
        ctx.Rsi = EMPTY_RSI;
        fault.ExceptionCode = EXCEPTION_BREAKPOINT;
        fault.ExceptionAddress = pc as *mut _;
        let no_wait = || panic!("unexpected wait");
        assert!(!recover_within(base, &fault, &mut ctx, WAIT_MOST, no_wait)); // no pool
        // A failed memory probe must not wait, change RIP, or leak its last error.
        image[POOL_POINTER..].copy_from_slice(&1usize.to_le_bytes());
        // SAFETY: writes and reads this thread's last error only.
        unsafe { SetLastError(42) };
        assert!(!recover_within(base, &fault, &mut ctx, WAIT_MOST, no_wait));
        assert_eq!(unsafe { GetLastError() }, 42);
        assert_eq!(ctx.Rip, pc as u64);

        let mut pool = [0u64; FREE_HEAD / 8 + 1];
        image[POOL_POINTER..].copy_from_slice(&(pool.as_mut_ptr() as usize).to_le_bytes());
        let head = &mut pool[FREE_HEAD / 8];
        *head = FREE_NONE | 0x1234_0000_0000;
        assert!(!recover_within(
            base,
            &fault,
            &mut ctx,
            Duration::ZERO,
            no_wait
        ));
        assert_eq!(ctx.Rip, pc as u64);

        assert_eq!(stats(), (0, 0));
        // Even a timeout that falls through to crash reporting must count.
        assert!(!recover_within(base, &fault, &mut ctx, WARN_AFTER, || {
            std::thread::sleep(WARN_AFTER);
        }));
        assert_eq!(ctx.Rip, pc as u64);
        let (recovers, wait_us) = stats();
        assert_eq!(recovers, 1);
        assert!(wait_us >= 50_000);

        // Return a context on the first pause, clobbering last error like a system call.
        // SAFETY: writes and reads this thread's last error only.
        unsafe { SetLastError(0x1234_5678) };
        assert!(recover_within(base, &fault, &mut ctx, WAIT_MOST, || {
            assert_eq!(*head & FREE_INDEX, FREE_NONE);
            std::thread::sleep(Duration::from_millis(1));
            *head = 2;
            unsafe { SetLastError(0xdead_beef) };
        }));
        assert_eq!(unsafe { GetLastError() }, 0x1234_5678);
        assert_eq!(ctx.Rip, (base + RETEST_RVA) as u64);

        let (recovers, wait_us) = stats();
        assert_eq!(recovers, 1);
        assert!(wait_us > 0);
        assert_eq!(stats(), (0, 0));

        // A free context cannot excuse another exception or the no-storage branch.
        ctx.Rip = (pc + 1) as u64;
        fault.ExceptionFlags = 1;
        assert!(!recover(&fault, &mut ctx));
        fault.ExceptionFlags = 0;
        fault.ExceptionAddress = (pc - 1) as *mut _;
        assert!(!recover(&fault, &mut ctx));
        fault.ExceptionAddress = (pc + 1) as *mut _;
        ctx.Rsi = 0;
        assert!(!recover(&fault, &mut ctx));
        ctx.Rsi = EMPTY_RSI;
        ctx.Rax = FREE_NONE | 0x2_0000;
        assert!(!recover(&fault, &mut ctx));
        ctx.Rax = FREE_NONE;
        image[BREAK_RVA] = 0x90;
        assert!(!recover(&fault, &mut ctx));
        image[BREAK_RVA] = 0xcc;
        assert_eq!(ctx.Rip, (pc + 1) as u64);
        let mut info = windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS {
            ExceptionRecord: &mut fault,
            ContextRecord: &mut ctx,
        };
        // SAFETY: both records remain live and exclusive for this simulated dispatch.
        assert_eq!(unsafe { crate::crash::handler(&mut info) }, -1);
        assert_eq!(ctx.Rip, (base + RETEST_RVA) as u64);
        assert!(!recover(&fault, &mut ctx)); // wrong instruction pointer
        assert_eq!(stats(), (1, 0)); // already free at the first probe
        assert!(enable_frame_batch_take("other image", base).is_none());
        ctx.Rip = pc as u64;
        assert!(!recover(&fault, &mut ctx));
    }
}
