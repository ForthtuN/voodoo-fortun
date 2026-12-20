//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
//!
//! One `Sleep(0)` is not passed on once the host asks for that
//! ([`skip_task_yield_at`]): a yield the title makes in the middle of a
//! recording task, at a place whose code the host has verified. The call
//! returns at once, as `Sleep(0)` does when no other thread is ready, and
//! nothing else the title does there changes.
#![allow(non_snake_case)]

use std::cell::Cell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use super::apu::workers;
use crate::{HleModule, hle_export, runtime};

/// The place of the `Sleep(0)` a recording task skips (the return address's
/// offset in the title's image); 0: none.
static TASK_YIELD_PLACE: AtomicUsize = AtomicUsize::new(0);
static TASK_YIELDS_SKIPPED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// This thread is inside a recording task ([`RecordingTask`]).
    static IN_RECORDING_TASK: Cell<bool> = const { Cell::new(false) };
}

/// From now on a `Sleep(0)` that returns to `place` (an offset in the
/// title's image) returns at once on a thread inside a [`RecordingTask`].
/// The caller has verified the title's code at that place; 0 turns it off.
pub fn skip_task_yield_at(place: usize) {
    TASK_YIELD_PLACE.store(place, Relaxed);
}

/// The `Sleep(0)` calls skipped so far.
pub fn task_yields_skipped() -> u64 {
    TASK_YIELDS_SKIPPED.load(Relaxed)
}

/// The calling thread runs a recording task of the title until this is
/// dropped: the only time [`skip_task_yield_at`]'s place is honoured.
pub struct RecordingTask {
    was: bool,
    /// Entered and left on one thread.
    _thread: PhantomData<*const ()>,
}

impl RecordingTask {
    pub fn enter() -> Self {
        Self { was: IN_RECORDING_TASK.replace(true), _thread: PhantomData }
    }
}

impl Drop for RecordingTask {
    fn drop(&mut self) {
        IN_RECORDING_TASK.set(self.was);
    }
}

/// Whether `Sleep(ms)` from `place` is the yield to skip: a `Sleep(0)`
/// only, at the armed place only, inside a recording task only.
#[inline]
fn is_task_yield(ms: u32, place: usize, armed: usize, in_task: bool) -> bool {
    ms == 0 && armed != 0 && place == armed && in_task
}

/// True if this call is skipped, which it then counts.
#[inline]
fn skip_task_yield(ms: u32, place: usize) -> bool {
    if ms != 0 {
        return false;
    }
    let armed = TASK_YIELD_PLACE.load(Relaxed);
    if armed == 0 || !is_task_yield(ms, place, armed, IN_RECORDING_TASK.get()) {
        return false;
    }
    let n = TASK_YIELDS_SKIPPED.fetch_add(1, Relaxed) + 1;
    if n == 1 || (n >= 4096 && n.is_power_of_two()) {
        tracing::info!("waits: Sleep(0) at title+{place:#x} skipped inside a recording task (skipped={n})");
    }
    true
}

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<false>)
}

// Choose the entry point when registering imports. Regular Sleep calls
// have no audio bookkeeping, TLS lookups or extra timing checks.
#[unsafe(naked)]
extern "system" fn timed_Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<true>)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from<const TIMED: bool>(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image()
        .and_then(|base| caller.checked_sub(base))
        .unwrap_or(0);
    if skip_task_yield(ms, place) {
        return;
    }
    // SAFETY: plain wait.
    let sleep = || unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
    larp_gpu::framewaits::title_sleep(place, ms, || {
        if TIMED {
            workers::timed_sleep(place, ms, sleep);
        } else {
            sleep();
        }
    });
}

pub(crate) fn module() -> HleModule {
    let mut export = hle_export!(Sleep);
    if workers::timing_enabled() {
        export.address = timed_Sleep as *const () as usize;
    }
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![export],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: usize = 0x0098_6B03;

    #[test]
    fn only_the_armed_zero_sleep_inside_a_recording_task_is_a_task_yield() {
        assert!(is_task_yield(0, AT, AT, true));
        // A sleep of any length is the title's to make.
        assert!(!is_task_yield(1, AT, AT, true));
        assert!(!is_task_yield(u32::MAX, AT, AT, true));
        // Another place, and a caller outside the title's image (place 0).
        assert!(!is_task_yield(0, AT + 1, AT, true));
        assert!(!is_task_yield(0, AT - 5, AT, true));
        assert!(!is_task_yield(0, 0, AT, true));
        // The same place outside a recording task.
        assert!(!is_task_yield(0, AT, AT, false));
        // Not armed.
        assert!(!is_task_yield(0, AT, 0, true));
        assert!(!is_task_yield(0, 0, 0, true));
    }

    // The only test that arms the process-wide place or skips a yield.
    #[test]
    fn skipped_yields_are_counted_and_the_scope_ends_with_the_task() {
        let before = task_yields_skipped();
        {
            let _task = RecordingTask::enter();
            assert!(!skip_task_yield(0, AT), "not armed");
        }
        skip_task_yield_at(AT);
        assert!(!skip_task_yield(0, AT), "outside a task");
        {
            let _task = RecordingTask::enter();
            assert!(skip_task_yield(0, AT));
            assert!(skip_task_yield(0, AT));
            assert!(!skip_task_yield(1, AT));
            assert!(!skip_task_yield(0, AT + 4));
            {
                let _inner = RecordingTask::enter();
                assert!(skip_task_yield(0, AT));
            }
            // Leaving an inner scope does not end the outer one.
            assert!(skip_task_yield(0, AT));
            // The scope is this thread's alone.
            assert!(!std::thread::spawn(|| skip_task_yield(0, AT)).join().unwrap());
        }
        assert!(!skip_task_yield(0, AT), "the task is over");
        assert_eq!(task_yields_skipped(), before + 4);

        skip_task_yield_at(0);
        let _task = RecordingTask::enter();
        assert!(!skip_task_yield(0, AT), "turned off");
        assert_eq!(task_yields_skipped(), before + 4);
    }
}
