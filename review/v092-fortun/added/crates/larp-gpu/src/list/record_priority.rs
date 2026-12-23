//! Opt-in title recording priority, ported from larpcity/larp#6004.
//! Exact upstream head b3f8e9b22a598e0d467deab16d55f20899a96949.
//! Vodka calls this at title-facing reset entry points, never at replay.

#[cfg(windows)]
static RECORD_PRIORITY: std::sync::OnceLock<u8> = std::sync::OnceLock::new();

fn opt_record_priority() -> u8 {
    #[cfg(windows)]
    {
        *RECORD_PRIORITY.get_or_init(|| {
            let mode = record_priority_mode(std::env::var_os("LARP_OPT_RECORD_PRIORITY").as_deref());
            tracing::info!(mode, "perf: title recording threads at HIGHEST priority (LARP_OPT_RECORD_PRIORITY)");
            mode
        })
    }
    #[cfg(not(windows))]
    { 0 }
}

fn record_priority_if_read() -> u8 {
    #[cfg(windows)]
    { RECORD_PRIORITY.get().copied().unwrap_or(0) }
    #[cfg(not(windows))]
    { 0 }
}

// Vodka has no larp-core switch dependency. Preserve the upstream accepted
// words, fail closed for unknown values, and read the setting only once.
#[cfg(any(windows, test))]
fn record_priority_mode(value: Option<&std::ffi::OsStr>) -> u8 {
    match value.map(|v| v.to_string_lossy().trim().to_ascii_lowercase()).as_deref() {
        Some("1" | "on") => 1,
        Some("ab") => 2,
        None | Some("" | "0" | "off") => 0,
        Some(other) => {
            tracing::warn!(other, "unknown LARP_OPT_RECORD_PRIORITY; leaving off");
            0
        }
    }
}

#[cfg(test)]
#[test]
fn record_priority_is_opt_in() {
    use std::ffi::OsStr;
    for (v, expected) in [(None, 0), (Some(""), 0), (Some("0"), 0),
        (Some("off"), 0), (Some("yes"), 0), (Some("1"), 1),
        (Some(" ON "), 1), (Some("ab"), 2), (Some("AB\r\n"), 2)] {
        assert_eq!(record_priority_mode(v.map(OsStr::new)), expected);
    }
}

/// The title's recording threads (`LARP_OPT_RECORD_PRIORITY`, opt-in): a
/// thread that resets one of the title's lists, below
/// `THREAD_PRIORITY_HIGHEST`, is raised to it for as long as the setting
/// asks, and put back to the priority it had when it no longer does.
///
/// The title runs its fourteen job threads at `HIGHEST` and the threads
/// that record its lists at `NORMAL`. On the console each has a processor
/// of its own; on a host with fewer cores than the title keeps busy (an
/// 8-core Ryzen 7 3700X: the process held ~92% of all 16 hardware threads
/// in the city) the scheduler lets any ready job thread go first, and the
/// long recording tasks at the end of a frame wait. Measured there
/// (RTX 3080), two distinct runs: an A/B/A/B run reading frame time
/// against draws gave 2.3 ms less a frame (+-0.45), and the later city
/// `ab`-mode run gave -3.6 ms (+-0.5) on 8 cores and -6.1 ms (+-0.5) on
/// 6 cores. Different scenes and protocols, same direction: the gain is
/// in the holes between submissions, with GPU busy unchanged. Only the recording threads are touched: a thread already at
/// `HIGHEST` or above (the render thread) is left as it is, and nothing is
/// ever lowered below where it was.
///
/// `1` (or `on`) raises them for the run; `ab` switches the setting at
/// every frame-rate line of the log, which then says which way the frames
/// above it ran, for an A/B measurement in one run; unset, `0` or anything
/// else leaves every thread as the title made it.
///
/// The `ab` switch is lazy per thread, like the raise itself: a thread
/// follows at its next list reset, so one that stops recording while
/// raised stays at `HIGHEST` into the next (`off`) segment until it next
/// resets a list. The segments are therefore not perfectly clean — a
/// thread that went quiet mid-segment carries its raised priority over
/// the boundary — and an `ab` table should be read with that in mind
/// (the same caveat #3751 documented for its off windows).
///
/// Off Windows this is a silent no-op: the setting is never read there
/// ([`opt_record_priority`] reports 0), so no thread is
/// raised, named or logged.
pub(super) fn recording_priority() {
    let mode = opt_record_priority();
    if mode == 0 {
        return;
    }
    let want = record_priority_wanted(mode, RECORD_PRIORITY_PHASE.load(std::sync::atomic::Ordering::Relaxed));
    #[cfg(not(windows))]
    let _ = want;
    #[cfg(windows)]
    {
        use std::cell::Cell;
        use windows::Win32::System::Threading::{
            GetCurrentThread, GetCurrentThreadId, GetThreadPriority, SetThreadPriority, THREAD_PRIORITY,
            THREAD_PRIORITY_HIGHEST,
        };
        /// Not looked at yet.
        const UNSEEN: i32 = i32::MIN;
        /// At `HIGHEST` or above already, or its priority unreadable: left
        /// as it is for the run.
        const LEFT: i32 = i32::MAX;
        thread_local! {
            /// `UNSEEN`, `LEFT`, or the priority the thread had when it was
            /// raised.
            static RAISED_FROM: Cell<i32> = const { Cell::new(UNSEEN) };
            /// Whether this thread was named in the log yet.
            static NAMED: Cell<bool> = const { Cell::new(false) };
        }
        RAISED_FROM.with(|from| {
            let was = from.get();
            if was == LEFT || (!want && was == UNSEEN) {
                return;
            }
            // SAFETY: the pseudo-handle of this thread.
            unsafe {
                let thread = GetCurrentThread();
                if want && was == UNSEEN {
                    // `THREAD_PRIORITY_ERROR_RETURN` is i32::MAX: left alone.
                    let now = GetThreadPriority(thread);
                    let raised = now < THREAD_PRIORITY_HIGHEST.0
                        && SetThreadPriority(thread, THREAD_PRIORITY_HIGHEST).is_ok();
                    from.set(if raised { now } else { LEFT });
                    // Once a thread (eight at most): which threads these
                    // are, for a trace of the scheduler beside the log.
                    if !NAMED.with(|n| n.replace(true)) {
                        tracing::info!(
                            thread = GetCurrentThreadId(),
                            priority = now,
                            "recording threads: a thread that records the title's lists {}",
                            if raised { "raised to HIGHEST" } else { "left as it is" },
                        );
                    }
                } else if !want && was != UNSEEN && SetThreadPriority(thread, THREAD_PRIORITY(was)).is_ok() {
                    from.set(UNSEEN);
                }
            }
        });
    }
}

/// `LARP_OPT_RECORD_PRIORITY=ab`: whether the recording threads run raised
/// until the next frame-rate line.
static RECORD_PRIORITY_PHASE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether the recording threads are to run raised now ([`recording_priority`]),
/// for a setting `mode` ([`opt_record_priority`]) at `ab`
/// phase `phase`. Pure — the caller loads the phase from
/// `RECORD_PRIORITY_PHASE` — so the tests below pass a phase instead of
/// mutating shared state and cannot race each other under the parallel
/// test runner.
fn record_priority_wanted(mode: u8, phase: bool) -> bool {
    match mode {
        0 => false,
        1 => true,
        _ => phase,
    }
}

#[cfg(test)]
mod record_priority_tests {
    use super::record_priority_wanted;

    #[test]
    fn unset_never_raises() {
        // The `ab` phase must not leak into a setting that does not ask for it.
        assert!(!record_priority_wanted(0, false));
        assert!(!record_priority_wanted(0, true));
    }

    #[test]
    fn on_always_raises() {
        assert!(record_priority_wanted(1, false));
        assert!(record_priority_wanted(1, true));
    }

    #[test]
    fn ab_follows_the_frame_rate_lines() {
        assert!(!record_priority_wanted(2, false));
        assert!(record_priority_wanted(2, true));
    }

    /// Off Windows the setting is inert end to end: the read seams report 0
    /// without reading it, `record_priority_wanted` is false at both `ab`
    /// phases, and `record_priority_line()` returns before it can flip
    /// `RECORD_PRIORITY_PHASE`. With the setting unset the inert and the
    /// live paths would look alike anyway (mode 0 either way); this pins the
    /// gate so a later change cannot make the mode nonzero off Windows, or
    /// let the line flip the phase unconditionally.
    #[cfg(not(windows))]
    #[test]
    fn inert_off_windows() {
        assert_eq!(super::opt_record_priority(), 0);
        assert_eq!(super::record_priority_if_read(), 0);
        assert!(!record_priority_wanted(0, false));
        assert!(!record_priority_wanted(0, true));
        super::record_priority_line();
        assert!(
            super::RECORD_PRIORITY_PHASE.load(std::sync::atomic::Ordering::Relaxed),
            "the `ab` phase starts raised; an inert line must leave it"
        );
    }
}

/// At each frame-rate line of the log: with `LARP_OPT_RECORD_PRIORITY=ab`,
/// says how the recording threads ran over its frames and switches for the
/// next ones (each thread follows at its next list reset). Off Windows the
/// mode is always 0, so this never switches and never says anything.
pub(crate) fn record_priority_line() {
    if record_priority_if_read() != 2 {
        return;
    }
    let was = RECORD_PRIORITY_PHASE.fetch_xor(true, std::sync::atomic::Ordering::Relaxed);
    tracing::info!(
        "recording threads (LARP_OPT_RECORD_PRIORITY=ab): {} over the frames of the line above, {} from now",
        if was { "raised" } else { "as the title made them" },
        if was { "as the title made them" } else { "raised" },
    );
}
