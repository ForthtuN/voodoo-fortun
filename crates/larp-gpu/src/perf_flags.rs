//! Environment-variable feature flags for GPU CPU-overhead optimizations.
//! Every optimization defaults to ON; set `<FLAG>=0` or `<FLAG>=off` to
//! disable it for A/B testing without rebuilding.

use std::sync::OnceLock;

mod heap_v341;
pub(crate) use heap_v341::*;
/// Default-on switches with all four explicit off words. Older flags using
/// `env_bool` retain their original `0` / `off` semantics.
pub(crate) fn default_on_flag(asked: Option<&str>) -> bool {
    !asked.map(str::trim).is_some_and(|v| {
        v == "0"
            || v.eq_ignore_ascii_case("off")
            || v.eq_ignore_ascii_case("false")
            || v.eq_ignore_ascii_case("no")
    })
}

/// Read and log once inside the caller's process-wide initializer.
pub(crate) fn env_default_on(var: &str, label: &str) -> bool {
    let on = default_on_flag(std::env::var(var).ok().as_deref());
    tracing::info!(on, "perf: {label} ({var})");
    on
}

#[inline]
pub(crate) fn env_bool(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_on(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var})");
        on
    })
}

/// [`env_bool`] for a switch that is off unless asked for: on only when set
/// to `1`, `on`, `true` or `yes` ([`flag_opted_in`]).
pub(crate) fn env_opt_in(cell: &OnceLock<bool>, var: &str, label: &str) -> bool {
    *cell.get_or_init(|| {
        let on = flag_opted_in(std::env::var_os(var).as_deref());
        tracing::info!(on, "perf: {label} ({var}, off unless 1)");
        on
    })
}

/// Whether an opt-in switch's value turns it on: `1`, `on`, `true` or `yes`,
/// trimmed like [`flag_on`] and case-insensitive. Unset, empty, `0`, `off`
/// and anything else leave it off.
fn flag_opted_in(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_some_and(|v| ["1", "on", "true", "yes"].iter().any(|on| v.eq_ignore_ascii_case(on)))
}

/// Whether a flag's value leaves its optimization on: unset, or anything but
/// `0` / `off`. The value is trimmed first: `set LARP_UPLOAD_ARENA_SHARED=0 ` in a
/// `.cmd` keeps the space, and the switch must still turn the path off.
fn flag_on(value: Option<&std::ffi::OsStr>) -> bool {
    value
        .and_then(|v| v.to_str())
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off"))
}

/// Texture events' upload arenas (`crate::texevents`): one thread makes the
/// next arena while the others wait for it, arenas made and not needed are
/// kept as spares, and the next is made in the background while the current
/// one is in use (`LARP_UPLOAD_ARENA_SHARED`, default on). Off: every
/// thread short of room makes an arena of its own and all but one are let go.
#[inline]
pub(crate) fn upload_arena_shared() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_ARENA_SHARED", "shared texture upload arenas")
}

/// Heaps of placed buffers (`crate::heaps`): one thread at a time makes a
/// heap of a kind and the others short of room wait for it; upload heaps are
/// made ahead in the background when their room runs low
/// (`LARP_HEAP_GROW_ONE`, default on).
#[inline]
pub(crate) fn heap_grow_one() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(
        &ON,
        "LARP_HEAP_GROW_ONE",
        "one heap creation per kind at a time, upload heaps ahead",
    )
}

/// Read-only title textures committed not resident and made resident by the
/// paging queue, the host queues waiting for it (`crate::residency`,
/// `LARP_ASYNC_RESIDENT`, default on).
#[inline]
pub(crate) fn async_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_ASYNC_RESIDENT", "asynchronous residency of new read-only textures")
}

/// Refill spares in the background once a quarter of the arena is used.
#[inline]
pub(crate) fn upload_arena_ahead() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_ARENA_AHEAD", "background texture upload arena refill")
}

/// Retain bounded upload capacity across bursts, subject to memory pressure.
#[inline]
pub(crate) fn upload_heap_retain() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    env_bool(&ON, "LARP_UPLOAD_HEAP_RETAIN", "bounded upload heap reserve")
}

/// Exercise the real cached switches in fresh processes. Remove inherited
/// overrides, then disable one switch at a time to catch crossed wires.
#[cfg(test)]
pub(crate) fn check_default_on<const N: usize>(test: &str, names: [&str; N], read: impl FnOnce() -> [bool; N]) {
    for name in names {
        for value in [None, Some("0"), Some("off"), Some("false"), Some("no"), Some(" OFF ")] {
            if !crate::descriptor::stage::run_isolated_with(test, |cmd| {
                for key in names {
                    cmd.env_remove(key);
                }
                if let Some(value) = value {
                    cmd.env(name, value);
                }
            }) {
                // In the child every switch is either unset or explicitly off.
                assert_eq!(read(), names.map(|key| std::env::var_os(key).is_none()), "{names:?}");
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{flag_on, flag_opted_in};
    use std::ffi::OsStr;

    #[test]
    fn opt_in_switches_need_an_explicit_yes() {
        for (value, on) in [
            (None, false),
            (Some(""), false),
            (Some("0"), false),
            (Some("off"), false),
            (Some("2"), false),
            (Some("1"), true),
            (Some(" 1 "), true),
            (Some("ON"), true),
            (Some("true"), true),
            (Some("Yes\r\n"), true),
        ] {
            assert_eq!(flag_opted_in(value.map(OsStr::new)), on, "{value:?}");
        }
    }

    #[test]
    fn unset_or_other_values_leave_the_optimization_on() {
        assert!(flag_on(None));
        assert!(flag_on(Some(OsStr::new("1"))));
        assert!(flag_on(Some(OsStr::new("on"))));
        assert!(flag_on(Some(OsStr::new(""))));
    }

    #[test]
    fn zero_or_off_turn_it_off_even_with_spaces() {
        for v in ["0", "off", "OFF", "Off", "0 ", " 0", "off ", "\t0\r\n"] {
            assert!(!flag_on(Some(OsStr::new(v))), "{v:?} should turn the flag off");
        }
    }
}
