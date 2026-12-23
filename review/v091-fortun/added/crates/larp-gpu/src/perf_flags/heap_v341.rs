//! Heap V3.4.1 flags from ForthtuN/larp 12a24535251b401ab62cfa182b2a156a067d37fd.
//! The master switch is a Vodka-specific compatibility gate. With it off,
//! all custom policies are inert and native Vodka switches retain their defaults.

use super::flag_on;
use std::sync::OnceLock;

fn heap_switch_on(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        let v = v.trim();
        v == "1" || v.eq_ignore_ascii_case("on") || v.eq_ignore_ascii_case("true")
    })
}

fn heap_opt_in(value: Option<&str>) -> bool {
    heap_tuning() && heap_switch_on(value)
}

// Earlier custom buffer-heap and memory-retention policy experiments.
// Keep upstream RC4 policy when the switch is absent or off.
#[inline]
pub(crate) fn heap_tuning() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_switch_on(std::env::var("LARP_HEAP_TUNING").ok().as_deref());
        tracing::info!(on, "custom heap tuning (LARP_HEAP_TUNING)");
        on
    })
}

/// V2.7 upload-heap churn experiment. Off preserves the V2.6 policy.
/// No shader, descriptor publication or GPU resource-lifetime changes.
#[inline]
pub(crate) fn heap_v27() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v28 = heap_v28();
        let on = heap_tuning() && upload_preparation_enabled(v28, std::env::var("LARP_HEAP_V27").ok().as_deref());
        tracing::info!(on, v28, "heap upload preparation (V2.7 and later)");
        on
    })
}

fn upload_preparation_enabled(v28: bool, v27: Option<&str>) -> bool {
    v28 || heap_switch_on(v27)
}

/// V2.8 extends V2.7 with upload growth coordination and ahead recovery.
/// Explicit opt-in; selecting V2.8 includes all V2.7 paths.
#[inline]
pub(crate) fn heap_v28() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() || heap_opt_in(std::env::var("LARP_HEAP_V28").ok().as_deref());
        tracing::info!(on, "Heap V2.8 upload coordination experiment (LARP_HEAP_V28)");
        on
    })
}

/// Corrected V2.9: V2.8 retention, precreation and worker semantics.
/// The only new active allocator policy is exact-equivalent search pruning.
#[inline]
pub(crate) fn heap_v29() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_opt_in(std::env::var("LARP_HEAP_V29").ok().as_deref());
        tracing::info!(on, "Heap V2.9 corrected (LARP_HEAP_V29)");
        on
    })
}

#[inline]
pub(crate) fn heap_v29_fast_fit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && flag_on(std::env::var_os("LARP_HEAP_V29_FAST_FIT").as_deref());
        tracing::info!(on, "Heap V2.9 pruned heap search (LARP_HEAP_V29_FAST_FIT)");
        on
    })
}

/// Sampled, paired search measurements; independent of the selected allocator.
#[inline]
pub(crate) fn heap_search_diag() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_opt_in(std::env::var("LARP_HEAP_SEARCH_DIAG").ok().as_deref());
        tracing::info!(on, "Heap paired search diagnostics (LARP_HEAP_SEARCH_DIAG)");
        on
    })
}

/// Independent experiments: never silently enable concurrent driver growth.
#[inline]
pub(crate) fn heap_priority_growth() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && heap_opt_in(std::env::var("LARP_HEAP_PRIORITY_GROWTH").ok().as_deref());
        tracing::info!(on, "Heap bounded priority growth (LARP_HEAP_PRIORITY_GROWTH)");
        on
    })
}

#[inline]
pub(crate) fn heap_split_pools() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && heap_opt_in(std::env::var("LARP_HEAP_SPLIT_POOLS").ok().as_deref());
        tracing::info!(on, "Heap independent pool locks (LARP_HEAP_SPLIT_POOLS)");
        on
    })
}

#[inline]
pub(crate) fn heap_lock_diag() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_opt_in(std::env::var("LARP_HEAP_LOCK_DIAG").ok().as_deref());
        tracing::info!(on, "Heap lock attribution diagnostics (LARP_HEAP_LOCK_DIAG)");
        on
    })
}

#[inline]
pub(crate) fn heap_fast_exists() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && flag_on(std::env::var_os("LARP_HEAP_FAST_EXISTS").as_deref());
        tracing::info!(on, "Heap short-circuit existence check (LARP_HEAP_FAST_EXISTS)");
        on
    })
}

#[inline]
pub(crate) fn heap_arena_singleflight() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v29() && heap_v27() && heap_opt_in(std::env::var("LARP_HEAP_ARENA_SINGLEFLIGHT").ok().as_deref());
        tracing::info!(on, "Heap texture arena singleflight (LARP_HEAP_ARENA_SINGLEFLIGHT)");
        on
    })
}

#[inline]
pub(crate) fn heap_arena_diag() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_opt_in(std::env::var("LARP_HEAP_ARENA_DIAG").ok().as_deref());
        tracing::info!(on, "Heap texture arena diagnostics (LARP_HEAP_ARENA_DIAG)");
        on
    })
}

// V3 policies are independent opt-ins. V2.9 remains the default/reference
// when every new policy flag is off, even in a V3 executable.
macro_rules! heap_v30_flag {
    ($name:ident, $env:literal, $description:literal, $requires_v29:expr) => {
        #[inline]
        pub(crate) fn $name() -> bool {
            static ON: OnceLock<bool> = OnceLock::new();
            *ON.get_or_init(|| {
                let on = (!$requires_v29 || heap_v29())
                    && heap_opt_in(std::env::var($env).ok().as_deref());
                tracing::info!(on, $description);
                on
            })
        }
    };
}
heap_v30_flag!(heap_v30_heapfeed, "LARP_HEAP_V30_HEAPFEED", "Heap V3 heapfeed singleflight", true);
heap_v30_flag!(heap_v30_predict, "LARP_HEAP_V30_PREDICT", "Heap V3 predicted backing reserve", true);
heap_v30_flag!(heap_v30_adaptive, "LARP_HEAP_V30_ADAPTIVE", "Heap V3 adaptive reserve retention", true);
heap_v30_flag!(heap_v30_standby, "LARP_HEAP_V30_STANDBY", "Heap V3 adaptive standby", true);
heap_v30_flag!(heap_v30_diag, "LARP_HEAP_V30_DIAG", "Heap V3 source latency diagnostics", false);
heap_v30_flag!(heap_v30_trace, "LARP_HEAP_V30_TRACE", "Heap V3 bounded workload recording", false);

// V3.4.1 prediction refinements are independent opt-ins to V3 prediction.
#[inline]
pub(crate) fn heap_v341_latency() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v30_predict() && heap_opt_in(std::env::var("LARP_HEAP_V341_LATENCY").ok().as_deref());
        tracing::info!(on, "Heap V3.4.1 bounded latency fallback");
        on
    })
}

#[inline]
pub(crate) fn heap_v341_backing_forecast() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v30_predict() && heap_opt_in(std::env::var("LARP_HEAP_V341_BACKING_FORECAST").ok().as_deref());
        tracing::info!(on, "Heap V3.4.1 aggregate backing forecast");
        on
    })
}

// V3.1 diagnostics and recording are independent opt-ins. The existing
// priority-growth switch remains independent of the recorder and diagnostics.
heap_v30_flag!(heap_v31_trace, "LARP_HEAP_V31_TRACE", "Heap V3.1 continuous bounded recording", false);
heap_v30_flag!(heap_v31_diag, "LARP_HEAP_V31_DIAG", "Heap V3.1 low-overhead diagnostics", false);
heap_v30_flag!(heap_v31_growth_diag, "LARP_HEAP_V31_GROWTH_DIAG", "Heap V3.1 growth concurrency diagnostics", false);
heap_v30_flag!(heap_v31_placement_diag, "LARP_HEAP_V31_PLACEMENT_DIAG", "Heap V3.1 native placement diagnostics", false);

// V3.2 policies are separately selectable; the filtered trace requires the
// rolling recorder.
heap_v30_flag!(heap_v32_join_growth, "LARP_HEAP_V32_JOIN_GROWTH", "Heap V3.2 joined upload growth", true);
heap_v30_flag!(heap_v33_batch_diag, "LARP_HEAP_V33_BATCH_DIAG", "Heap V3.3 batched hot-source diagnostics", false);
heap_v30_flag!(heap_v33_cross_growth, "LARP_HEAP_V33_CROSS_GROWTH", "Heap V3.3 optional cross-family growth deferral", true);
heap_v30_flag!(heap_v33_texture_diag, "LARP_HEAP_V33_TEXTURE_DIAG", "Heap V3.3 native texture growth classification", false);
heap_v30_flag!(heap_v33_texture_retention, "LARP_HEAP_V33_TEXTURE_RETENTION", "Heap V3.3 bounded texture block retention", false);

// V3.4 routing options are independent and off by default. The convenience
// switch is equivalent to both directions with the small-pool reserve.
heap_v30_flag!(heap_v34_texture_cross_pool, "LARP_HEAP_V34_TEXTURE_CROSS_POOL", "Heap V3.4 guarded bidirectional texture reuse", false);
heap_v30_flag!(heap_v34_texture_cross_0_to_2, "LARP_HEAP_V34_TEXTURE_CROSS_0_TO_2", "Heap V3.4 ordinary to small texture reuse", false);
heap_v30_flag!(heap_v34_texture_cross_2_to_0, "LARP_HEAP_V34_TEXTURE_CROSS_2_TO_0", "Heap V3.4 small to ordinary texture reuse", false);
heap_v30_flag!(heap_v34_texture_small_reserve, "LARP_HEAP_V34_TEXTURE_SMALL_RESERVE", "Heap V3.4 small texture reserve", false);
heap_v30_flag!(heap_v34_texture_unified_pool, "LARP_HEAP_V34_TEXTURE_UNIFIED_POOL", "Heap V3.4 unified non-RT texture pool", false);

heap_v30_flag!(heap_scratch_empty_card_fastpath, "LARP_HEAP_SCRATCH_EMPTY_CARD_FASTPATH", "Heap scratch empty-card fast path", false);

fn scratch_hold_ms(value: Option<&str>) -> u64 {
    match value.and_then(|v| v.trim().parse::<u64>().ok()) {
        Some(ms @ (250 | 500 | 1000 | 2000)) => ms,
        _ => 0,
    }
}

#[inline]
pub(crate) fn heap_scratch_pressure_hold_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        let ms = if heap_tuning() { scratch_hold_ms(std::env::var("LARP_HEAP_SCRATCH_PRESSURE_HOLD").ok().as_deref()) } else { 0 };
        tracing::info!(ms, "Heap scratch pressure hold (LARP_HEAP_SCRATCH_PRESSURE_HOLD)");
        ms
    })
}

#[inline]
pub(crate) fn heap_v32_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v31_trace() && heap_opt_in(std::env::var("LARP_HEAP_V32_TRACE").ok().as_deref());
        tracing::info!(on, "Heap V3.2 reduced rolling trace");
        on
    })
}

// Placement mode is independent of cross-pool routing and diagnostics.
fn parse_heap_v34_placement(value: Option<&str>) -> u32 {
    match value.unwrap_or("").trim().to_ascii_lowercase().as_str() {
        "1" | "min_memory" => 1,
        "2" | "min_time" => 2,
        "3" | "min_offset" => 3,
        "4" | "bounded8" => 4,
        "5" | "bounded2" => 5,
        "6" | "bounded4" => 6,
        "7" | "bounded16" => 7,
        _ => 0,
    }
}

pub(crate) fn heap_v34_placement() -> u32 {
    static MODE: OnceLock<u32> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = if heap_tuning() { parse_heap_v34_placement(std::env::var("LARP_HEAP_V34_PLACEMENT").ok().as_deref()) } else { 0 };
        tracing::info!(mode, "Heap V3.4 native non-RT placement");
        mode
    })
}

// V3.4.1 is an extension of existing joined optional growth, not a way
// to select a different mandatory-growth policy.
fn parse_heap_v341_precreate(value: Option<&str>) -> u64 {
    match value.map(str::trim) {
        Some("32") => 32 << 20,
        Some("64") => 64 << 20,
        Some("96") => 96 << 20,
        _ => 0,
    }
}

pub(crate) fn heap_v341_precreate() -> u64 {
    static THRESHOLD: OnceLock<u64> = OnceLock::new();
    *THRESHOLD.get_or_init(|| {
        let threshold = if heap_v28_precreate() && heap_v32_join_growth() && !heap_priority_growth() {
            parse_heap_v341_precreate(std::env::var("LARP_HEAP_V341_PRECREATE").ok().as_deref())
        } else { 0 };
        if threshold != 0 { tracing::info!(threshold, "Heap V3.4.1 predicted Upload growth"); }
        threshold
    })
}

// Both worker modes use the same joined Upload allocator. Independent
// opt-ins; no new scheduling or observations on the V3.4 reference path.
#[inline]
pub(crate) fn heap_v341_prediction_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| heap_v341_precreate() != 0 && heap_v341_backing_forecast())
}

pub(crate) fn heap_v341_worker() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v341_prediction_enabled()
            && std::env::var("LARP_HEAP_V341_WORKER").ok().as_deref().is_some_and(|s| s.trim() == "1");
        if on { tracing::info!("Heap V3.4.1 separate prediction worker"); }
        on
    })
}

pub(crate) fn heap_v341_reeval() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v341_prediction_enabled()
            && heap_opt_in(std::env::var("LARP_HEAP_V341_REEVAL").ok().as_deref());
        if on { tracing::info!("Heap V3.4.1 demand-driven prediction reevaluation"); }
        on
    })
}

/// Optional V2.8 preparation of an upload backing heap on the ahead worker.
#[inline]
pub(crate) fn heap_v28_precreate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = heap_v28() && heap_opt_in(std::env::var("LARP_HEAP_V28_PRECREATE").ok().as_deref());
        tracing::info!(on, "Heap V2.8 optional backing-heap preparation (LARP_HEAP_V28_PRECREATE)");
        on
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v341_threshold_is_numeric_mib_not_boolean() {
        for v in [None, Some("0"), Some("1"), Some("on"), Some("128"), Some("bad")] {
            assert_eq!(parse_heap_v341_precreate(v), 0);
        }
        for mib in [32, 64, 96] {
            assert_eq!(parse_heap_v341_precreate(Some(&mib.to_string())), mib << 20);
        }
    }

    #[test]
    fn master_off_keeps_every_custom_policy_off() {
        if heap_tuning() {
            return;
        }
        assert!(!heap_v27() && !heap_v28() && !heap_v29());
        assert!(!heap_v29_fast_fit() && !heap_fast_exists() && !heap_arena_singleflight());
        assert!(!heap_v30_heapfeed() && !heap_v30_predict() && !heap_v30_adaptive() && !heap_v30_standby());
        assert!(!heap_v32_join_growth() && !heap_v33_cross_growth() && !heap_v33_texture_retention());
        assert!(!heap_v34_texture_cross_pool() && !heap_v34_texture_cross_0_to_2() && !heap_v34_texture_cross_2_to_0());
        assert!(!heap_v34_texture_small_reserve() && !heap_v34_texture_unified_pool());
        assert_eq!(heap_v34_placement(), 0);
        assert_eq!(heap_v341_precreate(), 0);
        assert!(!heap_v341_latency() && !heap_v341_backing_forecast() && !heap_v341_worker() && !heap_v341_reeval());
        assert!(!heap_scratch_empty_card_fastpath());
        assert_eq!(heap_scratch_pressure_hold_ms(), 0);
    }

    #[test]
    fn production_profile_activates_required_dependencies() {
        if std::env::var("LARP_HEAP_PROFILE_CI").as_deref() != Ok("1") {
            return;
        }
        assert!(heap_tuning() && heap_v27() && heap_v28() && heap_v28_precreate());
        assert!(heap_v29() && heap_v29_fast_fit() && heap_fast_exists() && heap_arena_singleflight());
        assert!(heap_v30_heapfeed() && heap_v30_predict() && heap_v30_adaptive() && heap_v30_standby());
        assert!(heap_v32_join_growth() && heap_v33_texture_retention() && heap_v33_cross_growth() && heap_v33_batch_diag());
        assert!(heap_v34_texture_cross_0_to_2() && heap_v34_texture_small_reserve());
        assert!(!heap_v34_texture_cross_pool() && !heap_v34_texture_cross_2_to_0() && !heap_v34_texture_unified_pool());
        assert_eq!(heap_v34_placement(), 0);
        assert!(heap_v341_latency() && heap_v341_backing_forecast());
        assert_eq!(heap_v341_precreate(), 64 << 20);
        assert!(heap_v341_prediction_enabled() && heap_v341_worker() && heap_v341_reeval());
        assert!(!heap_priority_growth() && !heap_split_pools());
        assert!(crate::cardmem::perf_5496_enabled());
        assert!(!heap_scratch_empty_card_fastpath());
        assert_eq!(heap_scratch_pressure_hold_ms(), 0);
        assert!(!crate::cardmem::share_pool(), "alias sharing must stay off");
    }

    #[test]
    fn prediction_respects_joined_growth_and_explicit_threshold() {
        let expected = if heap_v28_precreate() && heap_v32_join_growth() && !heap_priority_growth() {
            parse_heap_v341_precreate(std::env::var("LARP_HEAP_V341_PRECREATE").ok().as_deref())
        } else { 0 };
        assert_eq!(heap_v341_precreate(), expected);
        let prediction = expected != 0 && heap_v341_backing_forecast();
        assert_eq!(heap_v341_prediction_enabled(), prediction);
        assert_eq!(heap_v341_worker(), prediction && std::env::var("LARP_HEAP_V341_WORKER").ok().as_deref().is_some_and(|s| s.trim() == "1"));
        assert_eq!(heap_v341_reeval(), prediction && heap_switch_on(std::env::var("LARP_HEAP_V341_REEVAL").ok().as_deref()));
    }
}
