#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

// Matched by #[repr(C)] GrowthObservation and PlacementDiag in texheap.rs.
// Cause: 0 unknown, 1 capacity, 2 fragmentation, 3 unexpected fit despite miss,
// 4 empty selected class, 5 dedicated allocation, 6 alignment-limited gap.
struct GrowthObservation {
    uint64_t pool, heap_flags, request_bytes, alignment, heap_bytes;
    uint64_t eligible_free, largest_aligned_gap, largest_raw_gap, blocks;
    uint64_t budget, usage, trim_bytes, trim_age_ms, trim_reason;
    uint64_t concurrent_requests, cause, heap_us, hr;
    uint64_t other_same_flags_fit_mask, other_incompatible_fit_mask, other_sampled_mask, budget_live;
    uint64_t sampled_budget, sampled_usage, budget_age_ms;
};
static_assert(sizeof(GrowthObservation) == 25 * sizeof(uint64_t), "growth observation ABI");
struct TexturePoolStats {
    uint64_t growth[7], growth_us, growth_bytes, failed;
    uint64_t trims, trimmed_bytes, retained_bytes, retained_age_ms;
    uint64_t retention_admits, retention_hits, retention_denied, retention_releases;
    uint64_t last_trim_bytes, last_trim_age_ms, last_trim_reason;
    // Admission first-failure reasons. Preserve retention_denied as the
    // sum of cap+budget denials, not ordinary history/minimum skips.
    uint64_t retention_denied_cap, retention_denied_budget_cached, retention_denied_budget_live;
    uint64_t retention_denied_budget_unavailable, retention_denied_budget_stale;
    uint64_t retention_skipped_history, retention_skipped_minimum, retention_skipped_already;
    uint64_t retention_released_pressure, retention_released_age, retention_released_force;
};
static_assert(sizeof(TexturePoolStats) == 32 * sizeof(uint64_t), "texture pool stats ABI");
enum class RetentionBudgetResult { Allow, Cached, Live, Unavailable, Stale };
struct TexturePolicy {
    static constexpr uint64_t CAP = 128ull << 20;
    static constexpr uint64_t AGE_MS = 10000;
    static constexpr uint64_t BUDGET_MAX_AGE_MS = 1500;
    bool diag = false, retain = false, placement = false, coordinate = false;
    // Immutable launch-time ceiling, zero means the DXGI budget.
    uint64_t configured_budget = 0;
    std::atomic<uint64_t> protected_bytes{0};
    std::atomic<uint64_t> dedicated_count{0}, dedicated_us{0}, dedicated_bytes{0}, dedicated_failed{0};
    // Direction 0 = ordinary->small, 1 = small->ordinary. Only touched
    // after an actual selected-pool miss with cross-pool fallback enabled.
    std::atomic<uint64_t> cross_attempts[2]{{0},{0}}, cross_hits[2]{{0},{0}};
    std::atomic<uint64_t> cross_busy[2]{{0},{0}}, cross_no_fit[2]{{0},{0}}, cross_failed[2]{{0},{0}};
    std::atomic<uint64_t> cross_reserve_denied[2]{{0},{0}};
    // One writer (shim setup, then maintenance worker), readers never wait.
    // Sequentially consistent atomic fields make the epoch check coherent.
    std::atomic<uint64_t> sample_epoch{0}, sample_budget{0}, sample_usage{0}, sample_time{0};
    static uint64_t clock_ms() {
        return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }
#if D3D12MA_DXGI_1_4
    IDXGIAdapter3* adapter = nullptr;
    ~TexturePolicy() { if (adapter) adapter->Release(); }
    bool sample(uint64_t& budget, uint64_t& usage) const {
        DXGI_QUERY_VIDEO_MEMORY_INFO info = {};
        if (!adapter || FAILED(adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info)))
            return false;
        budget=info.Budget;
        usage=info.CurrentUsage;
        return budget!=0;
    }
#else
    bool sample(uint64_t&, uint64_t&) const { return false; }
#endif
    bool headroom(uint64_t budget, uint64_t usage, uint64_t extra = 0) const {
        if (configured_budget && configured_budget < budget) budget=configured_budget;
        const uint64_t margin = budget/16 > (256ull<<20) ? budget/16 : (256ull<<20);
        // Keep the existing engine target. Admission requires one extra
        // candidate block of headroom; keeping an admitted spare does not.
        // Subtract rather than add, to avoid overflow on unknown limits.
        if (!budget || usage >= budget || budget-usage < margin) return false;
        return budget-usage-margin >= extra;
    }
    void refresh_budget() {
        uint64_t budget=0,usage=0;
        const bool ok=sample(budget,usage);
        sample_epoch.fetch_add(1);
        sample_budget.store(ok ? budget : 0);
        sample_usage.store(ok ? usage : 0);
        sample_time.store(ok ? clock_ms() : 0);
        sample_epoch.fetch_add(1);
    }
    bool read_budget(uint64_t& budget, uint64_t& usage, uint64_t& age) const {
        const auto first=sample_epoch.load();
        if (first&1) return false;
        const auto b=sample_budget.load(), u=sample_usage.load(), t=sample_time.load();
        if (first!=sample_epoch.load() || !t || !b) return false;
        const auto now=clock_ms();
        budget=b; usage=u; age=now>=t ? now-t : UINT64_MAX;
        return true;
    }
    RetentionBudgetResult fresh_headroom_result(uint64_t extra = 0) const {
        uint64_t b=0,u=0,age=0;
        if (!read_budget(b,u,age)) return RetentionBudgetResult::Unavailable;
        if (age>BUDGET_MAX_AGE_MS) return RetentionBudgetResult::Stale;
        return headroom(b,u,extra) ? RetentionBudgetResult::Allow : RetentionBudgetResult::Live;
    }
    bool fresh_headroom(uint64_t extra = 0) const {
        return fresh_headroom_result(extra)==RetentionBudgetResult::Allow;
    }
    bool reserve(uint64_t bytes) {
        auto current = protected_bytes.load(std::memory_order_relaxed);
        while (bytes <= CAP && current <= CAP - bytes) {
            if (protected_bytes.compare_exchange_weak(current,current+bytes,std::memory_order_relaxed))
                return true;
        }
        return false;
    }
    void release(uint64_t bytes) { protected_bytes.fetch_sub(bytes,std::memory_order_relaxed); }
};

extern "C" uint64_t larp_texture_growth_begin();
extern "C" void larp_texture_growth_end(uint64_t token);

// All timings are
// cumulative wall microseconds per shim request, including failed attempts.
struct PlacementDiag {
    uint64_t info_us, allocate_us, pool_wait_us, heap_us, placed_us;
    uint64_t info_calls, allocate_calls, heap_calls, placed_calls;
    uint64_t heap_active_max, heap_overlap_max, placed_active_max, placed_overlap_max;
    uint64_t growth_count, growth_dropped;
    GrowthObservation growth[4];
    // Nanoseconds to retain resolution on ordinary sub-microsecond cuts.
    // Inclusive allocation pool critical sections; not Free or GPU work.
    uint64_t pool_hold_ns;
};
static_assert(sizeof(PlacementDiag) == 116 * sizeof(uint64_t), "PlacementDiag Rust ABI");

namespace placement_diag {
inline thread_local PlacementDiag* current = nullptr;
inline thread_local TexturePolicy* current_policy = nullptr;
inline thread_local GrowthObservation* current_growth = nullptr;
// Low 32 bits: active measured calls. High 32 bits: starts (mod 2^32).
// A single atomic order lets each call count existing and later overlapping
// calls without a lock, even if those later calls finish before it does.
inline std::atomic<uint64_t> driver_state{0};
inline constexpr uint64_t driver_enter = (uint64_t{1} << 32) + 1;
inline uint64_t now_ms() {
    return uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}
inline uint64_t age_ms(uint64_t then, uint64_t now) { return then && now >= then ? now-then : UINT64_MAX; }
inline void observe(const GrowthObservation& o) {
    if (!current) return;
    auto& d = *current;
    if (d.growth_count < 4) {
        d.growth[d.growth_count++] = o;
    } else {
        ++d.growth_dropped;
        unsigned least = 0;
        for (unsigned i=1;i<4;++i)
            if (d.growth[i].heap_us < d.growth[least].heap_us) least=i;
        if (o.heap_us > d.growth[least].heap_us) d.growth[least]=o;
    }
}

struct Request {
    PlacementDiag* previous;
    TexturePolicy* previous_policy;
    explicit Request(PlacementDiag* diag, TexturePolicy* policy = nullptr)
        : previous(current), previous_policy(current_policy) { current = diag; current_policy = policy; }
    ~Request() { current = previous; current_policy = previous_policy; }
};

// Scope the coordination token to the actual native CreateHeap call, not the
// entire texture request or the time waiting to acquire a pool lock.
class NativeGrowth {
    using Clock=std::chrono::steady_clock;
    GrowthObservation* observation;
    uint64_t token=0;
    Clock::time_point start{};
public:
    NativeGrowth(GrowthObservation* observation, bool coordinate) : observation(observation) {
        if (coordinate) token=larp_texture_growth_begin();
        if (observation) start=Clock::now();
    }
    void finish(HRESULT hr) {
        if (observation) {
            observation->heap_us=uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count());
            observation->hr=uint32_t(hr);
            observation=nullptr;
        }
        if (token) { larp_texture_growth_end(token); token=0; }
    }
    ~NativeGrowth() { if (token) larp_texture_growth_end(token); }
    NativeGrowth(const NativeGrowth&)=delete;
    NativeGrowth& operator=(const NativeGrowth&)=delete;
};

class Measure {
    using Clock = std::chrono::steady_clock;
    PlacementDiag* diag;
    uint64_t PlacementDiag::*field;
    Clock::time_point start{};
    bool driver;
    uint64_t entry = 0;
public:
    explicit Measure(uint64_t PlacementDiag::*field,
                     uint64_t PlacementDiag::*calls = nullptr, bool driver = false)
        : diag(current), field(field), driver(driver) {
        if (!diag) return;
        if (calls) ++(diag->*calls);
        if (driver) {
            entry = driver_state.fetch_add(driver_enter, std::memory_order_relaxed);
            const uint64_t active = uint64_t(uint32_t(entry)) + 1;
            auto& maximum = field == &PlacementDiag::heap_us ? diag->heap_active_max : diag->placed_active_max;
            if (active > maximum) maximum = active;
        }
        start = Clock::now();
    }
    Measure(const Measure&) = delete;
    Measure& operator=(const Measure&) = delete;
    void finish() {
        if (!diag) return;
        const auto elapsed = Clock::now() - start;
        const auto duration = field == &PlacementDiag::pool_hold_ns
            ? std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()
            : std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
        if (driver) {
            const uint64_t end = driver_state.fetch_sub(1, std::memory_order_relaxed);
            const uint32_t later = uint32_t(end >> 32) - uint32_t(entry >> 32) - 1;
            const uint64_t overlaps = uint64_t(uint32_t(entry)) + later;
            auto& maximum = field == &PlacementDiag::heap_us ? diag->heap_overlap_max : diag->placed_overlap_max;
            if (overlaps > maximum) maximum = overlaps;
        }
        diag->*field += uint64_t(duration);
        diag = nullptr;
    }
    ~Measure() { finish(); }
};
} // namespace placement_diag
