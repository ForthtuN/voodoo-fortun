// The layer's use of D3D12 Memory Allocator (D3D12MemAlloc.h, D3D12MemAlloc.cpp: AMD's, v3.3.0, as
// released; LICENSE.txt, NOTICES.txt), as C functions for `larp_gpu::texheap`.
//
// A texture is placed in a piece of a heap in one of the allocator's pools. Render and depth
// targets have a separate pool for the lowest resource heap tier. The non-target pools are
// separated by size and alignment.
// The pools have a fixed heap size. That is what keeps the allocator's own budget rule out: in its
// default pools, and in a pool that sizes its heaps itself, an allocation made while the process is
// over the system's budget gets a heap of its own before the heaps there are looked at
// (`CalcAllocationParams`, `AllocateMemory`), so their free space is never taken again and every
// texture is a heap. A pool with a fixed heap size has no such path. Whether a pool may make a heap
// is the caller's word (`grow`).
//
// A small texture is placed on 4 KiB where the host allows it (`on_4k`): at the default alignment
// every texture takes a multiple of 64 KiB, and most streamed textures are smaller than that. The
// allocator asks for it only on its own `CreateResource` path, which would own the texture; here
// the caller's `AllocateMemory` is given the sizes the device answers. These textures have heaps of
// their own: tens of thousands of pieces of a few KiB, taken and given back among pieces of
// megabytes, leave free space in which no large texture fits, and a heap is then made for one with
// hundreds of megabytes free (a drive as a Series S: 12 heaps made so with 600 to 870 MB free).
//
// The piece is the texture's private data, so it goes back to the allocator when the host destroys
// the texture, whoever held it last. It is held through a `Piece` of this file's, which counts what
// each heap of the pools holds: a heap goes back to the system only once it is empty, so the layer
// moves the textures out of the heaps that hold little (`larp_d3d12ma_sparse`,
// `larp_d3d12ma_relocate`, `crate::mips` `compact`), and those heaps empty. (LarpCity PR #5691.)
//
// No exception leaves this file: its functions are called from Rust, and an exception unwound
// across that boundary ends the process. The counts of the heaps grow a map and a vector, which may
// throw `std::bad_alloc` when the process is short of memory, as it is when the card is past its
// budget; each exported function catches what is thrown, gives back what it took (the allocator's
// allocation of a piece not yet held), and answers `E_OUTOFMEMORY` (`E_FAIL` for anything else),
// or for those that answer nothing, the empty answer. (LarpCity PR #5691.)
#include "D3D12MemAlloc.h"
#include "placement_diag.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <shared_mutex>
#include <cstring>
#include <new>
#include <unordered_map>
#include <vector>

// For the tests (`texheap`): the next this many growths of the heaps' counts throw as an
// allocation that fails would. Zero otherwise. (LarpCity PR #5691.)
static std::atomic<int> fail_growths{0};

extern "C" void larp_d3d12ma_fail_growths(int count) { fail_growths = count; }

// Before each growth of the heaps' counts: throws where the tests asked it to.
static void growth() {
    int left = fail_growths.load();
    while (left > 0) {
        if (fail_growths.compare_exchange_weak(left, left - 1)) throw std::bad_alloc();
    }
}

// What `body` answers, or what it threw, as an HRESULT.
template <class Body>
static HRESULT guarded(Body&& body) noexcept {
    try {
        return body();
    } catch (const std::bad_alloc&) {
        return E_OUTOFMEMORY;
    } catch (...) {
        return E_FAIL;
    }
}

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

namespace D3D12MA {
// D3D12MemAlloc.cpp: the TLSF worst-case search narrowed to the lists that can hold the allocation.
extern std::atomic<bool> g_LarpTlsfNarrowSearch;
}

// `larp_d3d12ma_create`'s flags.
static const UINT32 LARP_D3D12MA_INFO_CACHE = 1;
static const UINT32 LARP_D3D12MA_NARROW_SEARCH = 2;

// A description as a key: every field, no padding.
struct InfoKey {
    UINT64 words[6];
    bool operator==(const InfoKey& other) const { return std::memcmp(words, other.words, sizeof words) == 0; }
};

struct InfoKeyHash {
    size_t operator()(const InfoKey& key) const {
        UINT64 h = 0xcbf29ce484222325ull;
        for (UINT64 w : key.words) {
            h ^= w;
            h *= 0x100000001b3ull;
            h ^= h >> 29;
        }
        return static_cast<size_t>(h);
    }
};

static InfoKey key_of(const D3D12_RESOURCE_DESC* d) {
    InfoKey k;
    k.words[0] = static_cast<UINT64>(d->Dimension) | static_cast<UINT64>(d->Layout) << 32;
    k.words[1] = d->Alignment;
    k.words[2] = d->Width;
    k.words[3] = static_cast<UINT64>(d->Height) | static_cast<UINT64>(d->DepthOrArraySize) << 32 |
                 static_cast<UINT64>(d->MipLevels) << 48;
    k.words[4] = static_cast<UINT64>(d->Format) | static_cast<UINT64>(d->Flags) << 32;
    k.words[5] = static_cast<UINT64>(d->SampleDesc.Count) | static_cast<UINT64>(d->SampleDesc.Quality) << 32;
    return k;
}

// The most descriptions kept; past it the cache starts again.
static const size_t INFO_KEPT = 16384;

struct Heaps {
    bool cache = false;
    std::shared_mutex infoLock;
    std::unordered_map<InfoKey, D3D12_RESOURCE_ALLOCATION_INFO, InfoKeyHash> infos;
    D3D12MA::Allocator* allocator;
    // Size-segregated pools to bound external fragmentation:
    // [0] medium non-RT (<= 1 MiB, 64 KiB aligned)       -> block / 2 (16 MiB on 8 GB, 32 MiB on 12+ GB)
    // [1] RT / DS targets (<= block)                      -> block     (32 MiB on 8 GB, 64 MiB on 12+ GB)
    // [2] tiny 4 KiB-aligned non-RT (<= 128 KiB)          -> block / 4 (8 MiB on 8 GB, 16 MiB on 12+ GB)
    // [3] large non-RT (1 MiB < size <= 4 MiB)            -> block / 2 (16 MiB on 8 GB, 32 MiB on 12+ GB)
    // [4] xlarge non-RT (> 4 MiB)                       -> block     (32 MiB on 8 GB, 64 MiB on 12+ GB)
    // In compact mode the xlarge pool still covers a full 4K BC7 mip chain (~21 MiB).
    // With larger blocks, non-RT textures above 16 MiB use dedicated heaps.
    D3D12MA::Pool* pools[5];
    UINT64 block;
    // Each pool's heap size, by pool.
    UINT64 sizes[5];
    TexturePolicy* policy = nullptr;
    bool cross_pool = false;
    UINT32 placement_mode = 0;
    // The bytes of pieces taken in each heap of the pools, by heap.
    // (LarpCity PR #5691.)
    std::mutex lock;
    struct Held {
        UINT64 taken;
        int pool;
    };
    std::unordered_map<ID3D12Heap*, Held> taken;
    // Under lock, including equal-size replacements and actual destruction
    // after GPU retirement. Rejected trial placements never become pieces.
    UINT64 revision[5] = {};
    std::atomic<UINT64> sparse_scan{0};
};

extern "C" void larp_d3d12ma_set_placement(Heaps* heaps, UINT32 mode) {
    heaps->placement_mode = mode <= 7 ? mode : 0;
}

extern "C" BOOL larp_d3d12ma_placement_gap(Heaps* heaps, UINT32 pool, UINT64 alignment, UINT64* gap) {
    if (pool>=5 || !heaps->pools[pool] || !gap || !alignment || (alignment & (alignment-1))) return FALSE;
    return heaps->pools[pool]->LarpGap(1,alignment,gap) ? TRUE : FALSE;
}

static D3D12MA::ALLOCATION_FLAGS placement_strategy(Heaps* heaps, bool target,
    D3D12MA::ALLOCATION_FLAGS baseline) {
    if (target) return baseline;
    switch (heaps->placement_mode) {
        case 1: return D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY;
        case 2: return D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_TIME;
        case 3: return D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_OFFSET;
        case 4: return D3D12MA::ALLOCATION_FLAG_STRATEGY_LARP_BOUNDED;
        case 5: return D3D12MA::ALLOCATION_FLAG_STRATEGY_LARP_BOUNDED2;
        case 6: return D3D12MA::ALLOCATION_FLAG_STRATEGY_LARP_BOUNDED4;
        case 7: return D3D12MA::ALLOCATION_FLAG_STRATEGY_LARP_BOUNDED16;
        default: return baseline;
    }
}

static const UINT64 MEDIUM_MOST = 1ULL << 20;   // 1 MiB
static const UINT64 LARGE_MOST  = 4ULL << 20;   // 4 MiB
static const UINT64 XLARGE_MOST = 16ULL << 20;  // 16 MiB

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

// The pool of a non-committed texture: targets apart, then by 4 KiB
// alignment and size.
static constexpr int pool_for(bool target, bool on_small, UINT64 size) {
    if (target) return 1;
    if (on_small) return 2;
    if (size <= MEDIUM_MOST) return 0;
    if (size <= LARGE_MOST) return 3;
    return 4;
}

// Keep the order reported by the card memory summary in sync with placement.
static_assert(pool_for(false, false, MEDIUM_MOST) == 0);
static_assert(pool_for(true, false, MEDIUM_MOST) == 1);
static_assert(pool_for(false, true, 4096) == 2);
static_assert(pool_for(false, false, LARGE_MOST) == 3);
static_assert(pool_for(false, false, LARGE_MOST + 1) == 4);

// A pool's heap size for pools of `block` bytes.
static UINT64 block_for_pool(UINT64 block, int pool) {
    const UINT64 tiny_block = block >= (16ULL << 20) ? (block / 4) : block;
    const UINT64 med_block  = block >= (16ULL << 20) ? (block / 2) : block;
    const UINT64 sizes[5] = { med_block, block, tiny_block, med_block, block };
    return sizes[pool];
}

// A texture's piece, as its private data: the allocator's allocation, and for a piece of a pool's
// heap its count in `Heaps::taken`, given back with the piece. (LarpCity PR #5691.)
struct Piece final : IUnknown {
    std::atomic<ULONG> refs{1};
    Heaps* heaps;
    D3D12MA::Allocation* allocation;
    ID3D12Heap* heap;
    UINT64 size;
    // The pool it is of; -1: a heap of its own.
    int pool;

    Piece(Heaps* h, D3D12MA::Allocation* a, int p) : heaps(h), allocation(a), heap(a->GetHeap()), size(a->GetSize()), pool(p) {
        if (pool >= 0) {
            std::lock_guard<std::mutex> g(heaps->lock);
            growth();
            Heaps::Held& held = heaps->taken[heap];
            held.taken += size;
            held.pool = pool;
            ++heaps->revision[pool];
        }
    }
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** out) override {
        if (IsEqualIID(riid, IID_IUnknown)) {
            *out = static_cast<IUnknown*>(this);
            AddRef();
            return S_OK;
        }
        *out = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refs; }
    ULONG STDMETHODCALLTYPE Release() override {
        const ULONG left = --refs;
        if (left == 0) {
            if (pool >= 0) {
                std::lock_guard<std::mutex> g(heaps->lock);
                auto it = heaps->taken.find(heap);
                if (it != heaps->taken.end()) {
                    it->second.taken -= (std::min)(it->second.taken, size);
                    if (it->second.taken == 0) heaps->taken.erase(it);
                    ++heaps->revision[pool];
                }
            }
            allocation->Release();
            delete this;
        }
        return left;
    }
};

// The piece holding `allocation`, of `pool`; none where it could not be made (its count in
// `Heaps::taken`, or the piece itself, wanted memory there was not), and the allocation is then
// given back, as nothing holds it. Throws nothing.
static Piece* piece_for(Heaps* heaps, D3D12MA::Allocation* allocation, int pool) noexcept {
    try {
        return new Piece(heaps, allocation, pool);
    } catch (...) {
        // A constructor that throws leaves no count behind: the map's growth is the last step.
        allocation->Release();
        return nullptr;
    }
}

// The piece `texture` holds, with a reference; none for a texture not placed here.
static Piece* piece_of(ID3D12Resource* texture) {
    IUnknown* held = nullptr;
    UINT size = sizeof(held);
    if (FAILED(texture->GetPrivateData(PIECE, &size, &held)) || size != sizeof(held) || !held) return nullptr;
    return static_cast<Piece*>(held);
}

// The allocator and its size-segregated pools of heaps.
static HRESULT create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, UINT32 flags, Heaps** heaps) {
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    Heaps* made = new Heaps();
    made->allocator = nullptr;
    for (D3D12MA::Pool*& pool : made->pools) pool = nullptr;
    made->block = block;
    made->cache = (flags & LARP_D3D12MA_INFO_CACHE) != 0;
    D3D12MA::g_LarpTlsfNarrowSearch.store((flags & LARP_D3D12MA_NARROW_SEARCH) != 0, std::memory_order_relaxed);
    for (int i = 0; i < 5; ++i) made->sizes[i] = block_for_pool(block, i);
    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made->allocator);
    for (int i = 0; SUCCEEDED(hr) && i < 5; ++i) {
        D3D12MA::POOL_DESC pool = {};
        pool.Flags = D3D12MA_RECOMMENDED_POOL_FLAGS;
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        pool.HeapFlags = holds(i == 1) | D3D12MA_RECOMMENDED_HEAP_FLAGS;
        pool.BlockSize = made->sizes[i];
        hr = made->allocator->CreatePool(&pool, &made->pools[i]);
    }
    if (FAILED(hr)) {
        for (D3D12MA::Pool* pool : made->pools)
            if (pool) pool->Release();
        if (made->allocator) made->allocator->Release();
        delete made;
        return hr;
    }
    *heaps = made;
    return S_OK;
}

extern "C" HRESULT larp_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, UINT32 flags, Heaps** heaps) {
    *heaps = nullptr;
    return guarded([&] { return create(device, adapter, block, flags, heaps); });
}

// Before the shim is published. No policy state or extra budget queries in
// the baseline configuration. The allocator's pools own no policy reference.
extern "C" HRESULT larp_d3d12ma_configure_v33(Heaps* heaps, IDXGIAdapter* adapter, UINT32 flags, UINT64 configuredBudget) {
    if (!flags || heaps->policy) return S_OK;
    return guarded([&]() -> HRESULT {
    // Vodka has five size-segregated pools. The opt-in 0/2 route
    // uses existing free space only, with the alternate pool's actual size
    // and reserve floor. Other size classes and RT/DS remain separate.
    bool compatible=false;
    // The source excludes split pools from its other routing experiments.
    // Only the protected forward route is adapted to Vodka's split geometry.
    const bool protectedForward = (flags & (8u|128u)) == (8u|128u) && !(flags & (16u|64u));
    if (protectedForward && heaps->pools[0] && heaps->pools[2]) {
        const auto ordinary=heaps->pools[0]->GetDesc(), small_pool_desc=heaps->pools[2]->GetDesc();
        const auto& a=ordinary.HeapProperties;
        const auto& b=small_pool_desc.HeapProperties;
        compatible=ordinary.BlockSize==heaps->sizes[0] && small_pool_desc.BlockSize==heaps->sizes[2] &&
            ordinary.HeapFlags==small_pool_desc.HeapFlags &&
            ordinary.HeapFlags==(holds(false)|D3D12MA_RECOMMENDED_HEAP_FLAGS) &&
            a.Type==D3D12_HEAP_TYPE_DEFAULT && b.Type==a.Type &&
            a.CPUPageProperty==b.CPUPageProperty && a.MemoryPoolPreference==b.MemoryPoolPreference &&
            a.CreationNodeMask==b.CreationNodeMask && a.VisibleNodeMask==b.VisibleNodeMask &&
            ordinary.Flags==small_pool_desc.Flags && ordinary.MinAllocationAlignment==small_pool_desc.MinAllocationAlignment &&
            ordinary.pProtectedSession==small_pool_desc.pProtectedSession && ordinary.ResidencyPriority==small_pool_desc.ResidencyPriority;
    }
    heaps->cross_pool = compatible;
    // Reserve by itself, or a routing request rejected by compatibility
    // checks, must not activate V33 native policy hooks. Preserve all
    // other bits (including the independent placement experiment).
    if (!(flags & ~(8u|16u|64u|128u)) && !heaps->cross_pool) return S_OK;
    auto* p = new (std::nothrow) TexturePolicy();
    if (!p) {
        heaps->cross_pool = false;
        return E_OUTOFMEMORY;
    }
    p->diag = (flags & 1) != 0;
    p->retain = (flags & 2) != 0;
    p->coordinate = (flags & 4) != 0;
    p->configured_budget = configuredBudget;
#if D3D12MA_DXGI_1_4
    if (adapter && (p->diag || p->retain))
        adapter->QueryInterface(IID_PPV_ARGS(&p->adapter));
#else
    (void)adapter;
#endif
    heaps->policy = p;
    for (UINT i=0;i<5;++i)
        if (heaps->pools[i]) heaps->pools[i]->LarpConfigure(p,i);
    return S_OK;
    });
}

// Return a valid-pool mask; busy pools are skipped without waiting.
extern "C" UINT32 larp_d3d12ma_maintain_v33(Heaps* heaps, TexturePoolStats* stats, BOOL forceTrim, UINT64* protectedBytes) {
    if (!heaps->policy) return 0;
    auto* p=heaps->policy;
    if (p->diag || p->retain) p->refresh_budget();
    UINT32 mask=0;
    for (UINT i=0;i<5;++i)
        if (heaps->pools[i] && heaps->pools[i]->LarpMaintain(&stats[i],forceTrim!=FALSE))
            mask|=1u<<i;
    stats[5].growth[5]=p->dedicated_count.load(std::memory_order_relaxed);
    stats[5].growth_us=p->dedicated_us.load(std::memory_order_relaxed);
    stats[5].growth_bytes=p->dedicated_bytes.load(std::memory_order_relaxed);
    stats[5].failed=p->dedicated_failed.load(std::memory_order_relaxed);
    *protectedBytes=p->protected_bytes.load(std::memory_order_relaxed);
    return mask | (1u<<5);
}

// Test-only consumer. The benchmark is serial and has no maintenance thread,
// so the independently locked pools form a coherent sample between calls.
// NextBlockId is already incremented by CreateBlock, even on failure. In this
// pooled-only workload it counts native heap creation attempts without
// turning on the timing/diagnostic instrumentation in the control arm.
extern "C" void larp_d3d12ma_benchmark_snapshot(Heaps* heaps, UINT64 out[4]) {
    out[0]=out[1]=out[2]=out[3]=0;
    for (auto* pool : heaps->pools) {
        if (!pool) continue;
        UINT64 sample[3]={};
        pool->LarpBenchmarkSnapshot(sample);
        for (unsigned i=0;i<3;++i) out[i]+=sample[i];
    }
    if (heaps->policy) out[3]=heaps->policy->protected_bytes.load(std::memory_order_relaxed);
}

// Cumulative, independently sampled counters; no native pool/driver lock.
extern "C" BOOL larp_d3d12ma_cross_pool_stats(Heaps* heaps, UINT64 out[12]) {
    if (!heaps->cross_pool) return FALSE;
    for (UINT i=0;i<2;++i) {
        auto* p=heaps->policy;
        out[6*i]=p->cross_attempts[i].load(std::memory_order_relaxed);
        out[6*i+1]=p->cross_hits[i].load(std::memory_order_relaxed);
        out[6*i+2]=p->cross_busy[i].load(std::memory_order_relaxed);
        out[6*i+3]=p->cross_no_fit[i].load(std::memory_order_relaxed);
        out[6*i+4]=p->cross_failed[i].load(std::memory_order_relaxed);
        out[6*i+5]=p->cross_reserve_denied[i].load(std::memory_order_relaxed);
    }
    return TRUE;
}

// Tests call only while all allocation workers are at a barrier or idle.
extern "C" void larp_d3d12ma_benchmark_layout(Heaps* heaps, UINT64 out[27]) {
    for (UINT i=0;i<27;++i) out[i]=0;
    for (UINT pool=0;pool<3;++pool)
        if (heaps->pools[pool]) heaps->pools[pool]->LarpBenchmarkLayout(out+9*pool);
}

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// DirectX-Headers exposes the COM return buffer explicitly on Windows GNU.
static D3D12_RESOURCE_ALLOCATION_INFO ask_device(ID3D12Device* device, const D3D12_RESOURCE_DESC* desc) {
    placement_diag::Measure timing(&PlacementDiag::info_us, &PlacementDiag::info_calls);
#if defined(_MSC_VER) || !defined(_WIN32)
    return device->GetResourceAllocationInfo(0, 1, desc);
#else
    D3D12_RESOURCE_ALLOCATION_INFO info;
    return *device->GetResourceAllocationInfo(&info, 0, 1, desc);
#endif
}

// What `desc` takes: kept by description with the cache (answers the device refused are not kept).
static D3D12_RESOURCE_ALLOCATION_INFO allocation_info(Heaps* heaps, ID3D12Device* device,
                                                      const D3D12_RESOURCE_DESC* desc) {
    if (!heaps->cache) return ask_device(device, desc);
    const InfoKey key = key_of(desc);
    {
        std::shared_lock<std::shared_mutex> read(heaps->infoLock);
        auto found = heaps->infos.find(key);
        if (found != heaps->infos.end()) return found->second;
    }
    const D3D12_RESOURCE_ALLOCATION_INFO info = ask_device(device, desc);
    if (info.SizeInBytes == UINT64_MAX) return info;
    try {
        std::unique_lock<std::shared_mutex> write(heaps->infoLock);
        if (heaps->infos.size() >= INFO_KEPT) heaps->infos.clear();
        heaps->infos.emplace(key, info);
    } catch (...) {
        // Not kept: asked again next time.
    }
    return info;
}

// The cache's answer for `desc` against the device's: for the layer's tests.
extern "C" int larp_d3d12ma_info_key_equal(const D3D12_RESOURCE_DESC* a, const D3D12_RESOURCE_DESC* b) {
    return key_of(a) == key_of(b) ? 1 : 0;
}

static HRESULT allocate_memory(Heaps* heaps, const D3D12MA::ALLOCATION_DESC* desc,
                               const D3D12_RESOURCE_ALLOCATION_INFO* info, D3D12MA::Allocation** piece) {
    placement_diag::Measure timing(&PlacementDiag::allocate_us, &PlacementDiag::allocate_calls);
    const HRESULT hr=heaps->allocator->AllocateMemory(desc, info, piece);
    timing.finish();
    // Diagnostic-only, after the selected pool lock was released. Other
    // pools are sampled independently; never claim their state was the same
    // at the original miss, or that size-segregation policy allows reuse.
    auto* d=placement_diag::current;
    if (heaps->policy && heaps->policy->diag && d) {
        for (UINT j=0;j<d->growth_count;++j) {
            auto& o=d->growth[j];
            if (o.request_bytes!=info->SizeInBytes || o.other_sampled_mask || o.pool>=5) continue;
            for (UINT i=0;i<5;++i) {
                if (!heaps->pools[i] || i==o.pool) continue;
                UINT64 gap=0;
                if (!heaps->pools[i]->LarpGap(info->SizeInBytes,info->Alignment,&gap)) continue;
                o.other_sampled_mask|=1ull<<i;
                if (gap>=info->SizeInBytes) {
                    if (UINT64(heaps->pools[i]->GetDesc().HeapFlags)==o.heap_flags)
                        o.other_same_flags_fit_mask|=1ull<<i;
                    else
                        o.other_incompatible_fit_mask|=1ull<<i;
                }
            }
        }
    }
    return hr;
}

static HRESULT create_placed(ID3D12Device* device, ID3D12Heap* heap, UINT64 offset,
                             const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES state,
                             ID3D12Resource** texture) {
    placement_diag::Measure timing(&PlacementDiag::placed_us, &PlacementDiag::placed_calls, true);
    return device->CreatePlacedResource(heap, offset, desc, state, nullptr, IID_PPV_ARGS(texture));
}

// What `desc` takes placed on 4 KiB, where that is allowed and is less than `whole` (what it takes
// at the default alignment): `desc` then names that alignment, as the placed texture's description
// must. Not for a target (the host allows those only the default) nor a texture of several samples.
// A host that cannot place on 4 KiB answers with the default alignment, with a size made larger so
// that it can align the texture itself (vkd3d-proton, where the driver wants more), or with no
// size: each leaves `desc` as it was.
static bool on_4k(Heaps* heaps, ID3D12Device* device, D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_ALLOCATION_INFO* whole) {
    if (whole->SizeInBytes > SMALL_MOST || desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
        return false;
    desc->Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
    const D3D12_RESOURCE_ALLOCATION_INFO on = allocation_info(heaps, device, desc);
    if (on.SizeInBytes != UINT64_MAX && on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT &&
        on.SizeInBytes < whole->SizeInBytes) {
        *whole = on;
        return true;
    }
    desc->Alignment = 0;
    return false;
}

// A texture of `desc` in `state` placed at `piece`, which it holds from then on; the piece is given
// back where it cannot be made. (LarpCity PR #5691.)
static HRESULT made_at(Heaps* heaps, ID3D12Device* device, Piece* piece, const D3D12_RESOURCE_DESC* desc,
                       D3D12_RESOURCE_STATES state, ID3D12Resource** texture) {
    (void)heaps;
    *texture = nullptr;
    HRESULT hr = create_placed(device, piece->heap, piece->allocation->GetOffset(), desc, state, texture);
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, piece);
    // On failure destroy the unsubmitted resource while the piece still pins its heap.
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    }
    piece->Release();
    return hr;
}

static HRESULT finish_placement(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
        D3D12_RESOURCE_STATES state, D3D12MA::Allocation* allocation, int pool,
        ID3D12Resource** texture, UINT32* out_pool) {
    // Record the actual pool in Vodka's Piece, including alternate-pool hits.
    if (heaps->cross_pool && pool >= 0 &&
        allocation->LarpPoolIndex(heaps->policy) != static_cast<UINT>(pool)) {
        allocation->Release();
        return E_ABORT;
    }
    Piece* piece = piece_for(heaps, allocation, pool);
    if (!piece) return E_OUTOFMEMORY;
    HRESULT hr = made_at(heaps, device, piece, desc, state, texture);
    if (SUCCEEDED(hr) && out_pool && pool >= 0) *out_pool = static_cast<UINT>(pool);
    return hr;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `larp_d3d12ma_texture`'s, without the 4.
static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     ID3D12Resource** texture, UINT32* how, UINT32* out_pool) {
    *texture = nullptr;
    *how = 0;
    if (out_pool) *out_pool = 0xFF;
    const bool target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* allocation = nullptr;
    HRESULT hr;
    const UINT64 compact_block = 32ULL << 20;
    const UINT64 committed_over = target || heaps->block <= compact_block ? heaps->block : XLARGE_MOST;
    int pool = -1;
    if (info->SizeInBytes > committed_over || desc->SampleDesc.Count > 1) {
        D3D12MA::ALLOCATION_DESC own = {};
        own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
        own.ExtraHeapFlags = holds(target);
        own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
        hr = allocate_memory(heaps, &own, info, &allocation);
        *how = 2;
    } else {
        pool = pool_for(target, on_small, info->SizeInBytes);
        D3D12MA::ALLOCATION_DESC in = {};
        in.CustomPool = heaps->pools[pool];
        const auto strategy = placement_strategy(heaps,target,D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY);
        const bool cross=heaps->cross_pool && !target && pool==0 &&
            info->SizeInBytes<=heaps->sizes[2] &&
            desc->Dimension!=D3D12_RESOURCE_DIMENSION_BUFFER && desc->SampleDesc.Count==1 &&
            (info->Alignment==D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT ||
             info->Alignment==D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
        if (cross) {
            // First exhaust the selected pool without creating a block.
            // NEVER_ALLOCATE also disables dedicated allocation in
            // CalcAllocationParams. No lock is held across these calls.
            in.Flags=strategy|D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
            hr=allocate_memory(heaps,&in,info,&allocation);
            if (hr==E_OUTOFMEMORY) {
                const int alternate=2;
                const UINT direction=0;
                auto* policy=heaps->policy;
                policy->cross_attempts[direction].fetch_add(1,std::memory_order_relaxed);
                D3D12MA::ALLOCATION_DESC other=in;
                other.CustomPool=heaps->pools[alternate];
                other.Flags|=D3D12MA::ALLOCATION_FLAG_LARP_TRY_EXISTING |
                    D3D12MA::ALLOCATION_FLAG_LARP_SMALL_RESERVE;
                D3D12MA::Allocation* other_piece=nullptr;
                const HRESULT tried=allocate_memory(heaps,&other,info,&other_piece);
                if (SUCCEEDED(tried)) {
                    // A driver refusal or failure to attach PIECE must
                    // not turn a speculative alternative into a failure
                    // of the ordinary placement path.
                    const HRESULT placed=finish_placement(heaps,device,desc,state,other_piece,
                        alternate,texture,out_pool);
                    if (SUCCEEDED(placed)) {
                        policy->cross_hits[direction].fetch_add(1,std::memory_order_relaxed);
                        *how=8; // actual compatible alternate-pool hit
                        return placed;
                    }
                    policy->cross_failed[direction].fetch_add(1,std::memory_order_relaxed);
                } else if (tried==E_PENDING) {
                    policy->cross_busy[direction].fetch_add(1,std::memory_order_relaxed);
                } else if (tried==E_OUTOFMEMORY) {
                    policy->cross_no_fit[direction].fetch_add(1,std::memory_order_relaxed);
                } else if (tried==E_ACCESSDENIED) {
                    // This is a pre-fit floor check, not proof the request
                    // would otherwise have fit an aligned gap.
                    policy->cross_reserve_denied[direction].fetch_add(1,std::memory_order_relaxed);
                } else {
                    policy->cross_failed[direction].fetch_add(1,std::memory_order_relaxed);
                }
            }
            if (FAILED(hr)) {
                // Original mandatory growth path and budget accounting.
                // Never grow the alternate; retry only the primary.
                in.Flags=strategy;
                hr=allocate_memory(heaps,&in,info,&allocation);
                *how=grow ? 0 : 1;
            }
        } else {
            in.Flags = strategy | (grow ? D3D12MA::ALLOCATION_FLAG_NONE : D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE);
            hr = allocate_memory(heaps, &in, info, &allocation);
            if (FAILED(hr) && !grow) {
                in.Flags = strategy;
                hr = allocate_memory(heaps, &in, info, &allocation);
                *how = 1;
            }
        }
    }
    if (FAILED(hr)) return hr;
    return finish_placement(heaps,device,desc,state,allocation,pool,texture,out_pool);
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is the piece's size. With
// `grow` its pool may make a heap for it; without, it is placed in the heaps there are, and only
// where none has room is a heap made all the same (`how` 1: the texture is needed). A texture
// larger than a heap gets a heap of its own (`how` 2). `how` has 4 added for a texture placed on
// 4 KiB, and `saved` is what that took less than the default alignment would have. A texture the
// device said it places on 4 KiB and then does not is placed at the default alignment.
static HRESULT texture_placed(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                              D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                              UINT64* bytes, UINT32* how, UINT64* saved, UINT32* out_pool) {
    D3D12_RESOURCE_DESC desc = *asked;
    const D3D12_RESOURCE_ALLOCATION_INFO whole = allocation_info(heaps, device, &desc);
    if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
    D3D12_RESOURCE_ALLOCATION_INFO info = whole;
    if (on_4k(heaps, device, &desc, &info)) {
        *bytes = info.SizeInBytes;
        if (SUCCEEDED(place(heaps, device, &desc, &info, true, state, grow, texture, how, out_pool))) {
            *how += 4;
            *saved = whole.SizeInBytes - info.SizeInBytes;
            return S_OK;
        }
        desc.Alignment = 0;
    }
    *bytes = whole.SizeInBytes;
    return place(heaps, device, &desc, &whole, false, state, grow, texture, how, out_pool);
}

extern "C" HRESULT larp_d3d12ma_texture_v341(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved, UINT32* out_pool, PlacementDiag* diag) {
    placement_diag::Request request(diag, heaps->policy);
    *texture = nullptr;
    *how = 0;
    *saved = 0;
    *bytes = 0;
    if (out_pool) *out_pool = 0xFF;
    return guarded([&] { return texture_placed(heaps, device, asked, state, grow, texture, bytes, how, saved, out_pool); });
}

extern "C" HRESULT larp_d3d12ma_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved) {
    return larp_d3d12ma_texture_v341(heaps,device,asked,state,grow,texture,bytes,how,saved,nullptr,nullptr);
}

// The bytes of the allocator's heaps of the card's own memory, and those of them in pieces taken (the
// allocator's own counts; no pass over its heaps).
extern "C" void larp_d3d12ma_bytes(Heaps* heaps, UINT64* all, UINT64* taken) {
    D3D12MA::Budget own = {};
    heaps->allocator->GetBudget(&own, nullptr);
    *all = own.Stats.BlockBytes;
    *taken = own.Stats.AllocationBytes;
}

// Where `texture`'s piece lies: its heap (as a number; 0 for a texture with a heap of its own or not
// placed here), the bytes taken in that heap, and the heap's size. (LarpCity PR #5691.)
extern "C" void larp_d3d12ma_where(Heaps* heaps, ID3D12Resource* texture, UINT64* heap, UINT64* taken, UINT64* size) {
    *heap = 0;
    *taken = 0;
    *size = 0;
    Piece* piece = piece_of(texture);
    if (!piece) return;
    // A lock that cannot be taken answers as for a texture not placed here.
    guarded([&]() -> HRESULT {
        if (piece->pool >= 0) {
            std::lock_guard<std::mutex> g(heaps->lock);
            auto it = heaps->taken.find(piece->heap);
            *heap = reinterpret_cast<UINT64>(piece->heap);
            *taken = it == heaps->taken.end() ? 0 : it->second.taken;
            *size = heaps->sizes[piece->pool];
        }
        return S_OK;
    });
    piece->Release();
}

// Supplemental results for the synchronous texheap calls. Keep their ABI
// intact. Each caller (submission or worker) copies its own snapshot before
// another scan. No resource or allocator pointers escape in the snapshot.
struct SparseStats {
    UINT64 pooled, taken, page;
    UINT64 revisions[64]; // one per returned heap, up to mips::COMPACT_HEAPS
};
static thread_local SparseStats last_sparse;
extern "C" BOOL larp_d3d12ma_sparse_stats(UINT64* pooled, UINT64* taken, UINT64* page, UINT64* revisions, UINT64 count) noexcept {
    if (count > 64) return FALSE;
    *pooled = last_sparse.pooled;
    *taken = last_sparse.taken;
    *page = last_sparse.page;
    std::copy_n(last_sparse.revisions, count, revisions);
    return TRUE;
}

struct PoolSpace {
    UINT64 pooled, taken, elsewhere, revision;
    bool sparse;
    constexpr bool movable() const { return sparse && elsewhere != 0; }
};
static_assert(!PoolSpace{100, 20, 0, 0, true}.movable());
static_assert(!PoolSpace{100, 80, 20, 0, false}.movable());
static_assert(PoolSpace{200, 100, 20, 0, true}.movable());

// The last page can be short. Keep it separate so a permanently blocked
// prefix cannot consume the refusal budget again before the tail is tried.
extern "C" UINT64 larp_d3d12ma_sparse_page(UINT64 scan, UINT64 count, UINT64 cap) noexcept {
    if (!cap || count <= cap) return 0;
    return scan % (1 + (count - 1) / cap);
}

// JamesCicada #1675 and hodenbaer #1580. Only a pool with both a sparse
// source and space in a fuller heap can contribute to the fragmentation
// gate. Empty retained heaps are absent from taken and cannot absorb moves.
extern "C" void larp_d3d12ma_sparse(Heaps* heaps, UINT64 most, UINT64* sparse, UINT64 cap, UINT64* count, UINT64* free) {
    *count = 0;
    *free = 0;
    last_sparse = {};
    guarded([&]() -> HRESULT {
        struct Candidate { UINT64 taken, heap; int pool; };
        std::vector<Candidate> found;
        PoolSpace pools[5] = {};
        {
            std::lock_guard<std::mutex> g(heaps->lock);
            for (const auto& [heap, held] : heaps->taken) {
                if (held.pool == 1) continue; // Targets never move.
                auto& pool = pools[held.pool];
                const UINT64 size = heaps->sizes[held.pool];
                pool.pooled += size;
                pool.taken += held.taken;
                pool.revision = heaps->revision[held.pool];
                if (held.taken * 1000 <= size * most) {
                    growth();
                    found.push_back({held.taken, reinterpret_cast<UINT64>(heap), held.pool});
                    pool.sparse = true;
                } else {
                    pool.elsewhere += size - (std::min)(held.taken, size);
                }
            }
        }
        std::sort(found.begin(), found.end(), [](const Candidate& a, const Candidate& b) {
            return a.taken < b.taken || (a.taken == b.taken && a.heap < b.heap);
        });
        for (const auto& pool : pools) {
            if (!pool.movable()) continue;
            *free += pool.elsewhere;
            last_sparse.pooled += pool.pooled;
            last_sparse.taken += pool.taken;
        }
        // Page only eligible sources. Preserve the diagnostic list when
        // no pool has room (Rust requires nonzero free space to proceed).
        if (*free) {
            found.erase(std::remove_if(found.begin(), found.end(), [&](const Candidate& c) {
                return !pools[c.pool].movable();
            }), found.end());
        }
        if (cap && found.size() > cap) {
            const auto scan = heaps->sparse_scan.fetch_add(1, std::memory_order_relaxed);
            last_sparse.page = larp_d3d12ma_sparse_page(scan, found.size(), cap);
        }
        for (UINT64 i = last_sparse.page * cap; i < found.size() && *count < cap; ++i) {
            const auto& c = found[i];
            if (*count < 64) last_sparse.revisions[*count] = pools[c.pool].revision;
            sparse[(*count)++] = c.heap;
        }
        return S_OK;
    });
}

// Only the two expected allocator outcomes are safe to remember.
// Everything else (including driver OOM during resource creation) retries.
enum class Refusal : UINT32 { Other = 0, NoFit = 1, Rejected = 2 };
static thread_local Refusal last_refusal;
extern "C" UINT32 larp_d3d12ma_last_refusal() noexcept {
    return static_cast<UINT32>(last_refusal);
}

static constexpr bool fuller(UINT64 there, UINT64 here) { return here != 0 && there > here; }
static_assert(!fuller(10, 10) && !fuller(0, 10) && fuller(11, 10));

// A texture like `old` (its description and pool) in `state`, placed in the free space of a heap
// there is that holds more than `old`'s heap holds: no heap is made for it. `old` is left as it is;
// the caller copies it into the new texture and lets it go. Fails (E_FAIL) where there is no such
// place, or `old` was not placed in a pool's heap. (LarpCity PR #5691.)
static HRESULT relocate(Heaps* heaps, ID3D12Device* device, ID3D12Resource* old, D3D12_RESOURCE_STATES state,
                       ID3D12Resource** texture, UINT64* bytes, UINT32* out_pool, UINT64* requested,
                       Refusal& refusal) {
    Piece* from = piece_of(old);
    if (!from) return E_FAIL;
    const int pool = from->pool;
    ID3D12Heap* const old_heap = from->heap;
    if (requested) *requested = from->size;
    from->Release();
    if (pool < 0 || pool == 1) return E_FAIL;
#if defined(_MSC_VER) || !defined(_WIN32)
    const D3D12_RESOURCE_DESC desc = old->GetDesc();
#else
    D3D12_RESOURCE_DESC desc;
    old->GetDesc(&desc);
#endif
    const D3D12_RESOURCE_ALLOCATION_INFO info = allocation_info(heaps, device, &desc);
    if (info.SizeInBytes == UINT64_MAX || info.SizeInBytes == 0) return E_FAIL;
    D3D12MA::ALLOCATION_DESC in = {};
    in.CustomPool = heaps->pools[pool];
    in.Flags = placement_strategy(heaps,false,D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_MEMORY) | D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE;
    D3D12MA::Allocation* allocation = nullptr;
    HRESULT hr = allocate_memory(heaps, &in, &info, &allocation);
    if (FAILED(hr)) {
        if (hr == E_OUTOFMEMORY) refusal = Refusal::NoFit; // NEVER_ALLOCATE
        return hr;
    }
    // Only into a heap that holds more than the one it leaves, or the move frees nothing.
    bool denser = false;
    try {
        if (allocation->GetHeap() != old_heap) {
            std::lock_guard<std::mutex> g(heaps->lock);
            auto at = heaps->taken.find(allocation->GetHeap());
            auto was = heaps->taken.find(old_heap);
            const UINT64 there = at == heaps->taken.end() ? 0 : at->second.taken;
            const UINT64 here = was == heaps->taken.end() ? 0 : was->second.taken;
            denser = fuller(there, here);
        }
    } catch (...) {
        // Nothing holds the allocation yet.
        allocation->Release();
        throw;
    }
    if (!denser) {
        refusal = Refusal::Rejected;
        allocation->Release();
        return E_FAIL;
    }
    *bytes = allocation->GetSize();
    return finish_placement(heaps, device, &desc, state, allocation, pool, texture, out_pool);
}

extern "C" HRESULT larp_d3d12ma_relocate_v341(Heaps* heaps, ID3D12Device* device, ID3D12Resource* old,
                                         D3D12_RESOURCE_STATES state, ID3D12Resource** texture, UINT64* bytes,
                                         UINT32* out_pool, UINT64* requested, PlacementDiag* diag) {
    placement_diag::Request request(diag, heaps->policy);
    *texture = nullptr;
    *bytes = 0;
    if (out_pool) *out_pool = 0xFF;
    if (requested) *requested = 0;
    Refusal refusal = Refusal::Other;
    HRESULT hr = guarded([&] { return relocate(heaps, device, old, state, texture, bytes, out_pool, requested, refusal); });
    last_refusal = refusal;
    if (FAILED(hr)) *bytes = 0;
    return hr;
}

extern "C" HRESULT larp_d3d12ma_relocate(Heaps* heaps, ID3D12Device* device, ID3D12Resource* old,
                                         D3D12_RESOURCE_STATES state, ID3D12Resource** texture, UINT64* bytes) {
    return larp_d3d12ma_relocate_v341(heaps,device,old,state,texture,bytes,nullptr,nullptr,nullptr);
}

// The pools' heaps: their count and bytes (a pass over them, for a line said now and then). What
// `larp_d3d12ma_bytes` counts beyond these bytes is in heaps of one texture.
// Also return [block bytes, allocated bytes] for each pool in this same pass.
extern "C" void larp_d3d12ma_blocks(Heaps* heaps, UINT64* count, UINT64* bytes, UINT64 pools[5][2]) {
    static_assert(sizeof(heaps->pools) / sizeof(heaps->pools[0]) == 5);
    *count = 0;
    *bytes = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
        (*pools)[0] = s.BlockBytes;
        (*pools)[1] = s.AllocationBytes;
        ++pools;
    }
}

// Test-only cleanup, after all resources have been released.
extern "C" void larp_d3d12ma_destroy(Heaps* heaps) {
    if (!heaps) return;
    for (auto* pool : heaps->pools) if (pool) pool->Release();
    if (heaps->allocator) heaps->allocator->Release();
    delete heaps->policy;
    delete heaps;
}
