//! Host textures for the textures the title places, cut from heaps that
//! stay.
//!
//! A committed texture is an allocation of the graphics kernel's on
//! Microsoft's runtime, and the title places textures by the thousand a
//! second while it streams: a capture of a drive had 171,774 of them in
//! 150 s at 0.31 ms each on the title's render thread, 72% of the time of
//! its long frames. A texture placed in a heap that
//! is there already asks the kernel for nothing.
//!
//! The heaps and their pieces are D3D12 Memory Allocator's (`d3d12ma/`,
//! built by `build.rs`). The shim keeps separate pools by size and use,
//! and takes a piece back when the host destroys the texture placed in it
//! (the piece is the texture's private data).
//!
//! Whether a heap may be made for a texture is the budget's word
//! (`crate::cardmem::may_grow`): while the card's use with one more heap is
//! at or under the target, it may; from there a texture takes free space of
//! the heaps there are, which `crate::mips` holds free by dropping kept
//! textures. A texture that finds no room there has a heap made all the
//! same, counted: it is one the title shows. A texture larger than a heap
//! has a heap of its own, counted.
//!
//! A texture that takes 128 KiB or less at the default 64 KiB is placed
//! on 4 KiB instead where the host allows it and it then takes less
//! (`d3d12ma/shim.cpp` `on_4k`): the title streams tens of thousands of
//! textures smaller than 64 KiB, and at the default each takes that. They
//! have heaps of their own, so that their coming and going leaves the
//! larger textures' heaps whole spaces.
//! Counted with the budget's line (`crate::cardmem`).
//!
//! The layer lets a texture go only once the submissions that name
//! it have finished, so a piece is not taken again while the card may use
//! it. A piece holds what the texture before it held: the levels a
//! placement shows are uploaded before they are read
//! (`crate::texevents`).

use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DESC, D3D12_RESOURCE_STATES, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};
use windows::core::{HRESULT, Interface};

unsafe extern "C" {
    fn larp_d3d12ma_create(device: *mut c_void, adapter: *mut c_void, block: u64, flags: u32, heaps: *mut *mut c_void) -> HRESULT;
    fn larp_d3d12ma_configure_v33(heaps: *mut c_void, adapter: *mut c_void, flags: u32, configured_budget: u64) -> HRESULT;
    fn larp_d3d12ma_set_placement(heaps: *mut c_void, mode: u32);
    fn larp_d3d12ma_cross_pool_stats(heaps: *mut c_void, out: *mut u64) -> i32;
    fn larp_d3d12ma_maintain_v33(
        heaps: *mut c_void, stats: *mut TexturePoolStats, force_trim: i32,
        protected_bytes: *mut u64,
    ) -> u32;
    fn larp_d3d12ma_texture_v341(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
        pool: *mut u32,
        diag: *mut PlacementDiag,
    ) -> HRESULT;
    #[cfg(test)]
    fn larp_d3d12ma_texture(
        heaps: *mut c_void,
        device: *mut c_void,
        desc: *const D3D12_RESOURCE_DESC,
        state: i32,
        grow: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        how: *mut u32,
        saved: *mut u64,
    ) -> HRESULT;
    fn larp_d3d12ma_bytes(heaps: *mut c_void, all: *mut u64, taken: *mut u64);
    fn larp_d3d12ma_blocks(heaps: *mut c_void, count: *mut u64, bytes: *mut u64, pools: *mut [u64; 2]);
    // LarpCity PR #5691: heap compaction.
    fn larp_d3d12ma_where(heaps: *mut c_void, texture: *mut c_void, heap: *mut u64, taken: *mut u64, size: *mut u64);
    fn larp_d3d12ma_sparse(heaps: *mut c_void, most: u64, sparse: *mut u64, cap: u64, count: *mut u64, free: *mut u64);
    fn larp_d3d12ma_relocate_v341(
        heaps: *mut c_void,
        device: *mut c_void,
        old: *mut c_void,
        state: i32,
        texture: *mut *mut c_void,
        bytes: *mut u64,
        pool: *mut u32,
        requested: *mut u64,
        diag: *mut PlacementDiag,
    ) -> HRESULT;
    #[cfg(test)]
    fn larp_d3d12ma_info_key_equal(a: *const D3D12_RESOURCE_DESC, b: *const D3D12_RESOURCE_DESC) -> i32;
}

// Native RAII calls these only during actual CreateHeap/CreateHeap1. The
// coordination policy itself is independently gated by growth_v33.
#[unsafe(no_mangle)]
extern "C" fn larp_texture_growth_begin() -> u64 {
    crate::heaps::growth_v33::texture_begin_token()
}

#[unsafe(no_mangle)]
extern "C" fn larp_texture_growth_end(token: u64) {
    crate::heaps::growth_v33::texture_end_token(token);
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct GrowthObservation {
    pool: u64, heap_flags: u64, request_bytes: u64, alignment: u64, heap_bytes: u64,
    eligible_free: u64, largest_aligned_gap: u64, largest_raw_gap: u64, blocks: u64,
    budget: u64, usage: u64, trim_bytes: u64, trim_age_ms: u64, trim_reason: u64,
    concurrent_requests: u64, cause: u64, heap_us: u64, hr: u64,
    other_same_flags_fit_mask: u64, other_incompatible_fit_mask: u64, other_sampled_mask: u64,
    budget_live: u64,
    sampled_budget: u64, sampled_usage: u64, budget_age_ms: u64,
}
const _: () = assert!(size_of::<GrowthObservation>() == 25 * size_of::<u64>());

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct TexturePoolStats {
    growth: [u64; 7], growth_us: u64, growth_bytes: u64, failed: u64,
    trims: u64, trimmed_bytes: u64, retained_bytes: u64, retained_age_ms: u64,
    retention_admits: u64, retention_hits: u64, retention_denied: u64, retention_releases: u64,
    last_trim_bytes: u64, last_trim_age_ms: u64, last_trim_reason: u64,
    retention_denied_cap: u64, retention_denied_budget_cached: u64, retention_denied_budget_live: u64,
    retention_denied_budget_unavailable: u64, retention_denied_budget_stale: u64,
    retention_skipped_history: u64, retention_skipped_minimum: u64, retention_skipped_already: u64,
    retention_released_pressure: u64, retention_released_age: u64, retention_released_force: u64,
}
const _: () = assert!(size_of::<TexturePoolStats>() == 32 * size_of::<u64>());
impl TexturePoolStats {
    fn budget_denied(&self)->u64 {
        self.retention_denied_budget_cached+self.retention_denied_budget_live+
            self.retention_denied_budget_unavailable+self.retention_denied_budget_stale
    }
}

// Keep in sync with d3d12ma/placement_diag.h. The pool wait and native heap
// call are nested inside AllocateMemory, not additional exclusive costs.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct PlacementDiag {
    info_us: u64,
    allocate_us: u64,
    pool_wait_us: u64,
    heap_us: u64,
    placed_us: u64,
    info_calls: u64,
    allocate_calls: u64,
    heap_calls: u64,
    placed_calls: u64,
    heap_active_max: u64,
    heap_overlap_max: u64,
    placed_active_max: u64,
    placed_overlap_max: u64,
    growth_count: u64,
    growth_dropped: u64,
    growth: [GrowthObservation; 4],
    pool_hold_ns: u64,
}
const _: () = assert!(size_of::<PlacementDiag>() == 116 * size_of::<u64>());

const PLACEMENT_MIN_US: u64 = 5_000;
const PLACEMENT_CAPACITY: usize = 32;
static PLACEMENT_LOST: AtomicU64 = AtomicU64::new(0);
static PLACEMENT_EVENTS: Mutex<[Option<PlacementEvent>; PLACEMENT_CAPACITY]> =
    Mutex::new([None; PLACEMENT_CAPACITY]);

// Exact completed-request counters within published TLS batches. No global
// atomic RMW on each ordinary texture request. Histograms are upper bounds
// in microseconds, and the outer successful scope ends at CPU return (not
// upload completion, a GPU fence, or first sampling by a draw).
const REQUEST_BATCH: u64 = 64;
const REQUEST_BUCKETS: usize = 24;
#[derive(Default)]
struct RequestTotals {
    requests:u64, successes:u64, requested_bytes:u64, successful_bytes:u64, unknown_bytes:u64,
    native_samples:u64, native_us:u64, native_max:u64, outer_success_us:u64, outer_success_max:u64,
    heap_calls:u64, heap_us:u64,
    native_hist:[u64;REQUEST_BUCKETS], outer_hist:[u64;REQUEST_BUCKETS],
}
fn request_bucket(us:u64) -> usize {
    // bucket 0 <=1 us, bucket 1 <=2 us, etc.; last bucket open-ended.
    (u64::BITS-us.saturating_sub(1).leading_zeros()).min((REQUEST_BUCKETS-1) as u32) as usize
}
fn request_percentile(hist:&[u64;REQUEST_BUCKETS], numerator:u64, denominator:u64) -> u64 {
    let total=hist.iter().sum::<u64>();
    if total==0 {return 0;}
    let rank=total.saturating_mul(numerator).div_ceil(denominator);
    let mut cumulative=0;
    for (i,n) in hist.iter().enumerate() {
        cumulative+=n;
        if cumulative>=rank {return if i==REQUEST_BUCKETS-1 {u64::MAX}else{1u64<<i};}
    }
    0
}
struct PublishedRequests {
    counters:[AtomicU64;10],
    native_max:AtomicU64, outer_max:AtomicU64,
    native_hist:[AtomicU64;REQUEST_BUCKETS], outer_hist:[AtomicU64;REQUEST_BUCKETS],
}
impl PublishedRequests {
    const fn new()->Self {Self {
        counters:[const {AtomicU64::new(0)};10],
        native_max:AtomicU64::new(0),outer_max:AtomicU64::new(0),
        native_hist:[const {AtomicU64::new(0)};REQUEST_BUCKETS],
        outer_hist:[const {AtomicU64::new(0)};REQUEST_BUCKETS],
    }}
    fn publish(&self,t:&RequestTotals) {
        let values=[t.requests,t.successes,t.requested_bytes,t.successful_bytes,t.unknown_bytes,
            t.native_samples,t.native_us,t.outer_success_us,t.heap_calls,t.heap_us];
        for (c,n) in self.counters.iter().zip(values) {if n!=0 {c.fetch_add(n,Relaxed);}}
        self.native_max.fetch_max(t.native_max,Relaxed);
        self.outer_max.fetch_max(t.outer_success_max,Relaxed);
        for (c,n) in self.native_hist.iter().zip(t.native_hist) {if n!=0 {c.fetch_add(n,Relaxed);}}
        for (c,n) in self.outer_hist.iter().zip(t.outer_hist) {if n!=0 {c.fetch_add(n,Relaxed);}}
    }
    fn report(&self,source:&'static str) {
        let [requests,successes,requested_bytes,successful_bytes,unknown_bytes,native_samples,native_us,
            outer_success_us,heap_calls,heap_us]=self.counters.each_ref().map(|n|n.load(Relaxed));
        if requests==0 {return;}
        let native=self.native_hist.each_ref().map(|n|n.load(Relaxed));
        let outer=self.outer_hist.each_ref().map(|n|n.load(Relaxed));
        let growth_per_gib=if requested_bytes!=0 {heap_calls as f64*(1u64<<30) as f64/requested_bytes as f64}else{0.0};
        tracing::info!(source,requests,successes,failures=requests.saturating_sub(successes),
            requested_bytes,successful_bytes,unknown_request_sizes=unknown_bytes,
            native_samples,native_us,native_max_us=self.native_max.load(Relaxed),
            native_p95_us_upper=request_percentile(&native,95,100),
            native_p99_us_upper=request_percentile(&native,99,100),
            native_p999_us_upper=request_percentile(&native,999,1000),
            cpu_return_success_samples=outer.iter().sum::<u64>(),
            cpu_return_success_us=outer_success_us,cpu_return_success_max_us=self.outer_max.load(Relaxed),
            cpu_return_success_p95_us_upper=request_percentile(&outer,95,100),
            cpu_return_success_p99_us_upper=request_percentile(&outer,99,100),
            cpu_return_success_p999_us_upper=request_percentile(&outer,999,1000),
            heap_calls,heap_us,native_heap_calls_per_gib_known_request_bytes=growth_per_gib,
            tls_batch=REQUEST_BATCH,"heap_v33 texture request cumulative (batched lower bounds; CPU return, not GPU ready)");
    }
}
static REQUEST_TOTALS:[PublishedRequests;2]=[const {PublishedRequests::new()};2];
#[derive(Default)]
struct RequestBatches([RequestTotals;2]);
impl RequestBatches {
    fn flush(&mut self,source:usize) {
        let t=std::mem::take(&mut self.0[source]);
        if t.requests!=0 {REQUEST_TOTALS[source].publish(&t);}
    }
    fn add(&mut self,source:usize,requested:u64,success:bool,successful:u64,
        native:Option<u64>,outer:u64,heap_calls:u64,heap_us:u64) {
        let t=&mut self.0[source];
        t.requests+=1;
        t.requested_bytes+=requested;
        t.unknown_bytes+=u64::from(requested==0);
        if success {
            t.successes+=1;
            t.successful_bytes+=successful;
            t.outer_success_us+=outer;
            t.outer_success_max=t.outer_success_max.max(outer);
            t.outer_hist[request_bucket(outer)]+=1;
        }
        if let Some(native)=native {
            t.native_samples+=1;
            t.native_us+=native;
            t.native_max=t.native_max.max(native);
            t.native_hist[request_bucket(native)]+=1;
        }
        t.heap_calls+=heap_calls;
        t.heap_us+=heap_us;
        if t.requests>=REQUEST_BATCH {self.flush(source);}
    }
}
impl Drop for RequestBatches {
    fn drop(&mut self) {self.flush(0);self.flush(1);}
}
thread_local! {
    static REQUEST_BATCHES:std::cell::RefCell<RequestBatches>=std::cell::RefCell::new(RequestBatches::default());
}
struct TextureRequestProbe {
    source:usize,began:Instant,requested:u64,successful:u64,success:bool,
    native:Option<u64>,heap_calls:u64,heap_us:u64,
}
impl TextureRequestProbe {
    fn new(source:usize,requested:u64)->Option<Self> {
        crate::perf_flags::heap_v33_texture_diag().then(||Self {
            source,began:Instant::now(),requested,successful:0,success:false,native:None,heap_calls:0,heap_us:0,
        })
    }
    fn observe(&mut self,probe:&PlacementProbe,ended:Instant,bytes:u64) {
        self.native=Some(ended.saturating_duration_since(probe.began).as_micros() as u64);
        self.heap_calls=probe.diag.heap_calls;
        self.heap_us=probe.diag.heap_us;
        if bytes!=0 {self.requested=bytes;}
    }
    fn success(&mut self,bytes:u64) {self.success=true;self.successful=bytes;}
}
impl Drop for TextureRequestProbe {
    fn drop(&mut self) {
        let outer=self.began.elapsed().as_micros() as u64;
        let _=REQUEST_BATCHES.try_with(|b| {
            if let Ok(mut b)=b.try_borrow_mut() {
                b.add(self.source,self.requested,self.success,self.successful,self.native,outer,self.heap_calls,self.heap_us);
            }
        });
    }
}

#[derive(Clone, Copy)]
struct PlacementEvent {
    source: &'static str,
    began: Instant,
    ended: Instant,
    frame: u64,
    end_frame: u64,
    thread: u32,
    native_us: u64,
    bytes: u64,
    how: u32,
    pool: u32,
    hr: i32,
    diag: PlacementDiag,
}

struct PlacementProbe {
    began: Instant,
    frame: u64,
    diag: PlacementDiag,
}

impl PlacementProbe {
    fn new() -> Option<Self> {
        (crate::perf_flags::heap_v31_placement_diag() || crate::perf_flags::heap_v33_texture_diag()).then(|| Self {
            began: Instant::now(),
            frame: crate::frame::current(),
            diag: PlacementDiag::default(),
        })
    }

    fn out(probe: &mut Option<Self>) -> *mut PlacementDiag {
        probe.as_mut().map_or(std::ptr::null_mut(), |p| &mut p.diag)
    }

    fn complete(self, ended: Instant, source: &'static str, bytes: u64, how: u32, pool: u32, hr: HRESULT) {
        let native_us = ended.saturating_duration_since(self.began).as_micros() as u64;
        if native_us < PLACEMENT_MIN_US && self.diag.growth_count==0 {
            return;
        }
        let event = PlacementEvent {
            source, began: self.began, ended, frame: self.frame,
            end_frame: crate::frame::current(),
            // SAFETY: reads the current OS thread ID.
            thread: unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() },
            native_us, bytes, how, pool, hr: hr.0, diag: self.diag,
        };
        match PLACEMENT_EVENTS.try_lock() {
            Ok(mut events) => {
                if let Some(slot) = events.iter_mut().find(|e| e.is_none()) {
                    *slot = Some(event);
                    return;
                }
                // Retain the longest requests if a burst fills the buffer.
                if let Some(slot) = events.iter_mut().min_by_key(|e| e.map_or((false,0), |e| (e.diag.growth_count!=0,e.native_us)))
                    && slot.is_some_and(|e| (e.diag.growth_count!=0,e.native_us)<(event.diag.growth_count!=0,native_us))
                {
                    *slot = Some(event);
                }
                PLACEMENT_LOST.fetch_add(1, Relaxed);
            }
            Err(_) => { PLACEMENT_LOST.fetch_add(1, Relaxed); }
        }
    }
}

/// Periodic report independent of the CPUFlow stream diagnostic flag.
/// Buffering is bounded and never waits on the placement path.
pub(crate) fn report_placement_diag() {
    let texture_diag=crate::perf_flags::heap_v33_texture_diag();
    if (crate::perf_flags::heap_v34_texture_cross_pool() ||
        crate::perf_flags::heap_v34_texture_cross_0_to_2() ||
        crate::perf_flags::heap_v34_texture_cross_2_to_0())
        && let Some(Some(allocator))=ALLOCATOR.get()
    {
        let mut counters=[0u64;12];
        // SAFETY: published allocator lives for the process; native getter
        // samples atomics only and writes at most twelve u64s.
        if unsafe {larp_d3d12ma_cross_pool_stats(allocator.raw,counters.as_mut_ptr())}!=0 {
            for (direction,values) in ["ordinary_to_small","small_to_ordinary"].into_iter().zip(counters.chunks_exact(6)) {
                tracing::info!(direction,attempts=values[0],hits=values[1],busy=values[2],
                    no_fit=values[3],failed=values[4],reserve_denied=values[5],
                    "heap_v34 cross-pool cumulative (independent snapshots)");
            }
        }
    }
    if texture_diag {
        // Publish this reporting thread's partial batch. Other threads'
        // batches remain lower bounds until their normal flush or exit.
        let _=REQUEST_BATCHES.try_with(|b| {
            if let Ok(mut b)=b.try_borrow_mut() {b.flush(0);b.flush(1);}
        });
    }
    if texture_diag || crate::perf_flags::heap_v33_texture_retention() {
        let unavailable=match TEXTURE_POLICY_WORKER.get() {
            Some(Some(sender))=>matches!(sender.try_send(()),Err(std::sync::mpsc::TrySendError::Disconnected(_))),
            Some(None)=>true,
            None=>false, // allocator not yet configured
        };
        if unavailable && texture_diag {
            // Preserve aggregate diagnostic visibility without performing
            // native maintenance, DXGI queries or heap release here.
            static WARN:std::sync::Once=std::sync::Once::new();
            WARN.call_once(||tracing::warn!("texture maintenance unavailable; native pool summaries unavailable, reporting CPU request counters only"));
            REQUEST_TOTALS[0].report("texture");
            REQUEST_TOTALS[1].report("relocate");
        }
    }
    if !crate::perf_flags::heap_v31_placement_diag() && !texture_diag {
        return;
    }
    let mut batch = match PLACEMENT_EVENTS.try_lock() {
        Ok(mut events) => std::mem::replace(&mut *events, [None; PLACEMENT_CAPACITY]),
        Err(_) => return,
    };
    let lost = PLACEMENT_LOST.swap(0, Relaxed);
    if batch.iter().all(Option::is_none) && lost == 0 {
        return;
    }
    let now = Instant::now();
    batch.sort_unstable_by_key(|e| e.map(|e| e.began));
    tracing::info!(lost, "heap_v31 placement diagnostics: slow requests (wall time; pool_wait/heap nested in allocate)");
    for event in batch.into_iter().flatten() {
        let d = event.diag;
        tracing::info!(
            source = event.source, frame = event.frame, end_frame = event.end_frame,
            thread = event.thread, native_us = event.native_us,
            start_age_us = now.saturating_duration_since(event.began).as_micros() as u64,
            end_age_us = now.saturating_duration_since(event.ended).as_micros() as u64,
            bytes = event.bytes, how = event.how, pool = event.pool, hr = event.hr,
            allocation_info_us = d.info_us, allocate_memory_us = d.allocate_us,
            pool_lock_wait_us = d.pool_wait_us, pool_hold_ns=d.pool_hold_ns, create_heap_us = d.heap_us,
            create_placed_us = d.placed_us,
            info_calls = d.info_calls, allocate_calls = d.allocate_calls,
            heap_calls = d.heap_calls, placed_calls = d.placed_calls,
            heap_active_at_entry_max = d.heap_active_max,
            heap_other_overlaps_max = d.heap_overlap_max,
            placed_active_at_entry_max = d.placed_active_max,
            placed_other_overlaps_max = d.placed_overlap_max,
            "heap_v31 placement request"
        );
        if crate::perf_flags::heap_v33_texture_diag() {
            for g in d.growth.iter().take(d.growth_count.min(4) as usize) {
                tracing::info!(
                    frame=event.frame, thread=event.thread,
                    pool=g.pool, heap_flags=g.heap_flags, cause=g.cause,
                    cause_name=match g.cause {1=>"capacity",2=>"fragmentation",3=>"unexpected_fit",
                        4=>"empty_selected_class",5=>"dedicated",6=>"alignment_limited",_=>"unknown"},
                    request_bytes=g.request_bytes, request_alignment=g.alignment, heap_bytes=g.heap_bytes,
                    eligible_free_bytes=g.eligible_free, largest_aligned_gap=g.largest_aligned_gap,
                    largest_raw_gap=g.largest_raw_gap, existing_blocks=g.blocks,
                    decision_budget_bytes=g.budget, decision_usage_bytes=g.usage,
                    live_budget_sample_available=g.budget_live!=0,
                    sampled_budget_bytes=g.sampled_budget, sampled_usage_bytes=g.sampled_usage,
                    live_budget_sample_age_ms=g.budget_age_ms,
                    previous_trim_bytes=g.trim_bytes, previous_trim_age_ms=g.trim_age_ms,
                    previous_trim_reason=g.trim_reason, same_pool_concurrent_requests=g.concurrent_requests,
                    recent_trim_could_fit_if_still_empty=g.trim_bytes>=g.request_bytes && g.trim_age_ms<10_000,
                    other_same_flags_fit_mask_after=g.other_same_flags_fit_mask,
                    other_incompatible_fit_mask_after=g.other_incompatible_fit_mask,
                    other_sampled_mask_after=g.other_sampled_mask,
                    gpu_pending="unknown", create_heap_us=g.heap_us, hr=g.hr,
                    observations_dropped=d.growth_dropped,
                    "heap_v33 native texture growth"
                );
            }
        }
    }
}

fn report_texture_policy(allocator:&Allocator, log:bool) {
    let mut stats=[TexturePoolStats::default();6];
    let mut protected_bytes=0;
    // SAFETY: allocator and pools are live for the run, array has six elements.
    let mask=unsafe {larp_d3d12ma_maintain_v33(allocator.raw,stats.as_mut_ptr(),0,&mut protected_bytes)};
    if !log {return;}
    if crate::perf_flags::heap_v33_texture_diag() {
        REQUEST_TOTALS[0].report("texture");
        REQUEST_TOTALS[1].report("relocate");
    }
    for (pool,s) in stats.into_iter().enumerate() {
        if mask & (1<<pool)==0 {continue;}
        tracing::info!(pool, protected_bytes, sampled_pool_mask=mask,
            growth_unknown=s.growth[0], growth_capacity=s.growth[1],
            growth_fragmented=s.growth[2], growth_unexpected_fit=s.growth[3],
            growth_empty_class=s.growth[4], growth_dedicated=s.growth[5],
            growth_alignment=s.growth[6], growth_us=s.growth_us, growth_requested_heap_bytes=s.growth_bytes,
            failed=s.failed, trims=s.trims, trimmed_bytes=s.trimmed_bytes,
            retained_bytes=s.retained_bytes, retained_age_ms=s.retained_age_ms,
            retention_admits=s.retention_admits, retention_hits=s.retention_hits,
            retention_denied=s.retention_denied, retention_releases=s.retention_releases,
            last_trim_bytes=s.last_trim_bytes, last_trim_age_ms=s.last_trim_age_ms,
            last_trim_reason=s.last_trim_reason, "heap_v33 texture pool cumulative");
        // Separate line keeps the existing report schema and tracing field
        // count bounded. Counters are cumulative, with first-failure order
        // history/minimum/already, global cap, cached budget, live budget.
        tracing::info!(pool, sampled_pool_mask=mask,
            retention_denied_budget=s.budget_denied(), retention_denied_cap=s.retention_denied_cap,
            retention_denied_budget_cached=s.retention_denied_budget_cached,
            retention_denied_budget_live=s.retention_denied_budget_live,
            retention_denied_budget_unavailable=s.retention_denied_budget_unavailable,
            retention_denied_budget_stale=s.retention_denied_budget_stale,
            retention_skipped_history=s.retention_skipped_history,
            retention_skipped_minimum=s.retention_skipped_minimum,
            retention_skipped_already=s.retention_skipped_already,
            retention_released_pressure=s.retention_released_pressure,
            retention_released_age=s.retention_released_age,
            retention_released_force=s.retention_released_force,
            "heap_v33 retention decisions cumulative");
    }
}

/// `larp_d3d12ma_create`'s flags (`d3d12ma/shim.cpp`).
const INFO_CACHE: u32 = 1;
const NARROW_SEARCH: u32 = 2;

/// Whether the device's answers for a description are kept, and a
/// texture's bytes taken from its placing.
fn info_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXTURE_ALLOC_INFO_CACHE", "placed textures' allocation info asked once")
}

/// Whether the allocator's search of a heap looks only where a texture could fit.
fn narrow_search() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_TEXHEAP_FAST_SEARCH", "placed textures' heap search narrowed")
}

fn allocator_flags() -> u32 {
    u32::from(info_cache()) * INFO_CACHE | u32::from(narrow_search()) * NARROW_SEARCH
}

// Larger blocks amortize driver heap creation, but each size pool can
// retain an empty block and compaction normally waits for three top blocks of slack.
// The choice lasts for the run. Allow for a 10-12 GiB launch budget falling
// below 10 GiB while streaming (#871), even with ample room at startup.
const BLOCK: u64 = 64 << 20;
const BLOCK_COMPACT: u64 = 32 << 20;
const BLOCK_STREAMING: u64 = 128 << 20;

fn select_block_size(override_mb: Option<&str>, figures: Option<crate::cardmem::Figures>) -> u64 {
    if let Some(raw) = override_mb
        && let Ok(mb) = raw.trim().parse::<u64>()
        && (8..=256).contains(&mb)
    {
        return mb << 20;
    }
    match crate::cardmem::pressure_figures(figures) {
        Some(f) if f.budget < 10 << 30 || f.target().saturating_sub(f.used) < 4 << 30 => {
            BLOCK_COMPACT
        }
        Some(f) if f.budget > 12 << 30 => BLOCK_STREAMING,
        _ => BLOCK,
    }
}

/// The heap size of the pools now: the allocator's base block
/// (`Allocator::block`), or the default before the first texture.
/// (`crate::mips` `compact` sizes the stranded space by it.)
pub(crate) fn block() -> u64 {
    ALLOCATOR.get().and_then(|a| a.as_ref()).map_or(BLOCK, |a| a.block)
}

/// The allocator and its pools (the shim's `Heaps`), kept for the run.
#[derive(Clone, Copy)]
struct Allocator {
    raw: *mut c_void,
    block: u64,
}
// SAFETY: D3D12 Memory Allocator's allocator is made for use from any
// thread (its own locks).
unsafe impl Send for Allocator {}
// SAFETY: as above.
unsafe impl Sync for Allocator {}

static ALLOCATOR: OnceLock<Option<Allocator>> = OnceLock::new();

static TEXTURE_POLICY_WORKER: OnceLock<Option<std::sync::mpsc::SyncSender<()>>> = OnceLock::new();

fn start_texture_policy_worker(allocator:Allocator) -> bool {
    TEXTURE_POLICY_WORKER.get_or_init(|| {
        let (send,recv)=std::sync::mpsc::sync_channel::<()>(1);
        match std::thread::Builder::new().name("texture-heap-maintenance".into()).spawn(move || {
            // Wait for publication before touching the configured native pools.
            if recv.recv().is_err() {return;}
            report_texture_policy(&allocator,true);
            loop {
                match recv.recv_timeout(std::time::Duration::from_secs(1)) {
                    Ok(()) => report_texture_policy(&allocator,true),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => report_texture_policy(&allocator,false),
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
                }
            }
        }) {
            Ok(_) => Some(send),
            Err(e) => {tracing::warn!(?e,"texture heap maintenance unavailable; retention disabled");None}
        }
    }).is_some()
}

fn allocator(host: &crate::host::Host) -> Option<&'static Allocator> {
    if let Some(a) = ALLOCATOR.get() {
        return a.as_ref();
    }
    // Query budget before entering `OnceLock::get_or_init` to avoid any re-entrancy
    // through `cardmem::look() -> texheap::bytes()`.
    let override_mb = std::env::var("LARP_TEX_BLOCK_MB").ok();
    let block = select_block_size(override_mb.as_deref(), crate::cardmem::figures());
    ALLOCATOR
        .get_or_init(|| {
            // SAFETY: plain queries and object creation; the allocator
            // holds the device and the adapter it is given.
            let made = unsafe {
                (|| -> windows::core::Result<Allocator> {
                    let adapter: IDXGIAdapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))?
                        .EnumAdapterByLuid(host.device.GetAdapterLuid())?;
                    let mut allocator = std::ptr::null_mut();
                    larp_d3d12ma_create(host.device.as_raw(), adapter.as_raw(), block, allocator_flags(), &mut allocator).ok()?;
                    let placement=crate::perf_flags::heap_v34_placement();
                    if placement!=0 {larp_d3d12ma_set_placement(allocator,placement);}
                    let cross_both=crate::perf_flags::heap_v34_texture_cross_pool();
                    let mut flags=u32::from(crate::perf_flags::heap_v33_texture_diag())
                        | (u32::from(crate::perf_flags::heap_v33_texture_retention())<<1)
                        | (u32::from(crate::perf_flags::heap_v33_cross_growth())<<2)
                        | (u32::from(cross_both || crate::perf_flags::heap_v34_texture_cross_0_to_2())<<3)
                        | (u32::from(crate::perf_flags::heap_v34_texture_unified_pool())<<4)
                        | (u32::from(cross_both || crate::perf_flags::heap_v34_texture_cross_2_to_0())<<6)
                        | (u32::from(cross_both || crate::perf_flags::heap_v34_texture_small_reserve())<<7);
                    if flags&3!=0 && !start_texture_policy_worker(Allocator { raw: allocator, block }) {
                        flags&=!2;
                    }
                    if flags != 0 {
                        let hr = larp_d3d12ma_configure_v33(allocator, adapter.as_raw(), flags, crate::cardmem::configured_budget());
                        if hr.is_err() { tracing::warn!(?hr, "Heap texture policy unavailable"); }
                        if flags & (8|16|64) != 0 {
                            let mut counters=[0u64;12];
                            if larp_d3d12ma_cross_pool_stats(allocator,counters.as_mut_ptr())==0 {
                                tracing::warn!("Vodka split pools: only protected 0-to-2 texture routing is supported");
                            }
                        }
                    }
                    if let Some(Some(sender))=TEXTURE_POLICY_WORKER.get() {let _=sender.try_send(());}
                    Ok(Allocator { raw: allocator, block })
                })()
            };
            match made {
                Ok(allocator) => {
                    tracing::info!(
                        "placed textures: host textures cut from D3D12 Memory Allocator's size-segregated pools \
                         (top block {} MiB)",
                        block >> 20
                    );
                    Some(allocator)
                }
                Err(e) => {
                    tracing::error!(error = %e, "placed textures: no allocator for their host textures: none is made");
                    None
                }
            }
        })
        .as_ref()
}

/// A host texture of `desc` (the host's layout) in `state`, placed in a
/// piece of a heap of the allocator's (module comment: whether one may be
/// made for it). `None`, said once, if the allocator or the host refuses
/// it.
#[track_caller]
pub(crate) fn texture(
    host: &crate::host::Host,
    desc: *const D3D12_RESOURCE_DESC,
    state: D3D12_RESOURCE_STATES,
) -> Option<(ID3D12Resource, u64)> {
    let mut request=TextureRequestProbe::new(0,0);
    let allocator = allocator(host)?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut how, mut saved) = (0u64, 0u32, 0u64);
    let mut pool = 0xFFu32;
    let grow = crate::cardmem::may_grow(allocator.block);
    // SAFETY: the allocator and the device are live; `desc` is a whole
    // description the caller holds; the out pointers are ours.
    let (made, placement) = unsafe {
        let mut probe = PlacementProbe::new();
        let made = larp_d3d12ma_texture_v341(
            allocator.raw,
            host.device.as_raw(),
            desc,
            state.0,
            grow.into(),
            &mut texture,
            &mut bytes,
            &mut how,
            &mut saved,
            &mut pool,
            PlacementProbe::out(&mut probe),
        );
        (made, probe.map(|p| (p, Instant::now())))
    };
    if let Some((probe, ended)) = placement {
        if let Some(request)=&mut request {request.observe(&probe,ended,bytes);}
        probe.complete(ended, "texture", bytes, how, pool, made);
    }
    if made.is_err() || texture.is_null() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::error!(
                error = %windows::core::Error::from(made),
                bytes,
                "placed textures: a host texture could not be placed in a heap: none is made (said once)"
            );
        });
        return None;
    }
    match how & 3 {
        1 => crate::cardmem::add(crate::cardmem::PAST_TARGET, 1),
        2 => crate::cardmem::add(crate::cardmem::OWN_HEAP, 1),
        _ => {}
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if how & 4 != 0 {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
    crate::made::at("texture placed in a heap", bytes);
    if let Some(request)=&mut request {request.success(bytes);}
    // SAFETY: a reference the call gave us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

/// The bytes of the heaps on the card and, of them, those in pieces taken
/// (the allocator's own counts); `None` before the first texture. A piece
/// given back is free space of its heap, for the next texture: the heap
/// itself goes back to the system only when it is empty, so letting
/// textures go lowers the second figure and, as a rule, not the card's
/// memory in use.
pub(crate) fn bytes() -> Option<[u64; 2]> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heaps, mut taken) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; the out pointers are ours.
    unsafe { larp_d3d12ma_bytes(allocator.raw, &mut heaps, &mut taken) };
    Some([heaps, taken])
}

/// The heap `texture` was placed in, as a number (never 0); `None` for a
/// texture with a heap of its own, or one not placed here.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn heap_of(texture: &ID3D12Resource) -> Option<u64> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let (mut heap, mut taken, mut size) = (0u64, 0u64, 0u64);
    // SAFETY: the allocator is live for the run, the texture is the caller's
    // live reference; the out pointers are ours.
    unsafe { larp_d3d12ma_where(allocator.raw, texture.as_raw(), &mut heap, &mut taken, &mut size) };
    (heap != 0).then_some(heap)
}

/// The heaps of the pools for textures that are no targets that hold at
/// most `most_milli` thousandths of their size, those that hold least first
/// (at most `cap`), and the free bytes of the other heaps of those pools.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn sparse(most_milli: u64, cap: usize) -> Option<(Vec<u64>, u64)> {
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let mut heaps = vec![0u64; cap];
    let (mut count, mut free) = (0u64, 0u64);
    // SAFETY: the allocator is live for the run; `heaps` has room for `cap`
    // numbers; the out pointers are ours.
    unsafe { larp_d3d12ma_sparse(allocator.raw, most_milli, heaps.as_mut_ptr(), cap as u64, &mut count, &mut free) };
    heaps.truncate(count as usize);
    Some((heaps, free))
}

/// A texture like `old` (its description, in the copy-destination state),
/// placed in the free space of a heap that holds more than `old`'s heap: no
/// heap is made for it. `None` where there is no such room, or `old` was not
/// placed in a pool's heap. `old` is left as it is: the caller copies it into
/// the new texture and lets it go, and its heap empties with the last.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn relocate(host: &crate::host::Host, old: &ID3D12Resource) -> Option<(ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_COPY_DEST;
    let mut request=TextureRequestProbe::new(1,0);
    let allocator = ALLOCATOR.get()?.as_ref()?;
    let mut texture = std::ptr::null_mut();
    let (mut bytes, mut pool) = (0u64, 0xFFu32);
    let mut requested = 0u64;
    // SAFETY: the allocator, the device and `old` are live; the out pointers
    // are ours.
    let (made, placement) = unsafe {
        let mut probe = PlacementProbe::new();
        let made = larp_d3d12ma_relocate_v341(
            allocator.raw,
            host.device.as_raw(),
            old.as_raw(),
            D3D12_RESOURCE_STATE_COPY_DEST.0,
            &mut texture,
            &mut bytes,
            &mut pool,
            &mut requested,
            PlacementProbe::out(&mut probe),
        );
        (made, probe.map(|p| (p, Instant::now())))
    };
    if let Some((probe, ended)) = placement {
        if let Some(request)=&mut request {request.observe(&probe,ended,requested);}
        probe.complete(ended, "relocate", requested, 0, pool, made);
    }
    if made.is_err() || texture.is_null() {
        return None;
    }
    crate::made::at("texture moved to a fuller heap", bytes);
    if let Some(request)=&mut request {request.success(bytes);}
    // SAFETY: a reference the call gave us.
    Some((unsafe { ID3D12Resource::from_raw(texture) }, bytes))
}

/// Whether the pools' heaps hold enough free space for their textures to be
/// moved together ([`sparse`], `crate::mips` `compact`): `heaps` bytes of
/// heaps, `taken` of them in pieces. Past [`COMPACT_SLACK_BLOCKS`] heaps'
/// worth and a quarter of the heaps, the free space is stranded in heaps
/// that hold a few textures each. With the card past its target
/// (`card_over`), the quarter is not waited for: the streaming pressure
/// thins textures then. Only past the budget do we accept two blocks
/// of slack, leaving one spare after reclaiming a whole block.
/// (LarpCity PR #5691: heap compaction.)
pub(crate) fn compaction_wanted(heaps: u64, taken: u64, block: u64, card_over: bool) -> bool {
    compaction_wanted_with(heaps, taken, block, card_over, || {
        crate::cardmem::figures().is_some_and(|f| f.over_budget())
    })
}

fn compaction_wanted_with(
    heaps: u64,
    taken: u64,
    block: u64,
    card_over: bool,
    over_budget: impl FnOnce() -> bool,
) -> bool {
    let free = heaps.saturating_sub(taken);
    if block == 0 || free < 2 * block {
        return false;
    }
    if free >= block * COMPACT_SLACK_BLOCKS {
        return card_over || free * 4 >= heaps;
    }
    // The caller reports crossing the target. Only query the budget in
    // the narrow range where the answer changes the decision.
    card_over && over_budget()
}

/// [`compaction_wanted`]'s free space, in heaps. (LarpCity PR #5691.)
const COMPACT_SLACK_BLOCKS: u64 = 3;

/// The pools' heaps, their count and bytes, and the bytes of all the
/// allocator's heaps (the rest are heaps of one texture); `None` before
/// the first texture. A pass over the heaps: for a line, not a frame.
pub(crate) fn blocks() -> Option<[u64; 3]> {
    block_usage().map(|([count, pooled, all, _], _)| [count, pooled, all])
}

/// [Block bytes, allocated bytes] in pool_for order: medium, targets, 4 KiB, large, huge.
pub(crate) type PoolBytes = [[u64; 2]; 5];

/// Sample the pool pairs alongside the totals, without a second statistics walk.
pub(crate) fn block_usage() -> Option<([u64; 4], PoolBytes)> {
    sample_blocks(ALLOCATOR.get()?.as_ref())
}

fn sample_blocks(allocator: Option<&Allocator>) -> Option<([u64; 4], PoolBytes)> {
    let allocator = allocator?;
    let (mut count, mut pooled, mut all, mut taken) = (0u64, 0u64, 0u64, 0u64);
    let mut pools = PoolBytes::default();
    // SAFETY: the allocator is live and the shim writes exactly five pairs.
    unsafe {
        larp_d3d12ma_blocks(allocator.raw, &mut count, &mut pooled, pools.as_mut_ptr());
        larp_d3d12ma_bytes(allocator.raw, &mut all, &mut taken);
    }
    Some(([count, pooled, all, taken], pools))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_allocator_has_no_pool_sample() {
        assert_eq!(sample_blocks(None), None);
    }

    /// The cache's key holds every field of a description: two that differ
    /// in any one are two keys.
    #[cfg(windows)]
    #[test]
    fn every_field_of_a_description_is_in_its_key() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        let base = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 512,
            Height: 256,
            DepthOrArraySize: 1,
            MipLevels: 10,
            Format: DXGI_FORMAT_BC7_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        let equal = |a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC| {
            // SAFETY: two whole descriptions.
            unsafe { larp_d3d12ma_info_key_equal(a, b) == 1 }
        };
        assert!(equal(&base, &base.clone()));
        let changes: [fn(&mut D3D12_RESOURCE_DESC); 11] = [
            |d| d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            |d| d.Alignment = 4096,
            |d| d.Width = 1024,
            |d| d.Height = 512,
            |d| d.DepthOrArraySize = 6,
            |d| d.MipLevels = 9,
            |d| d.Format = DXGI_FORMAT_R8G8B8A8_UNORM,
            |d| d.SampleDesc.Count = 4,
            |d| d.SampleDesc.Quality = 1,
            |d| d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            |d| d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut other = base;
            change(&mut other);
            assert!(!equal(&base, &other), "field {i}");
        }
    }

    // LarpCity PR #5691: heap compaction.
    #[test]
    fn compaction_waits_for_stranded_space() {
        const B: u64 = 32 << 20;
        // Full heaps, or one heap's worth free: nothing to gain.
        assert!(!super::compaction_wanted(20 * B, 20 * B, B, false));
        assert!(!super::compaction_wanted(20 * B, 19 * B, B, false));
        // A drive on a 6 GB card: 37 heaps holding 16 heaps' worth.
        assert!(super::compaction_wanted(37 * B, 16 * B, B, false));
        // Three heaps free of forty: under a quarter.
        assert!(!super::compaction_wanted(40 * B, 37 * B, B, false));
        // No heaps, or an allocator not made.
        assert!(!super::compaction_wanted(0, 0, B, false));
        assert!(!super::compaction_wanted(10 * B, 0, 0, false));
    }

    // LarpCity PR #5691: heap compaction.
    #[test]
    fn past_the_cards_target_the_slack_alone_decides() {
        const B: u64 = 32 << 20;
        // 31 heaps with 182 MB free: under a quarter, taken only when the card is over.
        let (heaps, taken) = (31 * B, 31 * B - (182 << 20));
        assert!(!super::compaction_wanted(heaps, taken, B, false));
        assert!(super::compaction_wanted(heaps, taken, B, true));
        assert!(!super::compaction_wanted(10 * B, 0, 0, true));
    }

    #[test]
    fn two_blocks_of_slack_trigger_compaction_only_past_budget() {
        const B: u64 = BLOCK_COMPACT;
        let wanted = |free, over_budget| compaction_wanted_with(40 * B, 40 * B - free, B, true, || over_budget);
        assert!(!wanted(2 * B - 1, true));
        assert!(wanted(2 * B, true));
        assert!(!wanted(2 * B, false));
        assert!(!wanted(3 * B - 1, false));
        assert!(wanted(3 * B, false));
        assert!(!compaction_wanted_with(8 * B, 6 * B, B, false, || unreachable!()));
        assert!(compaction_wanted_with(12 * B, 9 * B, B, false, || unreachable!()));
    }

    unsafe extern "C" {
        fn larp_d3d12ma_fail_growths(count: i32);
        fn larp_d3d12ma_destroy(heaps: *mut c_void);
        fn larp_d3d12ma_benchmark_snapshot(heaps: *mut c_void, out: *mut u64);
    }

    // The existing fault-injection counter is global to the native shim.
    static NATIVE_SHIM_TEST_LOCK: Mutex<()> = Mutex::new(());

    /// The shim's counts of its heaps grow a map and a list, which throw where
    /// memory is short: the shim answers a failure and gives the allocator's
    /// piece back, and nothing is thrown across to Rust (which would end the
    /// process). On WARP, which every Windows has.
    /// (LarpCity PR #5691.)
    #[test]
    fn a_failed_growth_of_the_shims_counts_is_an_answer_and_gives_the_piece_back() {
        let _serial = NATIVE_SHIM_TEST_LOCK.lock().unwrap();
        use windows::Win32::Foundation::E_OUTOFMEMORY;
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;
        // SAFETY: plain DXGI and D3D12 calls; the shim's on a device and
        // allocator made here, with pointers to live locals.
        unsafe {
            let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
                eprintln!("no WARP adapter: skipped");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                eprintln!("no WARP device: skipped");
                return;
            }
            let device = device.expect("device");
            let mut heaps = std::ptr::null_mut();
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK_COMPACT, allocator_flags(), &mut heaps).ok().expect("allocator");
            let allocator = Allocator { raw: heaps, block: BLOCK_COMPACT };
            let (_, empty) = sample_blocks(Some(&allocator)).unwrap();
            assert_eq!(empty, [[0, 0]; 5]);
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 64,
                Height: 64,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            let place = |texture: &mut *mut c_void| {
                let (mut bytes, mut how, mut saved) = (0, 0, 0);
                larp_d3d12ma_texture(heaps, device.as_raw(), &desc, D3D12_RESOURCE_STATE_COMMON.0, 1, texture, &mut bytes, &mut how, &mut saved)
            };
            let taken = || {
                let (mut all, mut taken) = (0, 0);
                larp_d3d12ma_bytes(heaps, &mut all, &mut taken);
                taken
            };

            // Both tries (on 4 KiB, then at the default alignment) fail to count their piece.
            larp_d3d12ma_fail_growths(2);
            let mut texture = std::ptr::null_mut();
            assert_eq!(place(&mut texture), E_OUTOFMEMORY);
            assert!(texture.is_null());
            assert_eq!(taken(), 0, "the allocator's piece is given back");

            // And the shim works on: no lock is left taken, nothing is counted twice.
            larp_d3d12ma_fail_growths(0);
            place(&mut texture).ok().expect("placed once memory is there");
            let texture = ID3D12Resource::from_raw(texture);
            assert!(taken() > 0);
            let ([_, pooled, _, allocated], pools) = sample_blocks(Some(&allocator)).unwrap();
            assert_eq!(pools.iter().map(|p| p[0]).sum::<u64>(), pooled);
            assert_eq!(pools.iter().map(|p| p[1]).sum::<u64>(), allocated);

            // The sparse heaps' list cannot grow: none is found, nothing is free.
            let (mut sparse, mut count, mut free) = ([0u64; 4], 7, 7);
            larp_d3d12ma_fail_growths(1);
            larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!((count, free), (0, 0));
            larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
            assert_eq!(count, 1, "the heap the texture is in, once the list can grow");

            drop(texture);
            assert_eq!(taken(), 0);
            larp_d3d12ma_destroy(heaps);
        }
    }

    #[test]
    fn v341_vodka_protected_cross_pool_geometry_on_warp() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;
        let _serial = NATIVE_SHIM_TEST_LOCK.lock().unwrap();
        const MIB: u64 = 1 << 20;
        const FORWARD: u32 = 8;
        const RESERVE: u32 = 128;
        unsafe {
            let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
                eprintln!("no WARP adapter: skipped");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                eprintln!("no WARP device: skipped");
                return;
            }
            let device = device.expect("device");
            let desc = |side: u32, target: bool| D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(side),
                Height: side,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                Flags: if target { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET } else { D3D12_RESOURCE_FLAG_NONE },
                ..Default::default()
            };
            // A 32 MiB top block gives Vodka distinct 16 MiB medium and 8 MiB
            // tiny pools. Unsupported source routes fail closed.
            for flags in [0, RESERVE, FORWARD, FORWARD|RESERVE|64, FORWARD|RESERVE|16, FORWARD|RESERVE] {
                let active = flags == (FORWARD|RESERVE);
                let mut heaps = std::ptr::null_mut();
                larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), 32*MIB, allocator_flags(), &mut heaps)
                    .ok().expect("allocator");
                larp_d3d12ma_configure_v33(heaps, adapter.as_raw(), flags, 0).ok().expect("policy");
                let place = |desc: &D3D12_RESOURCE_DESC, grow: bool| {
                    let mut raw = std::ptr::null_mut();
                    let (mut bytes, mut how, mut saved, mut pool) = (0,0,0,0xff);
                    larp_d3d12ma_texture_v341(heaps,device.as_raw(),desc,D3D12_RESOURCE_STATE_COMMON.0,grow.into(),
                        &mut raw,&mut bytes,&mut how,&mut saved,&mut pool,std::ptr::null_mut())
                        .ok().expect("texture");
                    assert!(!raw.is_null());
                    (ID3D12Resource::from_raw(raw), bytes, how, pool)
                };
                let location = |resource: &ID3D12Resource| {
                    let (mut heap, mut taken, mut size) = (0,0,0);
                    larp_d3d12ma_where(heaps,resource.as_raw(),&mut heap,&mut taken,&mut size);
                    (heap,taken,size)
                };
                let snapshot = || {
                    let mut out = [0u64;4];
                    larp_d3d12ma_benchmark_snapshot(heaps,out.as_mut_ptr());
                    out
                };
                let (small, _, how, pool) = place(&desc(64,false),true);
                assert_eq!((how&4,pool),(4,2));
                let (small_heap,_,capacity) = location(&small);
                assert_ne!(small_heap,0);
                assert_eq!(capacity,8*MIB);
                let before = snapshot();
                let mut kept = vec![small];
                for _ in 0..if active {6} else {1} {
                    let (texture,bytes,how,pool) = place(&desc(512,false),false);
                    assert_eq!(bytes,MIB);
                    if active {
                        assert_eq!((how&9,pool),(8,2));
                        let (heap,_,capacity) = location(&texture);
                        assert_eq!((heap,capacity),(small_heap,8*MIB));
                    } else {
                        assert_eq!((how&9,pool),(1,0));
                        let (heap,_,capacity) = location(&texture);
                        assert_ne!(heap,small_heap);
                        assert_eq!(capacity,16*MIB);
                    }
                    kept.push(texture);
                }
                assert_eq!(snapshot()[0]-before[0],u64::from(!active));
                let mut counts=[0u64;12];
                assert_eq!(larp_d3d12ma_cross_pool_stats(heaps,counts.as_mut_ptr())!=0,active);
                if active {
                    assert_eq!((counts[0],counts[1]),(6,6));
                    let before=snapshot();
                    let (fallback,_,how,pool)=place(&desc(512,false),false);
                    assert_eq!((how&9,pool),(1,0));
                    assert_eq!(location(&fallback).2,16*MIB);
                    assert_eq!(snapshot()[0]-before[0],1);
                    assert_ne!(larp_d3d12ma_cross_pool_stats(heaps,counts.as_mut_ptr()),0);
                    assert_eq!((counts[0],counts[1],counts[5]),(7,6,1));
                    assert_eq!(&counts[6..],&[0;6]);
                    // A borrowed texture remains a pool-2 allocation to the
                    // existing compactor. It must not move to a pool-0 heap
                    // or create a new heap merely to relocate it.
                    let before=snapshot();
                    let mut raw=std::ptr::null_mut();
                    let (mut bytes,mut pool,mut requested)=(0,0xff,0);
                    let hr=larp_d3d12ma_relocate_v341(heaps,device.as_raw(),kept[1].as_raw(),
                        D3D12_RESOURCE_STATE_COPY_DEST.0,&mut raw,&mut bytes,&mut pool,&mut requested,std::ptr::null_mut());
                    assert!(hr.is_err());
                    assert!(raw.is_null());
                    assert_eq!(requested,MIB);
                    assert_eq!(snapshot()[0],before[0]);
                    kept.push(fallback);
                }
                let (target,_,_,pool)=place(&desc(512,true),true);
                assert_eq!(pool,1);
                kept.push(target);
                drop(kept);
                // Snapshot[2] counts backing block capacity, including empty spares.
                // Verify actual live allocation bytes, not retained backing capacity.
                let (mut all, mut taken) = (0, 0);
                larp_d3d12ma_bytes(heaps, &mut all, &mut taken);
                assert_eq!(taken, 0, "all texture allocations must be returned");
                assert_eq!(all, snapshot()[2], "retained backing capacity remains accounted");
                larp_d3d12ma_destroy(heaps);
            }
        }
    }

    #[test]
    fn streaming_blocks_require_budget_and_headroom() {
        const GIB: u64 = 1 << 30;
        let card = |budget, used| Some(crate::cardmem::Figures { budget, used, system: 16 * GIB });
        assert_eq!(select_block_size(None, None), BLOCK);
        assert_eq!(select_block_size(None, card(0, GIB)), BLOCK);
        assert_eq!(select_block_size(Some("32"), card(0, GIB)), BLOCK_COMPACT);
        assert_eq!(select_block_size(None, card(14 * GIB, GIB)), BLOCK_STREAMING);
        assert_eq!(select_block_size(None, card(7 * GIB, GIB)), BLOCK_COMPACT);
        assert_eq!(select_block_size(None, card(10 * GIB - 1, 0)), BLOCK_COMPACT);
        assert_eq!(select_block_size(None, card(10 * GIB, 0)), BLOCK);
        assert_eq!(select_block_size(None, card(12 * GIB, 0)), BLOCK);
        assert_eq!(select_block_size(None, card(12 * GIB + 1, 0)), BLOCK_STREAMING);
        for (budget, expected) in [(11 * GIB, BLOCK), (16 * GIB, BLOCK_STREAMING)] {
            let used = card(budget, 0).unwrap().target() - 4 * GIB;
            assert_eq!(select_block_size(None, card(budget, used)), expected);
            assert_eq!(select_block_size(None, card(budget, used + 1)), BLOCK_COMPACT);
            assert_eq!(select_block_size(None, card(budget, budget + 1)), BLOCK_COMPACT);
        }
    }

    #[test]
    fn launch_block_allows_compaction_after_a_budget_drop() {
        // #871: the budget fell to 9864 MiB with 10195 MiB in use. The
        // original 128 MiB blocks left 375 MiB just below the normal slack gate.
        let launch = crate::cardmem::Figures {
            budget: 11175 << 20,
            system: 11175 << 20,
            used: 1295 << 20,
        };
        let block = select_block_size(None, Some(launch));
        assert_eq!(block, BLOCK);
        assert!(compaction_wanted(1408 << 20, 1033 << 20, block, true));
        assert!(!compaction_wanted_with(1408 << 20, 1033 << 20, BLOCK_STREAMING, true, || false));
        assert!(compaction_wanted_with(1408 << 20, 1033 << 20, BLOCK_STREAMING, true, || true));
    }

    #[test]
    fn explicit_block_size_takes_precedence_over_budget() {
        let small = Some(crate::cardmem::Figures { budget: 5 << 30, used: 0, system: 16 << 30 });
        let roomy = Some(crate::cardmem::Figures { budget: 16 << 30, used: 0, system: 16 << 30 });
        assert_eq!(select_block_size(Some(" 8 "), roomy), 8 << 20);
        assert_eq!(select_block_size(Some("256"), small), 256 << 20);
        assert_eq!(select_block_size(Some("128"), None), BLOCK_STREAMING);
        assert_eq!(select_block_size(Some("auto"), None), BLOCK);
        assert_eq!(select_block_size(Some("7"), small), BLOCK_COMPACT);
        assert_eq!(select_block_size(Some("257"), roomy), BLOCK_STREAMING);
    }
}
