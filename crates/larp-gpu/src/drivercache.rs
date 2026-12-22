//! Trims cold NVIDIA DXCache mappings from the Windows working set.

use std::sync::{Mutex, Once, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::System::Memory::WIN32_MEMORY_REGION_INFORMATION;

/// Scheduled looks, independent of uncached pipeline notifications.
const LOOKS: u32 = 5;
const PIECE: usize = 64 << 20;
const PAGE: usize = 4096;
const LARGE_VIEW: usize = 1 << 30;

// Advisory only. The pipeline queue always has its own deadline and never
// waits for this idle thread to finish or assumes a trim freed any RAM.
static PRESSURE_CHECK: AtomicBool = AtomicBool::new(false);

pub(crate) fn pressure_check_pending() -> bool {
    PRESSURE_CHECK.load(Ordering::Relaxed)
}

// Only native NVIDIA automatic/pressure schedules publish a worker. A warm
// startup can leave DXCache unmapped until the first in-world compilation.
static WORKER: OnceLock<std::thread::Thread> = OnceLock::new();
static PENDING: AtomicBool = AtomicBool::new(false);
static RETRIM: AtomicBool = AtomicBool::new(false);
static PROBING: AtomicBool = AtomicBool::new(false);
static WARM_MAPPED: AtomicBool = AtomicBool::new(false);
static LAST_MAPPED_MB: AtomicU64 = AtomicU64::new(0);
// RAM ran out during a bulk build ([`pressure_now`]), and a pass is running.
static CRITICAL: AtomicBool = AtomicBool::new(false);
static RUNNING: AtomicBool = AtomicBool::new(false);

pub(crate) fn adaptive() -> bool {
    WORKER.get().is_some()
}

pub(crate) fn warm_mapped() -> bool {
    WARM_MAPPED.load(Ordering::Acquire) && !is_probing()
}

pub(crate) fn is_probing() -> bool {
    PROBING.load(Ordering::Acquire)
}

pub(crate) fn last_mapped_mb() -> u64 {
    LAST_MAPPED_MB.load(Ordering::Relaxed)
}

/// The driver can fault a previously trimmed mapping back in before a
/// compile returns. Request a pass even without a completion notification.
pub(crate) fn long_wait() {
    if let Some(worker) = WORKER.get()
        && request_retrim(crate::pipeline::recovering_preloads())
    {
        worker.unpark();
    }
}

/// Free RAM just became critical during a bulk build: look now, not after two
/// polled samples. Called with the pipeline queue locked, so it only leaves a
/// note and wakes the worker.
pub(crate) fn pressure_now() {
    if let Some(worker) = WORKER.get() {
        request_critical(&CRITICAL, &PENDING);
        worker.unpark();
    }
}

/// Every pass that trims earlier views again goes through [`BurstTimer`] and
/// so shares its cooldown: lasting pressure must not trim back to back.
fn request_critical(critical: &AtomicBool, pending: &AtomicBool) {
    critical.store(true, Ordering::Relaxed);
    pending.store(true, Ordering::Release);
}

/// Whether a pass that can return RAM is pending or running.
pub(crate) fn reclaiming() -> bool {
    adaptive() && (PENDING.load(Ordering::Relaxed) || RUNNING.load(Ordering::Relaxed))
}

fn request_retrim(preloading: bool) -> bool {
    if preloading {
        return false;
    }
    RETRIM.store(true, Ordering::Relaxed);
    PENDING.store(true, Ordering::Release);
    true
}

fn take_retrim(look: Option<u32>) -> bool {
    look.is_none() && RETRIM.swap(false, Ordering::Relaxed)
}

/// A critical request trims earlier views again, as the driver faults them
/// back in, unless the pass it waited for has already returned the RAM.
fn take_critical(flag: &AtomicBool, look: Option<u32>, still_low: impl FnOnce() -> bool) -> bool {
    look.is_none() && flag.swap(false, Ordering::Relaxed) && still_low()
}

fn ram_low() -> bool {
    crate::pipeline::compile_budget(usize::MAX).1 == Some(crate::pipeline::MemoryLimit::Ram)
}

fn request_check(pending: &AtomicBool, preloading: bool) -> bool {
    !preloading && !pending.swap(true, Ordering::Relaxed)
}

pub(crate) fn uncached_pipeline_created() {
    if let Some(worker) = WORKER.get()
        && request_check(&PENDING, crate::pipeline::recovering_preloads())
    {
        worker.unpark();
    }
}

// Coalesce a burst from its first completion, without letting continuous
// compilation push the deadline back. A completion during a scan requests
// one more pass after the cooldown. Only the idle worker owns this timer.
#[derive(Default)]
struct BurstTimer {
    due: Option<Instant>,
    allowed: Option<Instant>,
}

impl BurstTimer {
    const DEBOUNCE: Duration = Duration::from_millis(150);
    const COOLDOWN: Duration = Duration::from_secs(5);

    fn delay(&mut self, now: Instant, pending: bool) -> Option<Duration> {
        if !pending {
            return None;
        }
        let due = *self.due.get_or_insert_with(|| {
            let first = now + Self::DEBOUNCE;
            self.allowed.map_or(first, |allowed| allowed.max(first))
        });
        Some(due.saturating_duration_since(now))
    }

    fn completed(&mut self, now: Instant) {
        self.due = None;
        self.cool_down(now);
    }

    /// A scheduled look trimmed as well. A request it left pending waits as
    /// long as after any other pass.
    fn cool_down(&mut self, now: Instant) {
        let allowed = now + Self::COOLDOWN;
        self.allowed = Some(allowed);
        self.due = self.due.map(|due| due.max(allowed));
    }

    /// After a scheduled look. One that RAM pressure pulled forward wants the
    /// views trimmed before as well, as they can be what came back. It never
    /// trims those itself: the request waits for the shared cooldown.
    fn looked(&mut self, now: Instant, trimmed: bool, early: bool, critical: &AtomicBool, pending: &AtomicBool) {
        if trimmed {
            self.cool_down(now);
        }
        if early {
            request_critical(critical, pending);
        }
    }

    // A proactive pass neither consumes a scheduled look nor restarts the
    // pressure sample interval. After the last look, park until notified.
    fn wait(&mut self, until: Option<Instant>, mut inspect: impl FnMut()) {
        loop {
            let now = Instant::now();
            if until.is_some_and(|end| now >= end) {
                return;
            }
            let delay = self.delay(now, PENDING.load(Ordering::Acquire));
            if delay == Some(Duration::ZERO) {
                PENDING.store(false, Ordering::Relaxed);
                inspect();
                self.completed(Instant::now());
                continue;
            }
            match (delay, until.map(|end| end - now)) {
                (Some(a), Some(b)) => std::thread::park_timeout(a.min(b)),
                (Some(dt), None) | (None, Some(dt)) => std::thread::park_timeout(dt),
                (None, None) => std::thread::park(),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Schedule {
    Automatic,
    // Trial: a view first observed at a later look can fault back in before
    // the render-phase fence. Allow one pressure-triggered pass in five looks.
    Pressure,
    Report,
    Seconds(u64),
}

impl Schedule {
    fn parse(value: Option<&str>) -> Option<Self> {
        match value.unwrap_or("1").trim() {
            "report" => Some(Self::Report),
            "pressure" => Some(Self::Pressure),
            "1" => Some(Self::Automatic),
            s => s.parse::<u64>().ok().filter(|&n| n >= 2).map(Self::Seconds),
        }
    }

    fn interval(self) -> Duration {
        Duration::from_secs(match self {
            Self::Automatic | Self::Pressure | Self::Report => 60,
            Self::Seconds(n) => n,
        })
    }

    fn adaptive(self, allowed: bool) -> bool {
        allowed && matches!(self, Self::Automatic | Self::Pressure)
    }

    fn keep_waiting(self, look: u32, accelerated: bool) -> bool {
        self == Self::Pressure && !accelerated && look < LOOKS
    }
}

fn physical_pressure(sample: Option<(u64, u64)>, floor: Option<u64>) -> bool {
    matches!((sample, floor), (Some((commit, ram)), Some(limit)) if ram < limit && commit >= limit)
}

// A large mapped DXCache can consume physical RAM before a normal check.
// Pull one check forward after two consecutive low samples.
// This idle worker never takes the pipeline queue lock. Commit pressure alone
// cannot be addressed by trimming file-backed pages.
fn wait_for_pressure(
    mut remaining: Duration,
    step: Duration,
    mut sleep: impl FnMut(Duration),
    mut sample: impl FnMut() -> bool,
) -> bool {
    let mut low = false;
    while remaining > step {
        sleep(step);
        remaining -= step;
        let now = sample();
        if low && now {
            return true;
        }
        low = now;
    }
    sleep(remaining);
    false
}

/// Whether a mapped file is the driver's shader cache, by its path as the
/// system gives it (`\Device\HarddiskVolumeN\...\NVIDIA\DXCache\x.nvph`).
///
/// @HombaGay420 (#3816): a relocated cache (`%LOCALAPPDATA%\NVIDIA\DXCache` as a junction or
/// symlink to another folder, #3815) maps under its target's path instead, so
/// views under the resolved cache folder count as well.
fn is_driver_cache(path: &str) -> bool {
    in_driver_cache(path, resolved_cache_dir())
}

fn in_driver_cache(path: &str, resolved: Option<&str>) -> bool {
    let path = path.to_ascii_lowercase();
    path.contains("\\nvidia\\dxcache\\") || resolved.is_some_and(|dir| path.starts_with(dir))
}

fn cache_dir() -> Option<std::path::PathBuf> {
    Some(std::path::PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("NVIDIA").join("DXCache"))
}

// read_dir follows the same directory junction as final_nt_path. Its NT
// device name is for matching mapped views, not a Win32 directory path.
// Count only top-level files, without opening their contents.
fn cache_inventory(dir: &std::path::Path) -> Option<Vec<(String, u64)>> {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Some(Vec::new()),
        Err(_) => return None,
    };
    let mut files = Vec::new();
    for (i, entry) in entries.enumerate() {
        if i >= 65_536 {
            return None;
        }
        let entry = entry.ok()?;
        let metadata = entry.metadata().ok()?;
        if metadata.is_file() {
            files.push((entry.file_name().into_string().ok()?, metadata.len()));
        }
    }
    Some(files)
}

fn cache_bytes(dir: &std::path::Path) -> Option<u64> {
    cache_inventory(dir)?.into_iter().try_fold(0u64, |sum, (_, size)| sum.checked_add(size))
}

// A junction changes the NT path prefix (#3816). Match each disk file
// against the leaf names of all its mappings, including partial views.
fn unmapped_large_bytes(files: &[(String, u64)], views: &[CacheView]) -> u64 {
    files.iter()
        .filter(|(name, size)| {
            *size >= LARGE_VIEW as u64 && !views.iter().any(|view| {
                view.path.rsplit('\\').next().unwrap_or_default().eq_ignore_ascii_case(name)
            })
        })
        .fold(0u64, |sum, (_, size)| sum.saturating_add(*size))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WarmMode {
    Off,
    On,
    Auto,
}

impl WarmMode {
    fn parse(value: Option<&str>) -> Self {
        match value.unwrap_or_default().trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" => Self::Off,
            "1" | "on" | "true" => Self::On,
            _ => Self::Auto,
        }
    }
}

const RAM_MARGIN: u64 = 512 << 20;

fn fits_in_ram(available: Option<u64>, cache: Option<u64>) -> bool {
    let required = cache.and_then(|n| n.checked_add(RAM_MARGIN));
    matches!((available, required), (Some(avail), Some(needed)) if avail >= needed)
}

/// `\Device\HarddiskVolumeN\...\` (lowercase, trailing backslash) of the
/// folder `%LOCALAPPDATA%\NVIDIA\DXCache` finally resolves to, once. The
/// system follows junctions and symlinks while opening (a reparse loop just
/// fails to open), and this only widens which mapped views count. It never
/// deletes or writes anything there; a trim only drops pages from our working set.
fn resolved_cache_dir() -> Option<&'static str> {
    static DIR: OnceLock<Option<String>> = OnceLock::new();
    DIR.get_or_init(|| {
        let dir = cache_dir()?;
        let resolved = final_nt_path(&dir)?;
        tracing::debug!(dir = %dir.display(), %resolved, "driver shader cache folder");
        Some(resolved)
    })
    .as_deref()
}

fn final_nt_path(dir: &std::path::Path) -> Option<String> {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_FLAG_BACKUP_SEMANTICS, FILE_SHARE_DELETE, FILE_SHARE_READ,
        FILE_SHARE_WRITE, GetFinalPathNameByHandleW, OPEN_EXISTING, VOLUME_NAME_NT,
    };
    let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(Some(0)).collect();
    // SAFETY: a NUL-terminated path; no access rights, only to name the folder.
    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            0,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return None;
    }
    let mut name = [0u16; 1024];
    // SAFETY: a valid handle; writes at most name.len() words.
    let n = unsafe {
        GetFinalPathNameByHandleW(handle, name.as_mut_ptr(), name.len() as u32, VOLUME_NAME_NT)
    };
    // SAFETY: the handle opened above.
    unsafe { CloseHandle(handle) };
    let n = n as usize;
    (n > 0 && n < name.len()).then(|| cache_prefix(&String::from_utf16_lossy(&name[..n])))?
}

/// Lowercase with one trailing backslash, so `...\DXCache2` never matches.
/// Refuses a bare volume root, which would accept every mapped file on it.
fn cache_prefix(nt: &str) -> Option<String> {
    let trimmed = nt.trim_end_matches('\\');
    let rest = trimmed.strip_prefix("\\Device\\")?;
    // At least volume plus one folder.
    (rest.matches('\\').count() >= 1).then(|| format!("{}\\", trimmed.to_ascii_lowercase()))
}

/// Called before pipeline workers start and from periodic host maintenance.
/// Publish the pending check before an idle worker can be delayed by compilation.
pub(crate) fn start() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        let value = std::env::var("LARP_DRIVER_CACHE_TRIM").ok();
        let Some(schedule) = Schedule::parse(value.as_deref()) else {
            return;
        };
        let adaptive = schedule.adaptive(crate::vendor::policy().adaptive_driver_cache);
        PRESSURE_CHECK.store(adaptive, Ordering::Relaxed);
        match std::thread::Builder::new()
            .name("larp-driver-cache".into())
            .spawn(move || run(schedule, adaptive))
        {
            Ok(handle) if adaptive => {
                let _ = WORKER.set(handle.thread().clone());
            }
            Ok(_) => {}
            Err(error) => {
                PRESSURE_CHECK.store(false, Ordering::Relaxed);
                tracing::warn!(%error, "could not start the driver cache trimmer");
            }
        }
    });
}

#[derive(Clone, PartialEq, Eq)]
struct CacheView {
    base: usize,
    len: usize,
    path: String,
}

// Serialize scans and trims so a stale snapshot cannot forget a mapping the
// other thread just trimmed. Never hold this lock across a driver compile.
struct TrimState {
    done: Vec<CacheView>,
    // Only a successful startup check permits later trims to open the
    // inline compilation gate. A skipped probe keeps bounded worker waits.
    allow_inline: bool,
}

static STATE: Mutex<TrimState> = Mutex::new(TrimState { done: Vec::new(), allow_inline: false });

#[derive(Debug, PartialEq, Eq)]
enum WarmAction {
    Skip,
    Probe,
    ProbeMapped,
    Clamp,
    ClampOnWorkers,
    Trim,
}

impl TrimState {
    fn begin_warm(
        &mut self,
        mode: WarmMode,
        views: &[CacheView],
        unmapped: Option<u64>,
        has_headroom: impl FnOnce(Option<u64>) -> bool,
    ) -> WarmAction {
        // Off still permits trimming existing views. Do not enable inline
        // compiles until all requested startup work has succeeded.
        self.allow_inline = false;
        match mode {
            WarmMode::On => WarmAction::Probe,
            WarmMode::Off if !needs_probe(views) => WarmAction::Trim,
            WarmMode::Off => WarmAction::Skip,
            WarmMode::Auto if needs_probe(views) => {
                if has_headroom(None) { WarmAction::Probe } else { WarmAction::Skip }
            }
            WarmMode::Auto => match unmapped {
                Some(0) => WarmAction::Clamp,
                None => WarmAction::ProbeMapped,
                Some(bytes) => {
                    if has_headroom(Some(bytes)) { WarmAction::ProbeMapped } else { WarmAction::ClampOnWorkers }
                }
            },
        }
    }

    fn publish_warm(&self) -> bool {
        let mapped = self.allow_inline && !is_probing() && !needs_probe(&self.done);
        WARM_MAPPED.store(mapped, Ordering::Release);
        mapped
    }
}

// The startup thread sets PROBING under STATE before releasing it to
// compile. Check under the same lock and keep it through every take_out.
fn lock_for_trim() -> Option<std::sync::MutexGuard<'static, TrimState>> {
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    (!is_probing()).then_some(state)
}

struct ProbeGuard<'a>(&'a AtomicBool);

impl<'a> ProbeGuard<'a> {
    fn begin(flag: &'a AtomicBool) -> Self {
        flag.store(true, Ordering::Release);
        Self(flag)
    }
}

impl Drop for ProbeGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

fn needs_probe(views: &[CacheView]) -> bool {
    !views.iter().any(|v| v.len >= LARGE_VIEW)
}

/// Whether the thread trims before its first wait. Explicit intervals and
/// reports keep their timing.
fn trims_at_start(adaptive: bool, views: &[CacheView]) -> bool {
    adaptive && !needs_probe(views)
}

fn trim_views(
    done: &mut Vec<CacheView>,
    fresh: &[&CacheView],
    retrim: bool,
    mut trim: impl FnMut(&CacheView) -> u64,
) -> u64 {
    let earlier = done.len();
    let mut skipped = 0;
    for &view in fresh {
        let missed = trim(view);
        skipped += missed;
        if missed == 0 {
            done.push(view.clone());
        }
    }
    if retrim {
        for view in &done[..earlier] {
            skipped += trim(view);
        }
    }
    skipped
}

/// An internal, never dispatched PSO. Its literal changes on every launch
/// and survives optimization because the shader writes it to the UAV.
fn compile_probe() -> windows::core::Result<()> {
    use crate::host;
    use std::mem::ManuallyDrop;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_ROOT_PARAMETER_TYPE_UAV,
        D3D12_SHADER_BYTECODE, ID3D12PipelineState,
    };
    use windows::core::s;

    let device = &host::host().ok_or_else(windows::core::Error::empty)?.device;
    let literal = std::time::UNIX_EPOCH.elapsed().unwrap_or_default().as_millis() as u32;
    let source = format!(
        "RWByteAddressBuffer u : register(u0); [numthreads(1,1,1)] void main() {{ u.Store(0, {literal}u); }}"
    );
    let code = host::compile(&source, s!("main"), s!("cs_5_1"))?;
    let params = [host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)];
    let root = host::root_signature_from_params(device, &params)?;
    let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root)),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: code.as_ptr().cast(),
            BytecodeLength: code.len(),
        },
        ..Default::default()
    };
    // SAFETY: the signature and shader bytes live through creation.
    let result = unsafe { device.CreateComputePipelineState::<ID3D12PipelineState>(&desc) };
    drop(ManuallyDrop::into_inner(desc.pRootSignature));
    result.map(drop)
}

fn wait_for_probe(
    recv: &std::sync::mpsc::Receiver<bool>,
    interval: Duration,
    limit: Duration,
    mut progress: impl FnMut(Duration),
) -> Result<bool, std::sync::mpsc::RecvTimeoutError> {
    use std::sync::mpsc::RecvTimeoutError;
    let start = Instant::now();
    loop {
        let remaining = limit.saturating_sub(start.elapsed());
        match recv.recv_timeout(interval.min(remaining)) {
            Err(RecvTimeoutError::Timeout) if start.elapsed() < limit => progress(start.elapsed()),
            result => return result,
        }
    }
}

fn probe(
    guard: ProbeGuard<'static>,
    warm: impl FnOnce() -> bool + Send + 'static,
) -> Result<(), &'static str> {
    use std::sync::mpsc::RecvTimeoutError;
    let (send, recv) = std::sync::mpsc::channel();
    let worker = std::thread::Builder::new().name("larp-cache-probe".into()).spawn(move || {
        // @fromthemoonx (#4984, f2a1943e): keep both driver calls under
        // one deadline and trim guard.
        let ok = warm();
        drop(guard);
        let _ = send.send(ok);
    });
    let worker = worker.map_err(|_| "spawn failed")?;
    // Mapping the file precedes the driver's CRC walk. Keep the render
    // phase held and the watchdog fed until the driver actually returns.
    let result = wait_for_probe(&recv, Duration::from_secs(15), Duration::from_secs(600), |elapsed| {
        tracing::info!(elapsed_s = elapsed.as_secs(), "driver shader cache: waiting for startup probe");
    });
    if result == Err(RecvTimeoutError::Timeout) {
        // Never release the title into the driver's global lock.
        crate::host::fail_without_device(
            "NVIDIA driver cache probe exceeded 600 s. Retry with LARP_DRIVER_CACHE_WARM=0.",
        );
    }
    worker.join().map_err(|_| "thread exited")?;
    match result {
        Ok(true) => Ok(()),
        Ok(false) => Err("compile failed"),
        Err(_) => Err("thread exited"),
    }
}

// @fromthemoonx (15df36d1): after the first launch the cached clamp
// may no longer trigger the driver's mapping of a second cache file.
fn startup_shaders(probe: impl FnOnce() -> bool, clamp: impl FnOnce() -> bool) -> bool {
    let probe_ok = probe();
    let clamp_ok = clamp();
    clamp_ok && probe_ok
}

pub(crate) fn warm_at_startup(warm_clamp: impl FnOnce() -> bool + Send + 'static) {
    let mode = WarmMode::parse(std::env::var("LARP_DRIVER_CACHE_WARM").ok().as_deref());
    if warm_views(
        mode,
        find,
        || cache_inventory(&cache_dir()?),
        startup_headroom,
        || compile_probe().is_ok(),
        warm_clamp,
        |view| take_out(view, || {}),
    ) {
        crate::pipeline::memory_freed();
    }
}

fn startup_headroom(bytes_override: Option<u64>) -> bool {
    let cache = bytes_override.or_else(|| cache_dir().and_then(|dir| cache_bytes(&dir)));
    let available = crate::host::available_physical_ram();
    if fits_in_ram(available, cache) {
        return true;
    }
    let mb = |n: Option<u64>| n.map_or_else(|| "unknown".to_owned(), |n| (n >> 20).to_string());
    tracing::info!(
        status = if bytes_override.is_some() { "second_file_low_ram" } else { "skipped_low_ram" },
        avail_phys_mb = %mb(available), cache_mb = %mb(cache), unmapped_mb = bytes_override.map(|n| n >> 20),
        margin_mb = RAM_MARGIN >> 20,
        "driver shader cache: insufficient or unknown RAM headroom, keeping compiles on workers"
    );
    false
}

// Returns whether the caller should wake pipeline workers after releasing STATE.
fn warm_views(
    mode: WarmMode,
    mut scan: impl FnMut() -> Vec<CacheView>,
    inventory: impl FnOnce() -> Option<Vec<(String, u64)>>,
    has_headroom: impl FnOnce(Option<u64>) -> bool,
    compile: impl FnOnce() -> bool + Send + 'static,
    warm_clamp: impl FnOnce() -> bool + Send + 'static,
    trim: impl FnMut(&CacheView) -> u64,
) -> bool {
    let started = Instant::now();
    if mode == WarmMode::Off {
        tracing::info!(status = "disabled", "driver shader cache: startup warm-map disabled");
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let mut views = scan();
    let unmapped = if mode == WarmMode::Auto && !needs_probe(&views) {
        let files = inventory();
        if files.is_none() {
            tracing::info!(inventory = "unknown", "driver shader cache: probing with a view mapped");
        }
        files.map(|files| unmapped_large_bytes(&files, &views))
    } else {
        None
    };
    let action = state.begin_warm(mode, &views, unmapped, has_headroom);
    if action == WarmAction::Skip {
        return false;
    }
    let run_probe = matches!(action, WarmAction::Probe | WarmAction::ProbeMapped);
    let status = if action == WarmAction::Trim {
        "already mapped"
    } else {
        let guard = ProbeGuard::begin(&PROBING);
        drop(state);
        let before = Instant::now();
        let result = probe(guard, move || startup_shaders(|| !run_probe || compile(), warm_clamp));
        let elapsed = before.elapsed();
        state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let previous = views;
        views = scan();
        if run_probe && elapsed > Duration::from_secs(10) && views.iter().any(|v| !previous.contains(v)) {
            tracing::info!(
                elapsed_ms = elapsed.as_millis(),
                "driver shader cache: mapping new views can cost this time on every launch. Clearing NVIDIA's shader cache removes duplicate files."
            );
        }
        state.allow_inline = result.is_ok() && action != WarmAction::ClampOnWorkers;
        result.err().unwrap_or(if run_probe { "compiled" } else { "clamp warmed" })
    };
    let done = &mut state.done;
    done.retain(|view| views.contains(view));
    let fresh: Vec<_> = views.iter().filter(|v| !done.contains(v)).collect();
    let skipped = trim_views(done, &fresh, false, trim);
    let mapped = state.publish_warm();
    tracing::info!(
        probe = run_probe, unmapped_mb = unmapped.map(|n| n >> 20), status,
        views = views.len(), mapped_mb = last_mapped_mb(), warm_mapped = mapped,
        skipped, elapsed_ms = started.elapsed().as_millis(),
        "driver shader cache: startup warm-map"
    );
    !fresh.is_empty()
}

fn set_pass_priority(bulk: bool) {
    use windows::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_IDLE, THREAD_PRIORITY_NORMAL,
    };
    let priority = if bulk { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_IDLE };
    // SAFETY: a plain call on our own thread.
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), priority);
    }
}

/// A pass of the trimmer's own thread, which is IDLE so VirtualQuery /
/// VirtualUnlock address-space walks never preempt title or D3D12 threads on
/// 6C/12T CPUs. Only a bulk build raises it: there are no frames to protect,
/// and the compile workers would starve an idle pass (14 s, not 3) while they
/// wait for the RAM it returns.
struct Pass {
    bulk: std::cell::Cell<bool>,
}

impl Pass {
    fn begin(bulk: bool) -> Self {
        RUNNING.store(true, Ordering::Relaxed);
        set_pass_priority(bulk);
        Self { bulk: std::cell::Cell::new(bulk) }
    }

    /// Called for each piece: the world can start in the middle of a pass.
    fn follow(&self, bulk: bool) {
        if self.bulk.replace(bulk) != bulk {
            set_pass_priority(bulk);
        }
    }
}

impl Drop for Pass {
    fn drop(&mut self) {
        set_pass_priority(false);
        RUNNING.store(false, Ordering::Relaxed);
    }
}

fn run(schedule: Schedule, mut adaptive: bool) {
    use crate::pipeline::bulk_building;
    set_pass_priority(false);
    let trim = schedule != Schedule::Report;
    let every = schedule.interval();
    let trial = adaptive && schedule == Schedule::Pressure;
    let step = Duration::from_millis(if trial { 500 } else { 1000 });
    // Returns whether it trimmed anything.
    let inspect = |look: Option<u32>, early: bool| {
        let pass = Pass::begin(bulk_building());
        let take_out = |view: &CacheView| take_out(view, || pass.follow(bulk_building()));
        let t0 = Instant::now();
        let Some(mut state) = lock_for_trim() else {
            tracing::debug!(look, "driver shader cache: skipping trim while startup probe is active");
            return false;
        };
        let retrim = take_retrim(look) | take_critical(&CRITICAL, look, ram_low);
        let done = &mut state.done;
        let views = find();
        done.retain(|view| views.contains(view));
        let headroom = || crate::pipeline::avail_memory_headroom().map(|(c, p)| (c >> 20, p >> 20));
        let before_trim = (trial && early).then(headroom).flatten();
        let mapped_mb = last_mapped_mb();
        let fresh: Vec<_> = views.iter().filter(|v| !done.contains(v)).collect();
        // `resident()` issues hundreds of `K32QueryWorkingSetEx` syscalls across
        // gigabytes of DXCache mappings, holding the process working-set lock
        // for ~15-19 seconds per look. Only query working-set residency in
        // diagnostic `report` mode where no trimming occurs.
        let back: u64 = if !trim {
            done.iter().map(|v| resident(v.base, v.len)).sum()
        } else {
            0
        };
        let before: u64 = if !trim {
            fresh.iter().map(|v| resident(v.base, v.len)).sum()
        } else {
            0
        };
        let earlier = done.len();
        let skipped = if trim { trim_views(done, &fresh, retrim, take_out) } else { 0 };
        // A fresh cache may first reach full size after the startup probe.
        state.publish_warm();
        let trimmed = trim && (!fresh.is_empty() || retrim && earlier != 0);
        if trial && early {
            tracing::info!(
                look, new_views = fresh.len(), before_commit_physical_mb = ?before_trim,
                after_commit_physical_mb = ?headroom(), elapsed_ms = t0.elapsed().as_millis(),
                "driver shader cache: startup RAM pressure check finished"
            );
        }
        drop(state);
        if trimmed {
            crate::pipeline::memory_freed();
        }
        if trial && (early || !fresh.is_empty()) {
            crate::pipeline::resample_drawn_preloads();
        }
        let mb = |b: u64| b >> 20;
        let Some(look) = look else {
            if retrim || !fresh.is_empty() {
                tracing::info!(
                    mapped_mb, new_views = fresh.len(), retrim, skipped, elapsed_ms = t0.elapsed().as_millis(),
                    "driver shader cache: checked views during pipeline creation"
                );
            }
            return trimmed;
        };
        tracing::info!(
            "driver shader cache (LARP_DRIVER_CACHE_TRIM), look {look} of {LOOKS}: {} views of {} MB mapped; new views {} \
             {}; pieces skipped as the range was no longer that view {} (must be 0); {} ms",
            views.len(),
            mapped_mb,
            fresh.len(),
            if trim {
                if fresh.is_empty() {
                    "already trimmed".to_owned()
                } else {
                    "trimmed from working set".to_owned()
                }
            } else {
                format!(
                    "with {} MB in the working set (report: left in); earlier views {} MB resident",
                    mb(before),
                    mb(back),
                )
            },
            skipped,
            t0.elapsed().as_millis(),
        );
        trimmed
    };
    let proactive = adaptive;
    let mut bursts = BurstTimer::default();
    // The pool is being sized right now, and a mapped cache can hold most of
    // the RAM. This takes none of the scheduled looks.
    let large = {
        let _pass = Pass::begin(bulk_building());
        trims_at_start(adaptive, &find())
    };
    if large {
        tracing::info!(mapped_mb = last_mapped_mb(), "driver shader cache: already mapped, trimming at the start");
        inspect(None, false);
        bursts.completed(Instant::now());
    }
    for look in 1..=LOOKS {
        let mut sleep = |dt| {
            if proactive {
                bursts.wait(Some(Instant::now() + dt), || _ = inspect(None, false));
            } else {
                std::thread::sleep(dt);
            }
        };
        let early = if adaptive {
            wait_for_pressure(every, step, &mut sleep, || {
                if !crate::pipeline::recovering_preloads() {
                    return false;
                }
                if trial {
                    physical_pressure(
                        crate::pipeline::avail_memory_headroom(),
                        crate::pipeline::drawn_preload_floor(),
                    )
                } else {
                    ram_low()
                }
            })
        } else {
            sleep(every);
            false
        };
        if early {
            tracing::info!(look, "driver shader cache: advancing check under sustained startup RAM pressure");
        }
        let trimmed = inspect(Some(look), early);
        bursts.looked(Instant::now(), trimmed, early, &CRITICAL, &PENDING);
        adaptive &= schedule.keep_waiting(look, early);
        PRESSURE_CHECK.store(adaptive, Ordering::Relaxed);
    }
    if proactive {
        bursts.wait(None, || _ = inspect(None, false));
    }
}

fn query(at: usize) -> Option<windows_sys::Win32::System::Memory::MEMORY_BASIC_INFORMATION> {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    // SAFETY: plain data filled in by the query.
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    (unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } != 0).then_some(m)
}

fn mapped_path(at: usize) -> Option<String> {
    use windows_sys::Win32::System::ProcessStatus::K32GetMappedFileNameW;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut name = [0u16; 1024];
    // SAFETY: queries a mapping in this process and writes at most name.len() words.
    let n = unsafe {
        K32GetMappedFileNameW(
            GetCurrentProcess(),
            at as *const _,
            name.as_mut_ptr(),
            name.len() as u32,
        )
    };
    (n > 0 && (n as usize) < name.len()).then(|| String::from_utf16_lossy(&name[..n as usize]))
}

/// Query the whole allocation containing `at`, even across protection changes.
/// Cache only the API address. The mapping can change between pieces.
fn allocation_info(at: usize) -> Option<WIN32_MEMORY_REGION_INFORMATION> {
    use std::ffi::c_void;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Memory::MemoryRegionInfo;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    type Query = unsafe extern "system" fn(*mut c_void, *const c_void, i32, *mut c_void, usize, *mut usize) -> i32;
    static API: std::sync::OnceLock<Option<Query>> = std::sync::OnceLock::new();
    let query = API.get_or_init(|| {
        if crate::host::on_wine() {
            return None;
        }
        // SAFETY: the memory API set resolves to an already loaded system
        // module. The signature matches QueryVirtualMemoryInformation.
        unsafe {
            let module = GetModuleHandleA(c"api-ms-win-core-memory-l1-1-4.dll".as_ptr().cast());
            if module.is_null() {
                return None;
            }
            let proc = GetProcAddress(module, c"QueryVirtualMemoryInformation".as_ptr().cast())?;
            Some(std::mem::transmute::<unsafe extern "system" fn() -> isize, Query>(proc))
        }
    });
    let query = query.as_ref()?;

    let mut info = WIN32_MEMORY_REGION_INFORMATION::default();
    // SAFETY: the query inspects our own address space and fills the
    // supplied structure. The allocation can disappear between queries.
    let ok = unsafe {
        query(
            GetCurrentProcess(),
            at as *const _,
            MemoryRegionInfo,
            std::ptr::from_mut(&mut info).cast(),
            size_of_val(&info),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(info)
}

fn allocation_end(base: usize, from: usize) -> Option<usize> {
    let info = allocation_info(base)?;
    let end = base.checked_add(info.RegionSize)?;
    (info.AllocationBase as usize == base && end >= from && end.is_multiple_of(PAGE)).then_some(end)
}

/// Skip the allocation in one query where possible, falling back to
/// galloping and binary search with `VirtualQuery` from `from`.
/// Avoids walking tens of thousands of 4KB/64KB sub-regions inside fragmented
/// `MEM_PRIVATE` game arenas or 16 GB DXCache `MEM_MAPPED` views (cut `find()`
/// from ~80,000 ms / 35% kernel CPU down to <50 ms).
fn skip_allocation(alloc_base: usize, from: usize) -> usize {
    allocation_end(alloc_base, from).unwrap_or_else(|| walk_allocation(alloc_base, from))
}

fn walk_allocation(alloc_base: usize, from: usize) -> usize {
    let mut lo = from;
    let mut step = 64usize << 10; // start at 64 KiB
    let mut hi: Option<usize> = None;
    while let Some(probe) = lo.checked_add(step) {
        if let Some(m) = query(probe)
            && m.AllocationBase as usize == alloc_base
        {
            lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            step = step.saturating_mul(2).min(1usize << 30);
        } else {
            hi = Some(probe);
            break;
        }
    }
    let Some(mut hi) = hi else {
        return lo;
    };
    while lo < hi {
        let mid = lo + ((hi - lo) / 2);
        let aligned = mid & !(PAGE - 1);
        if aligned <= lo {
            if let Some(m) = query(lo)
                && m.AllocationBase as usize == alloc_base
            {
                lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            }
            break;
        }
        if let Some(m) = query(aligned)
            && m.AllocationBase as usize == alloc_base
        {
            lo = (m.BaseAddress as usize).saturating_add(m.RegionSize);
        } else {
            hi = aligned;
        }
    }
    lo
}

// memoryapi.h: MappedDataFile is the second bit, independent of other attributes.
const MAPPED_DATA_FILE: u32 = 1 << 1;

/// At an allocation boundary the region query gives us its complete extent
/// without first walking the page table of a potentially multi-GiB region.
/// A hole, an interior address after a concurrent remap, or unavailable
/// metadata goes through the original VirtualQuery walk.
fn allocation_span(at: usize, info: &WIN32_MEMORY_REGION_INFORMATION) -> Option<(usize, bool)> {
    let end = at.checked_add(info.RegionSize)?;
    if at == 0 || info.AllocationBase as usize != at || end <= at || !end.is_multiple_of(PAGE) {
        return None;
    }
    // SAFETY: the query initializes this union. All bit patterns are valid u32s.
    let flags = unsafe { info.Anonymous.Flags };
    Some((end, flags & MAPPED_DATA_FILE != 0))
}

fn scan_region(at: usize) -> Option<(usize, bool)> {
    use windows_sys::Win32::System::Memory::MEM_MAPPED;
    if let Some(span) = allocation_info(at).and_then(|info| allocation_span(at, &info)) {
        return Some(span);
    }
    let m = query(at)?;
    let base = m.BaseAddress as usize;
    let alloc = m.AllocationBase as usize;
    let next = base.checked_add(m.RegionSize)?;
    if alloc == 0 {
        return Some((next, false));
    }
    if m.Type == MEM_MAPPED && alloc == base && base == at {
        let len = view_len(base);
        return if len == 0 { Some((next, false)) } else { Some((base.checked_add(len)?, true)) };
    }
    Some((skip_allocation(alloc, next), false))
}

/// The views of the driver's shader cache in the process.
fn find() -> Vec<CacheView> {
    const MIN_CACHE_REGION: usize = 4 << 20;
    let mut views = Vec::new();
    let mut at = 0usize;
    let mut steps = 0u32;
    while let Some((end, file)) = scan_region(at) {
        if end <= at {
            break;
        }
        let len = end - at;
        if file && len >= MIN_CACHE_REGION
            && let Some(path) = mapped_path(at).filter(|p| is_driver_cache(p))
        {
            views.push(CacheView { base: at, len, path });
        }
        at = end;
        steps = steps.wrapping_add(1);
        if steps.is_multiple_of(128) {
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let mapped: u64 = views.iter().map(|v| v.len as u64).sum();
    LAST_MAPPED_MB.store(mapped >> 20, Ordering::Relaxed);
    views
}

/// The length of the view at `base`: its regions while they share it as
/// their allocation base (O(log N) via [`skip_allocation`]).
fn view_len(base: usize) -> usize {
    let Some(m) = query(base) else {
        return 0;
    };
    if m.AllocationBase as usize != base {
        return 0;
    }
    let end = skip_allocation(base, (m.BaseAddress as usize).saturating_add(m.RegionSize));
    end.saturating_sub(base)
}

/// A single allocation snapshot must cover both endpoints of `[at, last]`.
fn covers_piece(
    view: &CacheView,
    at: usize,
    last: usize,
    info: &WIN32_MEMORY_REGION_INFORMATION,
) -> bool {
    // SAFETY: the query initialized the union; all bit patterns are valid u32s.
    let flags = unsafe { info.Anonymous.Flags };
    flags & MAPPED_DATA_FILE != 0
        && info.AllocationBase as usize == view.base
        && info.RegionSize == view.len
        && view.base <= at
        && at <= last
        && view
            .base
            .checked_add(info.RegionSize)
            .is_some_and(|end| last < end)
}

fn still_view(view: &CacheView, at: usize, last: usize) -> bool {
    // VirtualQuery can scan the whole remaining run of identical pages
    // at each endpoint, repeatedly walking the tail of a multi-GiB view.
    if let Some(info) = allocation_info(at) {
        return covers_piece(view, at, last, &info);
    }
    // Wine, older Windows, or a failed query. Never retry a known mismatch.
    [at, last].into_iter().all(|addr| {
        query(addr).is_some_and(|m| {
            m.Type == windows_sys::Win32::System::Memory::MEM_MAPPED
                && m.AllocationBase as usize == view.base
        })
    })
}

/// Bytes of `[base, base + len)` in the working set, by `QueryWorkingSetEx`
/// a piece at a time with a 1 ms pause between.
fn resident(base: usize, len: usize) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut q: Vec<[usize; 2]> = Vec::with_capacity(PIECE / PAGE);
    let mut pages = 0u64;
    let mut at = base;
    while at < base + len {
        let n = PIECE.min(base + len - at);
        q.clear();
        q.extend((0..n / PAGE).map(|i| [at + i * PAGE, 0]));
        // SAFETY: our own process; `q` holds that many entries of two words
        // (address, attributes), as the call's structure is laid out.
        if unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                q.as_mut_ptr().cast(),
                size_of_val(&q[..]) as u32,
            )
        } != 0
        {
            pages += q.iter().filter(|e| e[1] & 1 != 0).count() as u64;
        }
        at += n;
        std::thread::sleep(Duration::from_millis(1));
    }
    pages * PAGE as u64
}

/// Takes `[base, base + len)` out of the working set, [`PIECE`] bytes at a
/// time with 2 ms between, each piece only while the range is still that
/// view. Returns the pieces skipped (must be 0). `piece` runs before each.
fn take_out(view: &CacheView, piece: impl Fn()) -> u64 {
    use windows_sys::Win32::System::Memory::VirtualUnlock;
    let mut at = view.base;
    let Some(end) = view.base.checked_add(view.len) else {
        return view.len.div_ceil(PIECE) as u64;
    };
    let mut skipped = 0;
    while at < end {
        piece();
        let n = PIECE.min(end - at);
        if !still_view(view, at, at + n - 1)
            || mapped_path(at).as_deref() != Some(view.path.as_str())
        {
            skipped += (end - at).div_ceil(PIECE) as u64;
            break;
        }
        // SAFETY: a view of the process's own, checked just above; on memory
        // that is not locked the call fails with ERROR_NOT_LOCKED and has
        // taken the pages out of the working set.
        unsafe { VirtualUnlock(at as *const _, n) };
        at += n;
        std::thread::sleep(Duration::from_millis(2));
    }
    skipped
}

#[cfg(test)]
mod tests {
    use super::*;

    // Only tests exercising the real startup guard share STATE and PROBING.
    static STARTUP_TEST: Mutex<()> = Mutex::new(());

    fn cache_view(len: usize) -> CacheView {
        CacheView { base: PAGE, len, path: String::new() }
    }

    #[test]
    fn startup_warm_modes_default_to_auto() {
        for value in ["0", " off ", "FALSE"] {
            assert_eq!(WarmMode::parse(Some(value)), WarmMode::Off);
        }
        for value in ["1", "ON", " true "] {
            assert_eq!(WarmMode::parse(Some(value)), WarmMode::On);
        }
        for value in [None, Some("auto"), Some(""), Some("2"), Some("invalid")] {
            assert_eq!(WarmMode::parse(value), WarmMode::Auto);
        }
    }

    #[test]
    fn unmapped_large_files_match_nt_leaf_names_across_junctions() {
        let large = LARGE_VIEW as u64;
        let files = vec![
            ("a.NVPH".to_owned(), large),
            ("B.nvph".to_owned(), 2 * large),
            ("c.nvph".to_owned(), large - 1),
        ];
        let first = CacheView {
            path: r"\Device\HarddiskVolume1\NVIDIA\DXCache\A.nvph".into(),
            ..cache_view(LARGE_VIEW)
        };
        let duplicate = CacheView { base: 2 * LARGE_VIEW, ..first.clone() };
        let relocated = CacheView {
            path: r"\Device\HarddiskVolume2\relocated\b.NVPH".into(),
            ..cache_view(LARGE_VIEW)
        };
        assert_eq!(unmapped_large_bytes(&files, &[]), 3 * large);
        assert_eq!(unmapped_large_bytes(&files, &[first.clone(), duplicate]), 2 * large);
        assert_eq!(unmapped_large_bytes(&files, &[first, relocated]), 0);
    }

    #[test]
    fn startup_actions_check_only_the_ram_needed_for_the_probe() {
        let mut state = TrimState { done: Vec::new(), allow_inline: true };
        let views = [cache_view(LARGE_VIEW)];
        let no_check = |_| panic!("unexpected RAM check");
        let remaining = Some(2u64 << 30);
        assert_eq!(state.begin_warm(WarmMode::Auto, &views, Some(0), no_check), WarmAction::Clamp);
        assert!(!state.allow_inline);
        assert_eq!(state.begin_warm(WarmMode::Off, &views, None, no_check), WarmAction::Trim);
        assert_eq!(state.begin_warm(WarmMode::Off, &[], None, no_check), WarmAction::Skip);
        assert_eq!(state.begin_warm(WarmMode::On, &views, remaining, no_check), WarmAction::Probe);
        assert_eq!(state.begin_warm(WarmMode::On, &[], None, no_check), WarmAction::Probe);
        assert_eq!(state.begin_warm(WarmMode::Auto, &views, None, no_check), WarmAction::ProbeMapped);
        for fits in [false, true] {
            let action = state.begin_warm(WarmMode::Auto, &[], remaining, |bytes| {
                assert_eq!(bytes, None);
                fits
            });
            assert_eq!(action, if fits { WarmAction::Probe } else { WarmAction::Skip });
            let action = state.begin_warm(WarmMode::Auto, &views, remaining, |bytes| {
                assert_eq!(bytes, remaining);
                fits
            });
            assert_eq!(action, if fits { WarmAction::ProbeMapped } else { WarmAction::ClampOnWorkers });
            assert!(!state.allow_inline);
        }
    }

    #[test]
    fn auto_requires_known_physical_headroom_including_the_margin() {
        let cache = 12u64 << 30;
        let needed = cache + RAM_MARGIN;
        assert!(!fits_in_ram(Some(4 << 30), Some(cache)));
        assert!(!fits_in_ram(Some(needed - 1), Some(cache)));
        assert!(fits_in_ram(Some(needed), Some(cache)));
        assert!(fits_in_ram(Some(16 << 30), Some(cache)));
        assert!(!fits_in_ram(None, Some(0)));
        assert!(!fits_in_ram(Some(u64::MAX), None));
        assert!(!fits_in_ram(Some(u64::MAX), Some(u64::MAX)));
    }

    #[test]
    fn probe_guard_clears_on_error_and_unwind() {
        let flag = AtomicBool::new(false);
        let failure = || -> Result<(), ()> {
            let _guard = ProbeGuard::begin(&flag);
            assert!(flag.load(Ordering::Acquire));
            Err(())
        };
        assert_eq!(failure(), Err(()));
        assert!(!flag.load(Ordering::Acquire));
        assert!(std::panic::catch_unwind(|| {
            let _guard = ProbeGuard::begin(&flag);
            panic!("synthetic probe failure");
        }).is_err());
        assert!(!flag.load(Ordering::Acquire));
    }

    #[test]
    fn live_probe_blocks_trimming_and_skipped_probe_keeps_workers() {
        let _serial = STARTUP_TEST.lock().unwrap();
        let mut state = STATE.lock().unwrap();
        let guard = ProbeGuard::begin(&PROBING);
        state.done.push(cache_view(1 << 30));
        state.allow_inline = true;
        assert!(!state.publish_warm());
        assert!(!warm_mapped());
        drop(state);
        assert!(lock_for_trim().is_none(), "no take_out during CRC walk");
        drop(guard);
        let mut state = lock_for_trim().unwrap();
        assert!(state.publish_warm());
        assert!(warm_mapped());
        state.allow_inline = false;
        assert!(!state.publish_warm(), "a later trim cannot override a skipped probe");
        assert!(!warm_mapped());
        state.done.clear();
    }

    #[test]
    fn disabled_and_low_ram_starts_leave_the_clamp_to_the_startup_hold() {
        let _serial = STARTUP_TEST.lock().unwrap();
        let off = WarmMode::parse(Some("0"));
        // A panic on the probe worker would be reported as a failed compile.
        // Observe any unexpected call on the test thread instead.
        static CALLED: AtomicBool = AtomicBool::new(false);
        let unexpected = || CALLED.swap(true, Ordering::Relaxed);
        let no_trim = |_: &CacheView| panic!("unexpected trim");
        let no_files = || panic!("unexpected inventory");
        assert!(!warm_views(off, Vec::new, no_files, |_| panic!(), unexpected, unexpected, no_trim));
        assert!(!warm_views(WarmMode::Auto, Vec::new, no_files, |_| false, unexpected, unexpected, no_trim));
        // Off still trims existing mappings without opening the inline gate.
        assert!(warm_views(off, || vec![cache_view(LARGE_VIEW)], no_files, |_| panic!(), unexpected, unexpected, |_| 0));
        assert!(!CALLED.load(Ordering::Relaxed));
        assert!(!warm_mapped());
        lock_for_trim().unwrap().done.clear();
    }

    #[test]
    fn startup_compiles_a_new_shader_and_the_clamp() {
        use std::cell::Cell;
        for (probe, clamp) in [(true, true), (true, false), (false, true), (false, false)] {
            let ran = Cell::new((0, 0));
            let ok = startup_shaders(
                || { ran.set((ran.get().0 + 1, ran.get().1)); probe },
                || { ran.set((ran.get().0, ran.get().1 + 1)); clamp },
            );
            assert_eq!(ran.get(), (1, 1), "a failed probe must not leave the clamp to the world");
            assert_eq!(ok, probe && clamp);
        }
    }

    #[test]
    fn mapped_auto_holds_trims_on_the_probe_worker_and_rescans_after_the_clamp() {
        let _serial = STARTUP_TEST.lock().unwrap();
        let caller = std::thread::current().id();
        let second = std::sync::Arc::new(AtomicBool::new(false));
        let mapped = second.clone();
        let mut scans = 0;
        let mut trimmed = Vec::new();
        let first = cache_view(8 << 30);
        lock_for_trim().unwrap().done.push(first.clone());
        let changed = warm_views(
            WarmMode::Auto,
            || {
                scans += 1;
                if second.load(Ordering::Acquire) {
                    assert!(!is_probing());
                    vec![first.clone(), cache_view(16 << 30)]
                } else {
                    vec![first.clone()]
                }
            },
            || Some(Vec::new()),
            |_| panic!("already mapped"),
            || panic!("all files mapped"),
            move || {
                assert_ne!(std::thread::current().id(), caller);
                assert!(STATE.try_lock().is_ok(), "no trim lock across driver calls");
                assert!(lock_for_trim().is_none(), "no take_out while the clamp maps DXCache");
                assert!(!warm_mapped());
                mapped.store(true, Ordering::Release);
                true
            },
            |view| {
                trimmed.push(view.len);
                0
            },
        );
        assert!(changed);
        assert_eq!(scans, 2);
        assert_eq!(trimmed, [16 << 30]);
        assert!(warm_mapped());
        let mut state = lock_for_trim().unwrap();
        state.done.clear();
        state.allow_inline = false;
        assert!(!state.publish_warm());
    }

    #[test]
    fn mapped_auto_probes_a_second_file_only_with_headroom_and_keeps_low_ram_on_workers() {
        let _serial = STARTUP_TEST.lock().unwrap();
        for fits in [false, true] {
            let probed = std::sync::Arc::new(AtomicBool::new(false));
            let compiled = probed.clone();
            let clamped = std::sync::Arc::new(AtomicBool::new(false));
            let warmed = clamped.clone();
            let mut scans = 0;
            let mut trimmed = Vec::new();
            let changed = warm_views(
                WarmMode::Auto,
                || {
                    scans += 1;
                    let mut views = vec![cache_view(LARGE_VIEW)];
                    if clamped.load(Ordering::Acquire) {
                        views.push(cache_view(2 * LARGE_VIEW));
                    }
                    views
                },
                || Some(vec![("other.nvph".into(), 2 << 30)]),
                |bytes| {
                    assert_eq!(bytes, Some(2 << 30));
                    fits
                },
                move || {
                    compiled.store(true, Ordering::Release);
                    true
                },
                move || {
                    assert!(is_probing());
                    assert!(lock_for_trim().is_none());
                    warmed.store(true, Ordering::Release);
                    true
                },
                |view| {
                    assert!(!is_probing());
                    trimmed.push(view.len);
                    0
                },
            );
            assert!(changed);
            assert_eq!(scans, 2);
            assert!(clamped.load(Ordering::Acquire));
            assert_eq!(probed.load(Ordering::Acquire), fits);
            assert!(!is_probing());
            assert_eq!(trimmed, [LARGE_VIEW, 2 * LARGE_VIEW]);
            let mut state = lock_for_trim().unwrap();
            assert_eq!(state.allow_inline, fits);
            assert_eq!(state.publish_warm(), fits);
            state.done.clear();
            state.allow_inline = false;
            assert!(!state.publish_warm());
        }
    }

    #[test]
    fn failed_clamp_restores_trims_and_keeps_inline_compiles_disabled() {
        let _serial = STARTUP_TEST.lock().unwrap();
        assert!(warm_views(
            WarmMode::Auto,
            || vec![cache_view(LARGE_VIEW)],
            || Some(Vec::new()),
            |_| panic!(),
            || panic!(),
            || false,
            |_| 0,
        ));
        let mut state = lock_for_trim().unwrap();
        assert!(!state.publish_warm());
        state.done.clear();
    }

    #[test]
    fn progress_timeouts_keep_waiting_for_the_probe() {
        use std::sync::mpsc::{channel, RecvTimeoutError};
        let (send, recv) = channel();
        let mut ticks = 0;
        let result = wait_for_probe(&recv, Duration::ZERO, Duration::from_secs(60), |_| {
            ticks += 1;
            if ticks == 3 {
                send.send(true).unwrap();
            }
        });
        assert_eq!(result, Ok(true));
        assert_eq!(ticks, 3);
        // A live but blocked clamp must time out even before the next progress tick.
        let expired = wait_for_probe(&recv, Duration::from_secs(15), Duration::ZERO, |_| panic!());
        assert_eq!(expired, Err(RecvTimeoutError::Timeout));
        drop(send);
        assert_eq!(wait_for_probe(&recv, Duration::ZERO, Duration::ZERO, |_| panic!()), Err(RecvTimeoutError::Disconnected));
    }

    #[test]
    fn needs_probe() {
        let small = cache_view(16 << 20);
        assert!(super::needs_probe(&[]));
        assert!(super::needs_probe(std::slice::from_ref(&small)));
        assert!(super::needs_probe(&[small.clone(), cache_view((1 << 30) - PAGE)]));
        assert!(!super::needs_probe(&[small, cache_view(1 << 30)]));
        assert!(!super::needs_probe(&[cache_view((1 << 30) + PAGE)]));
    }

    #[test]
    fn burst_timer_retrims_on_long_wait() {
        let mut timer = BurstTimer::default();
        let start = Instant::now();
        let mut done = vec![cache_view(1 << 30)];
        let fresh = cache_view(16 << 20);
        let mut seen = Vec::new();
        assert!(!request_retrim(true));
        assert!(!PENDING.load(Ordering::Acquire));
        assert!(!RETRIM.load(Ordering::Relaxed));
        assert!(request_retrim(false));
        assert_eq!(timer.delay(start, PENDING.load(Ordering::Acquire)), Some(BurstTimer::DEBOUNCE));
        assert!(!take_retrim(Some(1)), "a scheduled look must leave the request pending");
        let first = start + BurstTimer::DEBOUNCE;
        assert_eq!(timer.delay(first, PENDING.swap(false, Ordering::Acquire)), Some(Duration::ZERO));
        trim_views(&mut done, &[&fresh], take_retrim(None), |v| {
            seen.push(v.len);
            0
        });
        assert_eq!(seen, [16 << 20, 1 << 30]);
        assert_eq!(done.len(), 2);
        timer.completed(first);
        assert!(request_check(&PENDING, false));
        assert_eq!(timer.delay(first, PENDING.load(Ordering::Acquire)), Some(BurstTimer::COOLDOWN));
        let next = first + BurstTimer::COOLDOWN;
        assert_eq!(timer.delay(next, PENDING.swap(false, Ordering::Acquire)), Some(Duration::ZERO));
        trim_views(&mut done, &[], take_retrim(None), |_| panic!("ordinary pass"));
    }

    #[test]
    fn uncached_completions_wake_once_per_gameplay_burst() {
        let pending = AtomicBool::new(false);
        assert!(!request_check(&pending, true));
        assert!(!pending.load(Ordering::Relaxed));
        assert!(request_check(&pending, false));
        for _ in 0..100 {
            assert!(!request_check(&pending, false));
        }
        // The worker clears the request before it scans, so a completion
        // during a slow scan can still request another pass.
        pending.store(false, Ordering::Relaxed);
        assert!(request_check(&pending, false));
    }

    #[test]
    fn uncached_bursts_have_a_fixed_deadline_and_a_trailing_check() {
        let mut timer = BurstTimer::default();
        let start = Instant::now();
        let first = start + BurstTimer::DEBOUNCE;
        assert_eq!(timer.delay(start, false), None);
        assert_eq!(timer.delay(start, true), Some(BurstTimer::DEBOUNCE));
        // A pressure sample or scheduled look may interrupt the debounce.
        let midway = start + BurstTimer::DEBOUNCE / 2;
        assert_eq!(timer.delay(midway, true), Some(first - midway));
        assert_eq!(timer.delay(first, true), Some(Duration::ZERO));
        let finish = first + Duration::from_secs(1);
        timer.completed(finish);
        assert_eq!(timer.delay(finish, true), Some(BurstTimer::COOLDOWN));
        let next = finish + BurstTimer::COOLDOWN;
        assert_eq!(timer.delay(next, true), Some(Duration::ZERO));
        timer.completed(next);
        assert_eq!(timer.delay(next, false), None);
        assert_eq!(timer.delay(next + Duration::from_secs(600), true), Some(BurstTimer::DEBOUNCE));
    }

    #[test]
    fn early_check_preserves_explicit_schedules_and_non_native_paths() {
        assert_eq!(Schedule::parse(None), Some(Schedule::Automatic));
        assert_eq!(Schedule::parse(Some(" 1 ")), Some(Schedule::Automatic));
        for schedule in [Schedule::Automatic, Schedule::Pressure] {
            assert!(schedule.adaptive(true));
            assert!(!schedule.adaptive(false));
        }
        assert!(!Schedule::Automatic.keep_waiting(1, false));
        for (value, secs) in [("report", 60), ("60", 60), ("8", 8), ("2", 2)] {
            let schedule = Schedule::parse(Some(value)).unwrap();
            assert!(!schedule.adaptive(true));
            assert_eq!(schedule.interval(), Duration::from_secs(secs));
            assert_eq!(schedule == Schedule::Report, value == "report");
        }
        for value in ["0", "off", "", "invalid"] {
            assert_eq!(Schedule::parse(Some(value)), None);
        }
    }

    #[test]
    fn pressure_trial_can_accelerate_the_third_look_once_after_a_late_mapping() {
        let schedule = Schedule::parse(Some("pressure")).unwrap();
        assert_eq!(schedule, Schedule::Pressure);
        assert!(schedule.keep_waiting(1, false)); // No views yet.
        assert!(schedule.keep_waiting(2, false)); // First sight of the mapping.
        let floor = Some(2048);
        let mut elapsed = Duration::ZERO;
        let mut samples = [(30945, 10069), (33002, 1646), (32897, 1554)].into_iter();
        assert!(wait_for_pressure(
            schedule.interval(),
            Duration::from_millis(500),
            |dt| elapsed += dt,
            || physical_pressure(samples.next(), floor),
        ));
        assert_eq!(elapsed, Duration::from_millis(1500));
        assert!(!schedule.keep_waiting(3, true));
        assert!(!schedule.keep_waiting(LOOKS, false));
        assert!(!physical_pressure(None, floor));
        assert!(!physical_pressure(Some((4096, 1024)), None));
        assert!(!physical_pressure(Some((1024, 4096)), floor));
        assert!(!physical_pressure(Some((1800, 1500)), floor));
        assert!(!physical_pressure(Some((2048, 2048)), floor));
        assert!(physical_pressure(Some((2048, 2047)), floor));
    }

    #[test]
    fn first_check_advances_only_on_consecutive_physical_pressure() {
        use crate::pipeline::MemoryLimit::{Commit, Ram};
        let run = |samples: &[Option<crate::pipeline::MemoryLimit>]| {
            let mut samples = samples.iter().copied();
            let mut elapsed = Duration::ZERO;
            let early = wait_for_pressure(
                Schedule::Automatic.interval(),
                Duration::from_secs(1),
                |dt| elapsed += dt,
                || samples.next().flatten() == Some(Ram),
            );
            (early, elapsed.as_secs())
        };
        assert_eq!(run(&[]), (false, 60));
        assert_eq!(run(&[Some(Ram), None, Some(Ram)]), (false, 60));
        assert_eq!(run(&[Some(Commit), Some(Commit), Some(Ram)]), (false, 60));
        assert_eq!(run(&[None, Some(Ram), Some(Ram)]), (true, 3));
        assert_eq!(run(&[Some(Ram), Some(Commit), Some(Ram), Some(Ram)]), (true, 4));
    }

    #[test]
    fn looks_at_the_start_only_when_a_large_view_is_mapped() {
        let large = [cache_view(16 << 20), cache_view(16 << 30)];
        assert!(trims_at_start(true, &large));
        assert!(!trims_at_start(true, &large[..1]));
        assert!(!trims_at_start(true, &[]));
        // Explicit intervals, reports, other vendors and Wine.
        assert!(!trims_at_start(false, &large));
    }

    #[test]
    fn pass_priority_follows_the_bulk_build() {
        use windows_sys::Win32::System::Threading::{
            GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_IDLE, THREAD_PRIORITY_NORMAL,
        };
        std::thread::spawn(|| {
            // SAFETY: a plain query on our own thread.
            let priority = || unsafe { GetThreadPriority(GetCurrentThread()) };
            let pass = Pass::begin(false);
            assert_eq!(priority(), THREAD_PRIORITY_IDLE);
            // The build starts and the world comes up between two pieces.
            for bulk in [true, true, false, true] {
                pass.follow(bulk);
                assert_eq!(priority(), if bulk { THREAD_PRIORITY_NORMAL } else { THREAD_PRIORITY_IDLE });
            }
            // However it ends, it never stays raised for the next wait.
            drop(pass);
            assert_eq!(priority(), THREAD_PRIORITY_IDLE);
            drop(Pass::begin(true));
            assert_eq!(priority(), THREAD_PRIORITY_IDLE);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn scheduled_and_critical_retrims_share_one_cooldown() {
        let (critical, pending) = (AtomicBool::new(false), AtomicBool::new(false));
        let start = Instant::now();
        let mut timer = BurstTimer::default();
        // An early look has just trimmed and asks for another round.
        timer.cool_down(start);
        request_critical(&critical, &pending);
        assert_eq!(timer.delay(start, pending.load(Ordering::Acquire)), Some(BurstTimer::COOLDOWN));
        // pressure_now() meanwhile joins that request, it does not hurry it.
        let later = start + Duration::from_secs(1);
        request_critical(&critical, &pending);
        assert_eq!(timer.delay(later, pending.load(Ordering::Acquire)), Some(BurstTimer::COOLDOWN - Duration::from_secs(1)));
        let due = start + BurstTimer::COOLDOWN;
        assert_eq!(timer.delay(due, pending.swap(false, Ordering::Acquire)), Some(Duration::ZERO));
        assert!(take_critical(&critical, None, || true));
        timer.completed(due);
        request_critical(&critical, &pending);
        assert_eq!(timer.delay(due, true), Some(BurstTimer::COOLDOWN));
        // The trial's two 500 ms samples pull a look forward 1 s after the
        // trim at the start. It finds nothing new, and the earlier views wait.
        let (critical, pending) = (AtomicBool::new(false), AtomicBool::new(false));
        let mut timer = BurstTimer::default();
        timer.completed(start);
        timer.looked(later, false, false, &critical, &pending);
        assert!(!critical.load(Ordering::Relaxed) && !pending.load(Ordering::Acquire), "no pressure, no request");
        timer.looked(later, false, true, &critical, &pending);
        assert_eq!(timer.delay(later, pending.load(Ordering::Acquire)), Some(BurstTimer::COOLDOWN - Duration::from_secs(1)));
        // Had it trimmed a new view, the cooldown would start over.
        timer.looked(later, true, true, &critical, &pending);
        assert_eq!(timer.delay(later, pending.load(Ordering::Acquire)), Some(BurstTimer::COOLDOWN));
        assert!(!take_critical(&critical, Some(2), || panic!("a look never takes it")));
        assert!(take_critical(&critical, None, || true));
        // A request already timed waits for a look that trims before it.
        let mut timer = BurstTimer::default();
        assert_eq!(timer.delay(start, true), Some(BurstTimer::DEBOUNCE));
        timer.cool_down(start);
        assert_eq!(timer.delay(start, true), Some(BurstTimer::COOLDOWN));
    }

    #[test]
    fn a_critical_request_trims_again_only_while_ram_is_still_low() {
        let flag = AtomicBool::new(false);
        assert!(!take_critical(&flag, None, || panic!("nothing asked")));
        flag.store(true, Ordering::Relaxed);
        assert!(!take_critical(&flag, Some(1), || panic!("a scheduled look leaves it pending")));
        assert!(take_critical(&flag, None, || true));
        assert!(!take_critical(&flag, None, || true), "one pass for each request");
        // The pass it waited for returned the RAM.
        flag.store(true, Ordering::Relaxed);
        assert!(!take_critical(&flag, None, || false));
        assert!(!flag.load(Ordering::Relaxed));
        // Without a trimmer there is nothing to ask for or to announce.
        pressure_now();
        assert!(!CRITICAL.load(Ordering::Relaxed));
        assert!(!reclaiming());
    }

    #[test]
    fn skips_a_partly_committed_reservation_without_crossing_its_end() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };

        let size = 32 * PAGE;
        // SAFETY: reserve private pages and commit only the first one.
        let ptr = unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, PAGE_READWRITE) };
        assert!(!ptr.is_null());
        let base = ptr as usize;
        // SAFETY: the first page lies in our reservation.
        let committed = unsafe { VirtualAlloc(ptr, PAGE, MEM_COMMIT, PAGE_READWRITE) };
        let from = base + PAGE;
        let direct = allocation_end(base, from);
        let walked = walk_allocation(base, from);
        let skipped = skip_allocation(base, from);
        let scanned = scan_region(base);
        let interior = allocation_end(from, from + PAGE);
        let too_short = allocation_end(base, base + size + PAGE);
        let private = CacheView {
            base,
            len: size,
            path: String::new(),
        };
        let mistaken_for_file = still_view(&private, from, base + size - 1);
        // SAFETY: release the whole reservation by its original base.
        unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
        assert_eq!(committed, ptr);
        assert_eq!(walked, base + size);
        assert_eq!(skipped, walked);
        assert_eq!(scanned, Some((walked, false)));
        assert!(direct.is_none_or(|end| end == walked));
        assert_eq!(interior, None);
        assert_eq!(too_short, None);
        assert!(!mistaken_for_file);
    }

    #[cfg(windows)]
    #[test]
    fn interior_query_recognizes_a_real_read_only_data_view() {
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile,
        };

        // A separate data view of the first four pages of this test binary.
        // Do not trim it or inspect any caller-owned cache.
        let file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
        let len = PAGE * 4;
        // SAFETY: the file stays open through creation, and the mapped view
        // holds a reference to the mapping after the handle is closed.
        let mapped = unsafe {
            let handle = CreateFileMappingW(
                file.as_raw_handle(), std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null(),
            );
            assert!(!handle.is_null());
            let mapped = MapViewOfFile(handle, FILE_MAP_READ, 0, 0, len);
            CloseHandle(handle);
            mapped
        };
        let base = mapped.Value as usize;
        assert_ne!(base, 0);
        let view = CacheView { base, len, path: String::new() };
        let at = base + PAGE;
        let last = base + len - 1;
        let info = allocation_info(at);
        let span = scan_region(base);
        let valid = still_view(&view, at, last);
        // SAFETY: the test owns this view and no longer queries it.
        unsafe { UnmapViewOfFile(mapped) };
        assert!(valid);
        assert_eq!(span, Some((base + len, true)));
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: look up a symbol in an already loaded system module.
        let supported = unsafe {
            let module = GetModuleHandleA(c"api-ms-win-core-memory-l1-1-4.dll".as_ptr().cast());
            !module.is_null()
                && GetProcAddress(module, c"QueryVirtualMemoryInformation".as_ptr().cast()).is_some()
        };
        if supported && !crate::host::on_wine() {
            assert!(info.is_some(), "native query rejected the test file mapping");
        }
        if let Some(info) = info {
            assert!(covers_piece(&view, at, last, &info));
        }
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn checks_both_endpoints_and_identity_of_large_file_views() {
        // Synthetic metadata only. No large mapping or working-set changes.
        let base = 1usize << 36;
        let len = 16usize << 30;
        let end = base + len;
        let view = CacheView {
            base,
            len,
            path: String::new(),
        };
        let mut info = WIN32_MEMORY_REGION_INFORMATION {
            AllocationBase: base as *mut _,
            RegionSize: len,
            ..Default::default()
        };
        info.Anonymous.Flags = 0b10; // MappedDataFile
        assert!(covers_piece(&view, base, end - 1, &info));
        info.Anonymous.Flags = 0b10000010; // Also carries an unrelated attribute.
        assert_eq!(allocation_span(base, &info), Some((end, true)));
        assert_eq!(allocation_span(base + PAGE, &info), None);
        let mut fake = info;
        fake.RegionSize = 0;
        assert_eq!(allocation_span(base, &fake), None);
        fake.RegionSize = usize::MAX;
        assert_eq!(allocation_span(base, &fake), None);
        fake.RegionSize = len;
        fake.Anonymous.Flags = 1;
        assert_eq!(allocation_span(base, &fake), Some((end, false)));
        assert_eq!(len / PIECE, 256);
        for at in (base..end).step_by(PIECE) {
            assert!(covers_piece(&view, at, at + PIECE - 1, &info));
        }
        assert!(covers_piece(&view, end - PAGE, end - 1, &info));
        assert!(!covers_piece(&view, base - PAGE, base, &info));
        assert!(!covers_piece(&view, end - PAGE, end, &info));
        assert!(!covers_piece(&view, end, end - 1, &info));

        // Even if the current piece still fits, a replacement is not this view.
        let at = base + PIECE;
        let last = at + PIECE - 1;
        info.AllocationBase = (base + PAGE) as *mut _;
        assert!(!covers_piece(&view, at, last, &info));
        info.AllocationBase = base as *mut _;
        for size in [len - PAGE, len + PAGE] {
            info.RegionSize = size;
            assert!(!covers_piece(&view, at, last, &info));
        }
        info.RegionSize = len;
        // Unknown, private, image, pagefile and physical mappings.
        for flags in [0, 1, 4, 8, 16] {
            info.Anonymous.Flags = flags;
            assert!(!covers_piece(&view, at, last, &info));
        }
    }

    #[test]
    fn skips_all_pieces_if_the_view_end_overflows() {
        let view = CacheView {
            base: usize::MAX - PAGE + 1,
            len: PIECE + PAGE,
            path: String::new(),
        };
        assert_eq!(take_out(&view, || {}), 2);
    }

    #[test]
    fn names_the_driver_cache() {
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\408da91c99a368bd.nvph"
        ));
        assert!(is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DxCache\0002a91c.nvph"
        ));
        assert!(!is_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\D3DSCache\31ef\a.dxcache-shm"
        ));
    }

    #[test]
    fn names_a_relocated_driver_cache() {
        let dir = cache_prefix(r"\Device\HarddiskVolume7\Shaders\DXCache").unwrap();
        assert_eq!(dir, r"\device\harddiskvolume7\shaders\dxcache\");
        let dir = Some(dir.as_str());
        assert!(in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache\408da91c.nvph", dir));
        assert!(in_driver_cache(
            r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\a.nvph",
            dir
        ));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache2\a.nvph", dir));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\other.bin", dir));
        assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache\a.nvph", None));
    }

    #[test]
    fn refuses_a_volume_root_as_the_cache_folder() {
        assert_eq!(cache_prefix(r"\Device\HarddiskVolume7\"), None);
        assert_eq!(cache_prefix(r"\Device\HarddiskVolume7"), None);
        assert_eq!(cache_prefix(r"C:\Shaders\DXCache"), None);
        assert_eq!(
            cache_prefix(r"\Device\HarddiskVolume7\DXCache\").as_deref(),
            Some(r"\device\harddiskvolume7\dxcache\")
        );
    }

    #[test]
    fn resolves_a_real_folder_through_a_junction() {
        // Removes the junction itself first (never the target's contents through
        // it), then the temp tree, even when an assert below fails.
        struct Cleanup {
            base: std::path::PathBuf,
            link: std::path::PathBuf,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir(&self.link);
                let _ = std::fs::remove_dir_all(&self.base);
            }
        }
        let base = std::env::temp_dir().join(format!("larp-dxcache-{}", std::process::id()));
        let target = base.join("Target").join("DXCache");
        let link = base.join("Link");
        let _cleanup = Cleanup { base: base.clone(), link: link.clone() };
        std::fs::create_dir_all(&target).unwrap();
        let made = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(&link)
            .arg(&target)
            .output()
            .expect("cmd /C mklink /J could not be started");
        // A junction needs no admin rights; failing here means the test checked nothing.
        assert!(
            made.status.success(),
            "mklink /J failed ({}): {}{}",
            made.status,
            String::from_utf8_lossy(&made.stdout),
            String::from_utf8_lossy(&made.stderr)
        );
        std::fs::write(target.join("first.nvph"), [0u8; 17]).unwrap();
        std::fs::write(target.join("second.bin"), [0u8; 31]).unwrap();
        std::fs::create_dir(target.join("nested")).unwrap();
        std::fs::write(target.join("nested/ignored"), [0u8; 10]).unwrap();
        assert_eq!(cache_bytes(&link), Some(48));
        assert_eq!(cache_bytes(&base.join("missing")), Some(0));
        let via_link = final_nt_path(&link).unwrap();
        assert_eq!(via_link, final_nt_path(&target).unwrap());
        assert!(via_link.ends_with("\\target\\dxcache\\"), "{via_link}");
        assert_eq!(final_nt_path(&base.join("missing")), None);
    }
}
