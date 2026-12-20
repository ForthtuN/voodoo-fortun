//! NVIDIA DLSS 5 neural rendering ("DLSS-NR") on the title's finished
//! picture. Experimental and off by default. Enable via F10 or the launcher.
//!
//! Adapted from bangforyourbuck-sudo (VODKA #479, 27e8bae), with the
//! capability and debounce design from somacoder (#272, f83fb8d). Based on
//! work by Git-Uzair and morphberry, HDR by Giuseppe Barchetta and
//! resolution scaling by Jx275. Live tuning and chained evaluation adapted
//! from @amazedturnip (VODKA #2531). GPL-3.0.
//!
//! Feature 18 is reserved in the public NGX headers. The parameter names
//! come from the community integrations and may change with the driver.
//!
//! Native Windows, GeForce RTX only. Every copy of nvngx_dlssnr.dll on
//! NGX's search path must be Authenticode-signed by NVIDIA Corporation.
//! Prefer the signed model when NGX reports support. The separate openNR
//! backend accepts only the pinned build in dlss-nr-compat, outside NGX's
//! folders (larpcity/larp#3157, @Git-Uzair, @morphberry, @clshortfuse).
//!
//! It runs at the title's present ([`present`], from `Host::present`), on
//! the picture the title hands to the display, before frame generation
//! reads it, so generated frames are made from the picture it gives. Its
//! guides are the frame's depth and motion vectors, the copies frame
//! generation gathers at the title's upscaler dispatch
//! ([`crate::dlssfg::peek_for_nr`]); a present without them (a menu, a
//! film) is shown as it is. All on a list of ours on the graphics queue,
//! behind the title's lists and before the present's own: behind every
//! compute flight of the title's in the air too, and marked so that its
//! later compute work goes behind it, since the picture and the guides
//! may be made there (`Host::run_own_over_picture`). It holds the picture
//! until it has run (`nr/shader.hlsl` does the colour work):
//!
//! - a pass of ours makes the "proxy" the model is shown: the picture as
//!   8-bit, display-encoded colour at the model's working size ([`scale`]:
//!   100%, 75%, 50% or 25% of each side). An HDR10 picture is
//!   brought to linear light relative to the paper white and pressed into
//!   the proxy's range by one hue-keeping scalar;
//! - the model is evaluated on the proxy;
//! - a second pass lays the model's answer on the picture at its own size
//!   and in its own encoding, into a private presentation texture. The
//!   title's image is never a copy destination. Where the source matches
//!   the proxy (full-size SDR), we use the model's answer. Where the source
//!   is finer or brighter than that (the model worked smaller, or an HDR
//!   highlight was pressed into the proxy), the model's change is laid on
//!   as a ratio of each channel's light, so the picture keeps its own
//!   detail and highlights.
//!
//! Not done: the model's interface and mask inputs (planes the title lays
//! over its picture stay out of it; an interface drawn into the picture
//! goes through the model). A floating-point HDR picture (scRGB) is shown
//! as it is; the title presents HDR10.

mod runtime;
mod timing;

use crate::cardmem::{Figures, fresh_figures};
use crate::overlay::advisor::vram;
use crate::resource::HostTexture;
use std::any::Any;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED;
use windows::core::Interface;

use crate::dlss::{Map, succeeded};
use crate::host::{Host, transition};

/// `NVSDK_NGX_Feature_Reserved18` (`nvsdk_ngx_defs.h`): neural rendering.
const NGX_FEATURE_NEURAL_RENDERING: i32 = 18;

/// The state the proxy is in between lists: read by the model.
const PROXY_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
/// The model output rests in UAV state. The presentation surface rests in COMMON.
const OUTPUT_REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

/// The proxy's and the model's format: the one the model was seen to take.
const PROXY_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

/// HDR10: the most a pixel's light is raised by the model's change (a
/// highlight in a part the model brightened as a whole, at a working size
/// below the picture's).
const MAX_RATIO: f32 = 2.0;

/// Evaluations NGX refuses in a row before neural rendering is given up.
const GIVE_UP_AFTER: u32 = 8;

// Only settings.ini drives these choices. No shader preparation inputs,
// polling or global search path changes. The direct safety override is read once.
// Zero is off, one is waiting for the runtime check. Values above one
// identify a specific activation, so a late probe cannot undo an F10 edit.
const PENDING: u64 = 1;
static ASKED_SCALE: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
static ASKED_PASSES: AtomicU32 = AtomicU32::new(PASSES_MIN);
static ASKED_STYLE: AtomicU32 = AtomicU32::new(STYLE_NATURAL);
static ASKED_STRENGTH: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
static ASKED_DETAIL: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
static ASKED_LOCAL_TONE: AtomicU32 = AtomicU32::new(0.0_f32.to_bits());
static ASKED_SKIN_DETAIL: AtomicU32 = AtomicU32::new((-1.0_f32).to_bits());
static ASKED_AUTO_MASK: AtomicBool = AtomicBool::new(true);
static ASKED_PRESET: AtomicU32 = AtomicU32::new(PRESET_AUTO);
static EPOCH: AtomicU64 = AtomicU64::new(0);
static NEEDS_CLEANUP: AtomicBool = AtomicBool::new(false);
static GIVEN_UP: OnceLock<String> = OnceLock::new();
static ACTIVE_SCALE: AtomicU32 = AtomicU32::new(0);
static ACTIVE_PASSES: AtomicU32 = AtomicU32::new(PASSES_MIN);
static ACTIVE_REQUESTED_PASSES: AtomicU32 = AtomicU32::new(PASSES_MIN);
static ACTIVE_PRESET: AtomicU32 = AtomicU32::new(PRESET_AUTO);
static ACTIVE_DETAIL: AtomicU32 = AtomicU32::new(1.0_f32.to_bits());
static BUSY: AtomicU64 = AtomicU64::new(0);
static EVALUATED: AtomicU64 = AtomicU64::new(0);
static NO_INPUTS: AtomicU64 = AtomicU64::new(0);
static NOT_THIS_PICTURE: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static FEATURES: AtomicU64 = AtomicU64::new(0);

fn held<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

// #3123 (@0xNic11). The owner is held even while NR is off, including
// after consuming an interrupted session. A second process cannot mistake
// a live marker for a crash or disarm another process's marker.
static RUN: OnceLock<Mutex<Run>> = OnceLock::new();
static DIRECT_LEGACY: AtomicBool = AtomicBool::new(false);
static CLOSED: AtomicBool = AtomicBool::new(false);

struct Run {
    _owner: File,
    marker: PathBuf,
    build: &'static str,
    admitted: bool,
    armed: bool,
}

fn ordinary(metadata: &fs::Metadata) -> io::Result<()> {
    const REPARSE_POINT: u32 = 0x400;
    if metadata.file_attributes() & REPARSE_POINT != 0 {
        return Err(io::Error::other("redirected NR session path"));
    }
    Ok(())
}

impl Run {
    fn acquire(marker: PathBuf, build: &'static str) -> io::Result<Self> {
        const OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        let owner = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(0)
            .custom_flags(OPEN_REPARSE_POINT)
            .open(marker.with_extension("owner"))?;
        ordinary(&owner.metadata()?)?;
        Ok(Self {
            _owner: owner,
            marker,
            build,
            admitted: false,
            armed: false,
        })
    }

    // Never parse a stale marker. Even a zero-byte write is evidence.
    fn start(&mut self) -> io::Result<bool> {
        match fs::symlink_metadata(&self.marker) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                self.admitted = true;
                Ok(true)
            }
            Err(e) => Err(e),
            Ok(meta) => {
                ordinary(&meta)?;
                fs::remove_file(&self.marker)?;
                Ok(false)
            }
        }
    }

    fn arm(&mut self, evidence: &str) -> io::Result<()> {
        let build = self.build;
        self.persist(|file| writeln!(file, "build={build:.128}\n{evidence:.512}"))
    }

    fn persist(&mut self, write: impl FnOnce(&mut File) -> io::Result<()>) -> io::Result<()> {
        if !self.admitted || self.armed {
            return Err(io::Error::other("NR admission closed"));
        }
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .share_mode(0)
            .open(&self.marker)?;
        // Keep a torn marker on failure. Never enter the backend before sync.
        write(&mut file)?;
        file.sync_all()?;
        self.armed = true;
        Ok(())
    }

    fn disarm(&mut self) -> io::Result<()> {
        if self.armed {
            ordinary(&fs::symlink_metadata(&self.marker)?)?;
            fs::remove_file(&self.marker)?;
            self.armed = false;
        }
        Ok(())
    }

    fn exit(&mut self, code: u32) -> io::Result<()> {
        if code == 0 {
            self.admitted = false;
            self.disarm()?;
        }
        Ok(())
    }
}

fn direct_override(value: Option<&str>) -> bool {
    value == Some("1")
}

/// Before settings are applied, including when the saved preference is off.
pub fn begin_run(marker: PathBuf, build: &'static str) {
    DIRECT_LEGACY.store(
        direct_override(std::env::var("LARP_NR_DIRECT_LEGACY").ok().as_deref()),
        Relaxed,
    );
    match Run::acquire(marker, build) {
        Ok(mut run) => {
            match run.start() {
                Ok(true) => {}
                Ok(false) => give_up("Previous NR session was interrupted".into()),
                Err(e) => session_error("Cannot check the NR session marker", e),
            }
            let _ = RUN.set(Mutex::new(run));
        }
        Err(e) => session_error("Cannot own the NR session lock", e),
    }
}

fn session_error(reason: &str, e: io::Error) {
    let detail = e
        .raw_os_error()
        .map_or_else(|| e.to_string(), |code| format!("error {code}"));
    give_up(format!("{reason} ({detail})"));
}

/// No presenter, fence or driver waits on the exit path. Serialize with
/// marker creation so no toggle can rearm it after a clean close.
pub fn clean_exit(code: u32) {
    if code == 0 {
        CLOSED.store(true, Relaxed);
        if let Some(run) = RUN.get()
            && let Err(e) = held(run).exit(code)
        {
            session_error("Cannot clear the NR session marker", e);
        }
        if let Some(session) = crate::pipeline::evidence::session() {
            session.end();
        }
    }
}

pub fn ask(on: Option<bool>) {
    if on.unwrap_or(false) {
        let _ = EPOCH.compare_exchange(0, PENDING, Relaxed, Relaxed);
    } else {
        EPOCH.store(0, Relaxed);
        ACTIVE_SCALE.store(0, Release);
    }
}

pub fn asked() -> bool {
    EPOCH.load(Relaxed) != 0
}

/// The applied scale is published after evaluation and cleared on
/// suspension, failure and disable. A pending request has no feature.
pub(crate) fn reserve_active() -> bool {
    ACTIVE_SCALE.load(Acquire) != 0 && !CLOSED.load(Relaxed) && GIVEN_UP.get().is_none()
}

/// The dispatch path only needs an atomic read. Never verify a DLL or ask
/// the driver from a dispatch, a settings query or offline preparation.
pub(crate) fn epoch() -> u64 {
    match EPOCH.load(Relaxed) {
        0 | PENDING => 0,
        active => active,
    }
}

/// The model's working scale, each side as a part of the picture's: one
/// of the scales it is offered ([`SCALES`]), the nearest to what is asked.
pub fn ask_scale(scale: Option<f64>) {
    let bits = scale
        .filter(|v| v.is_finite())
        .map_or(1.0, |v| nearest_scale(v as f32))
        .to_bits();
    ASKED_SCALE.store(bits, Relaxed);
}

/// Fractions of each output dimension, largest first to break ties.
pub const SCALES: [f32; 4] = [1.0, 0.75, 0.5, 0.25];

fn nearest_scale(v: f32) -> f32 {
    nearest_from(&SCALES, v)
}

pub fn scale() -> f32 {
    f32::from_bits(ASKED_SCALE.load(Relaxed))
}

/// Number of chained DLSS 5 passes per frame (`1x` to `3x`).
pub const PASSES_MIN: u32 = 1;
pub const PASSES_MAX: u32 = 3;

pub fn ask_passes(passes: Option<u32>) {
    let v = passes.map_or(PASSES_MIN, |n| n.clamp(PASSES_MIN, PASSES_MAX));
    ASKED_PASSES.store(v, Relaxed);
}

pub fn passes() -> u32 {
    ASKED_PASSES.load(Relaxed)
}

/// `DLSSNR.Style`: 0 standard, 1 natural (default, preserves authored tone
/// and avoids artificial shadow darkening), 2 cinematic.
pub const STYLE_STANDARD: u32 = 0;
pub const STYLE_NATURAL: u32 = 1;
pub const STYLE_CINEMATIC: u32 = 2;

pub fn ask_style(style: Option<u32>) {
    let v = match style {
        Some(STYLE_STANDARD) => STYLE_STANDARD,
        Some(STYLE_CINEMATIC) => STYLE_CINEMATIC,
        _ => STYLE_NATURAL,
    };
    ASKED_STYLE.store(v, Relaxed);
}

pub fn style() -> u32 {
    ASKED_STYLE.load(Relaxed)
}

fn style_name(style: u32) -> &'static str {
    match style {
        STYLE_STANDARD => "standard",
        STYLE_CINEMATIC => "cinematic",
        _ => "natural",
    }
}

/// Blend strength between original picture and neural output in linear light.
pub const STRENGTHS: [f32; 5] = [1.0, 0.8, 0.6, 0.4, 0.2];

fn nearest_from(values: &[f32], v: f32) -> f32 {
    let mut best = values[0];
    for &s in values {
        if (s - v).abs() < (best - v).abs() {
            best = s;
        }
    }
    best
}

pub fn ask_strength(strength: Option<f64>) {
    let bits = strength
        .filter(|v| v.is_finite())
        .map_or(1.0, |v| nearest_from(&STRENGTHS, v as f32))
        .to_bits();
    ASKED_STRENGTH.store(bits, Relaxed);
}

pub fn strength() -> f32 {
    f32::from_bits(ASKED_STRENGTH.load(Relaxed))
}

/// `DLSSNR.LocalStructureStrength`: fine surface detail / micro-contrast
/// enhancement (0.0 to 1.0; skin structure follows automatically at -1.0).
pub const DETAILS: [f32; 5] = [1.0, 0.75, 0.5, 0.25, 0.0];

pub fn ask_detail(detail: Option<f64>) {
    let bits = detail
        .filter(|v| v.is_finite())
        .map_or(1.0, |v| nearest_from(&DETAILS, v as f32))
        .to_bits();
    ASKED_DETAIL.store(bits, Relaxed);
}

pub fn detail() -> f32 {
    f32::from_bits(ASKED_DETAIL.load(Relaxed))
}

/// `DLSSNR.LocalToneStrength`: local contrast and tone mapping strength
/// (`0.0` default to `1.0`), applied live per frame without feature rebuild.
pub const LOCAL_TONES: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

pub fn ask_local_tone(tone: Option<f64>) {
    let bits = tone
        .filter(|v| v.is_finite())
        .map_or(0.0, |v| nearest_from(&LOCAL_TONES, v as f32))
        .to_bits();
    ASKED_LOCAL_TONE.store(bits, Relaxed);
}

pub fn local_tone() -> f32 {
    f32::from_bits(ASKED_LOCAL_TONE.load(Relaxed))
}

/// `DLSSNR.SkinStructureStrength`: negative (`-1.0`, default) lets the model
/// follow `LocalStructureStrength` automatically; `0.0` to `1.0` sets an
/// explicit live per-frame override for character skin detail.
pub const SKIN_DETAILS: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

pub fn ask_skin_detail(skin: Option<f64>) {
    let value = match skin.filter(|v| v.is_finite()) {
        Some(v) if v >= 0.0 => nearest_from(&SKIN_DETAILS, v as f32),
        _ => -1.0,
    };
    ASKED_SKIN_DETAIL.store(value.to_bits(), Relaxed);
}

pub fn skin_detail() -> f32 {
    f32::from_bits(ASKED_SKIN_DETAIL.load(Relaxed))
}

/// `DLSSNR.UseAutoMask`: automatic character/foreground masking (`true` by
/// default), applied live per frame without feature rebuild.
pub fn ask_auto_mask(on: Option<bool>) {
    ASKED_AUTO_MASK.store(on.unwrap_or(true), Relaxed);
}

pub fn auto_mask() -> bool {
    ASKED_AUTO_MASK.load(Relaxed)
}

/// `DLSSNR.Hint.Render.Preset`: 0 auto (runtime default), 1 A (main), 2 B (fast).
pub const PRESET_AUTO: u32 = 0;
pub const PRESET_A: u32 = 1;
pub const PRESET_B: u32 = 2;

pub fn ask_preset(preset: Option<u32>) {
    let v = match preset {
        Some(PRESET_A) => PRESET_A,
        Some(PRESET_B) => PRESET_B,
        _ => PRESET_AUTO,
    };
    ASKED_PRESET.store(v, Relaxed);
}

pub fn preset() -> u32 {
    ASKED_PRESET.load(Relaxed)
}

fn preset_name(preset: u32) -> &'static str {
    match preset {
        PRESET_A => "A",
        PRESET_B => "B",
        _ => "auto",
    }
}

/// Keep using the current feature while a sequence of rebuild-triggering edits settles.
struct Debounced<T> {
    applied: T,
    pending: Option<(T, Instant)>,
}

impl<T: Copy + PartialEq> Debounced<T> {
    fn new(applied: T) -> Self {
        Self {
            applied,
            pending: None,
        }
    }

    fn update(&mut self, requested: T, now: Instant) -> T {
        const DEBOUNCE: Duration = Duration::from_millis(250);
        match self.pending {
            _ if requested == self.applied => self.pending = None,
            Some((value, since)) if value == requested => {
                if now.duration_since(since) >= DEBOUNCE {
                    self.applied = value;
                    self.pending = None;
                }
            }
            _ => self.pending = Some((requested, now)),
        }
        self.applied
    }
}

type Resolution = Debounced<f32>;

/// The model's working size for a picture of `size` at `scale`: even, and
/// at least 64 pixels a side (the picture's own size at a scale of 1).
fn work_size(size: [u32; 2], scale: f32) -> [u32; 2] {
    if scale >= 1.0 {
        return size;
    }
    let side = |v: u32| (((v as f32 * scale).round() as u32) & !1).clamp(64.min(v), v);
    [side(size[0]), side(size[1])]
}

/// Model defaults shared by creation and evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Tuning {
    preset: u32,
    style: u32,
    intensity: f32,
    local_structure: f32,
    local_tone: f32,
    skin_structure: f32,
    auto_mask: bool,
}

impl Tuning {
    fn current(preset: u32, local_structure: f32) -> Tuning {
        Tuning {
            preset,
            style: style(),
            intensity: 1.0,
            local_structure,
            local_tone: local_tone(),
            skin_structure: skin_detail(),
            auto_mask: auto_mask(),
        }
    }

    /// Read by the model when the feature is made, and given again at
    /// every evaluation.
    fn set(&self, map: &Map) {
        map.set_f32(c"DLSSNR.Intensity", self.intensity);
        map.set_u32(c"DLSSNR.Style", self.style);
        map.set_f32(c"DLSSNR.LocalStructureStrength", self.local_structure);
        map.set_f32(c"DLSSNR.LocalToneStrength", self.local_tone);
        map.set_f32(c"DLSSNR.SkinStructureStrength", self.skin_structure);
        map.set_u32(c"DLSSNR.UseAutoMask", u32::from(self.auto_mask));
    }
}

fn feature_creation_error(result: u32) -> String {
    format!("NR {result:#x}. Check driver and Get Runtimes")
}

fn failure_status(why: &str) -> String {
    // One 74-column F10 row. Long driver errors remain in the local log.
    let message = format!("{why}. Restart to retry.");
    if message.chars().count() <= 74 {
        message
    } else {
        "Unavailable. See local log for details. Restart to retry.".into()
    }
}

// F10 has one 74-column row. The log gives the full warning (#2435, #3756).
const DIRECT_PAUSE: &str =
    "openNR paused: MFG Unlocker GPU hang risk. Force: LARP_NR_DIRECT_LEGACY=1";

/// The latest frame determines status. A cumulative count cannot establish
/// that a new resolution or a resumed scene actually evaluated.
pub fn status() -> String {
    if let Some(why) = GIVEN_UP.get() {
        return failure_status(why);
    }
    if !asked() {
        return String::new();
    }
    match PAUSE.load(Relaxed) {
        MEMORY => {
            return format!(
                "Paused for GPU memory. Waiting for {} stable frames.",
                RECOVERY_FRAMES.load(Relaxed)
            );
        }
        DIRECT => return DIRECT_PAUSE.into(),
        _ => {}
    }
    if !crate::dlss::on() {
        return "Enable DLSS, FSR or XeSS upscaling to use Neural Rendering.".into();
    }
    let applied = f32::from_bits(ACTIVE_SCALE.load(Acquire));
    if applied == 0.0 {
        return "Waiting for depth and motion vectors from DLSS, FSR or XeSS.".into();
    }
    let active_passes = ACTIVE_PASSES.load(Relaxed);
    let requested = ACTIVE_REQUESTED_PASSES.load(Relaxed);
    let pending_rebuild = scale() != applied
        || passes() != requested
        || preset() != ACTIVE_PRESET.load(Relaxed)
        || detail().to_bits() != ACTIVE_DETAIL.load(Relaxed);
    format_active_status(
        applied,
        active_passes,
        requested,
        style(),
        ACTIVE_PRESET.load(Relaxed),
        strength(),
        pending_rebuild,
    )
}

fn format_active_status(
    applied_scale: f32,
    active_passes: u32,
    requested: u32,
    active_style: u32,
    active_preset: u32,
    active_strength: f32,
    pending_rebuild: bool,
) -> String {
    let pass_tag = if active_passes < requested {
        format!("{active_passes}x ({requested}x set)")
    } else {
        format!("{active_passes}x")
    };
    format!(
        "{}: {}, {pass_tag}, {}, {}, {:.0}% strength.",
        if pending_rebuild {
            "Updating"
        } else {
            "Active"
        },
        scale_name(applied_scale),
        style_name(active_style),
        preset_name(active_preset),
        active_strength.clamp(0.0, 1.0) * 100.0,
    )
}

fn scale_name(scale: f32) -> String {
    format!("{:.0}% resolution", scale.min(1.0) * 100.0)
}

/// Keep the saved preference, but require fresh guides when upscaling resumes.
fn suspend() {
    let _ = EPOCH.fetch_update(Relaxed, Relaxed, |current| {
        (current > PENDING).then_some(PENDING)
    });
    ACTIVE_SCALE.store(0, Release);
}

/// Ends neural rendering for the run, saying why once.
fn give_up(why: String) {
    suspend();
    if GIVEN_UP.set(why.clone()).is_ok() {
        tracing::warn!("DLSS neural rendering: off for the rest of the run: {why}");
    }
}

/// How our passes read and write the title's picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Picture {
    /// HDR10: PQ over BT.2020.
    hdr: bool,
    /// The format our passes view the picture in.
    pub(crate) view: DXGI_FORMAT,
    /// That view decodes sRGB itself.
    srgb_view: bool,
    /// The resolved picture's format: the view's without sRGB (an
    /// unordered access view cannot be sRGB), and one a copy takes to the
    /// picture.
    store: DXGI_FORMAT,
}

/// The picture's resource format as our passes take it, where they can:
/// 8 or 10 bits a channel, and HDR10 (`hdr`, the swap chain's colour
/// space) only in 10 bits.
pub(crate) fn picture(resource: DXGI_FORMAT, hdr: bool) -> Option<Picture> {
    let (view, srgb_view) = match resource.0 {
        27 | 28 => (28, false),
        29 => (29, true),
        87 | 90 => (87, false),
        91 => (91, true),
        23 | 24 => (24, false),
        _ => return None,
    };
    if hdr && view != 24 {
        return None;
    }
    let store = match view {
        29 => 28,
        91 => 87,
        v => v,
    };
    Some(Picture {
        hdr,
        view: DXGI_FORMAT(view),
        srgb_view,
        store: DXGI_FORMAT(store),
    })
}

pub(crate) fn valid_surface(
    desc: &D3D12_RESOURCE_DESC,
    size: [u32; 2],
    format: DXGI_FORMAT,
    kind: Picture,
) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.Width == u64::from(size[0])
        && desc.Height == size[1]
        && size.into_iter().all(|side| side >= 64)
        && desc.MipLevels == 1
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
        && desc.SampleDesc.Quality == 0
        && desc.Flags.0 & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0 == 0
        && format == kind.store
}

fn usable(device: &ID3D12Device, format: DXGI_FORMAT, store: bool, sample: bool) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_FORMAT_SUPPORT,
            (&raw mut support).cast(),
            size_of_val(&support) as u32,
        )
    };
    asked.is_ok()
        && support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_LOAD.0 != 0
        && (!sample || support.Support1.0 & D3D12_FORMAT_SUPPORT1_SHADER_SAMPLE.0 != 0)
        && (!store
            || (support.Support1.0 & D3D12_FORMAT_SUPPORT1_TYPED_UNORDERED_ACCESS_VIEW.0 != 0
                && support.Support2.0 & D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE.0 != 0))
}

/// Surfaces touched during the chained NGX evaluation loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChainSurface {
    Proxy,
    Model,
    Ping,
}

/// D3D12 state tracked for intermediate chain surfaces (`Model`, `Ping`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChainState {
    Read,
    Write,
}

impl ChainState {
    const fn d3d12(self) -> D3D12_RESOURCE_STATES {
        match self {
            ChainState::Read => PROXY_REST,
            ChainState::Write => OUTPUT_REST,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChainTransition {
    surface: ChainSurface,
    from: ChainState,
    to: ChainState,
}

/// Zero-allocation D3D12 state tracker for chained multi-pass NR evaluation.
///
/// Resting states on entry and exit: `Proxy` in `Read` (`PROXY_REST`),
/// `Model` and `Ping` in `Write` (`OUTPUT_REST`). `Proxy` is never written
/// during evaluation so the final resolve ratio pass always reads the
/// unmodified encoded source.
#[derive(Clone, Copy, Debug)]
struct ChainTracker {
    model: ChainState,
    ping: ChainState,
}

impl ChainTracker {
    const fn new() -> Self {
        Self {
            model: ChainState::Write,
            ping: ChainState::Write,
        }
    }

    /// Returns `(color, output, transitions)` for `pass_idx`.
    fn prepare_pass(
        &mut self,
        pass_idx: usize,
    ) -> (ChainSurface, ChainSurface, [Option<ChainTransition>; 2]) {
        if pass_idx == 0 {
            return (ChainSurface::Proxy, ChainSurface::Model, [None, None]);
        }
        let mut ops = [None; 2];
        let mut n = 0;
        if pass_idx % 2 == 1 {
            if self.model != ChainState::Read {
                ops[n] = Some(ChainTransition {
                    surface: ChainSurface::Model,
                    from: self.model,
                    to: ChainState::Read,
                });
                n += 1;
                self.model = ChainState::Read;
            }
            if self.ping != ChainState::Write {
                ops[n] = Some(ChainTransition {
                    surface: ChainSurface::Ping,
                    from: self.ping,
                    to: ChainState::Write,
                });
                self.ping = ChainState::Write;
            }
            (ChainSurface::Model, ChainSurface::Ping, ops)
        } else {
            if self.ping != ChainState::Read {
                ops[n] = Some(ChainTransition {
                    surface: ChainSurface::Ping,
                    from: self.ping,
                    to: ChainState::Read,
                });
                n += 1;
                self.ping = ChainState::Read;
            }
            if self.model != ChainState::Write {
                ops[n] = Some(ChainTransition {
                    surface: ChainSurface::Model,
                    from: self.model,
                    to: ChainState::Write,
                });
                self.model = ChainState::Write;
            }
            (ChainSurface::Ping, ChainSurface::Model, ops)
        }
    }

    /// Transitions any intermediate surface left in `Read` back to `Write`
    /// (`OUTPUT_REST`). Safe to call both after normal completion and after
    /// a mid-chain failure.
    fn restore_to_rest(&mut self) -> [Option<ChainTransition>; 2] {
        let mut ops = [None; 2];
        let mut n = 0;
        if self.model != ChainState::Write {
            ops[n] = Some(ChainTransition {
                surface: ChainSurface::Model,
                from: self.model,
                to: ChainState::Write,
            });
            n += 1;
            self.model = ChainState::Write;
        }
        if self.ping != ChainState::Write {
            ops[n] = Some(ChainTransition {
                surface: ChainSurface::Ping,
                from: self.ping,
                to: ChainState::Write,
            });
            self.ping = ChainState::Write;
        }
        ops
    }
}

fn pixels([w, h]: [u32; 2]) -> u64 {
    u64::from(w) * u64::from(h)
}

fn feature_bytes(work: [u32; 2]) -> u64 {
    (vram::model().neural_pass_mib(pixels(work) as f64) as u64).saturating_mul(1 << 20)
}

/// Preserve the single-pass startup and recovery threshold: two work
/// textures and a full-size resolve. NGX decides if its own model fits.
fn base_bytes(size: [u32; 2], work: [u32; 2]) -> u64 {
    pixels(size)
        .saturating_mul(4)
        .saturating_add(pixels(work).saturating_mul(8))
}

fn fits_budget(memory: Option<Figures>, size: [u32; 2], work: [u32; 2]) -> bool {
    memory.is_some_and(|f| f.budget > f.used && f.budget - f.used >= base_bytes(size, work))
}

/// Keep the working prefix and add as many passes as the current budget
/// permits. Only optional passes need the streaming margin (at least 256
/// MiB). Passes two and three share one ping texture.
fn budgeted_passes(
    memory: Option<Figures>,
    work: [u32; 2],
    built: u32,
    target: u32,
    needs_ping: bool,
) -> u32 {
    let Some(f) = memory else { return built };
    let ceiling = f.target().min(f.budget.saturating_sub(256 << 20));
    let room = ceiling.saturating_sub(f.used);
    let ping = if needs_ping {
        pixels(work).saturating_mul(4)
    } else {
        0
    };
    let feature = feature_bytes(work);
    (built + 1..=target)
        .rev()
        .find(|&n| {
            feature
                .saturating_mul(u64::from(n - built))
                .saturating_add(ping)
                <= room
        })
        .unwrap_or(built)
}

fn pass_limit(dedicated_bytes: u64, requested: u32) -> u32 {
    if vram::allows_neural_stacking(dedicated_bytes) {
        requested.clamp(PASSES_MIN, PASSES_MAX)
    } else {
        PASSES_MIN
    }
}

fn fresh_dispatch(serial: u64, last: u64) -> bool {
    serial != 0 && serial != last
}

fn slot_available(next: u64, finished: u64) -> bool {
    next.saturating_sub(u64::from(VIEW_RING)) <= finished
}

/// A motion vector scale as the upscalers take it: 0 says none, which is 1.
fn scale_or_one(v: f32) -> f32 {
    if v == 0.0 { 1.0 } else { v }
}

/// The part of a guide texture the frame uses, within the texture: the
/// whole texture where the frame did not say (a size of 0).
fn guide_region(used: [u32; 2], texture: [u32; 2]) -> [u32; 2] {
    [
        if used[0] == 0 {
            texture[0]
        } else {
            used[0].min(texture[0])
        },
        if used[1] == 0 {
            texture[1]
        } else {
            used[1].min(texture[1])
        },
    ]
}

/// The NGX feature and the map it is made and evaluated with.
struct Feature {
    inner: Arc<runtime::Feature>,
    /// Our fence's value behind the list that made it: evaluated only on
    /// lists that run after that one has finished.
    made_at: u64,
    /// Nothing was evaluated with it yet: the model's history starts anew.
    fresh: bool,
}

/// Our textures: the proxy the model is shown, what it gives, an optional
/// ping-pong target allocated only when stacking (`passes > 1`), and the
/// resolved picture at the picture's size.
struct Textures {
    proxy: ID3D12Resource,
    model: ID3D12Resource,
    ping: Option<ID3D12Resource>,
    resolved: Arc<HostTexture>,
}

/// What the textures and the feature(s) are made for: made again when any of
/// it changes.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Made {
    size: [u32; 2],
    work: [u32; 2],
    picture: Picture,
}

/// Our compute passes (`nr/shader.hlsl`): the root signature, the
/// pipeline and a ring of descriptors.
#[derive(Clone)]
struct Pass {
    device: ID3D12Device,
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
}

const SHADER: &str = concat!(include_str!("../transfer.hlsl"), "\n", include_str!("nr/shader.hlsl"));

/// The shader's constants, as its `Params`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Constants {
    mode: u32,
    hdr: u32,
    src_srgb: u32,
    same_size: u32,
    src: [u32; 2],
    work: [u32; 2],
    white: f32,
    max_ratio: f32,
    mix: f32,
    pad: f32,
}

const CONSTANT_WORDS: u32 = (size_of::<Constants>() / 4) as u32;
const _: () = assert!(CONSTANT_WORDS == 12);

/// Descriptors a frame takes: three views read and one written, for each
/// of the two passes.
const VIEWS_PER_FRAME: u32 = 8;
/// Frames whose descriptors are kept before they are written again: more
/// than lists of ours are ever in flight.
const VIEW_RING: u32 = 16;

impl Pass {
    fn new(device: &ID3D12Device) -> Result<Pass, String> {
        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 3,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 0,
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: 3,
            },
        ];
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: CONSTANT_WORDS,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let code = crate::host::compile(
            SHADER,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .map_err(|e| format!("its shader did not compile ({e})"))?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the descriptions point at live parameters, ranges, sampler
        // and code; the blob's bytes are used before it is dropped.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature was refused ({e})"))?;
            let blob = blob.ok_or("no root signature blob")?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| format!("its root signature was not made ({e})"))?;
            let pipeline: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .map_err(|e| format!("its pipeline was not made ({e})"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: VIEWS_PER_FRAME * VIEW_RING,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("its descriptor heap was not made ({e})"))?;
            Ok(Pass {
                device: device.clone(),
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                root,
                pipeline,
                views,
            })
        }
    }

    /// Records one dispatch over `groups_of` pixels into `list`: `read` as
    /// t0 to t2 (none: a null view), `target` as u0, with `constants`.
    /// Descriptors from `slot` on are written: no list still to run may
    /// use them.
    ///
    /// # Safety
    /// An open list of ours; the resources live and in the states the
    /// views ask for until the list has run.
    unsafe fn dispatch(
        &self,
        list: &ID3D12GraphicsCommandList,
        slot: u32,
        read: [Option<(&ID3D12Resource, DXGI_FORMAT)>; 3],
        target: (&ID3D12Resource, DXGI_FORMAT),
        constants: &Constants,
        groups_of: [u32; 2],
    ) {
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: self.cpu + ((slot + at) * self.step) as usize,
        };
        let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: format,
            ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Texture2D: D3D12_TEX2D_SRV {
                    MostDetailedMip: 0,
                    MipLevels: 1,
                    ..Default::default()
                },
            },
        };
        // SAFETY: the caller's.
        unsafe {
            for (at, view) in read.iter().enumerate() {
                let at = cpu(at as u32);
                match view {
                    Some((resource, format)) => {
                        self.device
                            .CreateShaderResourceView(*resource, Some(&srv(*format)), at)
                    }
                    None => self.device.CreateShaderResourceView(
                        None::<&ID3D12Resource>,
                        Some(&srv(PROXY_FORMAT)),
                        at,
                    ),
                }
                crate::shows::wrote(
                    at,
                    view.map(|(r, _)| r),
                    "as a view of neural rendering's passes",
                );
            }
            let uav = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: target.1,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_UAV {
                        MipSlice: 0,
                        PlaneSlice: 0,
                    },
                },
            };
            self.device.CreateUnorderedAccessView(
                target.0,
                None::<&ID3D12Resource>,
                Some(&uav),
                cpu(3),
            );
            crate::shows::wrote(
                cpu(3),
                Some(target.0),
                "as the target of neural rendering's passes",
            );
            list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pipeline);
            list.SetComputeRoot32BitConstants(0, CONSTANT_WORDS, (&raw const *constants).cast(), 0);
            list.SetComputeRootDescriptorTable(
                1,
                D3D12_GPU_DESCRIPTOR_HANDLE {
                    ptr: self.gpu + u64::from(slot * self.step),
                },
            );
            list.Dispatch(groups_of[0].div_ceil(8), groups_of[1].div_ceil(8), 1);
        }
    }
}

/// A title texture a list of ours reads, held until that list
/// has run (the title may let go of it before then), and let go of then
/// the way the host lets go of what its lists name ([`crate::host::retire`]).
pub(crate) struct Held(pub(crate) Option<ID3D12Resource>);

impl Drop for Held {
    fn drop(&mut self) {
        if let Some(texture) = self.0.take() {
            crate::host::retire(texture);
        }
    }
}

/// A list of ours and its allocator, and our fence's value behind its last run.
struct OwnList {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    sent: u64,
}

/// Everything neural rendering has on the host, under one lock.
struct State {
    fence: ID3D12Fence,
    /// The value last signalled behind a list of ours.
    sent: u64,
    lists: Vec<OwnList>,
    /// What the textures and the feature are made for.
    made_for: Option<Made>,
    /// Creation-time model parameters the active feature was built with
    /// (`preset`, `local_structure.to_bits()`).
    feature_cfg_for: Option<(u32, u32)>,
    /// Our passes, made at the first frame.
    pass: Option<Pass>,
    textures: Option<Textures>,
    session: Option<Arc<runtime::Backend>>,
    /// One isolated NGX feature per stacked pass so each pass keeps clean temporal history.
    features: Vec<Feature>,
    /// Current build target. The presenter remembers memory reductions
    /// across rebuilds without changing the saved preference.
    features_target: Option<u32>,
    /// Things lists of ours name, each until our fence passes its value.
    retiring: Vec<(u64, Box<dyn Any + Send>)>,
    /// The dispatch whose inputs were last evaluated with.
    last_serial: u64,
    epoch: u64,
    resolution: Resolution,
    pass_count: Debounced<u32>,
    feature_cfg: Debounced<(u32, u32)>,
    timer: Option<timing::Timer>,
    /// The last present was not evaluated: the model's history is not of
    /// the frame before this one.
    gap: bool,
    failures: u32,
}

// SAFETY: host objects that are free-threaded, used by whoever holds the lock.
unsafe impl Send for State {}

const MEMORY: u32 = 1;
const DIRECT: u32 = 2;
static PAUSE: AtomicU32 = AtomicU32::new(0);
const STABLE_FRAMES: u32 = 300;
const MAX_BACKOFF: u32 = STABLE_FRAMES * 32;
static RECOVERY_FRAMES: AtomicU32 = AtomicU32::new(STABLE_FRAMES);

fn pause(reason: u32) {
    // The presenter is the sole writer. F10 only reads the snapshot.
    if PAUSE.load(Relaxed) != reason {
        PAUSE.store(reason, Relaxed);
        match reason {
            MEMORY => tracing::warn!("DLSS neural rendering: paused for GPU memory pressure"),
            DIRECT => tracing::warn!(
                "DLSS neural rendering: openNR paused to avoid a known GPU hang with DLSS FG \
                 and MFG Unlocker (#2435/#3756). Set LARP_NR_DIRECT_LEGACY=1 at your own risk."
            ),
            _ => tracing::info!("DLSS neural rendering: resuming with fresh guides"),
        }
    }
}

// Lives across teardown and F10 changes. Only the presenter advances it.
#[derive(Default)]
struct Recovery {
    good: u32,
    last: Option<u64>,
    required: u32,
}

impl Recovery {
    fn observe(&mut self, frame: u64, good: bool) -> bool {
        if !good {
            self.good = 0;
        } else if self.last != Some(frame) {
            self.good += 1;
        }
        self.last = Some(frame);
        self.good >= self.required
    }
}

fn pressured(level: u32, memory: Option<crate::cardmem::Figures>) -> bool {
    level >= 3 || memory.is_some_and(|f| f.over_budget())
}

/// A pass-count edit can clear the target while the old stack is still
/// live. A partial build can also have a target but no extra features yet.
fn can_shed(built: usize, target: Option<u32>) -> bool {
    built > 1 || (built == 1 && target.is_some_and(|n| n > PASSES_MIN))
}

/// Only the list that last used the discarded passes must finish. New
/// single-pass lists keep retiring their own inputs while we wait.
#[derive(Clone, Copy)]
enum Shedding {
    Retiring(u64),
    Settling(u64),
}

#[derive(Default)]
struct PassBudget {
    /// (Debounced user request, affordable passes), retained across teardown.
    limit: Option<(u32, u32)>,
    shedding: Option<Shedding>,
}

impl PassBudget {
    fn allowed(&mut self, requested: u32) -> u32 {
        if let Some((previous, limit)) = self.limit {
            if previous == requested {
                return limit;
            }
            self.limit = None;
        }
        requested
    }

    fn shed(&mut self, requested: u32, sent: u64) {
        self.limit = Some((requested, PASSES_MIN));
        self.shedding = Some(Shedding::Retiring(sent));
    }

    fn settling(&mut self, frame: u64, finished: u64) -> bool {
        // Streaming pressure normally falls by one level per 150 calm
        // frames. Allow both 4 -> 3 and 3 -> 2 after the memory is freed.
        const SETTLE_FRAMES: u64 = 300;
        match self.shedding {
            Some(Shedding::Retiring(sent)) if finished >= sent => {
                self.shedding = Some(Shedding::Settling(frame));
            }
            Some(Shedding::Settling(start)) if frame.saturating_sub(start) > SETTLE_FRAMES => {
                self.shedding = None;
            }
            _ => {}
        }
        self.shedding.is_some()
    }
}

#[derive(Default)]
struct Presenter {
    pass_budget: PassBudget,
    state: Option<State>,
    recovery: Option<Recovery>,
    // Escalate only if the last retry immediately ran out of room again.
    last_retry: Option<(u64, u32)>,
}

static STATE: Mutex<Presenter> = Mutex::new(Presenter {
    pass_budget: PassBudget {
        limit: None,
        shedding: None,
    },
    state: None,
    recovery: None,
    last_retry: None,
});

impl Presenter {
    fn start_recovery(&mut self, frame: u64) -> &mut Recovery {
        self.recovery.get_or_insert_with(|| {
            let required = match self.last_retry {
                Some((retry, previous))
                    if frame.saturating_sub(retry) < u64::from(STABLE_FRAMES) =>
                {
                    (previous * 2).min(MAX_BACKOFF)
                }
                _ => STABLE_FRAMES,
            };
            RECOVERY_FRAMES.store(required, Relaxed);
            Recovery {
                required,
                ..Recovery::default()
            }
        })
    }

    fn memory_blocked(
        &mut self,
        frame: u64,
        finished: u64,
        level: u32,
        memory: Option<crate::cardmem::Figures>,
        size: [u32; 2],
        work: [u32; 2],
    ) -> bool {
        if self.pass_budget.settling(frame, finished) {
            return false;
        }
        let bad = pressured(level, memory);
        if bad {
            self.start_recovery(frame);
        }
        let Some(recovery) = &mut self.recovery else {
            return false;
        };
        let good = !bad && self.state.is_none() && fits_budget(memory, size, work);
        if recovery.observe(frame, good) {
            self.last_retry = Some((frame, recovery.required));
            self.recovery = None;
            return false;
        }
        true
    }

    fn stop(&mut self) {
        // The fence belongs to this state. The reduced pass limit survives.
        self.pass_budget.shedding = None;
        suspend();
        if NEEDS_CLEANUP.load(Relaxed) {
            release(&mut self.state);
            if self.state.is_none() {
                crate::dlssfg::release_nr_inputs();
                NEEDS_CLEANUP.store(false, Relaxed);
            }
        }
    }
}

fn reap_completed<T>(finished: u64, retiring: &mut Vec<(u64, T)>) -> Option<u64> {
    // D3D12 reports device removal as UINT64_MAX. No work can be inferred
    // complete, including timestamp readbacks and command allocator reuse.
    if finished == u64::MAX {
        return None;
    }
    retiring.retain(|(value, _)| *value > finished);
    Some(finished)
}

impl State {
    fn new(host: &Host) -> Option<State> {
        // SAFETY: plain object creation.
        let fence = unsafe {
            host.device
                .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
        }
        .ok()?;
        Some(State {
            fence,
            sent: 0,
            lists: Vec::new(),
            made_for: None,
            feature_cfg_for: None,
            pass: None,
            textures: None,
            session: None,
            features: Vec::new(),
            features_target: None,
            retiring: Vec::new(),
            last_serial: 0,
            epoch: epoch(),
            resolution: Resolution::new(scale()),
            pass_count: Debounced::new(passes()),
            feature_cfg: Debounced::new((preset(), detail().to_bits())),
            timer: timing::Timer::new(host),
            gap: true,
            failures: 0,
        })
    }

    /// Lets go of what lists that have finished named; our fence's value.
    fn reap(&mut self) -> u64 {
        // SAFETY: our fence.
        let finished = unsafe { self.fence.GetCompletedValue() };
        let Some(finished) = reap_completed(finished, &mut self.retiring) else {
            crate::host::fail_hr(
                DXGI_ERROR_DEVICE_REMOVED,
                format_args!(
                    "DLSS neural rendering: device removed while checking the submission fence"
                ),
            );
        };
        if let Some(timer) = &mut self.timer {
            timer.reap(finished);
        }
        finished
    }

    /// Keeps `thing` until the list of ours run last has finished.
    fn retire(&mut self, thing: Box<dyn Any + Send>) {
        self.retiring.push((self.sent, thing));
    }

    /// True while retired features or textures are still referenced by an
    /// in-flight command list on the GPU.
    fn has_pending_retirements(&mut self) -> bool {
        !self.retiring.is_empty() && self.reap() < self.sent
    }

    /// A smaller chain can keep its working prefix. Every old handle and
    /// ping surface stays alive behind the last list that could name it.
    fn set_target(&mut self, target: u32) {
        if self.features.len() > target as usize {
            let suffix = self.features.split_off(target as usize);
            self.retire(Box::new(suffix));
        }
        if target == PASSES_MIN
            && let Some(ping) = self.textures.as_mut().and_then(|t| t.ping.take())
        {
            self.retire(Box::new(ping));
        }
        self.features_target = Some(target);
        self.gap = true;
    }

    /// Both full and reduced builds end here, including preparation or
    /// creation failures after at least one successful pass.
    fn finish_build(&mut self, host: &Host, made: Made, format: DXGI_FORMAT, tuning: &Tuning) {
        let active = self.features.len() as u32;
        debug_assert!(active > 0);
        self.set_target(active);
        host.log_video_memory("right after the DLSS neural rendering feature is made");
        tracing::info!(
            picture = format_args!("{}x{} format {}", made.size[0], made.size[1], format.0),
            model = format_args!("{}x{}", made.work[0], made.work[1]),
            passes = active,
            requested_passes = self.pass_count.applied,
            hdr10 = made.picture.hdr,
            ?tuning,
            "DLSS neural rendering: feature made (experimental; evaluated from the next frame with depth and motion vectors on)"
        );
    }

    /// The feature(s) and the textures, kept until no list names them.
    fn retire_made(&mut self) {
        self.retire_features();
        if let Some(textures) = self.textures.take() {
            self.retire(Box::new(textures));
        }
        self.made_for = None;
    }

    /// Only the NGX feature(s), kept until no list names them (textures stay reusable).
    fn retire_features(&mut self) {
        if !self.features.is_empty() {
            let old = std::mem::take(&mut self.features);
            self.retire(Box::new(old));
        }
        self.features_target = None;
        self.feature_cfg_for = None;
        self.gap = true;
    }

    /// Records with `record` into a list of ours whose last run has
    /// finished (a new one if none has), runs it on the graphics queue
    /// behind everything sent to it so far and every compute flight in the
    /// air, as a send the compute queue's later work goes behind
    /// (`Host::run_own_over_picture`), and signals our fence behind it.
    /// False if there was no list or it did not run.
    fn run(&mut self, host: &Host, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> bool {
        let finished = self.reap();
        let index = match self.lists.iter().position(|l| l.sent <= finished) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<OwnList> {
                        let allocator: ID3D12CommandAllocator = host
                            .device
                            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                        let list: ID3D12GraphicsCommandList = host.device.CreateCommandList(
                            0,
                            D3D12_COMMAND_LIST_TYPE_DIRECT,
                            &allocator,
                            None,
                        )?;
                        crate::host::name(&list, || "dlss nr".to_owned());
                        list.Close()?;
                        Ok(OwnList {
                            allocator,
                            list,
                            sent: 0,
                        })
                    })()
                };
                match made {
                    Ok(list) => {
                        self.lists.push(list);
                        self.lists.len() - 1
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "DLSS neural rendering: no host list");
                        return false;
                    }
                }
            }
        };
        let own = &mut self.lists[index];
        // SAFETY: the list's last run has finished and `record` records into an open list.
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                own.allocator.Reset()?;
                own.list.Reset(&own.allocator, None)?;
                record(&own.list);
                own.list.Close()
            })()
        };
        if let Err(error) = recorded {
            tracing::warn!(%error, "DLSS neural rendering: a list of ours did not record");
            return false;
        }
        // The queue may have accepted the list before signalling failed:
        // what it names cannot be let go without the fence.
        if let Err(error) = host.run_own_over_picture(&own.list, &self.fence, self.sent + 1) {
            crate::host::fail_hr(
                error.code(),
                format_args!(
                    "DLSS neural rendering: a submitted list could not be tracked ({error})"
                ),
            );
        }
        self.sent += 1;
        own.sent = self.sent;
        true
    }
}

/// A texture of ours for a picture of `width` by `height` in `format`.
pub(crate) fn texture(
    host: &Host,
    [width, height]: [u32; 2],
    format: DXGI_FORMAT,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: flags,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut made,
        )
    }
    .map_err(|e| {
        format!(
            "a {width}x{height} texture of format {} could not be made ({e})",
            format.0
        )
    })?;
    made.inspect(|t| crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, t))
        .ok_or_else(|| "a texture was not made".to_owned())
}

/// A map of the core's for the feature, with what the model reads when the
/// feature is made: its size, its tuning, and no interface or mask inputs.
fn configure_creation(map: &Map, [width, height]: [u32; 2], tuning: &Tuning) {
    map.set_u32(c"DLSSNR.Enabled", 1);
    map.set_u32(c"DLSSNR.Width", width);
    map.set_u32(c"DLSSNR.Height", height);
    map.set_u32(c"CreationNodeMask", 1);
    map.set_u32(c"VisibilityNodeMask", 1);
    map.set_u32(c"DLSSNR.Hint.Render.Preset", tuning.preset);
    tuning.set(map);
    map.set_u32(c"DLSSNR.UICorrection", 1);
    for name in [
        c"DLSSNR.ControlMask",
        c"DLSSNR.UI",
        c"DLSSNR.UIAlpha",
        c"DLSSNR.Backbuffer",
    ] {
        map.set_resource(name, std::ptr::null_mut());
    }
    for name in [
        c"DLSSNR.UISubrectBaseX",
        c"DLSSNR.UISubrectBaseY",
        c"DLSSNR.UISubrectWidth",
        c"DLSSNR.UISubrectHeight",
        c"DLSSNR.UIAlphaSubrectBaseX",
        c"DLSSNR.UIAlphaSubrectBaseY",
        c"DLSSNR.UIAlphaSubrectWidth",
        c"DLSSNR.UIAlphaSubrectHeight",
        c"DLSSNR.BackbufferSubrectBaseX",
        c"DLSSNR.BackbufferSubrectBaseY",
        c"DLSSNR.BackbufferSubrectWidth",
        c"DLSSNR.BackbufferSubrectHeight",
    ] {
        map.set_u32(name, 0);
    }
}

/// What one evaluation is given.
struct Frame<'a> {
    color: &'a ID3D12Resource,
    output: &'a ID3D12Resource,
    inputs: &'a crate::dlssfg::NrInputs,
    size: [u32; 2],
    reset: bool,
}

/// What the model reads at an evaluation: the frame's resources, the part
/// of each it uses, and how its guides are encoded.
fn set_evaluation(map: &Map, frame: &Frame, tuning: &Tuning) {
    let Frame {
        color,
        output,
        inputs,
        size,
        reset,
    } = frame;
    map.set_resource(c"DLSSNR.Color", color.as_raw());
    map.set_resource(c"DLSSNR.Depth", inputs.depth.as_raw());
    map.set_resource(c"DLSSNR.MVec", inputs.vectors.as_raw());
    map.set_resource(c"DLSSNR.Output", output.as_raw());
    map.set_u32(c"DLSSNR.Enabled", 1);
    map.set_u32(c"DLSSNR.Width", size[0]);
    map.set_u32(c"DLSSNR.Height", size[1]);
    map.set_u32(c"DLSSNR.DepthInverted", u32::from(inputs.depth_inverted));
    map.set_u32(c"DLSSNR.Reset", u32::from(*reset));
    let extent = |texture: &ID3D12Resource| {
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        [desc.Width as u32, desc.Height]
    };
    let depth = guide_region(inputs.render, extent(&inputs.depth));
    let vectors = guide_region(inputs.vectors_size, extent(&inputs.vectors));
    for (base_x, base_y, width, height, region) in [
        (
            c"DLSSNR.ColorSubrectBaseX",
            c"DLSSNR.ColorSubrectBaseY",
            c"DLSSNR.ColorSubrectWidth",
            c"DLSSNR.ColorSubrectHeight",
            *size,
        ),
        (
            c"DLSSNR.OutputSubrectBaseX",
            c"DLSSNR.OutputSubrectBaseY",
            c"DLSSNR.OutputSubrectWidth",
            c"DLSSNR.OutputSubrectHeight",
            *size,
        ),
        (
            c"DLSSNR.DepthSubrectBaseX",
            c"DLSSNR.DepthSubrectBaseY",
            c"DLSSNR.DepthSubrectWidth",
            c"DLSSNR.DepthSubrectHeight",
            depth,
        ),
        (
            c"DLSSNR.MVecSubrectBaseX",
            c"DLSSNR.MVecSubrectBaseY",
            c"DLSSNR.MVecSubrectWidth",
            c"DLSSNR.MVecSubrectHeight",
            vectors,
        ),
    ] {
        map.set_u32(base_x, 0);
        map.set_u32(base_y, 0);
        map.set_u32(width, region[0]);
        map.set_u32(height, region[1]);
    }
    // The title's own encoding, as its upscaler is told it.
    map.set_f32(c"DLSSNR.MVecScaleX", scale_or_one(inputs.vectors_scale[0]));
    map.set_f32(c"DLSSNR.MVecScaleY", scale_or_one(inputs.vectors_scale[1]));
    tuning.set(map);
}

/// Lets go of everything once no list of ours is still to run; until then
/// it is kept, and asked again at the next present.
fn release(state: &mut Option<State>) {
    let Some(s) = state.as_mut() else { return };
    s.retire_made();
    if s.reap() >= s.sent {
        *state = None;
        if let Some(run) = RUN.get()
            && let Err(e) = held(run).disarm()
        {
            session_error("Cannot clear the NR session marker", e);
        }
        tracing::info!("DLSS neural rendering: off; its feature and textures are released");
    }
}

/// Called under the presenter lock. All consumers submit their reads to
/// the graphics queue before the next resolve can overwrite this surface.
/// Each consumer retains the resource to its own fence, including when
/// the next present changes dimensions or disables NR.
pub(crate) fn present(
    host: &Host,
    shown: &HostTexture,
    size: [u32; 2],
    format: DXGI_FORMAT,
) -> Option<Arc<HostTexture>> {
    if !asked() || CLOSED.load(Relaxed) || GIVEN_UP.get().is_some() || !crate::dlss::on() {
        if NEEDS_CLEANUP.load(Relaxed) || PAUSE.load(Relaxed) != 0 {
            let mut presenter = held(&STATE);
            if let Some(recovery) = &mut presenter.recovery {
                recovery.observe(crate::frame::current(), false);
            }
            presenter.stop();
        }
        return None;
    }
    let mut presenter = held(&STATE);
    let frame = crate::frame::current();
    let finished = presenter.state.as_mut().map_or(0, State::reap);
    let level = crate::cardmem::pressure_level();
    let memory = crate::cardmem::figures();
    // Shed optional work first. If pressure interrupts a partial build,
    // report the working prefix just like a refused creation.
    if pressured(level, memory)
        && let Some(s) = &mut presenter.state
        && let Some(made) = s.made_for
        && can_shed(s.features.len(), s.features_target)
    {
        let building = s
            .features_target
            .is_some_and(|n| s.features.len() < n as usize);
        s.set_target(PASSES_MIN);
        tracing::warn!("DLSS neural rendering: dropping extra passes under GPU memory pressure");
        if building {
            let (preset, detail) = s.feature_cfg.applied;
            s.finish_build(
                host,
                made,
                format,
                &Tuning::current(preset, f32::from_bits(detail)),
            );
        }
        let requested = s.pass_count.applied;
        let sent = s.sent;
        presenter.pass_budget.shed(requested, sent);
    } else if presenter.memory_blocked(
        frame,
        finished,
        level,
        memory,
        size,
        work_size(size, scale()),
    ) {
        pause(MEMORY);
        presenter.stop();
        return None;
    }
    let evidence = match runtime::check(host) {
        Ok(evidence) => evidence,
        Err(reason) => {
            give_up(reason.to_owned());
            presenter.stop();
            return None;
        }
    };
    if evidence.blocked() || (PAUSE.load(Relaxed) == DIRECT && presenter.state.is_some()) {
        pause(DIRECT);
        presenter.stop();
        return None;
    }
    pause(0);
    if epoch() == 0 {
        static NEXT: AtomicU64 = AtomicU64::new(PENDING + 1);
        EPOCH
            .compare_exchange(PENDING, NEXT.fetch_add(1, Relaxed), Relaxed, Relaxed)
            .ok()?;
    }
    let _zone = larp_tracy::zone!("neural rendering: present");
    let mut enhanced = None;
    let start = Instant::now();
    NEEDS_CLEANUP.store(true, Relaxed);
    evaluate(
        host,
        shown,
        size,
        format,
        &mut presenter,
        evidence,
        &mut enhanced,
    );
    let blocked = PAUSE.load(Relaxed);
    if blocked != 0 {
        if blocked == MEMORY {
            presenter.start_recovery(frame).observe(frame, false);
        }
        presenter.stop();
        return None;
    }
    let guard = &presenter.state;
    let applied = if enhanced.is_some() {
        guard.as_ref().map_or(0, |s| {
            ACTIVE_PASSES.store((s.features.len() as u32).max(PASSES_MIN), Relaxed);
            ACTIVE_REQUESTED_PASSES.store(s.pass_count.applied, Relaxed);
            ACTIVE_PRESET.store(s.feature_cfg.applied.0, Relaxed);
            ACTIVE_DETAIL.store(s.feature_cfg.applied.1, Relaxed);
            s.resolution.applied.to_bits()
        })
    } else {
        0
    };
    ACTIVE_SCALE.store(applied, Release);
    if !asked() {
        enhanced = None;
        ACTIVE_SCALE.store(0, Release);
    }
    if let Some(s) = guard.as_ref() {
        let count = EVALUATED.load(Relaxed);
        if enhanced.is_some() && (count == 1 || count.is_multiple_of(300)) {
            tracing::debug!(
                serial = s.last_serial,
                evaluated = count,
                no_guides = NO_INPUTS.load(Relaxed),
                unsupported = NOT_THIS_PICTURE.load(Relaxed),
                busy = BUSY.load(Relaxed),
                failures = FAILED.load(Relaxed),
                cpu_submit_us = start.elapsed().as_micros() as u64,
                "DLSS neural rendering: local submission statistics"
            );
        }
    }
    enhanced
}

fn evaluate(
    host: &Host,
    shown: &HostTexture,
    size: [u32; 2],
    format: DXGI_FORMAT,
    presenter: &mut Presenter,
    evidence: &runtime::Evidence,
    enhanced: &mut Option<Arc<HostTexture>>,
) {
    let Presenter {
        state: guard,
        pass_budget,
        ..
    } = presenter;
    let current = epoch();
    if current == 0 {
        return;
    }
    let inputs = crate::dlssfg::peek_for_nr(current);
    if guard.is_none() && inputs.is_none() {
        NO_INPUTS.fetch_add(1, Relaxed);
        return;
    }
    if guard.is_none() {
        *guard = State::new(host);
    }
    let Some(s) = guard.as_mut() else {
        give_up("no fence could be made".to_owned());
        return;
    };
    if s.epoch != current {
        s.epoch = current;
        s.gap = true;
    }
    let now = Instant::now();
    let applied = s.resolution.update(scale(), now);
    let previous_passes = s.pass_count.applied;
    let applied_passes = s.pass_count.update(passes(), now);
    let allowed_passes = pass_budget.allowed(applied_passes);
    if previous_passes != applied_passes {
        s.features_target = None;
    }
    let applied_cfg = s.feature_cfg.update((preset(), detail().to_bits()), now);
    let aside = |s: &mut State, counter: &AtomicU64| {
        counter.fetch_add(1, Relaxed);
        s.gap = true;
    };
    let Some(inputs) = inputs.filter(|i| fresh_dispatch(i.serial, s.last_serial)) else {
        return aside(s, &NO_INPUTS);
    };
    s.last_serial = inputs.serial;
    // SAFETY: a live resource.
    let desc = unsafe { shown.texture.GetDesc() };
    let hdr = crate::hdr::hdr_active();
    let kind = picture(desc.Format, hdr).filter(|p| valid_surface(&desc, size, format, *p));
    let Some(kind) = kind.filter(|p| {
        s.made_for.is_some_and(|m| m.picture == *p)
            || (usable(&host.device, p.view, false, false)
                && usable(&host.device, p.store, true, false)
                && usable(&host.device, PROXY_FORMAT, true, true))
    }) else {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Relaxed) {
            tracing::info!(
                format = desc.Format.0,
                hdr,
                mips = desc.MipLevels,
                samples = desc.SampleDesc.Count,
                "DLSS neural rendering: not applied to a picture of this kind (not one plain 8- or 10-bit \
                 image, or HDR other than HDR10); such frames are shown as they are (said once; counted)"
            );
        }
        return aside(s, &NOT_THIS_PICTURE);
    };
    if s.pass.is_none() {
        match Pass::new(&host.device) {
            Ok(pass) => s.pass = Some(pass),
            Err(why) => return give_up(why),
        }
    }
    let tuning = Tuning::current(applied_cfg.0, f32::from_bits(applied_cfg.1));
    let work = work_size(size, applied);
    let made = Made {
        size,
        work,
        picture: kind,
    };
    if s.made_for != Some(made) {
        // Wait for retirement before replacing the base surfaces. Changes
        // in pass count alone never discard a working first pass.
        s.retire_made();
        if s.has_pending_retirements() {
            return;
        }
        if !fits_budget(fresh_figures(), size, work) {
            return pause(MEMORY);
        }
        let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        let textures = (|| {
            let proxy = texture(host, work, PROXY_FORMAT, uav, PROXY_REST)?;
            let model = texture(host, work, PROXY_FORMAT, uav, OUTPUT_REST)?;
            let resolved = Arc::new(HostTexture::own(
                texture(host, size, kind.store, uav, D3D12_RESOURCE_STATE_COMMON)?,
                D3D12_RESOURCE_STATE_COMMON.0 as u32,
            ));
            Ok::<_, String>(Textures {
                proxy,
                model,
                ping: None,
                resolved,
            })
        })();
        match textures {
            Ok(textures) => {
                s.textures = Some(textures);
                s.made_for = Some(made);
            }
            Err(why) => return give_up(why),
        }
    } else if !s.features.is_empty() && s.feature_cfg_for != Some(applied_cfg) {
        // Preset or local structure changed: recreate only the NGX feature(s)
        // and reuse the existing textures.
        s.retire_features();
    }
    if s.features_target.is_none() {
        if s.has_pending_retirements() {
            s.gap = true;
            return;
        }
        let target = if allowed_passes == PASSES_MIN {
            PASSES_MIN
        } else {
            pass_limit(host.adapter_memory(), allowed_passes)
        };
        s.set_target(target);
        s.feature_cfg_for = Some(applied_cfg);
    }
    let mut target_passes = s.features_target.unwrap_or(PASSES_MIN);
    if s.features.len() < target_passes as usize {
        // Build at most one NGX feature per present frame and let the previous
        // pass finish on the GPU first, avoiding multi-pass presenter stalls
        // and keeping VRAM accounting accurate before allocating the next pass.
        if let Some(last_made_at) = s.features.last().map(|f| f.made_at)
            && last_made_at > s.reap()
        {
            s.gap = true;
            return;
        }
        if s.session.is_none() {
            let Some(run) = RUN.get() else {
                return give_up("Cannot own the NR session lock".into());
            };
            if let Err(e) = held(run).arm(&evidence.describe()) {
                return session_error("Cannot persist the NR session marker", e);
            }
            match runtime::Backend::open(host) {
                Ok(Some(session)) => s.session = Some(Arc::new(session)),
                Ok(None) => return pause(DIRECT),
                Err(why) => return give_up(why),
            }
        }
        if s.features.is_empty() {
            host.log_video_memory("right before the DLSS neural rendering feature is made");
        }
        let pass_index = s.features.len() as u32;
        if pass_index > 0 {
            // Do not allocate ping until pass 1 has actually succeeded and
            // completed. A rebuild may already own it. Never retry a denied
            // allocation in the same build.
            let needs_ping = s.textures.as_ref().is_some_and(|t| t.ping.is_none());
            let affordable =
                budgeted_passes(fresh_figures(), work, pass_index, target_passes, needs_ping);
            if affordable < target_passes {
                tracing::warn!(
                    requested = applied_passes,
                    passes = affordable,
                    "DLSS neural rendering: low GPU memory, limiting stacked passes"
                );
                pass_budget.limit = Some((applied_passes, affordable));
                if affordable == pass_index {
                    return s.finish_build(host, made, format, &tuning);
                }
                target_passes = affordable;
                s.set_target(affordable);
            }
            if needs_ping {
                let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
                match texture(host, work, PROXY_FORMAT, uav, OUTPUT_REST) {
                    Ok(ping) => s.textures.as_mut().unwrap().ping = Some(ping),
                    Err(why) => {
                        tracing::warn!(
                            reason = why,
                            "DLSS neural rendering: no ping texture, continuing at 1x"
                        );
                        return s.finish_build(host, made, format, &tuning);
                    }
                }
            }
        }
        let mut inner = match runtime::Feature::prepare(s.session.as_ref().unwrap(), |map| {
            configure_creation(map, work, &tuning)
        }) {
            Ok(feature) => feature,
            Err(why) => {
                if s.features.is_empty() || why == runtime::UPDATE {
                    return give_up(why.into());
                }
                tracing::warn!(
                    pass = pass_index + 1,
                    requested = applied_passes,
                    active = s.features.len(),
                    reason = why,
                    "DLSS neural rendering: stacked pass could not be prepared; continuing with fewer passes"
                );
                s.finish_build(host, made, format, &tuning);
                return;
            }
        };
        let mut result = 0;
        let ran = s.run(host, |list| result = inner.create(list));
        // (Dropped behind the list that may name it: the map and, if one
        // was made, the feature.)
        let feature = Feature {
            inner: Arc::new(inner),
            made_at: s.sent,
            fresh: true,
        };
        if !ran || !succeeded(result) || !feature.inner.created() {
            s.retire(Box::new(feature));
            if s.features.is_empty() || result == runtime::OUT_OF_DATE {
                return give_up(if result == runtime::OUT_OF_DATE {
                    runtime::UPDATE.into()
                } else if ran {
                    feature_creation_error(result)
                } else {
                    "the list that makes the feature did not run".to_owned()
                });
            }
            tracing::warn!(
                pass = pass_index + 1,
                requested = applied_passes,
                active = s.features.len(),
                result = format_args!("{result:#x}"),
                "DLSS neural rendering: stacked pass creation failed; continuing with fewer passes"
            );
            s.finish_build(host, made, format, &tuning);
            return;
        }
        FEATURES.fetch_add(1, Relaxed);
        s.features.push(feature);
        if s.features.len() == target_passes as usize {
            s.finish_build(host, made, format, &tuning);
        }
        s.gap = true;
        return;
    }
    let finished = s.reap();
    let next = s.sent + 1;
    if !slot_available(next, finished) {
        // This frame's views take the slot of the list sent `VIEW_RING`
        // lists before it, which has not run yet.
        return aside(s, &BUSY);
    }
    let Some(textures) = s.textures.as_ref() else {
        return;
    };
    if s.features.is_empty() {
        return;
    }
    if s.features.iter().any(|f| f.made_at > finished) {
        // A list that makes one of the features has not run yet.
        s.gap = true;
        return;
    }
    // (Shares of our own: the list names them, and `s` runs it.)
    let textures = Textures {
        proxy: textures.proxy.clone(),
        model: textures.model.clone(),
        ping: textures.ping.clone(),
        resolved: textures.resolved.clone(),
    };
    let Some(pass) = s.pass.clone() else {
        return;
    };
    let max_passes = if textures.ping.is_some() {
        s.features.len().min(PASSES_MAX as usize)
    } else {
        1
    };
    // Stack-allocated pass list: zero heap allocations on the presenter hot path.
    let mut inners: [Option<(Arc<runtime::Feature>, bool)>; PASSES_MAX as usize] =
        [const { None }; PASSES_MAX as usize];
    for (slot_inner, f) in inners.iter_mut().zip(s.features.iter().take(max_passes)) {
        *slot_inner = Some((f.inner.clone(), inputs.reset || f.fresh || s.gap));
    }
    let active_pass_count = max_passes;
    let constants = Constants {
        mode: 0,
        hdr: u32::from(kind.hdr),
        src_srgb: u32::from(kind.srgb_view),
        same_size: u32::from(work == size),
        src: size,
        work,
        white: crate::hdr::scene_paper_white(),
        max_ratio: MAX_RATIO,
        mix: strength(),
        pad: 0.0,
    };
    // Each frame's descriptors in a slot of the ring of its own.
    let slot = (next % u64::from(VIEW_RING)) as u32 * VIEWS_PER_FRAME;
    let (proxy, model, ping, resolved) = (
        &textures.proxy,
        &textures.model,
        textures.ping.as_ref(),
        &textures.resolved.texture,
    );
    let resolve_surface = |which: ChainSurface| -> &ID3D12Resource {
        match which {
            ChainSurface::Proxy => proxy,
            ChainSurface::Model => model,
            ChainSurface::Ping => ping.expect("ping texture present when stacking > 1 pass"),
        }
    };
    let picture_view = Some((&shown.texture, kind.view));
    let mut result = None;
    let mut failed_pass = None;
    let mut timer = s.timer.take();
    let sample = timer.as_ref().filter(|t| t.sample(EVALUATED.load(Relaxed)));
    let ran = s.run(host, |list| {
        if let Some(t) = sample {
            t.mark(list, 0);
        }
        let (read, unread) =
            crate::barriers::bracket(shown, crate::barriers::ACCESS_SHADER_RESOURCE);
        // SAFETY: an open list of ours; the title's picture, bracketed to
        // where a shader reads it; our textures, at rest before and after.
        unsafe {
            crate::barriers::record_textures(list, &read);
            list.ResourceBarrier(&[transition(
                proxy,
                PROXY_REST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            pass.dispatch(
                list,
                slot,
                [picture_view, None, None],
                (proxy, PROXY_FORMAT),
                &constants,
                work,
            );
            list.ResourceBarrier(&[transition(
                proxy,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                PROXY_REST,
            )]);
        }
        if let Some(t) = sample {
            t.mark(list, 1);
        }
        // Chained multi-pass evaluation:
        //   pass 0: proxy -> model
        //   pass 1: model -> ping
        //   pass 2: ping  -> model
        // `proxy` stays intact for the final resolve ratio pass.
        let mk_barrier = |op: ChainTransition| {
            transition(resolve_surface(op.surface), op.from.d3d12(), op.to.d3d12())
        };
        let mut tracker = ChainTracker::new();
        let mut final_out = model;
        let mut ok = true;
        for (pass_idx, entry) in inners.iter().take(active_pass_count).enumerate() {
            let Some((inner, reset)) = entry.as_ref() else {
                break;
            };
            let (color_surface, out_surface, ops) = tracker.prepare_pass(pass_idx);
            // SAFETY: an open list of ours; transitions come from the tracked chain state.
            unsafe {
                match ops {
                    [Some(a), Some(b)] => list.ResourceBarrier(&[mk_barrier(a), mk_barrier(b)]),
                    [Some(a), None] | [None, Some(a)] => list.ResourceBarrier(&[mk_barrier(a)]),
                    [None, None] => {}
                }
            }
            let color = resolve_surface(color_surface);
            let output = resolve_surface(out_surface);
            let frame = Frame {
                color,
                output,
                inputs: &inputs,
                size: work,
                reset: *reset,
            };
            let evaluated = inner.evaluate(list, |map| set_evaluation(map, &frame, &tuning));
            result = Some(evaluated);
            final_out = output;
            if !succeeded(evaluated) {
                failed_pass = Some(pass_idx);
                ok = false;
                break;
            }
        }
        if let Some(t) = sample {
            t.mark(list, 2);
        }
        // SAFETY: as above. NGX's evaluation set state of its own on the
        // list: the dispatch sets everything it uses again.
        unsafe {
            let restore_ops = tracker.restore_to_rest();
            if ok {
                let read_back = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                list.ResourceBarrier(&[
                    transition(final_out, OUTPUT_REST, read_back),
                    transition(resolved, D3D12_RESOURCE_STATE_COMMON, OUTPUT_REST),
                ]);
                pass.dispatch(
                    list,
                    slot + 4,
                    [
                        picture_view,
                        Some((proxy, PROXY_FORMAT)),
                        Some((final_out, PROXY_FORMAT)),
                    ],
                    (resolved, kind.store),
                    &Constants {
                        mode: 1,
                        ..constants
                    },
                    size,
                );
                // Batch post-resolve and intermediate-surface restore barriers
                // into a single ResourceBarrier call (`restore_ops` never aliases
                // `final_out`, which is verified by `ChainTracker` unit tests).
                let b0 = transition(final_out, read_back, OUTPUT_REST);
                let b1 = transition(resolved, OUTPUT_REST, D3D12_RESOURCE_STATE_COMMON);
                match restore_ops {
                    [Some(a), Some(b)] => {
                        list.ResourceBarrier(&[b0, b1, mk_barrier(a), mk_barrier(b)]);
                    }
                    [Some(a), None] | [None, Some(a)] => {
                        list.ResourceBarrier(&[b0, b1, mk_barrier(a)]);
                    }
                    [None, None] => {
                        list.ResourceBarrier(&[b0, b1]);
                    }
                }
            } else {
                match restore_ops {
                    [Some(a), Some(b)] => list.ResourceBarrier(&[mk_barrier(a), mk_barrier(b)]),
                    [Some(a), None] | [None, Some(a)] => list.ResourceBarrier(&[mk_barrier(a)]),
                    [None, None] => {}
                }
            }
            crate::barriers::record_textures(list, &unread);
        }
        if let Some(t) = sample {
            t.mark(list, 3);
        }
    });
    if ran
        && sample.is_some()
        && let Some(t) = &mut timer
    {
        t.submitted(s.sent, inputs.serial);
    }
    s.timer = timer;
    match result {
        Some(code) if ran && succeeded(code) => {
            *enhanced = Some(textures.resolved.clone());
            EVALUATED.fetch_add(1, Relaxed);
            s.failures = 0;
            s.gap = false;
            for feature in &mut s.features {
                feature.fresh = false;
            }
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!(
                    picture = format_args!("{}x{} format {}", size[0], size[1], format.0),
                    passes = active_pass_count,
                    depth = ?inputs_region(&inputs, false),
                    motion_vectors = ?inputs_region(&inputs, true),
                    "DLSS neural rendering: the first frame was evaluated"
                );
            }
        }
        refused => {
            FAILED.fetch_add(1, Relaxed);
            s.failures += 1;
            s.gap = true;
            if let Some(code) = refused.filter(|_| s.failures == 1) {
                tracing::warn!(
                    result = format_args!("{code:#x}"),
                    "DLSS neural rendering: NGX refused an evaluation; the frame is shown as it is"
                );
            }
            if refused == Some(runtime::OUT_OF_DATE) {
                give_up(runtime::UPDATE.into());
            } else if ran && failed_pass.is_some_and(|i| i > 0) {
                // Never resolve a partly evaluated chain. Preserve the working
                // first feature and reset its history on the next fresh frame.
                s.set_target(PASSES_MIN);
                s.failures = 0;
                tracing::warn!(
                    ?failed_pass,
                    "DLSS neural rendering: extra pass refused, continuing at 1x"
                );
            } else if s.failures >= GIVE_UP_AFTER {
                give_up(match refused {
                    Some(code) => {
                        format!("NGX refused {GIVE_UP_AFTER} evaluations in a row (last {code:#x})")
                    }
                    None => format!("{GIVE_UP_AFTER} lists in a row did not run"),
                });
            }
        }
    }
    // Until that list has run: the frame's guides, our textures, and the
    // unmodified title picture it reads.
    s.retire(Box::new((
        inputs.hold,
        inputs.depth,
        inputs.vectors,
        textures,
        Held(Some(shown.texture.clone())),
    )));
}

/// The part of a frame's depth (or motion vector) texture it uses, for the log.
fn inputs_region(inputs: &crate::dlssfg::NrInputs, vectors: bool) -> [u32; 2] {
    let (used, texture) = if vectors {
        (inputs.vectors_size, &inputs.vectors)
    } else {
        (inputs.render, &inputs.depth)
    };
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    guide_region(used, [desc.Width as u32, desc.Height])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_exact_direct_override_is_accepted() {
        assert!(DIRECT_PAUSE.len() <= 74);
        assert!(DIRECT_PAUSE.contains("MFG Unlocker GPU hang risk"));
        assert!(DIRECT_PAUSE.contains("LARP_NR_DIRECT_LEGACY=1"));
        assert!(direct_override(Some("1")));
        for value in [None, Some(" 1 "), Some("true"), Some("on"), Some("0")] {
            assert!(!direct_override(value));
        }
    }

    fn with_marker(test: impl FnOnce(PathBuf)) {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "nr-run-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        let marker = dir.join("nr-session.lock");
        test(marker.clone());
        fs::remove_file(marker.with_extension("owner")).unwrap();
        fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn interrupted_session_is_consumed_once_and_only_by_the_owner() {
        with_marker(|path| {
            let acquire = || Run::acquire(path.clone(), "build");
            let mut live = acquire().unwrap();
            assert!(live.start().unwrap());
            assert!(!path.exists());
            live.arm("route=signed").unwrap();
            assert!(acquire().is_err());
            live.exit(1).unwrap();
            assert_eq!(
                fs::read_to_string(&path).unwrap(),
                "build=build\nroute=signed\n"
            );
            drop(live);
            let mut interrupted = acquire().unwrap();
            assert!(!interrupted.start().unwrap());
            assert!(interrupted.arm("toggle").is_err());
            assert!(!path.exists());
            assert!(acquire().is_err());
            drop(interrupted);
            let mut next = acquire().unwrap();
            assert!(next.start().unwrap());
            next.arm("first").unwrap();
            next.disarm().unwrap();
            next.arm("second").unwrap();
            next.exit(0).unwrap();
            next.exit(0).unwrap();
            assert!(!path.exists());
            assert!(next.arm("late").is_err());
        });
    }

    #[test]
    fn torn_busy_and_unwritable_markers_fail_closed() {
        with_marker(|path| {
            let acquire = || Run::acquire(path.clone(), "build").unwrap();
            let mut run = acquire();
            assert!(run.start().unwrap());
            fs::write(&path, []).unwrap();
            assert!(run.arm("cannot overwrite").is_err());
            assert!(!run.armed);
            drop(run);
            let busy = OpenOptions::new()
                .read(true)
                .share_mode(0)
                .open(&path)
                .unwrap();
            let mut run = acquire();
            assert!(run.start().is_err());
            assert!(run.arm("busy").is_err());
            drop((busy, run));
            assert!(!acquire().start().unwrap());
            assert!(!path.exists());
            let mut run = acquire();
            assert!(run.start().unwrap());
            run.arm("ok").unwrap();
            let busy = OpenOptions::new()
                .read(true)
                .share_mode(0)
                .open(&path)
                .unwrap();
            assert!(run.exit(0).is_err());
            assert!(run.armed && !run.admitted);
            drop(busy);
            run.exit(0).unwrap();
            assert!(!path.exists());
        });
    }

    #[test]
    fn failed_write_leaves_evidence_but_never_arms_a_backend() {
        with_marker(|path| {
            let mut run = Run::acquire(path.clone(), "build").unwrap();
            assert!(run.start().unwrap());
            let result = run.persist(|file| {
                file.write_all(b"partial")?;
                Err(io::Error::other("simulated write failure"))
            });
            assert!(result.is_err() && !run.armed);
            run.exit(0).unwrap();
            assert_eq!(fs::read(&path).unwrap(), b"partial");
            drop(run);
            let mut next = Run::acquire(path, "build").unwrap();
            assert!(!next.start().unwrap());
            assert!(!next.admitted);
        });
    }

    #[test]
    fn clean_close_serializes_with_rearm() {
        with_marker(|path| {
            let run = Mutex::new(Run::acquire(path.clone(), "build").unwrap());
            assert!(held(&run).start().unwrap());
            std::thread::scope(|scope| {
                scope.spawn(|| held(&run).exit(0).unwrap());
                scope.spawn(|| {
                    let _ = held(&run).arm("race");
                });
            });
            assert!(!path.exists());
            assert!(held(&run).arm("late").is_err());
        });
    }

    fn figures(budget: u64, used: u64) -> Option<crate::cardmem::Figures> {
        Some(crate::cardmem::Figures {
            system: budget + 1,
            budget,
            used,
        })
    }

    #[test]
    fn recovery_requires_distinct_good_frames_and_room_for_the_current_size() {
        let mut p = Presenter::default();
        let size = [128, 128];
        let need = base_bytes(size, size);
        let fit = figures(need + 1, 1);
        assert!(!p.memory_blocked(0, 0, 2, None, size, size));
        assert!(!p.memory_blocked(0, 0, 2, figures(1, 1), size, size));
        assert!(p.memory_blocked(0, 0, 2, figures(1, 2), size, size));
        for level in [3, 4] {
            assert!(p.memory_blocked(0, 0, level, fit, size, size));
        }
        for frame in 1..=299 {
            assert!(p.memory_blocked(frame, 0, 2, fit, size, size));
            assert!(p.memory_blocked(frame, 0, 2, fit, size, size));
        }
        assert_eq!(p.recovery.as_ref().unwrap().good, 299);
        assert!(p.memory_blocked(299, 0, 3, fit, size, size));
        assert!(p.memory_blocked(299, 0, 2, fit, size, size));
        assert_eq!(p.recovery.as_ref().unwrap().good, 0);
        for bad in [None, figures(0, 0), figures(1, 1), figures(need, 1)] {
            assert!(p.memory_blocked(300, 0, 2, bad, size, size));
        }
        assert!(p.memory_blocked(301, 0, 2, fit, size, size));
        assert!(p.memory_blocked(302, 0, 2, fit, [256, 128], size));
        assert_eq!(p.recovery.as_ref().unwrap().good, 0);
        for frame in 303..602 {
            assert!(p.memory_blocked(frame, 0, 2, fit, size, size));
        }
        assert!(!p.memory_blocked(602, 0, 2, fit, size, size));
        assert!(p.recovery.is_none());
    }

    #[test]
    fn pressure_can_shed_partial_builds_and_stacks_awaiting_a_pass_count_edit() {
        assert!(!can_shed(0, Some(3)));
        assert!(!can_shed(1, None));
        assert!(!can_shed(1, Some(1)));
        assert!(can_shed(1, Some(3)));
        assert!(can_shed(2, Some(2)));
        assert!(can_shed(3, None));
    }

    #[test]
    fn shedding_waits_for_the_discarded_passes_then_rechecks_pressure_at_one_pass() {
        let size = [1920, 1080];
        let fit = figures(8 << 30, 7 << 30);
        for sustained in [false, true] {
            let mut p = Presenter::default();
            p.pass_budget.shed(3, 42);
            // Pressure may outlast several presents and the retirement
            // itself. No pause or recovery countdown while the GPU catches up.
            for frame in 1..=5 {
                assert!(!p.memory_blocked(frame, 41, 4, figures(1, 2), size, size));
            }
            for frame in 6..=306 {
                let finished = 42 + frame - 6;
                let level = if frame < 156 { 4 } else { 3 };
                assert!(!p.memory_blocked(frame, finished, level, fit, size, size));
                assert_eq!(p.pass_budget.allowed(3), 1);
                assert!(p.recovery.is_none());
            }
            let level = if sustained { 3 } else { 2 };
            assert_eq!(
                p.memory_blocked(307, 343, level, fit, size, size),
                sustained
            );
            assert_eq!(p.recovery.is_some(), sustained);
            assert!(p.pass_budget.shedding.is_none());
            if sustained {
                // A fresh state after recovery must still start at 1x.
                for frame in 308..608 {
                    assert_eq!(p.memory_blocked(frame, 0, 2, fit, size, size), frame < 607);
                }
            }
            assert_eq!(p.pass_budget.allowed(3), 1);
            assert_eq!(p.pass_budget.allowed(2), 2);
            assert_eq!(p.pass_budget.allowed(3), 3);
        }
    }

    #[test]
    fn rapid_pressure_relapses_back_off_but_stable_play_resets_the_delay() {
        let mut p = Presenter::default();
        for required in [300, 600, 1200, 2400, 4800, 9600, 9600] {
            assert_eq!(p.start_recovery(100).required, required);
            assert_eq!(p.start_recovery(101).required, required);
            p.recovery = None;
            p.last_retry = Some((99, required));
        }
        assert_eq!(p.start_recovery(399).required, STABLE_FRAMES);
    }

    #[test]
    fn repeated_presents_cannot_evaluate_the_same_guides() {
        assert!(!fresh_dispatch(0, 1));
        assert!(!fresh_dispatch(7, 7));
        assert!(fresh_dispatch(8, 7));
    }

    #[test]
    fn removed_device_never_retires_work_or_returns_a_reusable_fence() {
        let mut retiring = vec![(1, "feature"), (2, "textures")];
        assert_eq!(reap_completed(u64::MAX, &mut retiring), None);
        assert_eq!(retiring, [(1, "feature"), (2, "textures")]);
        assert_eq!(reap_completed(1, &mut retiring), Some(1));
        assert_eq!(retiring, [(2, "textures")]);
        assert_eq!(
            reap_completed(u64::MAX - 1, &mut retiring),
            Some(u64::MAX - 1)
        );
        assert!(retiring.is_empty());
    }

    #[test]
    fn descriptor_reuse_waits_for_the_actual_fence() {
        let n = u64::from(VIEW_RING);
        assert!(slot_available(n, 0));
        assert!(!slot_available(n + 1, 0));
        assert!(slot_available(n + 1, 1));
        assert!(!slot_available(2 * n + 1, n));
    }

    #[test]
    fn bad_surfaces_and_insufficient_budget_bypass_the_model() {
        let size = [1920, 1080];
        let kind = picture(PROXY_FORMAT, false).unwrap();
        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1920,
            Height: 1080,
            MipLevels: 1,
            DepthOrArraySize: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Format: PROXY_FORMAT,
            ..Default::default()
        };
        assert!(valid_surface(&desc, size, PROXY_FORMAT, kind));
        assert!(!valid_surface(&desc, [1280, 720], PROXY_FORMAT, kind));
        assert!(!valid_surface(&desc, size, DXGI_FORMAT(24), kind));
        for height in [0, 1, 63] {
            let tiny = D3D12_RESOURCE_DESC {
                Height: height,
                ..desc
            };
            assert!(!valid_surface(&tiny, [1920, height], PROXY_FORMAT, kind));
        }
        desc.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
        assert!(!valid_surface(&desc, size, PROXY_FORMAT, kind));
        assert!(!fits_budget(None, size, size));
        assert!(!fits_budget(figures(4, 8), size, size));
        assert!(fits_budget(figures(1 << 30, 0), size, size));
    }

    #[test]
    fn pictures_are_taken_in_8_or_10_bits_and_hdr10_in_10() {
        use windows::Win32::Graphics::Dxgi::Common::{
            DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
            DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R10G10B10A2_UNORM,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
        };
        for format in [
            DXGI_FORMAT_R8G8B8A8_UNORM,
            DXGI_FORMAT_B8G8R8A8_UNORM,
            DXGI_FORMAT_R10G10B10A2_UNORM,
        ] {
            let kind = picture(format, false).expect("an SDR picture");
            assert_eq!(
                (kind.view, kind.store, kind.srgb_view, kind.hdr),
                (format, format, false, false)
            );
        }
        // An sRGB view decodes itself. Resolve to a plain UNORM texture.
        let kind = picture(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, false).unwrap();
        assert_eq!(
            (kind.view, kind.store, kind.srgb_view),
            (
                DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                DXGI_FORMAT_R8G8B8A8_UNORM,
                true
            )
        );
        let kind = picture(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, false).unwrap();
        assert_eq!(kind.store, DXGI_FORMAT_B8G8R8A8_UNORM);
        assert_eq!(
            picture(DXGI_FORMAT_R8G8B8A8_TYPELESS, false).unwrap().view,
            DXGI_FORMAT_R8G8B8A8_UNORM
        );
        // HDR10 is PQ in 10 bits; an 8-bit picture in an HDR10 swap chain
        // is not one the passes know how to read.
        let kind = picture(DXGI_FORMAT_R10G10B10A2_TYPELESS, true).expect("an HDR10 picture");
        assert_eq!((kind.view, kind.hdr), (DXGI_FORMAT_R10G10B10A2_UNORM, true));
        assert_eq!(picture(DXGI_FORMAT_R8G8B8A8_UNORM, true), None);
        assert_eq!(picture(DXGI_FORMAT_R16G16B16A16_FLOAT, false), None);
        assert_eq!(
            picture(DXGI_FORMAT_R16G16B16A16_FLOAT, true),
            None,
            "scRGB is shown as it is"
        );
    }

    #[test]
    fn the_working_size_is_even_and_never_tiny() {
        assert_eq!(work_size([3840, 2160], 1.0), [3840, 2160]);
        assert_eq!(work_size([3840, 2160], 0.75), [2880, 1620]);
        assert_eq!(work_size([3840, 2160], 0.5), [1920, 1080]);
        assert_eq!(work_size([2560, 1440], 0.75), [1920, 1080]);
        assert_eq!(work_size([1366, 768], 0.75), [1024, 576]);
        assert_eq!(
            work_size([1365, 767], 1.0),
            [1365, 767],
            "the whole size as it is"
        );
        assert_eq!(work_size([1365, 767], 0.5), [682, 384]);
        assert_eq!(
            work_size([100, 40], 0.5),
            [64, 40],
            "64 a side, or the picture's own if smaller"
        );
    }

    #[test]
    fn quarter_scale_keeps_even_dimensions_and_the_model_minimum() {
        assert_eq!(nearest_scale(0.25), 0.25);
        assert_eq!(nearest_scale(0.375), 0.5);
        assert_eq!(work_size([1920, 1080], 0.25), [480, 270]);
        assert_eq!(work_size([1366, 768], 0.25), [342, 192]);
        assert_eq!(work_size([320, 180], 0.25), [80, 64]);
        assert_eq!(work_size([64, 64], 0.25), [64, 64]);
    }

    #[test]
    fn scale_edits_coalesce_and_cancel() {
        let t = Instant::now();
        let mut r = Resolution::new(1.0);
        let mut set = |ms, v| r.update(v, t + Duration::from_millis(ms));
        assert_eq!(set(0, 0.75), 1.0);
        assert_eq!(set(100, 0.5), 1.0);
        assert_eq!(set(349, 0.5), 1.0);
        assert_eq!(set(350, 0.5), 0.5);
        assert_eq!(set(400, 1.0), 0.5);
        assert_eq!(set(500, 0.5), 0.5);
        assert_eq!(set(800, 1.0), 0.5);
    }

    #[test]
    fn feature_rejection_keeps_the_code_and_guidance_in_one_f10_row() {
        let message = failure_status(&feature_creation_error(0xbad00001));
        assert_eq!(
            message,
            "NR 0xbad00001. Check driver and Get Runtimes. Restart to retry."
        );
        assert!(message.chars().count() <= 74);
        assert!(failure_status(&"x".repeat(56)).contains("local log"));
    }

    #[test]
    fn the_status_names_the_model_resolution() {
        assert_eq!(scale_name(1.0), "100% resolution");
        assert_eq!(scale_name(0.75), "75% resolution");
        assert_eq!(scale_name(0.5), "50% resolution");
        assert_eq!(scale_name(0.25), "25% resolution");
        assert_eq!(style_name(STYLE_STANDARD), "standard");
        assert_eq!(style_name(STYLE_NATURAL), "natural");
        assert_eq!(style_name(STYLE_CINEMATIC), "cinematic");
        assert_eq!(preset_name(PRESET_AUTO), "auto");
        assert_eq!(preset_name(PRESET_A), "A");
        assert_eq!(preset_name(PRESET_B), "B");
        let worst =
            format_active_status(1.0, 1, PASSES_MAX, STYLE_CINEMATIC, PRESET_AUTO, 1.0, true);
        assert!(worst.contains("1x (3x set)"), "{worst}");
        assert!(
            worst.chars().count() <= 72,
            "worst-case status must fit 72-column F10 row: {worst} ({})",
            worst.chars().count()
        );
        let single = format_active_status(0.75, 1, 1, STYLE_NATURAL, PRESET_B, 0.8, false);
        assert!(single.contains("1x") && !single.contains("set"), "{single}");
    }

    #[test]
    fn passes_clamps_between_one_and_three() {
        assert_eq!(passes(), PASSES_MIN);
        ask_passes(Some(0));
        assert_eq!(passes(), 1);
        ask_passes(Some(2));
        assert_eq!(passes(), 2);
        ask_passes(Some(3));
        assert_eq!(passes(), 3);
        ask_passes(Some(4));
        assert_eq!(passes(), 3);
        ask_passes(Some(99));
        assert_eq!(passes(), 3);
        ask_passes(None);
        assert_eq!(passes(), 1);
    }

    #[test]
    fn tuning_defaults_and_snapping_behave_predictably() {
        assert_eq!(style(), STYLE_NATURAL);
        assert_eq!(preset(), PRESET_AUTO);
        assert_eq!(strength(), 1.0);
        assert_eq!(detail(), 1.0);
        ask_style(Some(STYLE_STANDARD));
        assert_eq!(style(), STYLE_STANDARD);
        ask_style(Some(STYLE_CINEMATIC));
        assert_eq!(style(), STYLE_CINEMATIC);
        ask_style(Some(99));
        assert_eq!(style(), STYLE_NATURAL);
        ask_preset(Some(PRESET_B));
        assert_eq!(preset(), PRESET_B);
        ask_preset(Some(PRESET_A));
        assert_eq!(preset(), PRESET_A);
        ask_preset(None);
        assert_eq!(preset(), PRESET_AUTO);
        ask_strength(Some(0.62));
        assert_eq!(strength(), 0.6);
        ask_strength(Some(f64::NAN));
        assert_eq!(strength(), 1.0);
        ask_detail(Some(0.48));
        assert_eq!(detail(), 0.5);
        ask_detail(Some(0.0));
        assert_eq!(detail(), 0.0);
        ask_detail(None);
        assert_eq!(detail(), 1.0);
        assert_eq!(local_tone(), 0.0);
        ask_local_tone(Some(0.72));
        assert_eq!(local_tone(), 0.75);
        ask_local_tone(Some(1.5));
        assert_eq!(local_tone(), 1.0);
        ask_local_tone(Some(-0.5));
        assert_eq!(local_tone(), 0.0);
        ask_local_tone(Some(f64::NAN));
        assert_eq!(local_tone(), 0.0);
        ask_local_tone(None);
        assert_eq!(local_tone(), 0.0);
        assert_eq!(skin_detail(), -1.0);
        ask_skin_detail(Some(0.48));
        assert_eq!(skin_detail(), 0.5);
        ask_skin_detail(Some(1.5));
        assert_eq!(skin_detail(), 1.0);
        ask_skin_detail(Some(0.0));
        assert_eq!(skin_detail(), 0.0);
        ask_skin_detail(Some(-0.2));
        assert_eq!(skin_detail(), -1.0);
        ask_skin_detail(Some(f64::NAN));
        assert_eq!(skin_detail(), -1.0);
        ask_skin_detail(None);
        assert_eq!(skin_detail(), -1.0);
        assert!(auto_mask());
        ask_auto_mask(Some(false));
        assert!(!auto_mask());
        ask_auto_mask(None);
        assert!(auto_mask());
        let t = Instant::now();
        let mut cfg = Debounced::new((PRESET_AUTO, 1.0_f32.to_bits()));
        let target = (PRESET_B, 0.5_f32.to_bits());
        assert_eq!(cfg.update(target, t), (PRESET_AUTO, 1.0_f32.to_bits()));
        assert_eq!(
            cfg.update(target, t + Duration::from_millis(249)),
            (PRESET_AUTO, 1.0_f32.to_bits())
        );
        assert_eq!(cfg.update(target, t + Duration::from_millis(250)), target);
    }

    #[test]
    fn the_passes_compile() {
        let code = crate::host::compile(
            SHADER,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .unwrap_or_else(|e| panic!("neural rendering's shader failed to compile: {e}"));
        assert!(code.len() > 64, "bytecode unexpectedly tiny");
    }

    #[test]
    fn guide_regions_stay_inside_their_textures() {
        assert_eq!(guide_region([1280, 720], [2560, 1440]), [1280, 720]);
        assert_eq!(
            guide_region([0, 0], [2560, 1440]),
            [2560, 1440],
            "a frame that did not say uses the whole"
        );
        assert_eq!(guide_region([4000, 720], [2560, 1440]), [2560, 720]);
    }

    #[test]
    fn a_motion_vector_scale_of_none_is_one() {
        assert_eq!(scale_or_one(0.0), 1.0);
        assert_eq!(scale_or_one(-0.5), -0.5);
        assert_eq!(scale_or_one(1920.0), 1920.0);
    }

    #[test]
    fn chain_tracker_preserves_d3d12_states_across_all_pass_counts_and_failures() {
        for passes in 1..=(PASSES_MAX as usize) {
            for fail_at in [None, Some(0), Some(1), Some(2)] {
                if fail_at.is_some_and(|idx| idx >= passes) {
                    continue;
                }
                let mut tracker = ChainTracker::new();
                let mut proxy_state = ChainState::Read;
                let mut model_state = ChainState::Write;
                let mut ping_state = ChainState::Write;

                let state_of = |s: ChainSurface, p, m, g| match s {
                    ChainSurface::Proxy => p,
                    ChainSurface::Model => m,
                    ChainSurface::Ping => g,
                };
                let apply_ops = |ops: [Option<ChainTransition>; 2],
                                 p: &mut ChainState,
                                 m: &mut ChainState,
                                 g: &mut ChainState| {
                    for op in ops.into_iter().flatten() {
                        assert_ne!(op.from, op.to, "redundant D3D12 transition: {op:?}");
                        assert_ne!(
                            op.surface,
                            ChainSurface::Proxy,
                            "proxy must stay untouched for resolve"
                        );
                        let slot = match op.surface {
                            ChainSurface::Proxy => &mut *p,
                            ChainSurface::Model => &mut *m,
                            ChainSurface::Ping => &mut *g,
                        };
                        assert_eq!(
                            *slot, op.from,
                            "D3D12 state mismatch on {:?}: had {:?}, barrier expected {:?}",
                            op.surface, *slot, op.from
                        );
                        *slot = op.to;
                    }
                };

                let mut final_out = ChainSurface::Model;
                for pass_idx in 0..passes {
                    let (color, output, ops) = tracker.prepare_pass(pass_idx);
                    apply_ops(ops, &mut proxy_state, &mut model_state, &mut ping_state);

                    let expected_io = match pass_idx {
                        0 => (ChainSurface::Proxy, ChainSurface::Model),
                        1 => (ChainSurface::Model, ChainSurface::Ping),
                        2 => (ChainSurface::Ping, ChainSurface::Model),
                        _ => unreachable!(),
                    };
                    assert_eq!((color, output), expected_io);
                    assert_ne!(color, output);
                    assert_ne!(output, ChainSurface::Proxy);
                    assert_eq!(
                        state_of(color, proxy_state, model_state, ping_state),
                        ChainState::Read
                    );
                    assert_eq!(
                        state_of(output, proxy_state, model_state, ping_state),
                        ChainState::Write
                    );
                    final_out = output;
                    if fail_at == Some(pass_idx) {
                        break;
                    }
                }

                let restore_ops = tracker.restore_to_rest();
                if fail_at.is_none() {
                    // Resolve reads `final_out` via Write -> Read -> Write, so
                    // `final_out` must be in Write and not aliased by `restore_ops`.
                    assert_eq!(
                        state_of(final_out, proxy_state, model_state, ping_state),
                        ChainState::Write
                    );
                    for op in restore_ops.into_iter().flatten() {
                        assert_ne!(
                            op.surface, final_out,
                            "restore barrier would alias final_out in batched post-resolve call"
                        );
                    }
                }
                apply_ops(
                    restore_ops,
                    &mut proxy_state,
                    &mut model_state,
                    &mut ping_state,
                );
                assert_eq!(proxy_state, ChainState::Read);
                assert_eq!(model_state, ChainState::Write);
                assert_eq!(ping_state, ChainState::Write);
                assert_eq!(tracker.restore_to_rest(), [None, None]);
            }
        }
    }

    #[test]
    fn stacking_is_opt_in_and_capped_on_eight_gib_even_with_free_budget() {
        for requested in [1, 2, 3] {
            assert_eq!(pass_limit(0, requested), 1);
            assert_eq!(pass_limit(8 << 30, requested), 1);
            assert_eq!(pass_limit(16 << 30, requested), requested);
        }
        assert_eq!(pass_limit(16 << 30, 0), 1);
        assert_eq!(pass_limit(16 << 30, 99), 3);
    }

    #[test]
    fn single_pass_admission_and_recovery_only_require_the_base_textures() {
        let budget = 8 << 30;
        let size = [1920, 1080];
        let base = 1920 * 1080 * 12;
        assert_eq!(base_bytes(size, size), base);
        assert_eq!(
            base_bytes(size, [960, 540]),
            1920 * 1080 * 4 + 960 * 540 * 8
        );
        let fit = figures(budget, budget - base);
        assert!(fits_budget(fit, size, size));
        assert!(!fits_budget(figures(budget, budget - base + 1), size, size));
        let mut p = Presenter::default();
        assert!(p.memory_blocked(0, 0, 3, fit, size, size));
        for frame in 1..=300 {
            assert_eq!(p.memory_blocked(frame, 0, 2, fit, size, size), frame < 300);
        }
    }

    #[test]
    fn stacking_uses_the_largest_affordable_prefix_and_exactly_one_ping() {
        let work = [1920, 1080];
        let feature = 420 << 20;
        let ping = 1920 * 1080 * 4;
        for (budget, reserve) in [(10 << 30, 320 << 20), (7 << 30, 256 << 20)] {
            let room = |bytes| figures(budget, budget - reserve - bytes);
            let from_one = |bytes| budgeted_passes(room(bytes), work, 1, 3, true);
            assert_eq!(from_one(feature + ping - 1), 1);
            assert_eq!(from_one(feature + ping), 2);
            assert_eq!(from_one(feature * 2 + ping - 1), 2);
            assert_eq!(from_one(feature * 2 + ping), 3);
            assert_eq!(
                budgeted_passes(room(feature * 2 + ping), work, 1, 2, true),
                2
            );
            // A tighter sample before pass three keeps pass two and its ping.
            assert_eq!(budgeted_passes(room(feature - 1), work, 2, 3, false), 2);
            assert_eq!(budgeted_passes(room(feature), work, 2, 3, false), 3);
            assert_eq!(budgeted_passes(room(300 << 20), [960, 540], 2, 3, false), 3);
        }
        assert_eq!(budgeted_passes(None, work, 1, 3, true), 1);
        assert_eq!(budgeted_passes(None, work, 2, 3, false), 2);
    }

    #[test]
    fn disabled_by_default_and_reset_does_not_request_guides() {
        assert!(!asked());
        assert_eq!(scale(), 1.0);
        assert_eq!(epoch(), 0);
        ask(Some(true));
        assert!(asked());
        assert_eq!(epoch(), 0, "no probe has passed");
        EPOCH.store(PENDING + 1, Relaxed);
        assert!(!reserve_active());
        ACTIVE_SCALE.store(0.75_f32.to_bits(), Relaxed);
        assert!(reserve_active());
        suspend();
        assert!(!reserve_active());
        assert!(asked(), "disabling the upscaler preserves the preference");
        assert_eq!(epoch(), 0, "stale guides cannot be reused");
        assert_eq!(ACTIVE_SCALE.load(Relaxed), 0);
        ask(None);
        assert!(!asked());
        assert_eq!(epoch(), 0);
    }
}
