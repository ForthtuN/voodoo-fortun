//! Window geometry belongs beside the launcher config, including in portable mode.
//! Keep it out of frontend config snapshots so delayed UI saves can't undo a move.
use std::{
    fs,
    path::Path,
    sync::{Arc, Mutex, mpsc},
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Manager, PhysicalPosition, PhysicalSize, Window, WindowEvent};

use crate::{Config, Launcher, config::Theme, settings, settings_write};

const FILE: &str = "launcher-window.json";

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
struct Placement {
    x: i32,
    y: i32,
    width: u32,
    height: u32,
    #[serde(default)]
    scale_factor: Option<f64>,
    maximized: bool,
}

#[derive(Clone, Copy)]
struct WorkArea {
    origin: PhysicalPosition<i32>,
    size: PhysicalSize<u32>,
    scale: f64,
}

impl From<&tauri::Monitor> for WorkArea {
    fn from(m: &tauri::Monitor) -> Self {
        Self {
            origin: m.work_area().position,
            size: m.work_area().size,
            scale: m.scale_factor(),
        }
    }
}

impl Placement {
    fn monitor(self, monitors: impl Iterator<Item = WorkArea>) -> Option<WorkArea> {
        // Use wide arithmetic even for invalid input and monitors left of the primary.
        let overlap = |p: i32, len: u32, start: i32, size: u32| {
            let end = i64::from(p) + i64::from(len);
            let limit = i64::from(start) + i64::from(size);
            (end.min(limit) - i64::from(p.max(start))).max(0)
        };
        let (area, monitor) = monitors
            .map(|m| {
                let x = overlap(self.x, self.width, m.origin.x, m.size.width);
                let y = overlap(self.y, self.height, m.origin.y, m.size.height);
                (x * y, m)
            })
            .max_by_key(|(area, _)| *area)?;
        (area > 0).then_some(monitor)
    }

    fn fit(self, monitors: impl Iterator<Item = WorkArea>, minimum: (f64, f64)) -> Option<Self> {
        if self.width < minimum.0 as u32
            || self.height < minimum.1 as u32
            || self.width > u16::MAX.into()
            || self.height > u16::MAX.into()
        {
            return None;
        }
        Some(self.clamp_to(self.monitor(monitors)?, minimum))
    }

    fn clamp_to(self, monitor: WorkArea, minimum: (f64, f64)) -> Self {
        // Older sidecars only recorded physical pixels. Adopt the current DPI
        // for those, and record the new scale so subsequent fits are idempotent.
        let scale = self
            .scale_factor
            .filter(|s| s.is_finite() && *s > 0.)
            .map_or(1., |s| monitor.scale / s);
        let fit_axis = |pos: i32, size: u32, start: i32, available: u32, min: f64| {
            let size = ((f64::from(size) * scale).round() as u32)
                .max((min * monitor.scale).round() as u32)
                .min(available);
            let end = start.saturating_add_unsigned(available - size);
            (pos.clamp(start, end), size)
        };
        let (x, width) = fit_axis(
            self.x,
            self.width,
            monitor.origin.x,
            monitor.size.width,
            minimum.0,
        );
        let (y, height) = fit_axis(
            self.y,
            self.height,
            monitor.origin.y,
            monitor.size.height,
            minimum.1,
        );
        Self {
            x,
            y,
            width,
            height,
            scale_factor: Some(monitor.scale),
            ..self
        }
    }

    fn maximized_on(mut self, source: Option<WorkArea>, dest: WorkArea) -> Self {
        self.maximized = true;
        if let Some(source) = source {
            // Move the *normal* rectangle by its logical offset from the work area.
            let scale = dest.scale / source.scale;
            let translate = |pos: i32, old: i32, new: i32| {
                (f64::from(new) + (f64::from(pos) - f64::from(old)) * scale).round() as i32
            };
            self.x = translate(self.x, source.origin.x, dest.origin.x);
            self.y = translate(self.y, source.origin.y, dest.origin.y);
            self.scale_factor.get_or_insert(source.scale);
        }
        self.clamp_to(dest, (0., 0.))
    }

    fn capture(
        window: &Window,
        previous: Option<Self>,
        moving: bool,
    ) -> tauri::Result<Option<Self>> {
        if window.is_minimized()? {
            return Ok(previous);
        }
        // The maximized rectangle must never become the restored rectangle.
        if window.is_maximized()? {
            return Ok(previous.map(|mut p| {
                p.maximized = true;
                if let Ok(Some(current)) = window.current_monitor() {
                    let source = window
                        .available_monitors()
                        .ok()
                        .and_then(|all| p.monitor(all.iter().map(WorkArea::from)));
                    p = p.maximized_on(source, WorkArea::from(&current));
                }
                p
            }));
        }
        let PhysicalPosition { x, y } = window.outer_position()?;
        let PhysicalSize { width, height } = window.inner_size()?;
        // Windows can deliver Moved before Resized updates the maximize flag.
        // Wait for Resized if both changed to avoid losing the normal rectangle.
        if width == 0
            || height == 0
            || (moving && previous.is_some_and(|p| (p.width, p.height) != (width, height)))
        {
            return Ok(previous);
        }
        Ok(Some(Self {
            x,
            y,
            width,
            height,
            scale_factor: Some(window.scale_factor()?),
            maximized: false,
        }))
    }
}

#[derive(Default)]
struct Cache {
    enabled: bool,
    last: Option<Placement>,
    saved: Option<Placement>,
}

impl Cache {
    fn flush(&mut self, base: &Path) -> anyhow::Result<()> {
        if self.enabled
            && self.last != self.saved
            && let Some(state) = self.last
        {
            settings::atomic_write(&base.join(FILE), &serde_json::to_vec(&state)?)?;
            self.saved = self.last;
        }
        Ok(())
    }
}

pub struct Memory {
    cache: Arc<Mutex<Cache>>,
    changed: mpsc::SyncSender<()>,
}

impl Memory {
    pub fn set_enabled(&self, enabled: bool) {
        let mut cache = self.cache.lock().unwrap();
        if cache.enabled == enabled {
            return;
        }
        cache.enabled = enabled;
        if enabled {
            let _ = self.changed.try_send(());
        }
    }
}

fn flush(launcher: &Launcher, cache: &Mutex<Cache>) {
    if let Ok(_guard) = settings_write(&launcher.settings_io)
        && let Err(error) = cache.lock().unwrap().flush(&launcher.base)
    {
        eprintln!("Saving launcher window state: {error:#}");
    }
}

fn read_saved(base: &Path) -> Option<Placement> {
    let bytes = fs::read(base.join(FILE)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn webview_directory(base: &Path) -> anyhow::Result<std::path::PathBuf> {
    use anyhow::Context;
    let path = base.join("webview");
    fs::create_dir_all(&path)
        .with_context(|| format!("Creating the launcher interface folder {}", path.display()))?;
    Ok(path)
}

// WebView2 can reject a hidden window with an invalid handle (#1301).
// Check the manager after failure, since creation can register the window
// before returning an error. Both paths use the same saved placement below.
#[cfg(any(windows, test))]
fn build_windows_webview<T, E: std::fmt::Display>(
    mut build: impl FnMut(bool) -> Result<T, E>,
    main_exists: impl FnOnce() -> bool,
) -> Result<T, E> {
    match build(false) {
        Err(error) if !main_exists() => {
            eprintln!("Creating the hidden launcher window failed, retrying visible: {error}");
            build(true)
        }
        result => result,
    }
}

#[cfg(any(windows, test))]
fn parse_hex_rgb(hex: &str) -> Option<(u8, u8, u8)> {
    let digits = hex.trim().strip_prefix('#')?;
    if digits.len() != 6 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let r = u8::from_str_radix(&digits[0..2], 16).ok()?;
    let g = u8::from_str_radix(&digits[2..4], 16).ok()?;
    let b = u8::from_str_radix(&digits[4..6], 16).ok()?;
    Some((r, g, b))
}

#[cfg(any(windows, test))]
fn preset_caption(preset: &str) -> Option<u32> {
    // shell.css uses --bg for --frame. Store palette.ts colors in COLORREF order (0x00BBGGRR).
    Some(match preset {
        "ember" => 0x000a_0b0c,
        "obsidian" => 0x000c_0c0c,
        "paper" => 0x00f3_f6f7,
        "vice" => 0x0014_070b,
        "ocean" => 0x001a_1106,
        "leonida" => 0x000d_0a12,
        "zinc" => 0x001b_1818,
        "chalk" => 0x00e4_e6e6,
        "ink" => 0x0000_0000,
        _ => return None,
    })
}

#[cfg(any(windows, test))]
fn caption_colorref_and_dark(theme: Option<&Theme>) -> (u32, bool) {
    let colorref = theme
        .and_then(|t| {
            t.colors
                .get("bg")
                .and_then(|hex| parse_hex_rgb(hex))
                .map(|(r, g, b)| u32::from_le_bytes([r, g, b, 0]))
                .or_else(|| preset_caption(&t.preset))
        })
        .unwrap_or(0x000a_0b0c);
    let [r, g, b, _] = colorref.to_le_bytes();
    let luminance = 0.2126 * f32::from(r) + 0.7152 * f32::from(g) + 0.0722 * f32::from(b);
    (colorref, luminance < 140.0)
}

// The main webview draws its own title bar. Tao still sets WS_CAPTION
// on top-level windows and can restore it when changing window flags.
// Removing WS_CAPTION suppresses Windows's native caption buttons (#4846),
// but also makes DefWindowProc maximize to rcMonitor instead of rcWork
// (covering the taskbar, #4972). Clamping WM_WINDOWPOSCHANGING while
// maximized (and not minimized) restores taskbar-aware maximization on
// every monitor, including secondary displays larger than primary.
#[cfg(windows)]
mod custom_frame {
    use windows::Win32::{
        Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM},
        Graphics::{
            Dwm::{
                DWMWA_BORDER_COLOR, DWMWA_CAPTION_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE,
                DWMWA_WINDOW_CORNER_PREFERENCE, DWMWCP_ROUND, DwmSetWindowAttribute,
            },
            Gdi::{
                GetMonitorInfoW, HMONITOR, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromRect,
                MonitorFromWindow,
            },
        },
        UI::{
            Shell::{
                ABE_BOTTOM, ABE_LEFT, ABE_RIGHT, ABE_TOP, ABM_GETAUTOHIDEBAREX, APPBARDATA,
                DefSubclassProc, GetWindowSubclass, RemoveWindowSubclass, SHAppBarMessage,
                SetWindowSubclass,
            },
            WindowsAndMessaging::*,
        },
    };

    const EDGE_LEFT: u8 = 1 << 0;
    const EDGE_TOP: u8 = 1 << 1;
    const EDGE_RIGHT: u8 = 1 << 2;
    const EDGE_BOTTOM: u8 = 1 << 3;

    fn maximized_work_rect(mon: RECT, mut work: RECT, autohide_edges: u8) -> Option<RECT> {
        // Reserve 1 px on any auto-hide taskbar edge when rcWork fills the
        // monitor, matching tao's WM_NCCALCSIZE and keeping the captionless
        // window from being classified as borderless fullscreen over the bar.
        if work == mon {
            if autohide_edges & EDGE_LEFT != 0 && work.right.saturating_sub(work.left) > 1 {
                work.left += 1;
            }
            if autohide_edges & EDGE_TOP != 0 && work.bottom.saturating_sub(work.top) > 1 {
                work.top += 1;
            }
            if autohide_edges & EDGE_RIGHT != 0 && work.right.saturating_sub(work.left) > 1 {
                work.right -= 1;
            }
            if autohide_edges & EDGE_BOTTOM != 0 && work.bottom.saturating_sub(work.top) > 1 {
                work.bottom -= 1;
            }
        }
        let width = work.right.checked_sub(work.left)?;
        let height = work.bottom.checked_sub(work.top)?;
        (width > 0 && height > 0).then_some(work)
    }

    fn proposed_rect(wp: &WINDOWPOS, current: Option<RECT>) -> Option<RECT> {
        let nomove = (wp.flags & SWP_NOMOVE) == SWP_NOMOVE;
        let nosize = (wp.flags & SWP_NOSIZE) == SWP_NOSIZE;
        if nomove && nosize {
            return None;
        }
        let (left, top) = if nomove {
            let cur = current?;
            (cur.left, cur.top)
        } else {
            (wp.x, wp.y)
        };
        let (cx, cy) = if nosize {
            let cur = current?;
            (cur.right.checked_sub(cur.left)?, cur.bottom.checked_sub(cur.top)?)
        } else {
            (wp.cx, wp.cy)
        };
        if cx <= 0 || cy <= 0 {
            return None;
        }
        Some(RECT {
            left,
            top,
            right: left.saturating_add(cx),
            bottom: top.saturating_add(cy),
        })
    }

    fn apply_work_rect(wp: &mut WINDOWPOS, work: RECT, current: Option<RECT>) {
        let Some(width) = work.right.checked_sub(work.left) else { return };
        let Some(height) = work.bottom.checked_sub(work.top) else { return };
        if width <= 0 || height <= 0 {
            return;
        }
        let nomove = (wp.flags & SWP_NOMOVE) == SWP_NOMOVE;
        let nosize = (wp.flags & SWP_NOSIZE) == SWP_NOSIZE;
        if !nomove || current.is_some_and(|c| c.left != work.left || c.top != work.top) {
            wp.x = work.left;
            wp.y = work.top;
            wp.flags &= !SWP_NOMOVE;
        }
        if !nosize
            || current.is_some_and(|c| {
                c.right.saturating_sub(c.left) != width || c.bottom.saturating_sub(c.top) != height
            })
        {
            wp.cx = width;
            wp.cy = height;
            wp.flags &= !SWP_NOSIZE;
        }
    }

    unsafe fn autohide_edges_for_monitor(mon: RECT) -> u8 {
        let mut edges = 0u8;
        for (edge, flag) in [
            (ABE_LEFT, EDGE_LEFT),
            (ABE_TOP, EDGE_TOP),
            (ABE_RIGHT, EDGE_RIGHT),
            (ABE_BOTTOM, EDGE_BOTTOM),
        ] {
            let mut abd = APPBARDATA {
                cbSize: size_of::<APPBARDATA>() as u32,
                uEdge: edge,
                rc: mon,
                ..Default::default()
            };
            // SAFETY: abd has valid cbSize, edge, and target monitor rect.
            if unsafe { SHAppBarMessage(ABM_GETAUTOHIDEBAREX, &mut abd) } != 0 {
                edges |= flag;
            }
        }
        edges
    }

    unsafe fn monitor_work_rect(monitor: HMONITOR) -> Option<RECT> {
        if monitor.is_invalid() {
            return None;
        }
        let mut info = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: the monitor comes from Windows and info has the required size.
        unsafe {
            if !GetMonitorInfoW(monitor, &mut info).as_bool() {
                return None;
            }
            let edges = if info.rcWork == info.rcMonitor {
                autohide_edges_for_monitor(info.rcMonitor)
            } else {
                0
            };
            maximized_work_rect(info.rcMonitor, info.rcWork, edges)
        }
    }

    unsafe fn clamp_maximized_windowpos(hwnd: HWND, wp: &mut WINDOWPOS) {
        let nomove = (wp.flags & SWP_NOMOVE) == SWP_NOMOVE;
        let nosize = (wp.flags & SWP_NOSIZE) == SWP_NOSIZE;
        if nomove && nosize {
            return;
        }
        // SAFETY: hwnd is a valid window handle passed to our subclass proc.
        unsafe {
            let mut cur = RECT::default();
            let current = if nomove || nosize {
                GetWindowRect(hwnd, &mut cur).ok().map(|()| cur)
            } else {
                None
            };
            let monitor = match proposed_rect(wp, current) {
                Some(rect) => MonitorFromRect(&rect, MONITOR_DEFAULTTONEAREST),
                None => MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST),
            };
            if let Some(work) = monitor_work_rect(monitor) {
                apply_work_rect(wp, work, current);
            }
        }
    }

    unsafe fn refit_maximized_window(hwnd: HWND) {
        // SAFETY: called on the owning thread. SetWindowPos reenters the position
        // clamp, which only edits the proposed bounds and never calls SetWindowPos.
        unsafe {
            let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            let Some(work) = monitor_work_rect(monitor) else {
                return;
            };
            let mut current = RECT::default();
            if GetWindowRect(hwnd, &mut current).is_ok() && current != work {
                let _ = SetWindowPos(
                    hwnd, None, work.left, work.top, work.right - work.left, work.bottom - work.top,
                    SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOOWNERZORDER,
                );
            }
        }
    }

    const FRAME_ID: usize = 1;
    const NO_CHROME: usize = usize::MAX;
    const DARK: usize = 1 << 24;

    fn cached_chrome(hwnd: HWND) -> Option<(u32, bool)> {
        let mut data = NO_CHROME;
        // SAFETY: query the current subclass on its owning thread, including after reentry.
        let installed = unsafe { GetWindowSubclass(hwnd, Some(frame), FRAME_ID, Some(&mut data)) };
        (installed.as_bool() && data != NO_CHROME)
            .then_some(((data & !DARK) as u32, data & DARK != 0))
    }

    fn paint_chrome(hwnd: HWND, color: u32, dark: bool) {
        // Tao leaves narrow non-client strips on all four edges. Paint both
        // surfaces to match --frame, even when Windows uses a different theme.
        for (attribute, value) in [
            (DWMWA_USE_IMMERSIVE_DARK_MODE, u32::from(dark)),
            (DWMWA_BORDER_COLOR, color),
            (DWMWA_CAPTION_COLOR, color),
        ] {
            // SAFETY: all three values are four bytes. Older Windows versions
            // can reject individual attributes, so try each independently.
            unsafe {
                let _ = DwmSetWindowAttribute(
                    hwnd, attribute, (&raw const value).cast(), size_of_val(&value) as u32,
                );
            }
        }
    }

    pub(super) fn set_chrome(hwnd: HWND, color: u32, dark: bool) {
        // Pack the 24-bit COLORREF and dark flag into the subclass reference
        // data. WM_NCDESTROY removes it with the subclass, without allocation.
        let data = color as usize | if dark { DARK } else { 0 };
        // SAFETY: update only an existing custom frame on its owning UI thread.
        unsafe {
            if GetWindowSubclass(hwnd, Some(frame), FRAME_ID, None).as_bool() {
                let _ = SetWindowSubclass(hwnd, Some(frame), FRAME_ID, data);
            }
        }
        paint_chrome(hwnd, color, dark);
    }

    unsafe extern "system" fn frame(
        hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM, id: usize, _: usize,
    ) -> LRESULT {
        // SAFETY: Windows passes writable STYLESTRUCT / WINDOWPOS pointers
        // for WM_STYLECHANGING and WM_WINDOWPOSCHANGING. Leave extended styles
        // and all resize, menu, and minimize flags intact. Note: the launcher
        // never enters borderless fullscreen; if fullscreen is ever added, skip
        // clamping while fullscreen because tao keeps WS_MAXIMIZE set.
        unsafe {
            if msg == WM_STYLECHANGING && w.0 as i32 == GWL_STYLE.0 && l.0 != 0 {
                (*(l.0 as *mut STYLESTRUCT)).styleNew &= !WS_CAPTION.0;
            } else if msg == WM_NCDESTROY {
                let _ = RemoveWindowSubclass(hwnd, Some(frame), id);
            }
            let res = DefSubclassProc(hwnd, msg, w, l);
            if msg == WM_WINDOWPOSCHANGING
                && l.0 != 0
                && IsZoomed(hwnd).as_bool()
                && !IsIconic(hwnd).as_bool()
            {
                clamp_maximized_windowpos(hwnd, &mut *(l.0 as *mut WINDOWPOS));
            } else if (msg == WM_DISPLAYCHANGE
                || (msg == WM_SETTINGCHANGE && w.0 == SPI_SETWORKAREA.0 as usize))
                && IsZoomed(hwnd).as_bool()
                && !IsIconic(hwnd).as_bool()
            {
                refit_maximized_window(hwnd);
            }
            // Let tao and Windows process the notification first. A work-area
            // change also needs the maximized refit above (#4972).
            if matches!(msg, WM_SETTINGCHANGE | WM_THEMECHANGED | WM_DWMCOLORIZATIONCOLORCHANGED)
                && let Some((color, dark)) = cached_chrome(hwnd)
            {
                paint_chrome(hwnd, color, dark);
            }
            res
        }
    }

    pub(super) fn install(hwnd: HWND) {
        // SAFETY: installed on the owning UI thread. The callback holds no
        // borrowed state. Refresh just the frame, without activation or moves.
        unsafe {
            if !SetWindowSubclass(hwnd, Some(frame), FRAME_ID, NO_CHROME).as_bool() {
                return;
            }
            let style = GetWindowLongW(hwnd, GWL_STYLE) as u32;
            if style & WS_CAPTION.0 != 0 {
                SetWindowLongW(hwnd, GWL_STYLE, (style & !WS_CAPTION.0) as i32);
                let _ = SetWindowPos(hwnd, None, 0, 0, 0, 0,
                    SWP_FRAMECHANGED | SWP_NOACTIVATE | SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER);
            }
            let corner = DWMWCP_ROUND;
            let _ = DwmSetWindowAttribute(hwnd, DWMWA_WINDOW_CORNER_PREFERENCE,
                (&raw const corner).cast(), size_of_val(&corner) as u32);
        }
    }

    #[test]
    fn maximized_work_rect_respects_taskbar_secondary_monitors_and_autohide() {
        let mon = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let bottom_bar = RECT { left: 0, top: 0, right: 2560, bottom: 1392 };
        assert_eq!(maximized_work_rect(mon, bottom_bar, EDGE_BOTTOM), Some(bottom_bar));

        let top_bar = RECT { left: 0, top: 48, right: 2560, bottom: 1440 };
        assert_eq!(maximized_work_rect(mon, top_bar, 0), Some(top_bar));

        // Secondary monitor larger than a 1080p primary, positioned to the left with a bottom taskbar.
        let sec_mon = RECT { left: -2560, top: 0, right: 0, bottom: 1440 };
        let sec_work = RECT { left: -2560, top: 0, right: 0, bottom: 1392 };
        let work = maximized_work_rect(sec_mon, sec_work, 0).unwrap();
        assert_eq!(work, sec_work);

        let mut wp = WINDOWPOS {
            x: -2560,
            y: 0,
            cx: 2560,
            cy: 1440,
            flags: SET_WINDOW_POS_FLAGS(0),
            ..Default::default()
        };
        assert_eq!(proposed_rect(&wp, None), Some(sec_mon));
        apply_work_rect(&mut wp, work, None);
        assert_eq!((wp.x, wp.y, wp.cx, wp.cy), (-2560, 0, 2560, 1392));

        // Auto-hide taskbar reserves 1 px only when rcWork equals rcMonitor.
        assert_eq!(
            maximized_work_rect(mon, mon, EDGE_BOTTOM),
            Some(RECT { left: 0, top: 0, right: 2560, bottom: 1439 }),
        );
        assert_eq!(
            maximized_work_rect(mon, mon, EDGE_TOP | EDGE_LEFT),
            Some(RECT { left: 1, top: 1, right: 2560, bottom: 1440 }),
        );

        // No-move + no-size updates (e.g. z-order/activation) are ignored.
        let z_only = WINDOWPOS {
            flags: SWP_NOMOVE | SWP_NOSIZE,
            ..Default::default()
        };
        assert_eq!(proposed_rect(&z_only, Some(sec_mon)), None);
    }

    #[test]
    fn hidden_frame_keeps_resize_controls_without_native_caption() {
        use windows::core::w;
        // SAFETY: a hidden test window on this thread, destroyed before return.
        unsafe {
            let hwnd = CreateWindowExW(WS_EX_TOOLWINDOW, w!("STATIC"), w!(""),
                WS_OVERLAPPEDWINDOW, 20, 20, 1040, 700, None, None, None, None).unwrap();
            let initial = GetWindowLongW(hwnd, GWL_STYLE) as u32;
            let extended = GetWindowLongW(hwnd, GWL_EXSTYLE);
            assert_eq!(initial & WS_CAPTION.0, WS_CAPTION.0);
            install(hwnd);
            assert_eq!(GetWindowLongW(hwnd, GWL_STYLE) as u32, initial & !WS_CAPTION.0);
            for flags in [initial ^ WS_MAXIMIZEBOX.0, initial] {
                SetWindowLongW(hwnd, GWL_STYLE, flags as i32);
                assert_eq!(GetWindowLongW(hwnd, GWL_STYLE) as u32, flags & !WS_CAPTION.0);
            }
            assert_eq!(GetWindowLongW(hwnd, GWL_EXSTYLE), extended);
            // Windows 10 does not expose the corner preference.
            let mut corner = windows::Win32::Graphics::Dwm::DWMWCP_DEFAULT;
            if windows::Win32::Graphics::Dwm::DwmGetWindowAttribute(
                hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, (&raw mut corner).cast(),
                size_of_val(&corner) as u32,
            ).is_ok() {
                assert_eq!(corner, DWMWCP_ROUND);
            }
            assert!(!IsWindowVisible(hwnd).as_bool());
            DestroyWindow(hwnd).unwrap();
        }
    }

    #[test]
    fn hidden_maximized_window_clamps_to_monitor_work_area() {
        use windows::core::w;
        // SAFETY: a hidden, non-activating tool window on this thread, destroyed before return.
        unsafe {
            let hwnd = CreateWindowExW(
                WS_EX_TOOLWINDOW,
                w!("STATIC"),
                w!(""),
                WS_OVERLAPPEDWINDOW | WS_MAXIMIZE,
                20,
                20,
                1040,
                700,
                None,
                None,
                None,
                None,
            ).unwrap();
            install(hwnd);

            let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            let mut info = MONITORINFO {
                cbSize: size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            assert!(GetMonitorInfoW(monitor, &mut info).as_bool());
            let mon = info.rcMonitor;
            let edges = if info.rcWork == mon {
                autohide_edges_for_monitor(mon)
            } else {
                0
            };
            let expected = maximized_work_rect(mon, info.rcWork, edges).unwrap();

            // Attempt to stretch the maximized captionless window over rcMonitor (covering the taskbar).
            SetWindowPos(
                hwnd,
                None,
                mon.left,
                mon.top,
                mon.right - mon.left,
                mon.bottom - mon.top,
                SWP_NOACTIVATE | SWP_NOZORDER,
            ).unwrap();
            let mut actual = RECT::default();
            GetWindowRect(hwnd, &mut actual).unwrap();
            assert_eq!(actual, expected);
            assert!(!IsWindowVisible(hwnd).as_bool());

            DestroyWindow(hwnd).unwrap();
        }
    }

    #[test]
    fn hidden_window_restores_chrome_after_system_theme_changes() {
        use windows::{
            Win32::{Foundation::E_INVALIDARG, Graphics::Dwm::DwmGetWindowAttribute},
            core::w,
        };

        struct HiddenWindow(HWND);
        impl Drop for HiddenWindow {
            fn drop(&mut self) {
                // SAFETY: the guard stays on the thread that created the window.
                unsafe {
                    let _ = DestroyWindow(self.0);
                }
            }
        }

        // Simulate a reset further down the subclass chain. Repainting before
        // DefSubclassProc would leave the window with these light attributes.
        unsafe extern "system" fn reset(
            hwnd: HWND, msg: u32, w: WPARAM, l: LPARAM, id: usize, _: usize,
        ) -> LRESULT {
            // SAFETY: forward the original message on the owning thread.
            unsafe {
                if msg == WM_NCDESTROY {
                    let _ = RemoveWindowSubclass(hwnd, Some(reset), id);
                }
                let result = DefSubclassProc(hwnd, msg, w, l);
                if matches!(msg, WM_SETTINGCHANGE | WM_THEMECHANGED | WM_DWMCOLORIZATIONCOLORCHANGED) {
                    paint_chrome(hwnd, 0x00ff_ffff, false);
                }
                result
            }
        }

        // SAFETY: this thread owns the hidden, non-activating tool window.
        unsafe {
            let hwnd = CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, w!("STATIC"), w!(""),
                WS_OVERLAPPEDWINDOW, 20, 20, 640, 480, None, None, None, None,
            ).unwrap();
            let _window = HiddenWindow(hwnd);
            assert!(SetWindowSubclass(hwnd, Some(reset), 1, 0).as_bool());
            install(hwnd);
            let color = 0x0033_2211;
            set_chrome(hwnd, 0x00f3_f6f7, false);
            set_chrome(hwnd, color, true);
            for msg in [WM_SETTINGCHANGE, WM_THEMECHANGED, WM_DWMCOLORIZATIONCOLORCHANGED] {
                let _ = SendMessageW(hwnd, msg, None, None);
                assert_eq!(cached_chrome(hwnd), Some((color, true)));
                for (attr, expected) in [
                    (DWMWA_BORDER_COLOR, color),
                    (DWMWA_CAPTION_COLOR, color),
                    (DWMWA_USE_IMMERSIVE_DARK_MODE, 1),
                ] {
                    let mut actual = 0u32;
                    // Some Windows 11 builds accept border and caption color writes
                    // but reject readback with E_INVALIDARG. Check cached state above.
                    match DwmGetWindowAttribute(
                        hwnd, attr, (&raw mut actual).cast(), size_of::<u32>() as u32,
                    ) {
                        Ok(()) => assert_eq!(actual, expected, "msg={msg:#x}, attr={attr:?}"),
                        Err(e) => {
                            assert_eq!(e.code(), E_INVALIDARG, "{attr:?}: {e}");
                            if msg == WM_SETTINGCHANGE {
                                let write = DwmSetWindowAttribute(
                                    hwnd, attr, (&raw const expected).cast(), size_of::<u32>() as u32,
                                );
                                eprintln!("DWM {attr:?} readback unavailable, write: {write:?}");
                                if let Err(e) = write {
                                    // Windows 10 also lacks the color setters.
                                    assert_eq!(e.code(), E_INVALIDARG, "{attr:?}: {e}");
                                }
                            }
                        }
                    }
                }
                assert!(!IsWindowVisible(hwnd).as_bool());
            }
        }
    }

    #[test]
    fn hidden_window_refits_on_work_area_and_display_changes_only_when_maximized() {
        use windows::core::w;
        // SAFETY: hidden tool windows owned by this thread, never activated or shown.
        unsafe {
            for maximized in [false, true] {
                let mut style = WS_OVERLAPPEDWINDOW;
                if maximized {
                    style |= WS_MAXIMIZE;
                }
                let hwnd = CreateWindowExW(
                    WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, w!("STATIC"), w!(""),
                    style, 20, 20, 640, 480, None, None, None, None,
                ).unwrap();
                install(hwnd);
                let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
                let mut info = MONITORINFO {
                    cbSize: size_of::<MONITORINFO>() as u32,
                    ..Default::default()
                };
                assert!(GetMonitorInfoW(monitor, &mut info).as_bool());
                let edges = if info.rcWork == info.rcMonitor {
                    autohide_edges_for_monitor(info.rcMonitor)
                } else {
                    0
                };
                let work = maximized_work_rect(info.rcMonitor, info.rcWork, edges).unwrap();
                for (msg, param) in [
                    (WM_SETTINGCHANGE, SPI_SETWORKAREA.0 as usize),
                    (WM_DISPLAYCHANGE, 32),
                ] {
                    // Bypass the usual WM_WINDOWPOSCHANGING clamp to simulate stale bounds.
                    SetWindowPos(
                        hwnd, None, work.left + 10, work.top + 10,
                        work.right - work.left - 20, work.bottom - work.top - 20,
                        SWP_NOACTIVATE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_NOSENDCHANGING,
                    ).unwrap();
                    let mut stale = RECT::default();
                    GetWindowRect(hwnd, &mut stale).unwrap();
                    assert_ne!(stale, work);
                    assert_eq!(IsZoomed(hwnd).as_bool(), maximized);
                    let _ = SendMessageW(hwnd, WM_SETTINGCHANGE, None, None);
                    let mut actual = RECT::default();
                    GetWindowRect(hwnd, &mut actual).unwrap();
                    assert_eq!(actual, stale);

                    let _ = SendMessageW(hwnd, msg, Some(WPARAM(param)), None);
                    GetWindowRect(hwnd, &mut actual).unwrap();
                    assert_eq!(actual, if maximized { work } else { stale }, "msg={msg:#x}");
                    assert!(!IsWindowVisible(hwnd).as_bool());
                }
                DestroyWindow(hwnd).unwrap();
            }
        }
    }

    #[test]
    #[ignore = "exercises real ShowWindow(SW_SHOWMAXIMIZED) path which activates its window"]
    fn maximized_window_clamps_via_showwindow_without_covering_taskbar() {
        use windows::core::w;
        // SAFETY: an invisible alpha=0 tool window on this thread, destroyed before return.
        unsafe {
            let hwnd = CreateWindowExW(
                WS_EX_TOOLWINDOW | WS_EX_LAYERED,
                w!("STATIC"),
                w!(""),
                WS_OVERLAPPEDWINDOW,
                20,
                20,
                1040,
                700,
                None,
                None,
                None,
                None,
            ).unwrap();
            let _ = SetLayeredWindowAttributes(hwnd, windows::Win32::Foundation::COLORREF(0), 0, LWA_ALPHA);
            install(hwnd);

            // Real maximize path: Windows sets WS_MAXIMIZE before WM_WINDOWPOSCHANGING.
            let _ = ShowWindow(hwnd, SW_SHOWMAXIMIZED);
            assert!(IsZoomed(hwnd).as_bool());
            let mut actual = RECT::default();
            GetWindowRect(hwnd, &mut actual).unwrap();

            let monitor = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
            let mut info = MONITORINFO {
                cbSize: size_of::<MONITORINFO>() as u32,
                ..Default::default()
            };
            assert!(GetMonitorInfoW(monitor, &mut info).as_bool());
            let edges = if info.rcWork == info.rcMonitor {
                autohide_edges_for_monitor(info.rcMonitor)
            } else {
                0
            };
            let expected = maximized_work_rect(info.rcMonitor, info.rcWork, edges).unwrap();
            assert_eq!(actual, expected);

            // Minimizing a maximized window must still minimize cleanly (!IsIconic guard).
            let _ = ShowWindow(hwnd, SW_SHOWMINNOACTIVE);
            assert!(IsIconic(hwnd).as_bool());

            // Restoring a minimized maximized window returns maximized and still clamped to rcWork.
            let _ = ShowWindow(hwnd, SW_RESTORE);
            assert!(IsZoomed(hwnd).as_bool());
            GetWindowRect(hwnd, &mut actual).unwrap();
            assert_eq!(actual, expected);

            // Unmaximizing back to normal must not clamp the restored rectangle.
            let _ = ShowWindow(hwnd, SW_SHOWNOACTIVATE);
            assert!(!IsZoomed(hwnd).as_bool());
            GetWindowRect(hwnd, &mut actual).unwrap();
            assert_eq!(actual, RECT { left: 20, top: 20, right: 1060, bottom: 720 });

            DestroyWindow(hwnd).unwrap();
        }
    }
}

#[cfg(windows)]
fn apply_windows_chrome(window: &Window, theme: Option<&Theme>) {
    use windows::Win32::Foundation::HWND;

    let (color, dark) = caption_colorref_and_dark(theme);
    let frame_window = window.clone();
    let _ = window.run_on_main_thread(move || {
        // Pin tao's preferred theme so WM_SETTINGCHANGE won't follow Windows.
        let _ = frame_window.set_theme(Some(if dark {
            tauri::Theme::Dark
        } else {
            tauri::Theme::Light
        }));
        if let Ok(hwnd) = frame_window.hwnd() {
            custom_frame::set_chrome(HWND(hwnd.0), color, dark);
        }
    });
}

pub fn sync_windows_chrome(app: &AppHandle, theme: &Theme) {
    #[cfg(windows)]
    if let Some(webview) = app.get_webview_window("main") {
        let window = webview.as_ref().window();
        apply_windows_chrome(&window, Some(theme));
    }
    #[cfg(not(windows))]
    let _ = (app, theme);
}

pub fn open(app: &AppHandle) -> anyhow::Result<()> {
    // A failed show can leave a fully initialized hidden webview. Retry it
    // without attempting to create a second window with the same label.
    if let Some(window) = app.get_webview_window("main") {
        window.show()?;
        app.state::<Launcher>()
            .session
            .lock()
            .unwrap()
            .retry_shown();
        return Ok(());
    }
    let launcher = app.state::<Launcher>().inner().clone();
    let base = &launcher.base;
    let config = &app.config().app.windows[0];
    let saved_config = Config::read_saved(base).ok().flatten();
    let enabled = saved_config.as_ref().is_none_or(|c| c.remember_window_state);
    let saved = if enabled { read_saved(base) } else { None };
    let restore = saved.and_then(|p| {
        let monitors = app.available_monitors().ok()?;
        p.fit(
            monitors.iter().map(WorkArea::from),
            (
                config.min_width.unwrap_or_default(),
                config.min_height.unwrap_or_default(),
            ),
        )
    });

    let directory = webview_directory(base)?;
    let build = |visible| {
        tauri::WebviewWindowBuilder::from_config(app, config)?
            .data_directory(directory.clone())
            .visible(visible)
            .build()
    };
    #[cfg(windows)]
    let webview = build_windows_webview(build, || app.get_webview_window("main").is_some());
    #[cfg(not(windows))]
    let webview = build(false);
    #[cfg(target_os = "linux")]
    let webview = webview.map_err(|e| anyhow::anyhow!(
        "Cannot create the launcher window. Check WebKitGTK 4.1 and your desktop session. You can also use linux/run.sh. {e}"
    ));
    let webview = webview?;
    let window = webview.as_ref().window();
    #[cfg(windows)]
    if !config.decorations {
        let frame_window = window.clone();
        let _ = window.run_on_main_thread(move || {
            if let Ok(hwnd) = frame_window.hwnd() {
                custom_frame::install(windows::Win32::Foundation::HWND(hwnd.0));
            }
        });
    }
    #[cfg(windows)]
    apply_windows_chrome(&window, saved_config.as_ref().map(|c| &c.theme));
    if let Some(p) = restore {
        // Placement is best effort. Some compositors do not allow positioning.
        let _ = window.set_position(PhysicalPosition::new(p.x, p.y));
        let _ = window.set_size(PhysicalSize::new(p.width, p.height));
        if p.maximized {
            let _ = window.maximize();
        }
    }
    let cache = Arc::new(Mutex::new(Cache {
        enabled,
        last: Placement::capture(&window, restore, false).unwrap_or(restore),
        saved,
    }));
    let (changed, pending) = mpsc::sync_channel(1);
    app.manage(Memory {
        cache: cache.clone(),
        changed,
    });
    // A bounded wakeup queue coalesces continuous dragging into one write after idle.
    std::thread::spawn(move || {
        while pending.recv().is_ok() {
            while pending.recv_timeout(Duration::from_millis(500)).is_ok() {}
            flush(&launcher, &cache);
        }
    });
    window.show()?;
    Ok(())
}

pub fn flush_window(window: &Window) {
    if window.label() != "main" {
        return;
    }
    let Some(memory) = window.try_state::<Memory>() else {
        return;
    };
    let previous = memory.cache.lock().unwrap().last;
    if let Ok(current) = Placement::capture(window, previous, false)
        && current != previous
    {
        memory.cache.lock().unwrap().last = current;
    }
    flush(&window.state::<Launcher>(), &memory.cache);
}

pub fn event(window: &Window, event: &WindowEvent) {
    if window.label() != "main"
        || !matches!(
            event,
            WindowEvent::Moved(_)
                | WindowEvent::Resized(_)
                | WindowEvent::ScaleFactorChanged { .. }
                | WindowEvent::CloseRequested { .. }
        )
    {
        return;
    }
    let Some(memory) = window.try_state::<Memory>() else {
        return;
    };
    let previous = memory.cache.lock().unwrap().last;
    if let Ok(current) =
        Placement::capture(window, previous, matches!(event, WindowEvent::Moved(_)))
        && current != previous
    {
        memory.cache.lock().unwrap().last = current;
        let _ = memory.changed.try_send(());
    }
    if matches!(event, WindowEvent::CloseRequested { .. }) {
        flush(&window.state::<Launcher>(), &memory.cache);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIN: (f64, f64) = (820., 560.);
    const NORMAL: Placement = Placement {
        x: 40,
        y: 80,
        width: 1040,
        height: 700,
        scale_factor: Some(1.),
        maximized: false,
    };

    fn monitor(x: i32, width: u32) -> WorkArea {
        WorkArea {
            origin: PhysicalPosition::new(x, 40),
            size: PhysicalSize::new(width, 1000),
            scale: 1.,
        }
    }

    #[test]
    fn hidden_success_never_attempts_a_visible_window() {
        let window = build_windows_webview(
            |visible| {
                assert!(!visible);
                Ok::<_, &str>(42)
            },
            || panic!("only check for a partial window after failure"),
        );
        assert_eq!(window, Ok(42));
    }

    #[test]
    fn failed_hidden_creation_retries_once_only_without_a_main_window() {
        for (exists, persistent, expected) in [
            (true, false, Err("hidden")),
            (false, true, Err("visible")),
            (false, false, Ok(42)),
        ] {
            let mut attempts = Vec::new();
            let result = build_windows_webview(
                |visible| {
                    attempts.push(visible);
                    if !visible {
                        Err("hidden")
                    } else if persistent {
                        Err("visible")
                    } else {
                        Ok(42)
                    }
                },
                || exists,
            );
            assert_eq!(result, expected);
            assert_eq!(attempts, if exists { vec![false] } else { vec![false, true] });
        }
    }

    #[test]
    fn maximized_move_translates_normal_bounds_and_dpi_only_once() {
        let a = monitor(0, 1920);
        let b = WorkArea {
            origin: PhysicalPosition::new(-2560, -80),
            size: PhysicalSize::new(2560, 1400),
            scale: 1.5,
        };
        let monitors = [a, b];
        let moved = NORMAL.maximized_on(NORMAL.monitor(monitors.into_iter()), b);
        assert_eq!(
            moved,
            Placement {
                x: -2500,
                y: -20,
                width: 1560,
                height: 1050,
                scale_factor: Some(1.5),
                maximized: true
            }
        );
        assert_eq!(
            moved.maximized_on(moved.monitor(monitors.into_iter()), b),
            moved
        );
        assert_eq!(moved.fit(monitors.into_iter(), MIN), Some(moved));
        assert_eq!(
            moved.maximized_on(Some(b), a),
            Placement {
                maximized: true,
                ..NORMAL
            }
        );
    }

    #[test]
    fn blocked_webview_directory_reports_the_path_and_leaves_the_file_intact() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("webview");
        fs::write(&path, b"fixture").unwrap();
        let error = webview_directory(dir.path()).unwrap_err();
        assert!(error.to_string().contains(&path.display().to_string()));
        assert_eq!(fs::read(path).unwrap(), b"fixture");
    }

    #[test]
    fn selects_largest_intersection_and_clamps_to_work_area() {
        let saved = Placement {
            x: -980,
            y: -10,
            maximized: true,
            ..NORMAL
        };
        let fitted = saved
            .fit([monitor(0, 1920), monitor(-1280, 1280)].into_iter(), MIN)
            .unwrap();
        assert_eq!(
            fitted,
            Placement {
                x: -1040,
                y: 40,
                ..saved
            }
        );
        let smaller = Placement {
            width: 2400,
            height: 1400,
            ..NORMAL
        };
        assert_eq!(
            smaller.fit([monitor(0, 1280)].into_iter(), MIN),
            Some(Placement {
                x: 0,
                y: 40,
                width: 1280,
                height: 1000,
                ..NORMAL
            })
        );
    }

    #[test]
    fn normal_bounds_restore_logical_size_and_legacy_pixels() {
        let scaled = WorkArea {
            scale: 1.25,
            ..monitor(0, 1600)
        };
        let fitted = NORMAL.fit([scaled].into_iter(), MIN).unwrap();
        assert_eq!(
            (fitted.width, fitted.height, fitted.scale_factor),
            (1300, 875, Some(1.25))
        );
        assert_eq!(fitted.fit([scaled].into_iter(), MIN), Some(fitted));
        assert_eq!(
            fitted.fit([monitor(0, 1920)].into_iter(), MIN),
            Some(NORMAL)
        );

        let legacy: Placement =
            serde_json::from_str(r#"{"x":40,"y":80,"width":1040,"height":700,"maximized":false}"#)
                .unwrap();
        assert_eq!(legacy.scale_factor, None);
        let scaled = WorkArea {
            scale: 1.5,
            ..monitor(0, 1600)
        };
        assert_eq!(
            legacy.fit([scaled].into_iter(), MIN),
            Some(Placement {
                width: 1230,
                height: 840,
                scale_factor: Some(1.5),
                ..NORMAL
            })
        );
    }

    #[test]
    fn rejects_missing_displays_corrupt_dimensions_and_offscreen_coordinates() {
        assert_eq!(NORMAL.fit(std::iter::empty(), MIN), None);
        for p in [
            Placement {
                x: i32::MAX,
                ..NORMAL
            },
            Placement {
                x: i32::MIN,
                ..NORMAL
            },
            Placement { y: 1060, ..NORMAL },
            Placement {
                x: -1200,
                maximized: true,
                ..NORMAL
            },
            Placement {
                width: u32::MAX,
                ..NORMAL
            },
            Placement {
                height: 1,
                ..NORMAL
            },
        ] {
            assert_eq!(p.fit([monitor(0, 1920)].into_iter(), MIN), None);
        }
    }

    #[test]
    fn preference_defaults_on_and_geometry_never_overwrites_config() {
        let dir = tempfile::tempdir().unwrap();
        let base = dir.path();
        let mut config: Config = serde_json::from_str("{}").unwrap();
        assert!(config.remember_window_state);
        config.remember_window_state = false;
        config.save(base).unwrap();
        // Loading a legacy config can persist migrations before geometry is saved.
        assert!(!Config::load(base).unwrap().remember_window_state);
        let path = base.join("launcher-config.json");
        let bytes = fs::read(&path).unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&bytes).unwrap()["rememberWindowState"],
            false
        );
        fs::write(base.join(FILE), "{invalid").unwrap();
        assert_eq!(read_saved(base), None);
        let mut cache = Cache {
            enabled: false,
            last: Some(NORMAL),
            saved: None,
        };
        cache.flush(base).unwrap();
        assert_eq!(fs::read(base.join(FILE)).unwrap(), b"{invalid");
        cache.enabled = true;
        cache.flush(base).unwrap();
        assert_eq!(read_saved(base), Some(NORMAL));
        assert_eq!(fs::read(&path).unwrap(), bytes);
        // No duplicate write, even after the user deletes the sidecar.
        fs::remove_file(base.join(FILE)).unwrap();
        cache.flush(base).unwrap();
        assert!(!base.join(FILE).exists());
    }

    #[test]
    fn frozen_updates_and_failed_writes_do_not_consume_pending_changes() {
        let dir = tempfile::tempdir().unwrap();
        let state = Launcher::new(dir.path().to_owned());
        let cache = Mutex::new(Cache {
            enabled: true,
            last: Some(NORMAL),
            saved: None,
        });
        *state.settings_io.lock().unwrap() = true;
        flush(&state, &cache);
        assert!(!dir.path().join(FILE).exists());
        *state.settings_io.lock().unwrap() = false;
        fs::create_dir(dir.path().join(FILE)).unwrap();
        assert!(cache.lock().unwrap().flush(dir.path()).is_err());
        fs::remove_dir(dir.path().join(FILE)).unwrap();
        flush(&state, &cache);
        assert_eq!(read_saved(dir.path()), Some(NORMAL));
    }

    #[test]
    fn every_palette_has_an_explicit_windows_caption() {
        for (preset, [r, g, b], dark) in [
            ("ember", [0x0c, 0x0b, 0x0a], true),
            ("obsidian", [0x0c, 0x0c, 0x0c], true),
            ("paper", [0xf7, 0xf6, 0xf3], false),
            ("vice", [0x0b, 0x07, 0x14], true),
            ("ocean", [0x06, 0x11, 0x1a], true),
            ("leonida", [0x12, 0x0a, 0x0d], true),
            ("zinc", [0x18, 0x18, 0x1b], true),
            ("chalk", [0xe6, 0xe6, 0xe4], false),
            ("ink", [0x00, 0x00, 0x00], true),
        ] {
            let expected = u32::from_le_bytes([r, g, b, 0]);
            assert_eq!(preset_caption(preset), Some(expected), "{preset}");
            let theme = Theme {
                preset: preset.into(),
                colors: Default::default(),
            };
            assert_eq!(
                caption_colorref_and_dark(Some(&theme)),
                (expected, dark),
                "{preset}"
            );
        }
    }

    #[test]
    fn windows_frame_uses_valid_bg_or_preset_regardless_of_panel_color() {
        assert_eq!(caption_colorref_and_dark(None), (0x000a_0b0c, true));
        let mut custom = Theme {
            preset: "paper".into(),
            colors: Default::default(),
        };
        custom.colors.insert("bg-elevated".into(), "#112233".into());
        assert_eq!(caption_colorref_and_dark(Some(&custom)), (0x00f3_f6f7, false));
        custom.colors.insert("bg".into(), " #1a2B3c ".into());
        assert_eq!(caption_colorref_and_dark(Some(&custom)), (0x003c_2b1a, true));
        for invalid in ["invalid", "#+12233"] {
            custom.colors.insert("bg".into(), invalid.into());
            assert_eq!(caption_colorref_and_dark(Some(&custom)), (0x00f3_f6f7, false));
        }
    }
}
