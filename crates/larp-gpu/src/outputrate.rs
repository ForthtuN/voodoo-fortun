//! Adapted from larp-more-better v0.8.0 (b72e757d06, GPL-3.0-or-later).
//! Exact output rate for VSync. A rounded desktop rate loses the 1000/1001 distinction.
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, PoisonError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Refresh {
    pub num: u32,
    pub den: u32,
}

#[cfg(test)]
impl Refresh {
    pub const fn hz(num: u32) -> Self {
        Self { num, den: 1 }
    }
}

static REVISION: AtomicU64 = AtomicU64::new(0);

/// The window thread must never wait for a display query by the presenter.
pub(crate) fn display_changed() {
    REVISION.fetch_add(1, Relaxed);
}

pub(crate) fn exact_refresh(hwnd: usize) -> Option<Refresh> {
    static READ: Mutex<Option<((usize, u64), Option<Refresh>)>> = Mutex::new(None);
    let output = (hwnd, REVISION.load(Relaxed));
    let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
    match *read {
        Some((seen, refresh)) if seen == output => refresh,
        _ => {
            let refresh = monitor_device(hwnd).and_then(|device| display_config_refresh(&device));
            *read = Some((output, refresh));
            refresh
        }
    }
}

fn monitor_device(hwnd: usize) -> Option<[u16; 32]> {
    use windows::Win32::Foundation::HWND;
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MONITORINFOEXW, MonitorFromWindow,
    };
    let mut info = MONITORINFOEXW::default();
    info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
    // SAFETY: MONITORINFOEXW starts with MONITORINFO and cbSize covers the full buffer.
    let known = unsafe {
        GetMonitorInfoW(
            MonitorFromWindow(HWND(hwnd as *mut _), MONITOR_DEFAULTTONEAREST),
            std::ptr::from_mut(&mut info).cast::<MONITORINFO>(),
        )
    };
    known.as_bool().then_some(info.szDevice)
}

fn same_device(a: &[u16; 32], b: &[u16; 32]) -> bool {
    let end = |n: &[u16; 32]| n.iter().position(|&c| c == 0).unwrap_or(n.len());
    let (a, b) = (&a[..end(a)], &b[..end(b)]);
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            char::from_u32(u32::from(*x)).map(|c| c.to_ascii_lowercase())
                == char::from_u32(u32::from(*y)).map(|c| c.to_ascii_lowercase())
        })
}

fn display_config_refresh(device: &[u16; 32]) -> Option<Refresh> {
    use windows::Win32::Devices::Display::{
        DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, DISPLAYCONFIG_DEVICE_INFO_HEADER,
        DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO, DISPLAYCONFIG_SOURCE_DEVICE_NAME,
        DisplayConfigGetDeviceInfo, GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS,
        QueryDisplayConfig,
    };
    use windows::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
    // SAFETY: both arrays are sized by Windows for the same flags and retried
    // up to 3 times if display topology grows between sizing and query.
    unsafe {
        let mut paths = Vec::new();
        for _ in 0..3 {
            let (mut paths_len, mut modes_len) = (0u32, 0u32);
            if GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut paths_len, &mut modes_len)
                .is_err()
            {
                return None;
            }
            paths.resize(paths_len as usize, DISPLAYCONFIG_PATH_INFO::default());
            let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); modes_len as usize];
            let status = QueryDisplayConfig(
                QDC_ONLY_ACTIVE_PATHS,
                &mut paths_len,
                paths.as_mut_ptr(),
                &mut modes_len,
                modes.as_mut_ptr(),
                None,
            );
            if status == ERROR_INSUFFICIENT_BUFFER {
                continue;
            }
            if status.is_err() {
                return None;
            }
            paths.truncate(paths_len as usize);
            return paths.iter().find_map(|path| {
                let mut name = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
                    header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                        r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                        size: size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
                        adapterId: path.sourceInfo.adapterId,
                        id: path.sourceInfo.id,
                    },
                    ..Default::default()
                };
                if DisplayConfigGetDeviceInfo((&raw mut name).cast()) != 0
                    || !same_device(&name.viewGdiDeviceName, device)
                {
                    return None;
                }
                let rate = path.targetInfo.refreshRate;
                rational(rate.Numerator, rate.Denominator)
            });
        }
        None
    }
}

fn rational(num: u32, den: u32) -> Option<Refresh> {
    (num != 0 && den != 0 && num / den > 1).then_some(Refresh { num, den })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_names_match_without_case_and_rates_need_a_real_ratio() {
        let mut a = [0u16; 32];
        let mut b = [0u16; 32];
        for (i, c) in r"\\.\DISPLAY1".encode_utf16().enumerate() {
            a[i] = c;
        }
        for (i, c) in r"\\.\display1".encode_utf16().enumerate() {
            b[i] = c;
        }
        assert!(same_device(&a, &b));
        b[11] = u16::from(b'2');
        assert!(!same_device(&a, &b));
        assert_eq!(
            rational(60_000, 1001),
            Some(Refresh {
                num: 60_000,
                den: 1001
            })
        );
        assert_eq!(rational(0, 1), None);
        assert_eq!(rational(60, 0), None);
        assert_eq!(rational(1, 1), None);
    }
}
