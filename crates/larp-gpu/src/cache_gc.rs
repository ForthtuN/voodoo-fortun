//! Best-effort maintenance after a clean startup checkpoint. No directory
//! walk, payload read or delete runs on the writer or progress thread.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::AsRawHandle;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{LazyLock, Once};
use std::time::{Duration, SystemTime};

use windows_sys::Win32::Foundation::GENERIC_READ;
use windows_sys::Win32::Storage::FileSystem::{
    DELETE, FILE_ATTRIBUTE_REPARSE_POINT, FILE_DISPOSITION_INFO, FILE_FLAG_OPEN_REPARSE_POINT,
    FILE_SHARE_READ, FileDispositionInfo, SetFileInformationByHandle,
};

type Key = [u8; 16];
// Use the actual manifest decoder, including digest, identity and ordering checks.
type Decode = fn(&[u8], &[u8; 32]) -> Option<HashMap<Key, Key>>;

fn grace(enabled: Option<&str>, days: Option<&str>) -> Option<Duration> {
    if enabled.is_some_and(|v| {
        ["0", "off", "false", "no"]
            .iter()
            .any(|w| v.trim().eq_ignore_ascii_case(w))
    }) {
        return None;
    }
    let days = days.and_then(|s| s.trim().parse::<u64>().ok()).unwrap_or(7);
    Some(Duration::from_secs(days.checked_mul(86400)?))
}

static GRACE: LazyLock<Option<Duration>> = LazyLock::new(|| {
    grace(
        std::env::var("LARP_CACHE_GC").ok().as_deref(),
        std::env::var("LARP_CACHE_GC_GRACE_DAYS").ok().as_deref(),
    )
});
static DRAINED: AtomicBool = AtomicBool::new(false);
static START: Once = Once::new();
type Publish = fn(&Path, &[u8]) -> std::io::Result<()>;
type GcResult<T> = Result<T, &'static str>;

pub(crate) fn startup_drained() -> bool {
    DRAINED.store(true, Ordering::Release);
    GRACE.is_some()
}

pub(crate) fn ready() -> bool {
    DRAINED.load(Ordering::Acquire) && GRACE.is_some() && !START.is_completed()
}

pub(crate) fn schedule(
    current: &Path,
    decode: Decode,
    publish: Publish,
    idle: fn() -> bool,
    removed: fn(&Key),
) {
    let Some(grace) = *GRACE else { return };
    START.call_once(|| {
        let path = current.to_owned();
        let worker = std::thread::Builder::new().name("cache gc".into()).spawn(move || {
            use windows::Win32::System::Threading::{
                GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_IDLE,
                THREAD_MODE_BACKGROUND_BEGIN, THREAD_MODE_BACKGROUND_END,
            };
            // SAFETY: only this maintenance thread changes its CPU and I/O priority.
            let thread = unsafe { GetCurrentThread() };
            if unsafe { SetThreadPriority(thread, THREAD_PRIORITY_IDLE) }.is_err()
                || unsafe { SetThreadPriority(thread, THREAD_MODE_BACKGROUND_BEGIN) }.is_err()
            {
                tracing::info!("cache gc: skipped, background priority unavailable");
                return;
            }
            let mut stats = Stats::default();
            // A save can jump ahead of queued blob writes. Let them drain.
            let result = if (0..60).any(|_| {
                std::thread::sleep(Duration::from_millis(500));
                idle()
            }) {
                collect(&path, grace, decode, publish, idle, removed, &mut stats)
            } else {
                Err("pipeline queue or cache writes did not settle")
            };
            // SAFETY: balance BACKGROUND_BEGIN on this same thread.
            unsafe { let _ = SetThreadPriority(thread, THREAD_MODE_BACKGROUND_END); }
            if let Err(reason) = result {
                tracing::info!("cache gc: stopped, {reason} ({} blobs and {} shaders reclaimed)", stats.blobs, stats.shaders);
            } else {
                tracing::info!(
                    "cache gc: reclaimed {} MB across {} stale pipeline blobs and {} stale shaders",
                    stats.bytes / 1_000_000, stats.blobs, stats.shaders
                );
            }
        });
        if let Err(error) = worker {
            tracing::info!(%error, "cache gc: could not start worker");
        }
    });
}

fn ordinary(meta: &fs::Metadata) -> bool {
    meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0
}

// Refuse a partial union. Even one unreadable or invalid retained profile
// may be the sole owner of a blob. An empty current manifest isn't proof
// that the title's graphics pipelines were successfully described.
fn live_set(current: &Path, decode: Decode, idle: fn() -> bool) -> GcResult<HashSet<Key>> {
    let mut live = HashSet::new();
    let mut found = false;
    let root = current.parent().ok_or("missing blob directory")?;
    for file in fs::read_dir(root).map_err(|_| "unreadable manifest directory")? {
        let file = file.map_err(|_| "unreadable directory entry")?;
        let name = file.file_name();
        let Some(hex) = name
            .to_str()
            .ok_or("unrecognized filename")?
            .strip_prefix("warm-manifest-v2-")
            .and_then(|n| n.strip_suffix(".bin"))
        else {
            continue;
        };
        let identity = blake3::Hash::from_hex(hex).map_err(|_| "invalid manifest identity")?;
        let meta = file
            .metadata()
            .map_err(|_| "unreadable manifest metadata")?;
        if !idle() {
            return Err("pipeline work resumed");
        }
        if !meta.is_file() || !ordinary(&meta) || meta.len() > 64 << 20 {
            return Err("unexpected manifest type or size");
        }
        let bytes = fs::read(file.path()).map_err(|_| "unreadable retained manifest")?;
        let entries = decode(&bytes, identity.as_bytes()).ok_or("invalid retained manifest")?;
        if file.path() == current {
            if entries.is_empty() {
                return Err("empty current manifest");
            }
            found = true;
        }
        live.extend(entries.into_values());
    }
    if !found {
        return Err("missing current manifest");
    }
    Ok(live)
}

// Negative evidence alone cannot distinguish an orphan from another build's
// compute PSO. Only names previously decoded from a verified graphics/mesh
// manifest qualify. The blob hash includes the pipeline kind. Unknown names
// (including pre-upgrade orphans) stay untouched, even on the first run.
// This index is expendable. Losing it only postpones collection.
const HISTORY_TAG: &[u8; 8] = b"VICGFX01";
const MAX_HISTORY: usize = 2_000_000;

fn graphics_history(path: &Path) -> GcResult<HashSet<Key>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(HashSet::new()),
        Err(_) => return Err("unreadable graphics history"),
    };
    if !ordinary(&meta) || !meta.is_file() || meta.len() > (MAX_HISTORY * 16 + 40) as u64 {
        return Err("unexpected graphics history type or size");
    }
    let bytes = fs::read(path).map_err(|_| "unreadable graphics history")?;
    let (body, digest) = bytes
        .split_last_chunk::<32>()
        .ok_or("truncated graphics history")?;
    let (keys, tail) = body
        .strip_prefix(HISTORY_TAG)
        .ok_or("unknown graphics history format")?
        .as_chunks::<16>();
    if !tail.is_empty() || blake3::hash(body).as_bytes() != digest {
        return Err("damaged graphics history");
    }
    Ok(keys.iter().copied().collect())
}

fn save_history(path: &Path, known: &HashSet<Key>, publish: Publish) -> GcResult<()> {
    if known.len() > MAX_HISTORY {
        return Err("graphics history too large");
    }
    let mut bytes = Vec::with_capacity(40 + 16 * known.len());
    bytes.extend_from_slice(HISTORY_TAG);
    for key in known {
        bytes.extend_from_slice(key);
    }
    bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
    publish(path, &bytes).map_err(|_| "unable to publish graphics history")
}

#[derive(Default)]
struct Stats {
    bytes: u64,
    blobs: usize,
    shaders: usize,
}

fn hex(s: &str, digits: usize) -> bool {
    s.len() == digits && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn blob_key(prefix: &str, name: &str) -> Option<Key> {
    // path_of writes ab/<30 hex>, without an extension. Also recognize
    // the .bin spelling only with the same sharding and payload header.
    let suffix = name.strip_suffix(".bin").unwrap_or(name);
    if !hex(suffix, 30) {
        return None;
    }
    let mut key = [0; 16];
    key[0] = u8::from_str_radix(prefix, 16).ok()?;
    for (i, byte) in key[1..].iter_mut().enumerate() {
        *byte = u8::from_str_radix(&suffix[i * 2..i * 2 + 2], 16).ok()?;
    }
    Some(key)
}

fn old_shader(file: &mut File) -> bool {
    // Cache::path_for uses ab/<62 hex>. The warm index is NOT a set of
    // translation keys. Even an ancient VSH5 may serve another profile.
    // The VSH5 decoder rejects these earlier formats unconditionally.
    let mut magic = [0; 4];
    file.read_exact(&mut magic).is_ok() && matches!(&magic, b"VSH1" | b"VSH2" | b"VSH3" | b"VSH4")
}

fn delete_stale(
    path: &Path,
    cutoff: SystemTime,
    shader: bool,
    safe: impl Fn() -> bool,
) -> Option<u64> {
    // Delete by the same handle we validate. No following file links,
    // racing a replacement by pathname or deleting a newly written VSH5.
    let mut file = File::options()
        .access_mode(GENERIC_READ | DELETE)
        .share_mode(FILE_SHARE_READ)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    if !ordinary(&meta) || !meta.is_file() || meta.modified().ok()? >= cutoff {
        return None;
    }
    if shader {
        if !old_shader(&mut file) {
            return None;
        }
    } else {
        let mut header = [0; 16];
        file.read_exact(&mut header).ok()?;
        if &header[..8] != b"VICBLOB1"
            || meta.len() <= 32
            || u64::from_le_bytes(header[8..].try_into().ok()?) != meta.len() - 32
        {
            return None;
        }
    }
    if !safe() {
        return None;
    }
    let disposition = FILE_DISPOSITION_INFO { DeleteFile: true };
    // SAFETY: live file with DELETE access and a correctly sized input
    // for FileDispositionInfo. No shared writer can replace its contents.
    let ok = unsafe {
        SetFileInformationByHandle(
            file.as_raw_handle(),
            FileDispositionInfo,
            std::ptr::from_ref(&disposition).cast(),
            std::mem::size_of_val(&disposition) as u32,
        )
    };
    (ok != 0).then_some(meta.len())
}

fn collect(
    current: &Path,
    grace: Duration,
    decode: Decode,
    publish: Publish,
    idle: fn() -> bool,
    removed: fn(&Key),
    stats: &mut Stats,
) -> GcResult<()> {
    let root = current.parent().ok_or("missing blob directory")?;
    let cutoff = SystemTime::now()
        .checked_sub(grace)
        .ok_or("grace period out of range")?;
    let stamp = || {
        fs::symlink_metadata(root)
            .ok()
            .filter(ordinary)?
            .modified()
            .ok()
    };
    let before = stamp().ok_or("unreadable or linked blob directory")?;
    let live = live_set(current, decode, idle)?;
    let history = root.join("gc-graphics-v1.bin");
    let known = graphics_history(&history)?;
    // A sibling rename publishes a manifest. Refuse a stale snapshot.
    let check = || {
        if !idle() {
            Err("pipeline work resumed")
        } else if stamp() != Some(before) {
            Err("manifest directory changed")
        } else {
            Ok(())
        }
    };
    check()?;
    let mut next = live.clone();
    if !known.is_subset(&live) {
        scan(
            root,
            cutoff,
            &check,
            |prefix, name| {
                let key = blob_key(prefix, name)?;
                (known.contains(&key) && !live.contains(&key)).then_some(key)
            },
            |key, reclaimed| {
                if let Some(bytes) = reclaimed {
                    removed(&key);
                    stats.bytes += bytes;
                    stats.blobs += 1;
                } else {
                    // Keep the proof for young or locked blobs until a later run.
                    next.insert(key);
                }
            },
            false,
        )?;
    }
    check()?;
    if next != known {
        save_history(&history, &next, publish)?;
    }
    // Shader eligibility is independent of graphics history and manifests.
    if let Some(parent) = root.parent().filter(|p| p.ends_with("pipelines")) {
        let shaders = parent.with_file_name("shaders");
        if fs::symlink_metadata(&shaders).is_ok_and(|m| ordinary(&m) && m.is_dir()) {
            scan(
                &shaders,
                cutoff,
                &|| idle().then_some(()).ok_or("pipeline work resumed"),
                |_, name| hex(name, 62).then_some(()),
                |_, reclaimed| {
                    if let Some(bytes) = reclaimed {
                        stats.bytes += bytes;
                        stats.shaders += 1;
                    }
                },
                true,
            )?;
        }
    }
    Ok(())
}

fn scan<T>(
    dir: &Path,
    cutoff: SystemTime,
    check: &impl Fn() -> GcResult<()>,
    candidate: impl Fn(&str, &str) -> Option<T>,
    mut finish: impl FnMut(T, Option<u64>),
    shader: bool,
) -> GcResult<()> {
    let mut scanned = 0;
    let mut probes = 0;
    for bucket in fs::read_dir(dir).map_err(|_| "unreadable cache directory")? {
        let bucket = bucket.map_err(|_| "unreadable bucket entry")?;
        let prefix = bucket.file_name();
        let Some(prefix) = prefix.to_str().filter(|s| hex(s, 2)) else {
            continue;
        };
        check()?;
        if !bucket.metadata().is_ok_and(|m| m.is_dir() && ordinary(&m)) {
            continue;
        }
        for file in fs::read_dir(bucket.path()).map_err(|_| "unreadable cache bucket")? {
            let file = file.map_err(|_| "unreadable cache entry")?;
            scanned += 1;
            if scanned % 128 == 0 || probes == 8 {
                std::thread::sleep(Duration::from_millis(20));
                probes = 0;
                check()?;
            }
            let Some(key) = file.file_name().to_str().and_then(|n| candidate(prefix, n)) else {
                continue;
            };
            let mut reclaimed = None;
            if file.metadata().is_ok_and(|m| {
                ordinary(&m) && m.is_file() && m.modified().is_ok_and(|t| t < cutoff)
            }) {
                check()?;
                probes += 1;
                reclaimed = delete_stale(&file.path(), cutoff, shader, || check().is_ok());
            }
            finish(key, reclaimed);
        }
    }
    check()
}

#[cfg(test)]
pub(crate) fn test_collect(
    current: &Path,
    decode: Decode,
    publish: Publish,
    idle: fn() -> bool,
) -> GcResult<(usize, usize)> {
    let mut stats = Stats::default();
    collect(
        current,
        grace(None, None).unwrap(),
        decode,
        publish,
        idle,
        |_| {},
        &mut stats,
    )?;
    Ok((stats.blobs, stats.shaders))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_out_and_grace_days() {
        for disabled in ["0", " OFF ", "false", "No"] {
            assert_eq!(grace(Some(disabled), Some("0")), None);
        }
        assert_eq!(grace(None, Some("0")), Some(Duration::ZERO));
        assert_eq!(grace(None, None), Some(Duration::from_secs(7 * 86400)));
        assert_eq!(grace(None, Some("bad")), grace(None, None));
        assert_eq!(
            grace(Some("1"), Some(" 30 ")),
            Some(Duration::from_secs(30 * 86400))
        );
        assert_eq!(grace(None, Some("18446744073709551615")), None);
    }

    #[test]
    fn only_sharded_blob_names_match() {
        assert_eq!(blob_key("ff", &"ff".repeat(15)), Some([255; 16]));
        for name in [
            "warm-manifest-v2-test.bin",
            "abc.tmp",
            "index.bin",
            "unrelated",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.1.tmp",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.bin.bin",
        ] {
            assert!(blob_key("ff", name).is_none());
        }
    }
}
