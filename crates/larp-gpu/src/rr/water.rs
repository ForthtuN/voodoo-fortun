//! The water's surface for Ray Reconstruction's guides. The title draws water after its G-buffer,
//! so without this a pixel of water has the ground below in the guides, or nothing, and keeps the
//! noise of its reflections (idea from larp-more-better's water guide).
//!
//! The title's textures are read right after the dispatch that reads them itself, its water ray
//! prepass: later in the frame their memory may be another texture's and their layout one no shader
//! can read. What it read is kept in two textures of ours, for one conversion:
//! - Each prepass takes a turn, which the card writes beside the water. A conversion takes the
//!   newest turn, once, and its shader leaves water of any other. So lists run in another order
//!   than they were recorded in, or a frame that had no conversion, show no water, not old water.
//! - Only the size of the view that Ray Reconstruction last had is kept, and none of a frame where
//!   two views of that size have water.
//! - The title prepares water at most once a frame, and only with water in view.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::convert;
use crate::host::HostList;

pub(super) const SURFACE: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;
pub(super) const DEPTH: DXGI_FORMAT = DXGI_FORMAT_R32_FLOAT;

/// The view the last conversion was for, and which prepass left it water. Frames are those of
/// [`crate::queue::presented`].
struct Turns {
    view: Option<([u32; 2], u64)>,
    turn: u32,
    /// The turn and its frame.
    left: Option<(u32, u64)>,
    /// The frame in which a second prepass came before the first was taken.
    twice: Option<u64>,
}

impl Turns {
    const fn new() -> Turns {
        Turns { view: None, turn: 0, left: None, twice: None }
    }

    /// Whether water of `size` in frame `now` is for a view Ray Reconstruction has.
    fn wanted(&self, size: [u32; 2], now: u64) -> bool {
        self.view.is_some_and(|(view, frame)| view == size && now.saturating_sub(frame) <= super::fresh_frames())
    }

    /// The turn a prepass in frame `now` keeps its water in; `None` where another did already.
    fn next(&mut self, now: u64) -> Option<u32> {
        if self.left.as_ref().is_some_and(|(_, frame)| *frame == now) {
            self.left = None;
            self.twice = Some(now);
        }
        (self.twice != Some(now)).then(|| {
            self.turn = (self.turn + 1) % convert::TURNS;
            self.turn
        })
    }

    /// An upscaling of a view of `size` in frame `now`: the turn it is to show, and its frame.
    /// Whether or not it shows it, no later one does.
    fn take(&mut self, size: [u32; 2], now: u64) -> Option<(u32, u64)> {
        let same = self.view.replace((size, now)).is_some_and(|(view, _)| view == size);
        self.left.take().filter(|_| same)
    }
}

/// Ours, both the size of the view and at rest readable by shaders.
struct Kept {
    size: [u32; 2],
    /// Normals packed as the G-buffer's. In alpha the roughness, 6 bits, below the turn.
    surface: ID3D12Resource,
    depth: ID3D12Resource,
}

struct Water {
    turns: Turns,
    kept: Option<Kept>,
}
impl Water {
    /// Without a view no prepass of a frame still on its way makes the textures again.
    fn release(&mut self) -> Option<Kept> {
        (self.turns.view, self.turns.left) = (None, None);
        self.kept.take()
    }
}
// SAFETY: D3D12 resources are free-threaded; reached under `WATER`'s lock.
unsafe impl Send for Water {}
static WATER: Mutex<Water> = Mutex::new(Water { turns: Turns::new(), kept: None });

fn water() -> std::sync::MutexGuard<'static, Water> {
    WATER.lock().unwrap_or_else(|e| e.into_inner())
}

/// Lets the textures go. Water is kept again once Ray Reconstruction has another view.
pub(super) fn release() {
    let kept = water().release();
    drop(kept);
}

/// Forgets water left in a frame that is `stale`; the textures stay.
pub(super) fn forget(stale: impl Fn(u64) -> bool) {
    water().turns.left.take_if(|(_, frame)| stale(*frame));
}

/// The title's textures, as its prepass has them bound: whole, and not views of others' memory.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Bound {
    pub surface: usize,
    pub depth: usize,
}

/// Whether `desc` is one a pass of ours can read by pixel.
fn plain(desc: &D3D12_RESOURCE_DESC) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.SampleDesc.Count == 1
        && !desc.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
}

/// The format to read a depth texture's depth with.
pub(super) fn depth_view(desc: &D3D12_RESOURCE_DESC) -> Option<DXGI_FORMAT> {
    let view = match desc.Format {
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => DXGI_FORMAT_R16_UNORM,
        _ => return None,
    };
    plain(desc).then_some(view)
}

/// The size of the prepass' surface and depth, and the formats to read them with.
fn readable(surface: &D3D12_RESOURCE_DESC, depth: &D3D12_RESOURCE_DESC) -> Option<([u32; 2], [DXGI_FORMAT; 2])> {
    let known = plain(surface) && matches!(surface.Format, DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM);
    let same = (surface.Width, surface.Height) == (depth.Width, depth.Height);
    let size = [u32::try_from(surface.Width).ok()?, surface.Height];
    (known && same).then_some((size, [SURFACE, depth_view(depth)?]))
}

/// Right after the title's water ray prepass was recorded into `list` with `bound`: records the
/// copy of what it read. Whether it did, and so left the list in a state of its own.
pub(crate) fn keep(list: &HostList, bound: Bound) -> bool {
    match record(list, bound) {
        Ok(recorded) => recorded,
        Err(why) => {
            static SAID: AtomicBool = AtomicBool::new(false);
            if !SAID.swap(true, Relaxed) {
                tracing::info!("Ray Reconstruction: a view's water is left out of the guides: {why} (said once)");
            }
            false
        }
    }
}

fn record(list: &HostList, bound: Bound) -> Result<bool, String> {
    // The conversion runs on the graphics queue. A write from another could meet its read.
    if list.compute {
        return Err("its rays are prepared on the compute queue".to_owned());
    }
    let Some(host) = crate::host::host() else {
        return Err("host device unavailable".to_owned());
    };
    let copy = |resource: usize| {
        let held = crate::resource::held_texture(resource).ok_or("one of its textures is released")?;
        if crate::resource::alias_of(held.get()).is_some() {
            return Err("one of its textures is another's memory");
        }
        crate::resource::host_copy_made(held.get()).ok_or("one of its textures has no host copy")
    };
    let (surface, depth) = (copy(bound.surface)?, copy(bound.depth)?);
    // SAFETY: live D3D12 resources, both of them.
    let (surface_desc, depth_desc) = unsafe { (surface.texture.GetDesc(), depth.texture.GetDesc()) };
    let (size, views) = readable(&surface_desc, &depth_desc).ok_or_else(|| {
        format!(
            "its surface is {}x{} format {}, its depth {}x{} format {}",
            surface_desc.Width, surface_desc.Height, surface_desc.Format.0, depth_desc.Width, depth_desc.Height, depth_desc.Format.0
        )
    })?;
    let now = crate::queue::presented() + 1;
    // Held to the end: a turn is recorded whole before the next.
    let mut water = water();
    if !water.turns.wanted(size, now) {
        return Ok(false);
    }
    let made = convert::made_for_map(&host.device)?;
    let Some(turn) = water.turns.next(now) else {
        return Err("two views of its size have water in one frame".to_owned());
    };
    if water.kept.as_ref().is_none_or(|kept| kept.size != size) {
        water.kept = None;
        let make = |format| convert::create_texture(&host.device, size, format).map_err(|e| format!("no texture to keep it in: {e}"));
        water.kept = Some(Kept { size, surface: make(SURFACE)?, depth: make(DEPTH)? });
        tracing::info!(?size, "Ray Reconstruction: the water's surface joins the guides");
    }
    let Some(kept) = &water.kept else {
        return Err("no texture to keep it in".to_owned());
    };
    let from = [(&surface.texture, views[0]), (&depth.texture, views[1])];
    convert::record_keep(list, &host.device, made, size, turn, from, [&kept.surface, &kept.depth])?;
    water.turns.left = Some((turn, now));
    Ok(true)
}

/// The newest water of a view of `size`, for the one upscaling that asks.
pub(super) struct Taken {
    pub surface: ID3D12Resource,
    pub depth: ID3D12Resource,
    pub turn: u32,
    pub frame: u64,
}

/// To be asked by every upscaling Ray Reconstruction is wanted for, before it can fail: water one
/// leaves is not the next one's.
pub(super) fn take(size: [u32; 2]) -> Option<Taken> {
    let mut water = water();
    let (turn, frame) = water.turns.take(size, crate::queue::presented() + 1)?;
    let kept = water.kept.as_ref().filter(|kept| kept.size == size)?;
    Some(Taken { surface: kept.surface.clone(), depth: kept.depth.clone(), turn, frame })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc(format: i32, size: [u32; 2]) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(size[0]),
            Height: size[1],
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT(format),
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        }
    }

    const VIEW: [u32; 2] = [1712, 960];

    /// A prepass in frame `now` whose water is recorded.
    fn prepass(turns: &mut Turns, now: u64) -> Option<u32> {
        let turn = turns.wanted(VIEW, now).then(|| turns.next(now)).flatten()?;
        turns.left = Some((turn, now));
        Some(turn)
    }

    #[test]
    fn each_conversion_takes_the_water_of_its_own_frame_once() {
        let mut turns = Turns::new();
        // Nothing is kept before Ray Reconstruction had a view, nor of another size.
        assert_eq!(prepass(&mut turns, 1), None);
        assert_eq!(turns.take(VIEW, 1), None);
        assert!(turns.wanted(VIEW, 2) && !turns.wanted([856, 480], 2) && !turns.wanted(VIEW, 60));
        let mut last = 0;
        for now in 2..12 {
            let turn = prepass(&mut turns, now).unwrap();
            assert_ne!(turn, last);
            last = turn;
            // The title may have presented in between.
            assert_eq!(turns.take(VIEW, now + now % 2), Some((turn, now)));
            assert_eq!(turns.take(VIEW, now + 1), None, "taken once, and none of a frame without water");
        }
    }

    #[test]
    fn water_of_a_skipped_frame_or_of_two_views_is_dropped() {
        let mut turns = Turns::new();
        turns.take(VIEW, 1);
        prepass(&mut turns, 2).unwrap();
        // Its upscaling took it and failed: the next, of a frame without water, has none.
        assert!(turns.take(VIEW, 2).is_some());
        assert_eq!(turns.take(VIEW, 3), None);
        // A newer one replaces it.
        prepass(&mut turns, 4).unwrap();
        let newer = prepass(&mut turns, 5).unwrap();
        assert_eq!(turns.take(VIEW, 5), Some((newer, 5)));
        // Which of two is the view's? Neither is shown, nor a third.
        prepass(&mut turns, 6).unwrap();
        assert_eq!((prepass(&mut turns, 6), prepass(&mut turns, 6)), (None, None));
        assert_eq!(turns.take(VIEW, 6), None);
        // Another size of view takes none of this one's.
        prepass(&mut turns, 7).unwrap();
        assert_eq!(turns.take([856, 480], 7), None);
        assert_eq!(prepass(&mut turns, 8), None);
        turns.take(VIEW, 8);
        assert!(prepass(&mut turns, 9).is_some());
    }

    #[test]
    fn no_water_is_kept_after_a_release_until_the_next_view() {
        let mut water = Water { turns: Turns::new(), kept: None };
        water.turns.take(VIEW, 1);
        prepass(&mut water.turns, 2).unwrap();
        water.release();
        assert_eq!(prepass(&mut water.turns, 2), None);
        assert_eq!(prepass(&mut water.turns, 3), None);
        assert_eq!(water.turns.take(VIEW, 4), None);
        assert!(prepass(&mut water.turns, 5).is_some());
    }

    #[test]
    fn water_is_read_only_in_shapes_the_pass_knows() {
        let size = [1712, 960];
        // As the title makes them.
        assert_eq!(readable(&desc(28, size), &desc(39, size)), Some((size, [SURFACE, DXGI_FORMAT_R32_FLOAT])));
        assert_eq!(readable(&desc(27, size), &desc(19, size)), Some((size, [SURFACE, DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS])));
        // Another size of either, or a surface that is no packed colour.
        assert_eq!(readable(&desc(28, size), &desc(39, [856, 480])), None);
        assert_eq!(readable(&desc(10, size), &desc(39, size)), None);
        for bad in [
            D3D12_RESOURCE_DESC { DepthOrArraySize: 2, ..desc(39, size) },
            D3D12_RESOURCE_DESC { SampleDesc: DXGI_SAMPLE_DESC { Count: 4, Quality: 0 }, ..desc(39, size) },
            D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE, ..desc(39, size) },
        ] {
            assert_eq!(readable(&desc(28, size), &bad), None);
        }
    }

    #[test]
    fn depth_formats_no_shader_reads_are_refused() {
        // D32, D16 and D32S8 themselves, and R16_FLOAT, whose bits are no R16_UNORM.
        for format in [40, 55, 20, 54, 28] {
            assert_eq!(depth_view(&desc(format, [64, 64])), None, "format {format}");
        }
        assert_eq!(depth_view(&desc(53, [64, 64])), Some(DXGI_FORMAT_R16_UNORM));
    }
}
