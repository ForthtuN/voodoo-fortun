//! Restore missing free-roam rain on build 1.0.2.1.
//!
//! Adapted from @kGierek's rebase (#2326, originally #1652) of Enlil's
//! rain fix (GPL-3.0-or-later), based on KetcappDev's Larp Universal Rain Fix
//! (MIT, <https://github.com/KetcappDev/Larp-Universal-Rain-Fix>).
//!
//! Only the two records being blended can affect this update. Re-read both
//! after every dynamic update, including the first one after a save load.
//! This avoids keeping a table of stale pointers or hooking save loading.
//! F10 publishes a choice. Only the weather thread touches title memory.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_game::hooks::{Weather, WeatherGlobals};

/// Executable BLAKE3 for the verified 1.0.2.1 layout.
const IMAGE: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const WEATHER_TYPE_COUNT: usize = 0x0AB4_5E80;
const WEATHER_TYPES_PTR: usize = 0x0AB4_5EB8;
const PREV_TYPE_IDX: usize = 0x0AB4_6190;
const NEXT_TYPE_IDX: usize = 0x0AB4_6194;
const INTERP: usize = 0x0AB4_6198;
/// Negative values let the game sample the weather at the camera.
const RAIN_FX_OVERRIDE: usize = 0x09E6_FFD0;

/// A weather type's record.
const TYPE_STRIDE: usize = 0x38;
/// The type's `ModAtmosphere` timecycle modifier hash (0 when it has none).
const TYPE_ATMOSPHERE: usize = 0x04;
const TYPE_PRESET: usize = 0x28;
const TYPE_KIND: usize = 0x30;
const PRESET_RAIN: usize = 0x18;
/// The cycle's types start here; below are the base types (by their own name).
const FIRST_CYCLE_TYPE: usize = 17;
const MAX_TYPES: u32 = 512;

const RAINY_BASE_TYPES: [usize; 5] = [7, 8, 10, 11, 12];

/// The base type that rains for a wet kind (its name hash), if it is one.
fn rainy_base(kind: u32) -> Option<usize> {
    Some(match kind {
        0x54A6_9840 => 8,  // rain -> rain
        0x7D71_0BF6 => 10, // heavyrain -> thunderstorm
        0xE726_79D5 => 12, // shower -> shower
        0x031E_5073 => 12, // showers -> shower
        0xE7CB_5783 => 10, // heavyshower -> thunderstorm
        0x995C_7F44 => 7,  // drizzle -> drizzle
        0x7C1C_4A13 => 10, // thunderstorm -> thunderstorm
        0x6515_D1FA => 11, // tropicalstorm -> hurricane
        0x320D_0951 => 11, // hurricane -> hurricane
        0xB677_829F => 8,  // thunder -> rain (the game's own thunder is dry)
        0x606D_FA69 => 10, // thunderlightning -> thunderstorm
        _ => return None,
    })
}

/// A `ModPrecipitation` modifier's family (`w_mod_precip_<strength>_<family>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Precip {
    None,
    Drizzle,
    Rain,
    HeavyRain,
}

/// `ModPrecipitation` tags by name hash (`joaat("w_mod_precip_<n>_<family>")`):
/// family and the rain strength the tag names.
const PRECIPITATION_TAGS: [(u32, Precip, f32); 16] = [
    (0x03AB_85B6, Precip::None, 0.0), // w_mod_precip_0
    (0xCCF4_59BC, Precip::Drizzle, 0.2),
    (0x342D_C4B6, Precip::Drizzle, 0.4),
    (0x2C20_7B4E, Precip::Drizzle, 0.6),
    (0xCE5F_F86F, Precip::Drizzle, 0.8),
    (0x2ADD_2736, Precip::Drizzle, 1.0),
    (0x2F81_3006, Precip::Rain, 0.2),
    (0xDAB7_C79C, Precip::Rain, 0.4),
    (0x7534_96AE, Precip::Rain, 0.6),
    (0x341E_67D4, Precip::Rain, 0.8),
    (0x2045_4440, Precip::Rain, 1.0),
    (0xF959_E7D1, Precip::HeavyRain, 0.2),
    (0xE45B_8E26, Precip::HeavyRain, 0.4),
    (0xF10E_1333, Precip::HeavyRain, 0.6),
    (0x2574_1297, Precip::HeavyRain, 0.8),
    (0x60CE_51BB, Precip::HeavyRain, 1.0),
];

/// The family and rain strength a `ModPrecipitation` tag names, if it is one.
fn precipitation(tag: u32) -> Option<(Precip, f32)> {
    PRECIPITATION_TAGS
        .iter()
        .find(|&&(hash, ..)| hash == tag)
        .map(|&(_, family, strength)| (family, strength))
}

/// The rainy base type for a wet kind, using the type's `ModPrecipitation` tag
/// for showers so the visible rain matches the rain-audio modifier: rain at
/// 60% or more -> RAIN, 40% rain -> DRIZZLE, heavy rain below 60% -> RAIN and
/// from 60% -> THUNDERSTORM (lightning only where the tag asks for real force).
fn rainy_base_for(kind: u32, tag: Option<u32>) -> Option<usize> {
    let base = rainy_base(kind)?;
    if base != 12 {
        return Some(base);
    }
    Some(match tag.and_then(precipitation) {
        Some((Precip::HeavyRain, s)) if s >= 0.6 => 10,
        Some((Precip::HeavyRain, _)) => 8,
        Some((Precip::Rain, s)) if s >= 0.6 => 8,
        Some((Precip::Rain, s)) if s >= 0.4 => 7,
        _ => base,
    })
}

fn sanitize_interp(interp: f32) -> f32 {
    if interp.is_finite() {
        interp.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn blend_rain(prev: f32, next_idx: i32, next: f32, interp: f32) -> f32 {
    if next_idx < 0 {
        prev
    } else {
        prev * (1.0 - interp) + next * interp
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MappedRegion {
    base: usize,
    end: usize,
    writable: bool,
}

impl MappedRegion {
    const EMPTY: Self = Self {
        base: 0,
        end: 0,
        writable: false,
    };
}

/// Small cache of committed Win32 virtual-memory regions verified via
/// `VirtualQuery`. Avoids calling `VirtualQuery` on every weather tick (which
/// contends on the process-wide Windows VAD lock with GPU page-watch/pager
/// `VirtualProtect`/`VirtualAlloc` calls and stalls the update thread).
/// Invalidated whenever the title's weather table or atmosphere manager root
/// pointer changes or becomes null.
struct MappedCache {
    entries: [MappedRegion; 16],
    len: usize,
    next: usize,
}

impl MappedCache {
    const fn new() -> Self {
        Self {
            entries: [MappedRegion::EMPTY; 16],
            len: 0,
            next: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.next = 0;
    }

    fn record(&mut self, region: MappedRegion) {
        for slot in &mut self.entries[..self.len] {
            if slot.base == region.base && slot.end == region.end {
                slot.writable |= region.writable;
                return;
            }
        }
        if self.len < self.entries.len() {
            self.entries[self.len] = region;
            self.len += 1;
        } else {
            self.entries[self.next] = region;
            self.next = (self.next + 1) % self.entries.len();
        }
    }

    fn check(&mut self, addr: usize, len: usize, write: bool) -> bool {
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        if addr < 0x10000 || len == 0 {
            return false;
        }
        for entry in &self.entries[..self.len] {
            if entry.base <= addr && end <= entry.end && (!write || entry.writable) {
                return true;
            }
        }
        let Some(region) = query_mapped_region(addr, len, write) else {
            return false;
        };
        self.record(region);
        true
    }
}

impl Default for MappedCache {
    fn default() -> Self {
        Self::new()
    }
}

// Count even probes that bypass the cache, without counting parallel tests.
#[cfg(test)]
thread_local! {
    static REGION_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Check dynamic title pointers before forming references. The weather thread
// owns the lifetime of the active table and its records throughout this hook.
fn query_mapped_region(addr: usize, len: usize, write: bool) -> Option<MappedRegion> {
    #[repr(C)]
    struct MemoryBasicInformation {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const core::ffi::c_void,
            buffer: *mut MemoryBasicInformation,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_GUARD: u32 = 0x100;
    const READ: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
    const WRITE: u32 = 0x04 | 0x08 | 0x40 | 0x80;
    let end = addr.checked_add(len)?;
    if addr < 0x10000 || len == 0 {
        return None;
    }
    let mut info = std::mem::MaybeUninit::<MemoryBasicInformation>::uninit();
    let size = size_of::<MemoryBasicInformation>();
    #[cfg(test)]
    REGION_PROBES.set(REGION_PROBES.get() + 1);
    // SAFETY: VirtualQuery only probes the address. The output has the Win64 layout.
    if unsafe { VirtualQuery(addr as *const _, info.as_mut_ptr(), size) } != size {
        return None;
    }
    // SAFETY: the complete structure was returned.
    let info = unsafe { info.assume_init() };
    let limit = info.base_address.checked_add(info.region_size)?;
    let writable = info.protect & WRITE != 0;
    let readable = info.protect & READ != 0;
    (info.state == MEM_COMMIT
        && info.protect & PAGE_GUARD == 0
        && if write { writable } else { readable }
        && info.base_address <= addr
        && end <= limit)
        .then_some(MappedRegion {
            base: info.base_address,
            end: limit,
            writable,
        })
}

fn mapped(addr: usize, len: usize, write: bool) -> bool {
    query_mapped_region(addr, len, write).is_some()
}

/// Read an aligned word from a live, checked title range.
///
/// # Safety
/// `addr` must be 4-byte aligned and readable for the duration of the call.
unsafe fn word(addr: usize) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

/// # Safety
/// `addr` must be pointer-aligned and readable for the duration of the call.
unsafe fn pointer(addr: usize) -> usize {
    unsafe { (addr as *const usize).read_volatile() }
}

/// # Safety
/// `addr` must be readable for the duration of the call.
unsafe fn byte(addr: usize) -> u8 {
    unsafe { (addr as *const u8).read_volatile() }
}

fn preset_rain_with(preset: usize, cache: &mut MappedCache) -> Option<f32> {
    if preset == 0 {
        return Some(0.0);
    }
    if !preset.is_multiple_of(4) || !cache.check(preset, PRESET_RAIN + 4, false) {
        return None;
    }
    // SAFETY: the weather update holds this preset live, checked through the rain field.
    let value = f32::from_bits(unsafe { word(preset + PRESET_RAIN) });
    value.is_finite().then(|| value.max(0.0))
}

#[cfg(test)]
fn preset_rain(preset: usize) -> Option<f32> {
    let mut cache = MappedCache::new();
    preset_rain_with(preset, &mut cache)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Types {
    table: usize,
    count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Patch {
    index: usize,
    kind: u32,
    original: usize,
    replacement: usize,
    /// The type's own `ModAtmosphere` modifier hash before we patched it.
    original_atmosphere: u32,
    /// The rainy base type's `ModAtmosphere` hash (0: no override).
    replacement_atmosphere: u32,
    /// The type's `ModPrecipitation` modifier hash, if it names one.
    precipitation: u32,
}

impl Types {
    fn checked_with(table: usize, count: u32, cache: &mut MappedCache) -> Option<Self> {
        let count = count as usize;
        if count <= FIRST_CYCLE_TYPE || count > MAX_TYPES as usize {
            return None;
        }
        (table.is_multiple_of(align_of::<AtomicUsize>())
            && cache.check(table, count * TYPE_STRIDE, true))
        .then_some(Self { table, count })
    }

    #[cfg(test)]
    fn checked(table: usize, count: u32) -> Option<Self> {
        let mut cache = MappedCache::new();
        Self::checked_with(table, count, &mut cache)
    }

    fn record(&self, index: usize) -> Option<usize> {
        (index < self.count).then(|| self.table + index * TYPE_STRIDE)
    }

    fn kind(&self, index: usize, cache: &mut MappedCache) -> Option<u32> {
        let record = self.record(index)?;
        // SAFETY: checked, aligned record within the current table.
        let named = unsafe { pointer(record + TYPE_KIND) };
        if named == 0 {
            return Some(if index < FIRST_CYCLE_TYPE {
                unsafe { word(record) }
            } else {
                0
            });
        }
        if !named.is_multiple_of(4) || !cache.check(named, 4, false) {
            return None;
        }
        // SAFETY: the kind's name hash is live and readable.
        Some(unsafe { word(named) })
    }

    fn slot(&self, index: usize) -> Option<&AtomicUsize> {
        let record = self.record(index)?;
        // SAFETY: checked for read/write, aligned, and never retained beyond this tick.
        Some(unsafe { AtomicUsize::from_ptr((record + TYPE_PRESET) as *mut usize) })
    }

    fn preset(&self, index: usize) -> Option<usize> {
        Some(self.slot(index)?.load(Ordering::Relaxed))
    }

    fn atmosphere_slot(&self, index: usize) -> Option<&AtomicU32> {
        let record = self.record(index)?;
        // SAFETY: checked, aligned record field within the current table.
        Some(unsafe { AtomicU32::from_ptr((record + TYPE_ATMOSPHERE) as *mut u32) })
    }

    fn atmosphere(&self, index: usize) -> Option<u32> {
        Some(self.atmosphere_slot(index)?.load(Ordering::Relaxed))
    }

    fn precipitation_tag(&self, index: usize) -> Option<u32> {
        let record = self.record(index)?;
        // The eight Mod* axes sit in the type record after its name hash; the
        // first is `ModAtmosphere`, which this hook may rewrite, so skip it.
        (1..8)
            // SAFETY: checked, aligned record fields within the current table.
            .map(|i| unsafe { word(record + TYPE_ATMOSPHERE + i * 4) })
            .find(|&v| precipitation(v).is_some())
    }

    // Compute both changes before writing either. If the weather table is
    // partially constructed, retry on the next tick without a partial patch.
    fn sample(
        &self,
        index: usize,
        old: &[Option<Patch>; 2],
        cache: &mut MappedCache,
    ) -> Option<(f32, Option<Patch>)> {
        let current = self.preset(index)?;
        let kind = self.kind(index, cache)?;
        let rain = preset_rain_with(current, cache)?;
        let tag = self.precipitation_tag(index);
        let Some(base) = rainy_base_for(kind, tag) else {
            return Some((rain, None));
        };
        // The game can restore just the preset mid-blend. Keep the original
        // atmosphere while our rainy one is still in the record.
        let ours = old.iter().flatten().find(|p| {
            p.index == index
                && p.kind == kind
                && (p.replacement == current
                    || (p.original == current
                        && self.atmosphere(index) == Some(p.replacement_atmosphere)))
        });
        let original = ours.map_or(current, |p| p.original);
        let original_rain = if original == current {
            rain
        } else {
            preset_rain_with(original, cache)?
        };
        // When the type's own data rains, keep it (the patch then only syncs
        // the atmosphere); otherwise borrow the rainy base type's data.
        let (replacement, amount) = if original_rain > 0.0 {
            (original, original_rain)
        } else {
            let replacement = self.preset(base)?;
            let amount = if replacement == current {
                rain
            } else {
                preset_rain_with(replacement, cache)?
            };
            (replacement, amount)
        };
        // The tag's strength is a floor: it never weakens the data's own rain.
        let amount = tag
            .and_then(precipitation)
            .map_or(amount, |(_, strength)| amount.max(strength));
        if amount <= 0.0 {
            return None;
        }
        // A wet type's own `ModAtmosphere` (clear, high pressure) would keep a
        // sunny sky over the rain, whether or not its data is swapped.
        let original_atmosphere = match ours {
            Some(p) => p.original_atmosphere,
            None => self.atmosphere(index)?,
        };
        let replacement_atmosphere = self.atmosphere(base)?;
        if replacement == original && replacement_atmosphere == original_atmosphere {
            return Some((amount, None));
        }
        Some((
            amount,
            Some(Patch {
                index,
                kind,
                original,
                replacement,
                original_atmosphere,
                replacement_atmosphere,
                precipitation: tag.unwrap_or(0),
            }),
        ))
    }

    fn has_missing_rain(&self, blend: Blend, cache: &mut MappedCache) -> bool {
        let mut wet_preset_rain = |index: i32| {
            let index = usize::try_from(index).ok()?;
            rainy_base(self.kind(index, cache)?)?;
            preset_rain_with(self.preset(index)?, cache)
        };
        let t = sanitize_interp(blend.interp);
        ((blend.next < 0 || t < 1.0) && wet_preset_rain(blend.prev) == Some(0.0))
            || (blend.next >= 0 && t > 0.0 && wet_preset_rain(blend.next) == Some(0.0))
    }

    fn plan(
        &self,
        blend: Blend,
        old: &[Option<Patch>; 2],
        cache: &mut MappedCache,
    ) -> Option<Plan> {
        let (prev, a) = self.sample(usize::try_from(blend.prev).ok()?, old, cache)?;
        let (next, b) = if blend.next == -1 || blend.next == blend.prev {
            (prev, None)
        } else {
            self.sample(usize::try_from(blend.next).ok()?, old, cache)?
        };
        let amount = blend_rain(prev, blend.next, next, sanitize_interp(blend.interp));
        if amount <= 0.0 {
            return None;
        }
        let patches = [a, b];
        if patches != *old && patches.iter().any(Option::is_some) {
            for base in RAINY_BASE_TYPES {
                if preset_rain_with(self.preset(base)?, cache)? <= 0.0 {
                    return None;
                }
            }
        }
        Some(Plan {
            patches,
            intensity: amount.min(1.0),
        })
    }

    fn restore(&self, patch: Patch, cache: &mut MappedCache) {
        // A load can rebuild a table in place. Never replace a different kind,
        // a new game-owned preset or a pointer whose old allocation is gone.
        if self.kind(patch.index, cache) != Some(patch.kind) {
            return;
        }
        let Some(slot) = self.slot(patch.index) else {
            return;
        };
        let preset = slot.load(Ordering::Relaxed);
        if patch.original != patch.replacement
            && preset == patch.replacement
            && preset_rain_with(patch.original, cache).is_some()
        {
            let _ = slot.compare_exchange(
                patch.replacement,
                patch.original,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        // The atmosphere goes back on its own, also when the game already put
        // the preset back, but not into a record that now holds another preset.
        if patch.original_atmosphere != patch.replacement_atmosphere
            && (preset == patch.replacement || preset == patch.original)
            && let Some(atmosphere) = self.atmosphere_slot(patch.index)
        {
            let _ = atmosphere.compare_exchange(
                patch.replacement_atmosphere,
                patch.original_atmosphere,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Blend {
    prev: i32,
    next: i32,
    interp: f32,
}

struct Plan {
    patches: [Option<Patch>; 2],
    intensity: f32,
}

#[derive(Default)]
struct State {
    table: Option<Types>,
    patches: [Option<Patch>; 2],
    // Original and last written bits, so even a nonstandard override round-trips exactly.
    fx: Option<(u32, u32)>,
    // Last logged engagement state: Some((prev, next, patched_count)) when active, None when idle.
    logged_active: Option<(i32, i32, u8)>,
    logged_disabled_wet: bool,
    // Root pointers (`WEATHER_TYPES_PTR`, `atmos_preset_mgr_ptr`) for `mapped_cache` invalidation.
    last_roots: (usize, usize),
    mapped_cache: MappedCache,
}

impl State {
    fn release_fx(&mut self, fx: &AtomicU32) {
        if let Some((original, mine)) = self.fx.take() {
            let _ = fx.compare_exchange(mine, original, Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    fn update(&mut self, types: Option<Types>, blend: Option<Blend>, fx: &AtomicU32) {
        let Some(types) = types else {
            // A transient invalid table or count drops our FX override but keeps
            // remembered preset patches so disabling later can still restore them
            // if the same table returns.
            self.release_fx(fx);
            return;
        };
        if self.table.is_some_and(|old| old.table != types.table) {
            self.release_fx(fx);
            self.patches = [None; 2];
        }
        self.table = Some(types);
        let plan = blend.and_then(|b| types.plan(b, &self.patches, &mut self.mapped_cache));
        let wanted = plan.as_ref().map_or([None; 2], |p| p.patches);
        let mut kept_unresolved = [None; 2];
        let mut unresolved_n = 0usize;
        for &patch in self.patches.iter().flatten() {
            if !wanted.contains(&Some(patch)) {
                if patch.index < types.count {
                    types.restore(patch, &mut self.mapped_cache);
                } else if unresolved_n < kept_unresolved.len() {
                    kept_unresolved[unresolved_n] = Some(patch);
                    unresolved_n += 1;
                }
            }
        }
        if unresolved_n != 0 {
            // A transiently shrunk count hid an owned patch at the same table
            // address. Restore any remaining owned patches that are still in
            // bounds, release FX, and keep only the unresolved patches until
            // the table count recovers so disabling/missions can still restore
            // every slot we touched.
            for &patch in self.patches.iter().flatten() {
                if wanted.contains(&Some(patch)) && patch.index < types.count {
                    types.restore(patch, &mut self.mapped_cache);
                }
            }
            self.patches = kept_unresolved;
            self.release_fx(fx);
            return;
        }
        for (i, change) in wanted.iter().enumerate() {
            let Some(patch) = *change else { continue };
            let Some(slot) = types.slot(patch.index) else {
                continue;
            };
            let owned_before = self.patches.contains(&Some(patch));
            let preset_mine = slot.load(Ordering::Relaxed) == patch.replacement;
            let atmosphere_slot = (patch.original_atmosphere != patch.replacement_atmosphere)
                .then(|| types.atmosphere_slot(patch.index))
                .flatten();
            let atmosphere_mine = atmosphere_slot
                .is_none_or(|a| a.load(Ordering::Relaxed) == patch.replacement_atmosphere);
            if owned_before && preset_mine && atmosphere_mine {
                continue;
            }
            let mut wrote_preset = false;
            if !preset_mine {
                if slot
                    .compare_exchange(
                        patch.original,
                        patch.replacement,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_err()
                {
                    // Roll back only slots we acquired or already owned. A game
                    // write that won this comparison must be left alone.
                    for &p in wanted[..i].iter().chain(&self.patches).flatten() {
                        types.restore(p, &mut self.mapped_cache);
                    }
                    self.patches = [None; 2];
                    self.release_fx(fx);
                    return;
                }
                wrote_preset = true;
            }
            if let Some(atmosphere) = atmosphere_slot
                && atmosphere.load(Ordering::Relaxed) != patch.replacement_atmosphere
                && atmosphere
                    .compare_exchange(
                        patch.original_atmosphere,
                        patch.replacement_atmosphere,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_err()
            {
                if wrote_preset {
                    let _ = slot.compare_exchange(
                        patch.replacement,
                        patch.original,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                }
                for &p in wanted[..i].iter().chain(&self.patches).flatten() {
                    types.restore(p, &mut self.mapped_cache);
                }
                self.patches = [None; 2];
                self.release_fx(fx);
                return;
            }
        }
        self.patches = wanted;
        let Some(plan) = plan else {
            self.release_fx(fx);
            return;
        };
        let now = fx.load(Ordering::Relaxed);
        let owned = self.fx.filter(|&(_, mine)| mine == now);
        if owned.is_none() {
            self.fx = None;
            let current = f32::from_bits(now);
            // Acquire only from the game's finite negative inactive sentinel (e.g. -1.0).
            if !(current.is_finite() && current < 0.0) {
                return;
            }
        }
        let original = owned.map_or(now, |(saved, _)| saved);
        let mine = plan.intensity.to_bits();
        if self.fx == Some((original, mine)) && now == mine {
            return;
        }
        if fx
            .compare_exchange(now, mine, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            self.fx = Some((original, mine));
        }
    }
}

struct Site {
    base: usize,
    globals: WeatherGlobals,
    default_on: bool,
}

static SITE: OnceLock<Site> = OnceLock::new();
static STATE: Mutex<State> = Mutex::new(State {
    table: None,
    patches: [None; 2],
    fx: None,
    logged_active: None,
    logged_disabled_wet: false,
    last_roots: (0, 0),
    mapped_cache: MappedCache::new(),
});
static ORIG_UPDATE_DYNAMIC: AtomicUsize = AtomicUsize::new(0);

fn supported(hash: &str) -> Option<Weather> {
    if hash != IMAGE {
        return None;
    }
    larp_game::hooks::hooks(hash)?.weather
}

fn valid_image(base: usize, size: usize, w: &Weather) -> bool {
    let g = &w.globals;
    let fields = [
        (WEATHER_TYPES_PTR, 8),
        (WEATHER_TYPE_COUNT, 4),
        (PREV_TYPE_IDX, 4),
        (NEXT_TYPE_IDX, 4),
        (INTERP, 4),
        (RAIN_FX_OVERRIDE, 4),
        (g.on_mission_flag, 1),
        (g.atmos_preset_mgr_ptr, 8),
        (g.force_type_idx, 4),
        (g.override_type_idx, 4),
    ];
    let f = w.update_dynamic;
    base >= 0x10000
        && base.checked_add(size).is_some()
        && f.rva
            .checked_add(f.entry.len())
            .is_some_and(|end| end <= size)
        && mapped(base + f.rva, f.entry.len(), false)
        && fields.into_iter().all(|(rva, len)| {
            rva.checked_add(len).is_some_and(|end| end <= size)
                && (base + rva).is_multiple_of(len)
                && mapped(base + rva, len, rva == RAIN_FX_OVERRIDE)
        })
}

impl Site {
    /// True only when a story mission or cutscene atmosphere manager owns weather.
    /// Free-roam weather locks (`force_type_idx`, `override_type_idx`, `over_type_idx`,
    /// `freeze_weather`) are intentionally allowed so player/trainer weather selection
    /// still receives working rain presets and falling drops.
    fn mission_or_cutscene_with(&self, cache: &mut MappedCache) -> bool {
        let g = &self.globals;
        // SAFETY: valid_image checked each fixed global before installation.
        unsafe {
            if byte(self.base + g.on_mission_flag) != 0 {
                return true;
            }
            let mgr = pointer(self.base + g.atmos_preset_mgr_ptr);
            mgr != 0
                && (!mgr.is_multiple_of(4) || !cache.check(mgr, 8, false) || word(mgr + 4) != 0)
        }
    }

    #[cfg(test)]
    fn mission_or_cutscene(&self) -> bool {
        let mut cache = MappedCache::new();
        self.mission_or_cutscene_with(&mut cache)
    }

    /// Resolve the active weather blend, honoring forced/overridden weather indices
    /// before falling back to the dynamic cycle's prev/next/interp fields.
    fn active_blend(&self) -> Blend {
        let g = &self.globals;
        // SAFETY: valid_image checked each fixed global before installation.
        unsafe {
            let override_idx = word(self.base + g.override_type_idx) as i32;
            if override_idx >= 0 {
                return Blend {
                    prev: override_idx,
                    next: -1,
                    interp: 0.0,
                };
            }
            let force_idx = word(self.base + g.force_type_idx) as i32;
            if force_idx >= 0 {
                return Blend {
                    prev: force_idx,
                    next: -1,
                    interp: 0.0,
                };
            }
            Blend {
                prev: word(self.base + PREV_TYPE_IDX) as i32,
                next: word(self.base + NEXT_TYPE_IDX) as i32,
                interp: f32::from_bits(word(self.base + INTERP)),
            }
        }
    }
}

/// # Safety
/// Call only synchronously on the title's weather thread immediately after the
/// dynamic weather update, while the title owns and keeps the active records live.
/// `STATE` serializes only Rust-side bookkeeping, not foreign game writers.
pub(crate) unsafe fn tick() {
    let Some(site) = SITE.get() else { return };
    let enabled = larp_hle::settings::rain_fix().unwrap_or(site.default_on);
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: SITE was validated at install and the caller keeps the records live.
    unsafe { tick_at(site, &mut state, enabled) }
}

// Same safety requirements as tick, with a validated site and exclusive state.
unsafe fn tick_at(site: &Site, state: &mut State, enabled: bool) {
    let check_disabled_rain =
        !enabled && !state.logged_disabled_wet && tracing::enabled!(tracing::Level::INFO);
    if !enabled && !check_disabled_rain && state.fx.is_none() && state.patches == [None; 2] {
        return;
    }
    // SAFETY: on the weather thread after its update. All globals were checked
    // at install. Only this tick holds references into the live weather table.
    unsafe {
        let base = site.base;
        let raw_table = pointer(base + WEATHER_TYPES_PTR);
        let raw_mgr = pointer(base + site.globals.atmos_preset_mgr_ptr);
        if raw_table == 0 || (raw_table, raw_mgr) != state.last_roots {
            state.mapped_cache.clear();
            state.last_roots = (raw_table, raw_mgr);
        }
        let types = Types::checked_with(
            raw_table,
            word(base + WEATHER_TYPE_COUNT),
            &mut state.mapped_cache,
        );
        let mission = site.mission_or_cutscene_with(&mut state.mapped_cache);
        let blend = (enabled && !mission).then(|| site.active_blend());
        let fx = AtomicU32::from_ptr((base + RAIN_FX_OVERRIDE) as *mut u32);
        state.update(types, blend, fx);
        // Inspect only contributing records, after restoring any live F10 patches.
        if check_disabled_rain
            && !mission
            && let Some(types) = types
            && types.has_missing_rain(site.active_blend(), &mut state.mapped_cache)
        {
            state.logged_disabled_wet = true;
            tracing::info!("rain fix: disabled, active wet weather has a dry preset");
        }
        let active_key = state.fx.map(|(_, mine)| {
            let b = blend.unwrap_or(Blend {
                prev: -1,
                next: -1,
                interp: 0.0,
            });
            let patched = state.patches.iter().flatten().count() as u8;
            (b.prev, b.next, patched, f32::from_bits(mine))
        });
        let compact = active_key.map(|(p, n, c, _)| (p, n, c));
        if compact != state.logged_active {
            state.logged_active = compact;
            if let Some((prev, next, patched, intensity)) = active_key {
                let atmosphere = state
                    .patches
                    .iter()
                    .flatten()
                    .find(|p| p.original_atmosphere != p.replacement_atmosphere)
                    .map(|p| {
                        format!(
                            "{:#010x}->{:#010x}",
                            p.original_atmosphere, p.replacement_atmosphere
                        )
                    })
                    .unwrap_or_default();
                let precipitation = state
                    .patches
                    .iter()
                    .flatten()
                    .map(|p| p.precipitation)
                    .find(|&p| p != 0)
                    .map(|p| format!("{p:#010x}"))
                    .unwrap_or_default();
                tracing::info!(
                    prev,
                    next,
                    patched,
                    intensity,
                    atmosphere = %atmosphere,
                    precipitation = %precipitation,
                    "rain fix: driving falling rain"
                );
            } else {
                let reason = if !enabled {
                    "disabled"
                } else if mission {
                    "mission_or_cutscene"
                } else {
                    "dry_or_external"
                };
                tracing::info!(reason, "rain fix: released");
            }
        }
    }
}

extern "system" fn hook_update_dynamic() {
    // SAFETY: detour publishes the trampoline before any title thread runs.
    let orig: extern "system" fn() =
        unsafe { std::mem::transmute(ORIG_UPDATE_DYNAMIC.load(Ordering::Acquire)) };
    orig();
    // SAFETY: this is the title thread immediately after the original update.
    unsafe { tick() };
}

/// Install before the title starts, even when initially off, so F10 works
/// without restarting. Share the built-in weather hook if it was installed.
pub(crate) fn install(hash: &str, base: usize, size: usize, weather_hooked: bool) {
    let Some(w) = supported(hash) else { return };
    if !valid_image(base, size, &w) {
        tracing::warn!("rain fix: invalid weather image ranges");
        return;
    }
    if !weather_hooked {
        let f = w.update_dynamic;
        // SAFETY: exact build, mapped function bounds checked above. The
        // loader checks all displaced bytes before writing the detour.
        if let Err(e) = unsafe {
            larp_loader::detour(
                base + f.rva,
                f.entry,
                f.rip_relative,
                hook_update_dynamic as *const () as usize,
                &ORIG_UPDATE_DYNAMIC,
            )
        } {
            tracing::warn!("rain fix: weather update hook unavailable: {e}");
            return;
        }
    }
    let default_on =
        larp_hle::settings::rain_fix_default(std::env::var("LARP_RAIN_FIX").ok().as_deref());
    let _ = SITE.set(Site {
        base,
        globals: w.globals,
        default_on,
    });
    larp_hle::settings::set_rain_hook_available();
    tracing::info!(
        enabled = larp_hle::settings::rain_fix().unwrap_or(default_on),
        "rain fix: live toggle available"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rain_fix_defaults_on_unless_explicitly_disabled() {
        use larp_hle::settings::rain_fix_default;

        assert!(rain_fix_default(None));
        for value in ["", "1", "on", "true", " On ", "unknown"] {
            assert!(rain_fix_default(Some(value)), "{value:?}");
        }
        for value in ["0", "off", "false", " 0 ", " OFF ", " FaLsE "] {
            assert!(!rain_fix_default(Some(value)), "{value:?}");
        }
    }

    #[test]
    fn interp_and_missing_next_type_preserve_rain() {
        assert_eq!(sanitize_interp(f32::NAN), 0.0);
        assert_eq!(sanitize_interp(1.5), 1.0);
        assert_eq!(sanitize_interp(-0.2), 0.0);
        assert_eq!(blend_rain(0.75, -1, 0.0, 1.0), 0.75);
        assert_eq!(blend_rain(0.75, 8, 0.25, 0.5), 0.5);
    }

    #[test]
    fn every_wet_kind_has_a_rainy_base_type() {
        for kind in [
            0x54A6_9840,
            0x7D71_0BF6,
            0xE726_79D5,
            0x995C_7F44,
            0x7C1C_4A13,
            0x6515_D1FA,
            0xB677_829F,
            0x606D_FA69,
        ] {
            assert!(
                rainy_base(kind).is_some_and(|b| (7..=12).contains(&b) && b != 9),
                "{kind:#x}"
            );
        }
        assert_eq!(rainy_base(0x614A_1F91), None); // Sunny
    }

    const WET: Blend = Blend {
        prev: 17,
        next: -1,
        interp: 1.0,
    };
    const DRY: Blend = Blend {
        prev: 0,
        next: -1,
        interp: 0.0,
    };

    // Synthetic title layout, including real pointers and the field offsets used by the hook.
    struct World {
        records: [AtomicUsize; 19 * TYPE_STRIDE / 8],
        wet: [AtomicU32; 7],
        dry: [AtomicU32; 7],
        kind: AtomicU32,
        fx: AtomicU32,
    }

    impl World {
        fn new() -> Self {
            Self {
                records: std::array::from_fn(|_| AtomicUsize::new(0)),
                wet: std::array::from_fn(|_| AtomicU32::new(0.75f32.to_bits())),
                dry: std::array::from_fn(|_| AtomicU32::new(0)),
                kind: AtomicU32::new(0x54A6_9840),
                fx: AtomicU32::new((-1.0f32).to_bits()),
            }
        }

        fn init(&self) -> Types {
            let table = self.records.as_ptr() as usize;
            let types = Types::checked(table, 19).unwrap();
            for i in RAINY_BASE_TYPES {
                types
                    .slot(i)
                    .unwrap()
                    .store(self.wet.as_ptr() as usize, Ordering::Relaxed);
            }
            for i in [17, 18] {
                self.records[(i * TYPE_STRIDE + TYPE_KIND) / 8]
                    .store(self.kind.as_ptr() as usize, Ordering::Relaxed);
                types
                    .slot(i)
                    .unwrap()
                    .store(self.dry.as_ptr() as usize, Ordering::Relaxed);
            }
            types
        }

        fn intensity(&self) -> f32 {
            f32::from_bits(self.fx.load(Ordering::Relaxed))
        }
    }

    #[test]
    fn exact_build_and_checked_addresses_only() {
        let w = supported(IMAGE).unwrap();
        assert!(supported(&IMAGE[1..]).is_none());
        assert!(!valid_image(usize::MAX - 1, usize::MAX, &w));
        assert!(!valid_image(0x10000, 32, &w));
        for addr in [0, 1, 0x10000 - 8, usize::MAX - 7, usize::MAX] {
            assert!(Types::checked(addr, 19).is_none());
        }
        let world = World::new();
        let types = world.init();
        assert!(Types::checked(types.table, MAX_TYPES + 1).is_none());
        assert!(Types::checked(types.table, 17).is_none());
        assert!(Types::checked(types.table + 1, 19).is_none());
        assert!(types.record(usize::MAX).is_none());
        assert!(types.record(19).is_none());
        assert!(preset_rain(usize::MAX - 3).is_none());
    }

    #[test]
    fn shower_precipitation_tags_pick_a_matching_base_and_amount() {
        // 100_rain: base RAIN (Rain 0.6) and intensity 1.0.
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0x2045_4440)), Some(8));
        // 60/80_rain -> RAIN; heavy rain from 60% -> THUNDERSTORM, below -> RAIN.
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0x7534_96AE)), Some(8));
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0x341E_67D4)), Some(8));
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0x60CE_51BB)), Some(10));
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0xF10E_1333)), Some(10));
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0xE45B_8E26)), Some(8));
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0xF959_E7D1)), Some(8));
        // 40_rain -> DRIZZLE (0.4); 20_rain and drizzle tags stay SHOWER.
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0xDAB7_C79C)), Some(7));
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0x2F81_3006)), Some(12));
        assert_eq!(rainy_base_for(0xE726_79D5, Some(0x2ADD_2736)), Some(12));
        assert_eq!(rainy_base_for(0xE726_79D5, None), Some(12));
        // Non-shower kinds keep their base whatever the tag says.
        assert_eq!(rainy_base_for(0x995C_7F44, Some(0x60CE_51BB)), Some(7));
        assert_eq!(precipitation(0x2045_4440), Some((Precip::Rain, 1.0)));
        assert_eq!(precipitation(0x03AB_85B6), Some((Precip::None, 0.0)));
        assert_eq!(precipitation(0), None);
    }

    #[test]
    fn precipitation_tags_are_the_names_joaat_hashes() {
        fn joaat(s: &str) -> u32 {
            let mut h = 0u32;
            for b in s.bytes() {
                h = h.wrapping_add(u32::from(b.to_ascii_lowercase()));
                h = h.wrapping_add(h << 10);
                h ^= h >> 6;
            }
            h = h.wrapping_add(h << 3);
            h ^= h >> 11;
            h.wrapping_add(h << 15)
        }
        assert_eq!(joaat("w_mod_precip_0"), PRECIPITATION_TAGS[0].0);
        for &(hash, family, strength) in &PRECIPITATION_TAGS[1..] {
            let family = match family {
                Precip::Drizzle => "drizzle",
                Precip::Rain => "rain",
                Precip::HeavyRain => "heavyrain",
                Precip::None => unreachable!(),
            };
            let percent = (strength * 100.0).round() as u32;
            let name = format!("w_mod_precip_{percent}_{family}");
            assert_eq!(joaat(&name), hash, "{name}");
        }
        assert_eq!(joaat("w_mod_atmos_hipr"), 0x11B4_94D3);
    }

    const SHOWER: u32 = 0xE726_79D5;
    const OWN_ATMOS: u32 = 0x11B4_94D3; // joaat("w_mod_atmos_hipr")

    /// Writes a record word (`Mod*` axes, atmosphere) of type `index`.
    fn set_word(types: Types, index: usize, offset: usize, value: u32) {
        let at = types.record(index).unwrap() + offset;
        // SAFETY: an aligned word inside the test's own record table.
        unsafe { AtomicU32::from_ptr(at as *mut u32) }.store(value, Ordering::Relaxed);
    }

    fn atmosphere_of(types: Types, index: usize) -> u32 {
        types.atmosphere(index).unwrap()
    }

    #[test]
    fn precipitation_tag_raises_but_never_lowers_the_rain() {
        let world = World::new();
        world.kind.store(SHOWER, Ordering::Relaxed);
        let types = world.init();
        // 100_rain in the second Mod* word: base RAIN data (0.75) floored to 1.0.
        set_word(types, 17, TYPE_ATMOSPHERE + 4, 0x2045_4440);
        let mut state = State::default();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(world.intensity(), 1.0);
        // 20_rain asks for 0.2: the data's own 0.75 stays.
        set_word(types, 17, TYPE_ATMOSPHERE + 4, 0x2F81_3006);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.intensity(), 0.75);
        // A tag in the atmosphere word is not a precipitation tag.
        set_word(types, 17, TYPE_ATMOSPHERE + 4, 0);
        set_word(types, 18, TYPE_ATMOSPHERE, 0x2045_4440);
        assert_eq!(types.precipitation_tag(18), None);
        state.update(Some(types), None, &world.fx);
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn game_rewritten_atmosphere_is_claimed_again_while_the_patch_holds() {
        let world = World::new();
        let types = world.init();
        set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
        let mut state = State::default();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(atmosphere_of(types, 17), 0);
        // The game puts the type's own atmosphere back; the next tick re-claims it.
        set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(atmosphere_of(types, 17), 0);
        assert_eq!(types.preset(17), types.preset(8));
        // A third value written by the game is left alone and the patch released.
        set_word(types, 17, TYPE_ATMOSPHERE, 0x1234_5678);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(atmosphere_of(types, 17), 0x1234_5678);
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn raining_type_with_a_sunny_atmosphere_only_gets_the_atmosphere_synced() {
        let world = World::new();
        let types = world.init();
        let wet = world.wet.as_ptr() as usize;
        types.slot(17).unwrap().store(wet, Ordering::Relaxed);
        set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
        let mut state = State::default();
        state.update(Some(types), Some(WET), &world.fx);
        // The game's own rain data stays; only the sunny atmosphere goes.
        assert_eq!(types.preset(17), Some(wet));
        assert_eq!(atmosphere_of(types, 17), 0);
        assert_eq!(world.intensity(), 0.75);
        state.update(Some(types), Some(DRY), &world.fx);
        assert_eq!(atmosphere_of(types, 17), OWN_ATMOS);
        assert_eq!(types.preset(17), Some(wet));
        assert_eq!(world.intensity(), -1.0);
        // Nothing to sync: no patch at all, the rain is still driven.
        set_word(types, 17, TYPE_ATMOSPHERE, 0);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(state.patches, [None; 2]);
        assert_eq!(world.intensity(), 0.75);
    }

    #[test]
    fn swapped_type_moves_to_an_atmosphere_only_patch_when_its_own_data_rains() {
        let world = World::new();
        let types = world.init();
        set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
        let mut state = State::default();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        // The type's own data starts raining: give it back, keep the sky in step.
        world.dry[PRESET_RAIN / 4].store(0.5f32.to_bits(), Ordering::Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
        assert_eq!(atmosphere_of(types, 17), 0);
        assert_eq!(world.intensity(), 0.5);
        state.update(Some(types), None, &world.fx);
        assert_eq!(atmosphere_of(types, 17), OWN_ATMOS);
    }

    #[test]
    fn wet_blend_keeps_the_rainy_atmosphere_when_the_game_restores_only_the_preset() {
        let world = World::new();
        let types = world.init();
        let dry = world.dry.as_ptr() as usize;
        set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
        let mut state = State::default();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(atmosphere_of(types, 17), 0);

        types.slot(17).unwrap().store(dry, Ordering::Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(atmosphere_of(types, 17), 0);
        assert_eq!(world.intensity(), 0.75);

        state.update(Some(types), Some(DRY), &world.fx);
        assert_eq!(types.preset(17), Some(dry));
        assert_eq!(atmosphere_of(types, 17), OWN_ATMOS);
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn atmosphere_restores_even_after_the_game_put_the_preset_back() {
        let world = World::new();
        let types = world.init();
        let dry = world.dry.as_ptr() as usize;
        set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
        let mut state = State::default();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(atmosphere_of(types, 17), 0);
        // The game restores the preset itself; the atmosphere must not stay rainy.
        types.slot(17).unwrap().store(dry, Ordering::Relaxed);
        state.update(Some(types), None, &world.fx);
        assert_eq!(atmosphere_of(types, 17), OWN_ATMOS);
        // A record that now holds some other preset keeps whatever it has.
        set_word(types, 17, TYPE_ATMOSPHERE, OWN_ATMOS);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(atmosphere_of(types, 17), 0);
        let other = world.wet.as_ptr() as usize + 4;
        types.slot(17).unwrap().store(other, Ordering::Relaxed);
        state.update(Some(types), None, &world.fx);
        assert_eq!(atmosphere_of(types, 17), 0);
        assert_eq!(types.preset(17), Some(other));
    }

    #[test]
    fn wet_patch_syncs_base_atmosphere_and_restores_the_types_own() {
        let world = World::new();
        let types = world.init();
        let own = 0x11b4_94d3u32; // joaat("w_mod_atmos_hipr")
        let base = 0x0000_0042u32;
        types.atmosphere_slot(17).unwrap().store(own, Ordering::Relaxed);
        types.atmosphere_slot(8).unwrap().store(base, Ordering::Relaxed);
        let mut state = State::default();
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(types.atmosphere_slot(17).unwrap().load(Ordering::Relaxed), base);
        state.update(Some(types), None, &world.fx);
        assert_eq!(types.atmosphere_slot(17).unwrap().load(Ordering::Relaxed), own);
        // A wet type that already has no atmosphere override needs no atmosphere swap.
        types.atmosphere_slot(18).unwrap().store(base, Ordering::Relaxed);
        state.update(
            Some(types),
            Some(Blend { prev: 18, next: -1, interp: 0.0 }),
            &world.fx,
        );
        assert_eq!(types.atmosphere_slot(18).unwrap().load(Ordering::Relaxed), base);
        state.update(Some(types), None, &world.fx);
        assert_eq!(types.atmosphere_slot(18).unwrap().load(Ordering::Relaxed), base);
    }

    #[test]
    fn wet_blend_releases_both_presets_and_fx_on_dry_or_disable() {
        let world = World::new();
        let types = world.init();
        let mut state = State::default();
        for stop in [Some(DRY), None] {
            state.update(
                Some(types),
                Some(Blend {
                    next: 0,
                    interp: 0.5,
                    ..WET
                }),
                &world.fx,
            );
            assert_eq!(world.intensity(), 0.375);
            assert_eq!(types.preset(17), types.preset(8));
            assert_eq!(types.preset(18), Some(world.dry.as_ptr() as usize));
            state.update(Some(types), Some(Blend { next: 18, ..WET }), &world.fx);
            assert_eq!(types.preset(18), types.preset(8));
            assert_eq!(world.intensity(), 0.75);
            state.update(Some(types), stop, &world.fx);
            for index in [17, 18] {
                assert_eq!(types.preset(index), Some(world.dry.as_ptr() as usize));
            }
            assert_eq!(world.intensity(), -1.0);
        }
    }

    #[test]
    fn load_rechecks_rebuilt_records_and_never_restores_into_another_table() {
        let a = World::new();
        let b = World::new();
        let mut state = State::default();
        let first = a.init();
        state.update(Some(first), Some(WET), &a.fx);
        a.init();
        state.update(Some(first), Some(WET), &a.fx);
        assert_eq!(first.preset(17), first.preset(8));
        let second = b.init();
        state.update(Some(second), Some(WET), &a.fx);
        assert_eq!(second.preset(17), second.preset(8));
        state.update(Some(second), None, &a.fx);
        assert_eq!(second.preset(17), Some(b.dry.as_ptr() as usize));
        assert_eq!(first.preset(17), first.preset(8));
        assert_eq!(a.intensity(), -1.0);
        state.update(Some(second), Some(WET), &a.fx);
        state.update(None, None, &a.fx);
        assert_eq!(a.intensity(), -1.0);
    }

    #[test]
    fn shrunk_count_at_same_table_preserves_patch_until_recovery() {
        let world = World::new();
        let full = world.init();
        let mut state = State::default();
        // Patch index 18 at count = 19.
        state.update(Some(full), Some(Blend { prev: 18, next: -1, interp: 0.0 }), &world.fx);
        assert_eq!(full.preset(18), full.preset(8));
        assert_eq!(world.intensity(), 0.75);
        // Transiently shrunk count = 18 at the same table address hides index 18.
        let shrunk = Types::checked(full.table, 18).unwrap();
        state.update(Some(shrunk), None, &world.fx);
        assert_eq!(world.intensity(), -1.0);
        // Count recovers to 19 while disabled/in-mission: index 18 restores cleanly.
        state.update(Some(full), None, &world.fx);
        assert_eq!(full.preset(18), Some(world.dry.as_ptr() as usize));
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn transient_unavailable_table_preserves_patches_until_restore() {
        let world = World::new();
        let types = world.init();
        let mut state = State::default();
        // valid -> unavailable (None) -> same table -> off
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(world.intensity(), 0.75);
        state.update(None, Some(WET), &world.fx);
        assert_eq!(world.intensity(), -1.0);
        // Same table returns while Rain Fix is now disabled: original preset restores.
        state.update(Some(types), None, &world.fx);
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn new_game_owned_values_survive_release_and_wet_updates() {
        let world = World::new();
        let types = world.init();
        let mut state = State::default();
        // Pre-existing external or non-finite FX overrides are never stomped during wet weather.
        for special in [0.25f32, f32::INFINITY, f32::NAN] {
            let bits = special.to_bits();
            world.fx.store(bits, Ordering::Relaxed);
            state.update(Some(types), Some(WET), &world.fx);
            assert_eq!(world.fx.load(Ordering::Relaxed), bits);
            state.update(Some(types), None, &world.fx);
            assert_eq!(world.fx.load(Ordering::Relaxed), bits);
        }

        // Once the game clears its override back to -1.0, Rain Fix drives it,
        // then yields immediately if the game writes a new non-negative value mid-rain.
        world.fx.store((-1.0f32).to_bits(), Ordering::Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.intensity(), 0.75);
        types.slot(17).unwrap().store(0, Ordering::Relaxed);
        world.fx.store(0.1f32.to_bits(), Ordering::Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(world.intensity(), 0.1);
        state.update(Some(types), None, &world.fx);
        assert_eq!(types.preset(17), Some(0));
        assert_eq!(world.intensity(), 0.1);
        // Once the game resets FX back to -1.0, Rain Fix resumes cleanly.
        world.fx.store((-1.0f32).to_bits(), Ordering::Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.intensity(), 0.75);
        state.update(Some(types), None, &world.fx);
        assert_eq!(world.intensity(), -1.0);
        assert_eq!(types.preset(17), Some(0));
    }

    #[test]
    fn invalid_or_partial_weather_never_leaves_a_partial_patch() {
        let world = World::new();
        let types = world.init();
        let mut state = State::default();
        let bad = usize::MAX - 3;
        for index in [12, 18] {
            types.slot(index).unwrap().store(bad, Ordering::Relaxed);
            state.update(Some(types), Some(Blend { next: 18, ..WET }), &world.fx);
            assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
            assert_eq!(world.intensity(), -1.0);
            world.init();
        }
        state.update(Some(types), Some(WET), &world.fx);
        state.update(Some(types), Some(Blend { next: 19, ..WET }), &world.fx);
        assert_eq!(world.intensity(), -1.0);
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
        world.wet[6].store(f32::NAN.to_bits(), Ordering::Relaxed);
        state.update(Some(types), Some(WET), &world.fx);
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn working_rain_is_left_in_place_and_particle_intensity_is_capped() {
        let world = World::new();
        let types = world.init();
        world.wet[6].store(1.5f32.to_bits(), Ordering::Relaxed);
        let mut state = State::default();
        state.update(Some(types), Some(Blend { prev: 8, ..WET }), &world.fx);
        assert_eq!(state.patches, [None; 2]);
        assert_eq!(world.intensity(), 1.0);
        state.update(Some(types), Some(DRY), &world.fx);
        assert_eq!(world.intensity(), -1.0);
    }

    #[test]
    fn mission_and_cutscene_own_weather_while_forced_freeroam_stays_active() {
        use std::sync::atomic::AtomicU8;
        let mission = AtomicU8::new(0);
        let frozen = AtomicU8::new(1);
        let release_pending = AtomicU8::new(1);
        let manager = [AtomicU32::new(0), AtomicU32::new(0)];
        let mgr = AtomicUsize::new(manager.as_ptr() as usize);
        let force = AtomicU32::new(17);
        let over = AtomicU32::new(17);
        let override_type = AtomicU32::new(u32::MAX);
        let script = AtomicU32::new(17);
        let globals = WeatherGlobals {
            on_mission_flag: mission.as_ptr() as usize,
            freeze_weather: frozen.as_ptr() as usize,
            release_pending: release_pending.as_ptr() as usize,
            atmos_preset_mgr_ptr: mgr.as_ptr() as usize,
            force_type_idx: force.as_ptr() as usize,
            over_type_idx: over.as_ptr() as usize,
            override_type_idx: override_type.as_ptr() as usize,
            script_trans_prev: script.as_ptr() as usize,
            script_trans_next: script.as_ptr() as usize,
            ..supported(IMAGE).unwrap().globals
        };
        let site = Site {
            base: 0,
            globals,
            default_on: false,
        };
        // Trainer/player forced weather + freeze in free roam must NOT disable Rain Fix.
        assert!(!site.mission_or_cutscene());
        assert_eq!(
            site.active_blend(),
            Blend {
                prev: 17,
                next: -1,
                interp: 0.0,
            }
        );
        // Override takes precedence over force.
        override_type.store(18, Ordering::Relaxed);
        assert_eq!(
            site.active_blend(),
            Blend {
                prev: 18,
                next: -1,
                interp: 0.0,
            }
        );
        // End-to-end: forced regional wet type gets patched and drives FX override.
        let world = World::new();
        let types = world.init();
        let mut state = State::default();
        state.update(Some(types), Some(site.active_blend()), &world.fx);
        assert_eq!(types.preset(18), types.preset(8));
        assert_eq!(world.intensity(), 0.75);

        // Mission flag and cutscene atmosphere manager DO yield ownership.
        mission.store(1, Ordering::Relaxed);
        assert!(site.mission_or_cutscene());
        mission.store(0, Ordering::Relaxed);
        assert!(!site.mission_or_cutscene());

        manager[1].store(1, Ordering::Relaxed);
        assert!(site.mission_or_cutscene());
        manager[1].store(0, Ordering::Relaxed);
        assert!(!site.mission_or_cutscene());

        mgr.store(usize::MAX - 3, Ordering::Relaxed);
        assert!(site.mission_or_cutscene());
    }

    #[test]
    fn shrink_and_blend_change_with_two_owned_patches_restores_in_bounds_slot() {
        let world = World::new();
        let types = world.init();
        let mut state = State::default();
        let orig_17 = types.preset(17);
        let orig_18 = types.preset(18);
        assert_ne!(orig_17, types.preset(8));
        assert_ne!(orig_18, types.preset(8));

        // Acquire two owned patches simultaneously: index 17 and index 18.
        state.update(
            Some(types),
            Some(Blend { prev: 17, next: 18, interp: 0.5 }),
            &world.fx,
        );
        assert_eq!(types.preset(17), types.preset(8));
        assert_eq!(types.preset(18), types.preset(8));

        // Same tick: table shrinks to hide index 18 while blend changes to keep
        // only index 17 wanted. Index 17 must be restored before bailing out,
        // and index 18 must remain tracked until the count recovers.
        let shrunk = Types { count: 18, ..types };
        state.update(
            Some(shrunk),
            Some(Blend { prev: 17, next: -1, interp: 0.0 }),
            &world.fx,
        );
        assert_eq!(types.preset(17), orig_17);
        assert_eq!(types.preset(18), types.preset(8));
        assert_eq!(world.intensity(), -1.0);

        // Once count recovers and weather clears, index 18 is restored too.
        state.update(
            Some(types),
            Some(Blend { prev: 0, next: -1, interp: 0.0 }),
            &world.fx,
        );
        assert_eq!(types.preset(17), orig_17);
        assert_eq!(types.preset(18), orig_18);
    }

    #[test]
    fn all_region_probes_use_the_counted_call_site() {
        let calls = include_str!("rain.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("fn VirtualQuery"))
            .map(|line| line.matches(concat!("VirtualQuery", "(")).count())
            .sum::<usize>();
        assert_eq!(calls, 1);
    }

    fn weather_site() -> (Vec<u64>, Site) {
        // Back just the span between the first and last fixed RVAs. Keep the
        // installed SITE and process-wide settings untouched during tests.
        let mut image = vec![0u64; (INTERP - RAIN_FX_OVERRIDE) / 8 + 1];
        let site = Site {
            base: image.as_mut_ptr() as usize - RAIN_FX_OVERRIDE,
            globals: WeatherGlobals {
                on_mission_flag: RAIN_FX_OVERRIDE + 4,
                atmos_preset_mgr_ptr: RAIN_FX_OVERRIDE + 8,
                force_type_idx: RAIN_FX_OVERRIDE + 16,
                override_type_idx: RAIN_FX_OVERRIDE + 20,
                ..supported(IMAGE).unwrap().globals
            },
            default_on: true,
        };
        // SAFETY: aligned, disjoint fields in image.
        let field = |rva| unsafe { AtomicU32::from_ptr((site.base + rva) as *mut u32) };
        field(WEATHER_TYPE_COUNT).store(19, Ordering::Relaxed);
        field(site.globals.force_type_idx).store(u32::MAX, Ordering::Relaxed);
        field(site.globals.override_type_idx).store(u32::MAX, Ordering::Relaxed);
        field(RAIN_FX_OVERRIDE).store((-1.0f32).to_bits(), Ordering::Relaxed);
        (image, site)
    }

    // Both tests reach the disabled-rain callsite. Its interest cache is
    // process-wide even though the counting subscriber is thread-local.
    static DISABLED_RAIN_TRACE: Mutex<()> = Mutex::new(());

    #[test]
    fn disabled_wet_weather_logs_once_only_for_missing_free_roam_rain() {
        use std::sync::Arc;
        use tracing::{Event, Level, Metadata, Subscriber, span};

        struct CountInfo(Arc<AtomicUsize>);
        impl Subscriber for CountInfo {
            fn enabled(&self, meta: &Metadata<'_>) -> bool {
                *meta.level() == Level::INFO
            }
            fn event(&self, event: &Event<'_>) {
                event.record(
                    &mut |field: &tracing::field::Field, value: &dyn std::fmt::Debug| {
                        if field.name() == "message"
                            && format!("{value:?}").contains("rain fix: disabled")
                        {
                            self.0.fetch_add(1, Ordering::Relaxed);
                        }
                    },
                );
            }
            fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
                span::Id::from_u64(1)
            }
            fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
            fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
            fn enter(&self, _: &span::Id) {}
            fn exit(&self, _: &span::Id) {}
        }

        let _trace = DISABLED_RAIN_TRACE.lock().unwrap_or_else(|e| e.into_inner());
        let count = Arc::new(AtomicUsize::new(0));
        let _guard = tracing::subscriber::set_default(CountInfo(count.clone()));
        let (_image, site) = weather_site();
        let world = World::new();
        let types = world.init();
        let mut state = State::default();
        let manager = [AtomicU32::new(0), AtomicU32::new(0)];
        // SAFETY: the image, weather table and manager stay live for all ticks.
        let field = |rva| unsafe { AtomicU32::from_ptr((site.base + rva) as *mut u32) };
        unsafe {
            ((site.base + WEATHER_TYPES_PTR) as *mut usize).write(types.table);
            ((site.base + site.globals.atmos_preset_mgr_ptr) as *mut usize)
                .write(manager.as_ptr() as usize);
        }
        let tick = |state: &mut State, enabled| unsafe { tick_at(&site, state, enabled) };
        field(NEXT_TYPE_IDX).store(17, Ordering::Relaxed);
        tick(&mut state, false); // The wet record has zero weight.
        field(INTERP).store(0.5f32.to_bits(), Ordering::Relaxed);
        for owner in [field(site.globals.on_mission_flag), &manager[1]] {
            owner.store(1, Ordering::Relaxed);
            tick(&mut state, false);
            owner.store(0, Ordering::Relaxed);
        }
        world.dry[PRESET_RAIN / 4].store(0.5f32.to_bits(), Ordering::Relaxed);
        tick(&mut state, false);
        world.dry[PRESET_RAIN / 4].store(0, Ordering::Relaxed);
        assert_eq!(count.load(Ordering::Relaxed), 0);
        tick(&mut state, false);
        assert_eq!(count.load(Ordering::Relaxed), 1);
        tick(&mut state, false);
        tick(&mut state, true);
        tick(&mut state, false);
        assert_eq!(count.load(Ordering::Relaxed), 1);
        assert_eq!(types.preset(17), Some(world.dry.as_ptr() as usize));
    }

    #[test]
    fn weather_ticks_probe_only_on_warmup_and_root_changes() {
        let _trace = DISABLED_RAIN_TRACE.lock().unwrap_or_else(|e| e.into_inner());
        let world = World::new();
        let replacement = World::new();
        let table = world.init().table;
        let other_table = replacement.init().table;
        let managers = [const { [const { AtomicU32::new(0) }; 2] }; 2];
        let mgr = managers[0].as_ptr() as usize;
        let other_mgr = managers[1].as_ptr() as usize;
        let mut state = State::default();
        let (_image, site) = weather_site();
        // SAFETY: aligned, disjoint fields in the live test image.
        let field = |rva| unsafe { AtomicU32::from_ptr((site.base + rva) as *mut u32) };
        let mut run = |table: usize, manager: usize, prev: u32, next: u32, interp: f32, expected: f32| {
            field(PREV_TYPE_IDX).store(prev, Ordering::Relaxed);
            field(NEXT_TYPE_IDX).store(next, Ordering::Relaxed);
            field(INTERP).store(interp.to_bits(), Ordering::Relaxed);
            REGION_PROBES.set(0);
            unsafe {
                ((site.base + WEATHER_TYPES_PTR) as *mut usize).write(table);
                ((site.base + site.globals.atmos_preset_mgr_ptr) as *mut usize).write(manager);
                tick_at(&site, &mut state, true);
            }
            assert_eq!(field(RAIN_FX_OVERRIDE).load(Ordering::Relaxed), expected.to_bits());
            REGION_PROBES.get()
        };
        assert!(run(table, mgr, 17, 18, 0.5, 0.75) > 0);
        for _ in 0..32 {
            assert_eq!(run(table, mgr, 17, 18, 0.25, 0.75), 0);
            assert_eq!(run(table, mgr, 18, 0, 0.5, 0.375), 0);
            assert_eq!(run(table, mgr, 0, u32::MAX, 0.0, -1.0), 0);
            assert_eq!(run(table, mgr, 0, 17, 0.75, 0.5625), 0);
        }
        // Changing either root independently must invalidate even when the
        // new address lies inside an already cached region.
        for (table, manager) in [(other_table, mgr), (other_table, other_mgr), (other_table, 0), (other_table, mgr)] {
            assert!(run(table, manager, 17, 18, 0.5, 0.75) > 0);
            assert_eq!(run(table, manager, 17, 18, 0.5, 0.75), 0);
        }
        assert!(run(0, mgr, 17, 18, 0.5, -1.0) > 0);
        assert_eq!(run(0, 0, 17, 18, 0.5, -1.0), 0);
        assert!(run(other_table, mgr, 17, 18, 0.5, 0.75) > 0);
        assert_eq!(run(other_table, mgr, 17, 18, 0.5, 0.75), 0);

        // Keep both roots warm while ownership changes and patches are restored.
        let tick = |state: &mut State, enabled| {
            REGION_PROBES.set(0);
            // SAFETY: same live image, table and manager as above.
            unsafe { tick_at(&site, state, enabled) };
            assert_eq!(REGION_PROBES.get(), 0);
        };
        for owner in [field(site.globals.on_mission_flag), &managers[0][1]] {
            assert!(state.patches.iter().any(Option::is_some));
            owner.store(1, Ordering::Relaxed);
            for _ in 0..8 {
                tick(&mut state, true);
                assert_eq!(state.patches, [None; 2]);
                assert!(state.fx.is_none());
            }
            owner.store(0, Ordering::Relaxed);
            tick(&mut state, true);
        }

        // A temporarily hidden slot prevents the disabled fast path from
        // skipping the tick. Keep retrying, then restore it on count recovery.
        field(WEATHER_TYPE_COUNT).store(18, Ordering::Relaxed);
        for _ in 0..8 {
            tick(&mut state, false);
            assert!(state.patches.iter().flatten().any(|p| p.index == 18));
            assert!(state.fx.is_none());
        }
        field(WEATHER_TYPE_COUNT).store(19, Ordering::Relaxed);
        tick(&mut state, false);
        assert_eq!(state.patches, [None; 2]);
    }

    #[test]
    fn mapped_cache_rechecks_permissions_and_cleared_regions() {
        let world = World::new();
        let types = world.init();
        REGION_PROBES.set(0);
        // Read-only cached region must not satisfy a write=true request without probing.
        let mut cache = MappedCache::new();
        cache.record(MappedRegion {
            base: types.table,
            end: types.table + 0x1000,
            writable: false,
        });
        assert!(cache.check(types.table, 8, false));
        assert_eq!(REGION_PROBES.get(), 0);
        assert!(cache.check(types.table, 8, true));
        assert_eq!(REGION_PROBES.get(), 1);

        // Invalid/unmapped addresses are never cached.
        assert!(!cache.check(0, 4, false));
        assert!(!cache.check(usize::MAX - 3, 4, false));

        // Clearing forces a fresh probe.
        let before_clear = REGION_PROBES.get();
        cache.clear();
        assert!(cache.check(types.table, 8, true));
        assert_eq!(REGION_PROBES.get(), before_clear + 1);
    }
}
