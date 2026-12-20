//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

#[cfg(test)]
mod cache_hardware;

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::mem::offset_of;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// Read only when initializing a cache, never on a cache hit.
pub(crate) fn hot_flags_cache() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("LARP_HOT_FLAGS_CACHE").is_some_and(|v| v == "0"))
}

/// Non-owning shortcut to an immutable OnceLock result, including a terminal
/// failure. Only the append-only maps can opt in. Standalone values (including
/// synthetic quad stages) can move and always use the owning cell directly.
struct Published<T> {
    ptr: AtomicPtr<Option<T>>,
    enabled: bool,
}

impl<T> Published<T> {
    fn new(enabled: bool) -> Self {
        Self { ptr: AtomicPtr::new(std::ptr::null_mut()), enabled }
    }

    #[inline(always)]
    fn get(&self) -> Option<&Option<T>> {
        // SAFETY: publish requires a permanent cell. Acquire pairs with its
        // Release store, and a null pointer means there is no shortcut yet.
        unsafe { self.ptr.load(Ordering::Acquire).as_ref() }
    }

    /// SAFETY: when enabled, the initialized cell must never move or be
    /// cleared, and must remain alive and safe to share across all readers.
    unsafe fn publish(&self, result: &Option<T>) {
        if self.enabled {
            self.ptr.store(std::ptr::from_ref(result).cast_mut(), Ordering::Release);
        }
    }
}

#[derive(Default)]
struct CompileState {
    bits: AtomicU8,
    translation: Published<Translated>,
}

impl<T> Default for Published<T> {
    fn default() -> Self {
        Self::new(false)
    }
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Builds or consumes data in the title's culling chain.
    cull: bool,
    container: Vec<u8>,
    /// Cached [`Shader::is_builder_spilled`] result (#1700).
    builder_spilled: OnceLock<bool>,
    /// Worker first-use bits (regular and quad, updated under QUEUE) and
    /// the independently published regular translation.
    compile_started: CompileState,
    translated: OnceLock<Option<Translated>>,
    /// Pure translation without `shader_replace`, made only if D3D12 refuses a
    /// pipeline that used a shader replacement.
    unreplaced: OnceLock<Option<Translated>>,
    /// A pixel program's quad mask variant ([`Shader::quad_translated`]).
    quad: OnceLock<Option<Translated>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
// Containers are never let go; translated DXIL may be shed after warmup (shed_dxil).

/// What the shader table keeps in memory: containers and their bytes,
/// translations and their bytes.
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
    ]
}

/// Whether translated DXIL blobs are shed once warmup finishes (default on;
/// `LARP_SHED_DXIL=0` disables). Ported from DarlingLucia `03ad2d8`.
fn shed_dxil_enabled_from(val: Option<&str>) -> bool {
    !val.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}
fn shed_dxil_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| shed_dxil_enabled_from(std::env::var("LARP_SHED_DXIL").ok().as_deref()))
}
/// Late pipelines can translate again if the entry disappeared after shedding.
fn reload_dxil(container: &[u8], quad: bool) -> Option<Arc<[u8]>> {
    let reloaded = if quad {
        crate::shader_cache::host_shader_quad_masked(container)
    } else {
        crate::shader_cache::host_shader(container)
    };
    match reloaded {
        Ok(host) => Some(Arc::from(host.dxil)),
        Err(e) => {
            tracing::warn!(error = %e, quad, "shader: shed DXIL could not be reloaded from shader cache");
            None
        }
    }
}
/// Drops translated DXIL bytecodes from non-replaced shaders once warmup has
/// finished, keeping `Shader::container` and binding metadata resident. Late
/// pipelines reload DXIL on demand via `Shader::dxil_bytes` without re-pinning.
/// Only sheds a slot when the disk entry contains the held bytes.
pub(crate) fn shed_dxil() {
    if !shed_dxil_enabled() {
        return;
    }
    let snapshot: Vec<Arc<Shader>> = {
        let guard = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|m| m.values().cloned().collect()).unwrap_or_default()
    };
    let mut count = 0u64;
    let mut freed = 0u64;
    for s in &snapshot {
        for quad in [false, true] {
            if let Some(bytes) = s.shed_dxil_if_safe(quad) {
                count += 1;
                freed += bytes;
            }
        }
        if let Some(bytes) = s.shed_unreplaced_if_safe() {
            count += 1;
            freed += bytes;
        }
    }
    if count > 0 {
        tracing::info!(count, freed_mb = format_args!("{:.1}", freed as f64 / (1024.0 * 1024.0)), "shader translations: shed DXIL blobs after warmup (reloaded from shader cache on demand)");
    }
}
/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    shared_shader(stage, blake3::hash(bytes), Cow::Borrowed(bytes))
}

/// Replay has already hashed the full container when indexing the file.
fn shared_shader(stage: &'static str, full: blake3::Hash, bytes: Cow<'_, [u8]>) -> Arc<Shader> {
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    match shaders.get_or_insert_with(HashMap::new).entry(*full.as_bytes()) {
        // On a hit the guard drops before the unused replay bytes are freed.
        Entry::Occupied(entry) => Arc::clone(entry.get()),
        Entry::Vacant(entry) => {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            let shader = Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                cull: crate::cullfirst::on() && crate::cullfirst::of_container(stage, &bytes),
                container: bytes.into_owned(),
                builder_spilled: OnceLock::new(),
                translated: OnceLock::new(),
                compile_started: CompileState {
                    translation: Published::new(hot_flags_cache()),
                    ..Default::default()
                },
                unreplaced: OnceLock::new(),
                quad: OnceLock::new(),
            });
            entry.insert(Arc::clone(&shader));
            shader
        }
    }
}

/// Opt-in specialization of the *native* translation. The v0.7.2 source
/// fingerprint covers every emitter file, even code behind a disabled switch.
/// Use the public IR entry point instead. Keep VSH5 as the canonical input
/// (including for replacements, fallback and offline preparation).
pub(crate) mod inline_cs {
    use larp_pipeline::{Cache, CacheKey};
    use larp_shader::emit::{self, HostShader, SLOT_TABLES, UserData};
    use larp_shader::gfx10::{Fields, NULL, Operand};
    use larp_shader::ir::{Program, Reg, Value};
    use larp_shader::resource::{self, Resources, Role, Source};
    use larp_shader::{Container, FourCC, HwStage, NativeProgram, ResourceType, RootParam, RootType};
    use std::sync::OnceLock;

    // Other(0x100..=0x10b) are system words. Keep class and the complete
    // encoded shape separate. Only an originally listed, unbounded raw read
    // may take a fed offset. A promoted raw view keeps descriptor bounds.
    pub(super) const BASE: u32 = 0x200;
    pub(super) const UAV: u32 = BASE + 256;
    pub(super) const FED: u32 = UAV + 256;

    pub(crate) fn opted_in() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            std::env::var_os("LARP_INLINE_COMPUTE_BIND").is_some_and(|v| v == "1")
                && !std::env::var("LARP_UNIFIED_ABI_PLANNER")
                    .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"))
        })
    }

    pub(super) fn enabled() -> bool {
        opted_in() && emit::promote_bindings_enabled()
    }

    pub(crate) fn tagged(root: RootType) -> bool {
        matches!(root, RootType::Other(tag) if (BASE..FED + 256).contains(&tag))
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct InlineIndex {
        slot: u8,
        dword: u32,
        tag: u32,
    }

    impl InlineIndex {
        fn word(self, index: u32) -> UserData {
            UserData { index, slot: self.slot, root: RootType::Other(self.tag), dword: self.dword }
        }
    }

    fn eligible(s: &HostShader) -> bool {
        s.stage == HwStage::Cs && s.half_views.is_empty() && s.half_accesses == 0
            && s.root_indexed_views.is_empty() && !s.root_uavs.contains(&emit::SLOT_FAULTS)
            && !s.user_data.iter().any(|u| tagged(u.root))
            && !s.root_srvs.iter().any(|&r| r == emit::SLOT_MEMORY || emit::sites::is_rtas_slot(r))
            && !s.user_data.iter().any(|u| matches!(u.root, RootType::Other(t)
                if t == emit::USER_VIEW_ADDRESS || t == emit::USER_VIEW_ADDRESS + 1 || t == emit::USER_MEMORY_BASE))
            && (!s.promoted_table_srvs.is_empty() || !s.promoted_table_uavs.is_empty()
                || s.root_srvs.contains(&SLOT_TABLES))
    }

    // Inherit the unified planner's ranks, including its per-loop weights,
    // exact typed properties and the priority of direct CBVs and scalar SRVs.
    // v1 is deliberately all-or-nothing for the stage. A failed proof leaves
    // the *entire* original translation and its list consumers in place.
    fn candidates(
        s: &HostShader,
        n: &NativeProgram,
        p: &Program,
        r: &Resources,
    ) -> Option<(Vec<InlineIndex>, Vec<(resource::Site, usize)>)> {
        if !eligible(s)
            || n.stage != HwStage::Cs
            || larp_shader::spill::is_spilled(n)
            || !r.waterfall.loads.is_empty()
            || !r.waterfall.reads.is_empty()
            || !r.lane_copied.is_empty()
            || !r.bvh.is_empty()
            || !r.root_indexed_views.is_empty()
            || r.scalar.iter().any(|(_, a)| a.param == resource::MEMORY)
        {
            return None;
        }
        let mut views = Vec::new();
        for (base, bindings) in [(BASE, &s.promoted_table_srvs), (UAV, &s.promoted_table_uavs)] {
            for &(_, slot, entry, shape) in bindings {
                if !valid_shape(base, shape) {
                    return None;
                }
                views.push(InlineIndex { slot, dword: entry.checked_mul(8)?, tag: base + u32::from(shape) });
            }
        }
        let mut loads = Vec::new();
        for d in &r.descriptors {
            if d.role == Role::Sampler {
                continue;
            }
            let (load, first) = match d.source {
                Source::Loaded { load, first } => (load, first),
                Source::Built { address, .. }
                    if n.layout.get(address.param)?.root == RootType::Descriptor =>
                {
                    continue;
                }
                _ => return None,
            };
            let a = r.scalar.iter().find(|x| x.0 == load)?.1;
            let root = n.layout.get(a.param)?;
            if root.root != RootType::Table || a.dynamic.is_some() || first != 0 || a.offset % 32 != 0 {
                return None;
            }
            let (slot, dword) = (root.slot, a.offset / 4);
            let mut matching = n.used.iter().filter(|u| {
                u.root == RootType::Table
                    && u.slot == slot
                    && u.user_data == root.user_data
                    && u.table_offset_dwords == dword
            });
            let used = matching.next()?;
            if matching.any(|other| other != used) {
                return None;
            }
            if s.promoted_cbvs.iter().any(|&(_, t, k)| t == slot && k == dword / 8)
                || s.promoted_srvs.iter().any(|&(_, t, k, _)| t == slot && k == dword / 8)
            {
                continue;
            }
            let op = &p.blocks[d.site.0].insts[d.site.1];
            if op.name().contains("atomic") || op.name().contains("d16") {
                return None;
            }
            let i = match views.iter().position(|v| (v.slot, v.dword) == (slot, dword)) {
                Some(i) => i,
                // A raw list access with a static entry and explicit byte
                // address. Keep stores and all UAV reads descriptor-bounded.
                None if s.root_srvs.contains(&SLOT_TABLES)
                    && matches!(
                        op.fields,
                        Fields::Buffer { format: None, idxen: false, lds: false, tfe: false, .. }
                    )
                    && s.packed_shifts
                    && (op.name().starts_with("buffer_load_dword")
                        || op.name().starts_with("buffer_store_dword")) =>
                {
                    let class = match used.kind {
                        ResourceType::Srv
                            if op.name().starts_with("buffer_load_dword")
                                && !s.slot_views.contains(&(slot, dword / 8))
                                && !s.slot_views.contains(&(slot, emit::EVERY_ENTRY)) =>
                        {
                            FED
                        }
                        ResourceType::Uav => UAV,
                        _ => return None,
                    };
                    views.push(InlineIndex { slot, dword, tag: class + 11 });
                    views.len() - 1
                }
                _ => return None,
            };
            let tag = views[i].tag;
            let uav = (UAV..FED).contains(&tag);
            if used.kind != if uav { ResourceType::Uav } else { ResourceType::Srv } {
                return None;
            }
            match op.fields {
                Fields::Image { dim: 0..=2, d16: false, .. } if used.dwords == 8 => {}
                Fields::Buffer { format: None, lds: false, tfe: false, .. }
                    if used.dwords == 4
                        && tag as u8 == 11
                        && !op.name().contains("format")
                        && (tag < FED || op.name().starts_with("buffer_load_dword")) => {}
                _ => return None,
            }
            if !loads.contains(&(load, i)) {
                loads.push((load, i));
            }
        }
        if views.is_empty()
            || views.len() > super::host::VIEW_INPUTS
            || (0..views.len()).any(|i| !loads.iter().any(|l| l.1 == i))
        {
            return None;
        }
        // The unified planner has already excluded numeric uses of a
        // promoted descriptor. Require the same proof for list-only loads.
        // Do not change an SMEM address that also supplies data or a phi.
        if s.root_srvs.contains(&SLOT_TABLES) {
            let mut defs = std::collections::HashMap::new();
            for &((b, i), _) in &loads {
                let inst = &p.blocks[b].insts[i];
                for &(reg, v) in &inst.writes {
                    if matches!(reg, Reg::S(_)) && defs.insert(v, (b, i)).is_some() {
                        return None;
                    }
                }
            }
            for (b, block) in p.blocks.iter().enumerate() {
                if block.phis.iter().flat_map(|phi| &phi.args).any(|v| defs.contains_key(v)) {
                    return None;
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    for (_, v) in &inst.reads {
                        if let Some(&load) = defs.get(v)
                            && !r.descriptors.iter().any(|d| {
                                d.site == (b, i)
                                    && d.role != Role::Sampler
                                    && d.source == (Source::Loaded { load, first: 0 })
                            })
                        {
                            return None;
                        }
                    }
                }
            }
        }
        Some((views, loads))
    }

    pub(super) fn valid_shape(class: u32, shape: u8) -> bool {
        match class {
            BASE | UAV => matches!(shape, 1 | 2 | 4 | 11 | 0x81 | 0x82 | 0x84),
            FED => shape == 11,
            _ => false,
        }
    }

    fn start(n: &NativeProgram, count: usize) -> Option<u32> {
        let larp_shader::native::StageIo::Cs(cs) = &n.io else { return None };
        let end = n
            .layout
            .iter()
            .map(|p| u32::from(p.user_data).checked_add(p.sgprs))
            .try_fold(u32::from(cs.initialized_sgprs()), |max, end| Some(max.max(end?)))?;
        // Spilled programs are structure builders and have already been refused.
        (end.checked_add(count as u32)? <= emit::ROOT_SIGNATURE_DWORDS).then_some(end)
    }

    fn register_inputs(
        native: &mut NativeProgram,
        p: &mut Program,
        r: &mut Resources,
        count: usize,
        loads: Vec<(resource::Site, usize)>,
    ) -> Option<u32> {
        let first = start(native, count)?;
        let param = native.layout.len();
        native.layout.push(RootParam {
            root: RootType::Constants,
            user_data: first as u8,
            sgprs: count as u32,
            table_offset_dwords: 0,
            base_register: 0,
            slot: u8::MAX,
        });
        // Do not change spill classification by appending a synthetic input.
        if larp_shader::spill::is_spilled(native) {
            return None;
        }
        let next = p
            .inputs
            .iter()
            .map(|v| v.1.0)
            .chain(p.blocks.iter().flat_map(|b| {
                b.phis
                    .iter()
                    .map(|v| v.value.0)
                    .chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1.0)))
            }))
            .max()?
            .checked_add(1)?;
        // A retry (including implicit widening or lane pairing on Wave32)
        // rebuilds Resources from Program, sizing its SSA arrays from the
        // defined values. Define each word there too, outside all guest and
        // system inputs. Re-tracking an SMEM address from Constants then
        // yields a non-table address, which cannot pass the list fold.
        for i in 0..count as u32 {
            let value = Value(next.checked_add(i)?);
            let reg = Reg::S(native.stage.user_sgpr((first + i) as u8));
            if p.inputs.iter().any(|&(input, _)| input == reg) {
                return None;
            }
            p.inputs.push((reg, value));
            r.params.push((value, param, i));
        }
        // Give each fixed descriptor one distinct uniform b0 source. Lowering
        // owns user_at, shape/props, coherent flags, handle and offset semantics.
        // The resulting temporary list access is folded only after validating
        // every load's b0 provenance in fold_lists. No guest heap addressing.
        for ((b, i), ordinal) in loads {
            let at = &mut p.blocks[b].insts[i];
            let Fields::Smem {
                base: Operand::Scalar { code, .. },
                offset,
                soffset: Operand::Scalar { code: NULL, .. },
                ..
            } = &mut at.fields
            else {
                return None;
            };
            let v = Value(next + ordinal as u32);
            at.reads.iter_mut().find(|a| a.0 == Reg::S(*code))?.1 = v;
            *offset = 0;
            r.scalar.iter_mut().find(|x| x.0 == (b, i))?.1.dynamic = Some(v);
        }
        Some(first)
    }

    fn lower(c: &Container, n: &NativeProgram, s: &HostShader) -> Option<HostShader> {
        let mut p = larp_shader::spill::build(n).ok()?;
        let st = larp_shader::structure::structure(&p).ok()?;
        let mut r = resource::track(&p, &n.layout, n.stage, Some(&st)).ok()?;
        let io = larp_shader::io::raise(&p, n).ok()?;
        let (views, loads) = candidates(s, n, &p, &r)?;
        let mut native = n.clone();
        let first = register_inputs(&mut native, &mut p, &mut r, views.len(), loads)?;
        let mut out = emit::emit(c, &native, &p, &st, &io, &r).ok()?;
        if !out.packed_shifts
            || out.half_accesses != 0
            || !out.root_indexed_views.is_empty()
            || !out.promoted_table_srvs.is_empty()
            || !out.promoted_table_uavs.is_empty()
            || out.promoted_srvs != s.promoted_srvs
            || out.promoted_cbvs != s.promoted_cbvs
            || out.promoted_samplers != s.promoted_samplers
            || out.root_cbvs != s.root_cbvs
            || out.root_uavs != s.root_uavs
            || !out.half_views.is_empty()
            || out.samplers != s.samplers
            || out.static_samplers != s.static_samplers
            // A surviving table word that previously named a list offset
            // cannot silently become a guest handle. Already list-free
            // stages may still consume their unchanged original root word.
            || out.user_data.iter().any(|u| {
                u.root == RootType::Table
                    && views.iter().any(|v| v.slot == u.slot)
                    && (s.root_srvs.contains(&SLOT_TABLES) || !s.user_data.contains(u))
            })
            || out.lds_meetings != s.lds_meetings
            || out.constant_reads != s.constant_reads
        {
            return None;
        }
        for (i, view) in views.iter().enumerate() {
            let index = first + i as u32;
            let word = out.user_data.iter_mut().find(|u| u.index == index)?;
            if word.root != RootType::Constants || word.slot != u8::MAX || word.dword != i as u32 {
                return None;
            }
            *word = view.word(index);
        }
        let list = out.root_srvs.iter().position(|&v| v == SLOT_TABLES)?;
        out.root_srvs.remove(list);
        if out.root_srvs.iter().copied().ne(s.root_srvs.iter().copied().filter(|&v| v != SLOT_TABLES))
            || out.root_dwords() > emit::stage_root_cap(HwStage::Cs)
        {
            return None;
        }
        out.dxil = fold_lists(&out.dxil, first, views.len(), list)?;
        out.slot_views.clone_from(&s.slot_views);
        Some(out)
    }

    // Store a derived artifact, never a modified body under the base or
    // verified-output key. Both live and offline callers enter after selecting
    // the native translation, before making any root or PSO. The existing
    // DXIL shedding check retains variants that the base cache cannot reload.
    fn key(container: &[u8], base: &HostShader, settings: &[u8; 32]) -> CacheKey {
        static PASS: OnceLock<blake3::Hash> = OnceLock::new();
        let mut h = blake3::Hasher::new();
        h.update(PASS.get_or_init(|| super::inline_v2::legacy_pass()).as_bytes());
        h.update(emit::key::SOURCES_DIGEST.as_bytes());
        h.update(settings);
        h.update(blake3::hash(container).as_bytes());
        h.update(&crate::shader_cache::abi_digest(base));
        h.update(&base.dxil);
        CacheKey::for_version("shader.inline-compute", 1, h.finalize().as_bytes())
    }

    fn encode(k: &CacheKey, s: &HostShader) -> Option<Vec<u8>> {
        let mut body = Vec::new();
        body.extend(crate::shader_cache::abi_digest(s));
        body.push(u8::try_from(s.user_data.len()).ok()?);
        for u in &s.user_data {
            let root = match u.root {
                RootType::Constants => 0,
                RootType::Table => 1,
                RootType::Other(n) if n > 1 => n,
                _ => return None,
            };
            body.extend([u8::try_from(u.index).ok()?, u.slot]);
            body.extend(root.to_le_bytes());
            body.extend(u.dword.to_le_bytes());
        }
        body.extend(&s.dxil);
        let digest = blake3::keyed_hash(k.as_bytes(), &body);
        body.extend(digest.as_bytes());
        Some(body)
    }

    fn decode(k: &CacheKey, base: &HostShader, bytes: &[u8]) -> Option<HostShader> {
        let (body, digest) = bytes.split_at_checked(bytes.len().checked_sub(32)?)?;
        if blake3::keyed_hash(k.as_bytes(), body).as_bytes() != digest {
            return None;
        }
        let (abi, body) = body.split_at_checked(32)?;
        let (&count, data) = body.split_first()?;
        if count > 64 {
            return None;
        }
        let (words, code) = data.split_at_checked(usize::from(count) * 10)?;
        let c = Container::parse(code).ok()?;
        if c.size != code.len() || c.digest != emit::container_digest(code) {
            return None;
        }
        let mut s = base.clone();
        s.dxil = code.to_vec();
        s.root_srvs.retain(|&slot| slot != SLOT_TABLES);
        s.promoted_table_srvs.clear();
        s.promoted_table_uavs.clear();
        s.promoted_bundle = 0;
        s.raw_uav_shift_base = 0;
        s.packed_shifts = true;
        s.user_data.clear();
        for word in words.chunks_exact(10) {
            let root = match u32::from_le_bytes(word[2..6].try_into().ok()?) {
                0 => RootType::Constants,
                1 => RootType::Table,
                n => RootType::Other(n),
            };
            s.user_data.push(UserData {
                index: word[0].into(),
                slot: word[1],
                root,
                dword: u32::from_le_bytes(word[6..].try_into().ok()?),
            });
        }
        super::host::InlinePlan::decode(&s)?;
        (crate::shader_cache::abi_digest(&s) == abi).then_some(s)
    }

    // The synthetic SMEM base hides table_place from subsequent lowering.
    // Water's ray-ID check and the UINT tile classifiers need that place.
    // Keep all active per-program rules (including code patches, LanePairs
    // and WaveWide) on their original translation, even for a disk hit.
    fn excluded_program(container: &[u8], hash: &str) -> bool {
        matches!(hash, "2f03a2df10503cef" | "9991e29feaa26e3e" | "9a33a94e28209a2f")
            || emit::rules_for(container) != [0; 32]
    }

    pub(super) fn specialize(container: &[u8], hash: &str, base: &HostShader) -> Option<HostShader> {
        if !enabled()
            || !eligible(base)
            || excluded_program(container, hash)
            || crate::shader_replace::has(hash, "compute")
            || crate::shader_replace::heap_structures(hash)
            || emit::sites::listed(u64::from_str_radix(hash, 16).ok()?)
        {
            return None;
        }
        static CACHE: OnceLock<Option<Cache>> = OnceLock::new();
        let disk = super::blobs::dir()
            .and_then(|dir| CACHE.get_or_init(|| Cache::open(dir.join("inline-compute")).ok()).as_ref());
        let k = key(container, base, &crate::shader_cache::translation_settings());
        if let Some(cache) = disk
            && let Ok(bytes) = std::fs::read(cache.path_for(&k))
            && let Some(s) = decode(&k, base, &bytes)
        {
            return Some(s);
        }
        let c = Container::parse(container).ok()?;
        let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
        let [n] = programs.as_slice() else { return None };
        let out = larp_shader::structure::without_live_quads(|| lower(&c, n, base))?;
        super::host::InlinePlan::decode(&out)?;
        let bytes = encode(&k, &out)?;
        if decode(&k, base, &bytes).as_ref() != Some(&out) {
            return None;
        }
        if let Some(cache) = disk
            && let Err(e) = cache.store(&k, &bytes)
        {
            tracing::debug!(%e, "inline compute: could not store derived shader");
        }
        Some(out)
    }

    // The public emitter deliberately exposes no mutable Module. Specialize
    // only its own unabbreviated LLVM 3.7 records. No cached/replacement or
    // guest bitcode is parsed here. Unknown forms abandon the specialization.
    // Preserve value numbering, including forward and backward phi edges.
    #[derive(Default)]
    struct Bits {
        words: Vec<u32>,
        at: usize,
    }

    impl Bits {
        fn read(&mut self, n: usize) -> Option<u32> {
            let w = self.at / 32;
            let shift = self.at % 32;
            self.at += n;
            let mut v = self.words.get(w)? >> shift;
            if n + shift > 32 {
                v |= self.words.get(w + 1)? << (32 - shift)
            }
            Some(v & ((1 << n) - 1))
        }
        fn vbr(&mut self, n: usize) -> Option<u64> {
            let mut v = 0;
            for shift in (0..64).step_by(n - 1) {
                let b = self.read(n)?;
                let high = 1 << (n - 1);
                v |= u64::from(b & (high - 1)) << shift;
                if b < high {
                    return Some(v);
                }
            }
            None
        }
        fn write(&mut self, n: usize, v: u32) {
            let w = self.at / 32;
            let shift = self.at % 32;
            self.at += n;
            if w == self.words.len() {
                self.words.push(0)
            }
            self.words[w] |= v << shift;
            if n + shift > 32 {
                self.words.push(v >> (32 - shift))
            }
        }
        fn put(&mut self, n: usize, mut v: u64) {
            let high = 1 << (n - 1);
            while v >= high {
                self.write(n, (v & (high - 1) | high) as u32);
                v >>= n - 1;
            }
            self.write(n, v as u32);
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum ValueKind {
        Unknown,
        Int(u32),
        UserBinding,
        UserHandle,
        Row(u32),
        Token(u32),
        Shifted(usize),
        Address(usize),
        TableBinding,
        TableCreated,
        TableHandle,
        Loaded(usize),
    }

    #[derive(Default)]
    struct Fold {
        // Type indices are absolute. Instructions reference prior SSA
        // values by distance; function calls carry an explicit function type.
        void: Option<usize>,
        types: Vec<Option<usize>>,
        values: Vec<ValueKind>,
        int32: Option<usize>,
        ty: usize,
        zero: Option<usize>,
        list: usize,
        first: u32,
        count: usize,
        read: u64,
        removed: bool,
        raw_load: Option<usize>,
        live_calls: Vec<usize>,
        phi_inputs: Vec<usize>,
        flags: Option<usize>,
        skip_function: Option<usize>,
        clear_raw: Option<usize>,
    }

    impl Fold {
        fn record(&mut self, block: u64, code: &mut u64, args: &mut Vec<u64>) -> Option<()> {
            use ValueKind::*;
            match (block, *code) {
                (8, 7 | 8) => self.values.push(Unknown),
                (17, 1 | 19) => {}
                (17, ty) => {
                    if ty == 2 {
                        self.void = Some(self.types.len())
                    }
                    if ty == 7 && args == &[32] {
                        self.int32 = Some(self.types.len())
                    }
                    self.types.push(if ty == 21 { Some(*args.get(1)? as usize) } else { None });
                }
                (11, 1) => self.ty = *args.first()? as usize,
                (11, kind) => {
                    let value = match kind {
                        4 => {
                            let raw = args[0];
                            let k = (raw >> 1) as u32;
                            if raw == 0 && Some(self.ty) == self.int32 {
                                self.zero = Some(self.values.len())
                            }
                            Int(if raw & 1 == 0 { k } else { k.wrapping_neg() })
                        }
                        7 if args.len() == 4 => {
                            let fields = args.iter().map(|&i| self.values[i as usize]).collect::<Vec<_>>();
                            match &fields[..] {
                                [Int(0), Int(0), Int(emit::USER_DATA_SPACE), Int(2)] => UserBinding,
                                [Int(252), Int(252), Int(emit::ROOT_CBV_SPACE), Int(0)] => TableBinding,
                                _ => Unknown,
                            }
                        }
                        _ => Unknown,
                    };
                    self.values.push(value);
                }
                (12, _) => {
                    let callee = if *code == 34 {
                        Some(self.values.len().checked_sub(args[3] as usize)?)
                    } else {
                        None
                    };
                    self.instruction(code, args)?;
                    if let Some(f) = callee
                        && *code == 34
                    {
                        self.live_calls.push(f);
                        if self.skip_function.is_some_and(|i| f > i) {
                            args[3] += 1
                        }
                    }
                }
                _ => {}
            }
            Some(())
        }

        // Replacing a definition with an integer identity is safe only if
        // every use is also folded. Check actual value operands, excluding
        // literal indices, types and block labels (see bitcode::Module).
        fn check_uses(&mut self, code: u64, a: &[u64]) -> Option<()> {
            use ValueKind::*;
            let id = self.values.len();
            let operands = match code {
                1 | 10 => return Some(()),
                11 if a.len() == 1 => return Some(()),
                11 => 2..3,
                2 | 28 | 38 | 44 => 0..2,
                3 | 20 | 26 => 0..1,
                29 | 46 => 0..3,
                34 => 3..a.len(),
                43 => 2..a.len(),
                16 => {
                    // Phi operands are signed distances and can refer to
                    // later instructions. Check them at the end of the body.
                    for &rel in a.get(1..)?.iter().step_by(2) {
                        let n = (rel >> 1) as usize;
                        self.phi_inputs.push(if rel & 1 == 0 {
                            id.checked_sub(n)?
                        } else {
                            id.checked_add(n)?
                        });
                    }
                    return Some(());
                }
                _ => return None,
            };
            let arg = |i| self.values.get(id.checked_sub(*a.get(i)? as usize)?);
            for i in operands {
                let expected = match arg(i)? {
                    TableBinding => 217,
                    TableCreated => 216,
                    TableHandle => 139,
                    Loaded(_) if code == 26 && a.get(1) == Some(&0) => continue,
                    Loaded(_) => return None,
                    _ => continue,
                };
                if code != 34
                    || i != 5
                    || !matches!(arg(4)?, Int(op) if *op == expected)
                    || self.types.get(*a.get(2)? as usize)?.as_ref()? == &self.void?
                {
                    return None;
                }
            }
            Some(())
        }

        fn instruction(&mut self, code: &mut u64, a: &mut Vec<u64>) -> Option<()> {
            use ValueKind::*;
            self.check_uses(*code, a)?;
            let id = self.values.len();
            let abs = |k: usize| id.checked_sub(*a.get(k)? as usize);
            let arg = |k| self.values.get(abs(k)?).copied();
            let mut copy = None;
            let value = match *code {
                1 | 10 | 11 | 44 => return Some(()),
                2 => match (arg(0)?, arg(1)?, a[2]) {
                    (Token(_), Int(5), 8) => Shifted(abs(0)?),
                    (Shifted(i), Int(2), 7) => Address(i),
                    (v, Int(0), 0) => v,
                    _ => Unknown,
                },
                26 => match arg(0)? {
                    Row(row) if a[1] < 4 => Token(row.checked_mul(4)?.checked_add(a[1] as u32)?),
                    Loaded(i) if a[1] == 0 => {
                        let Token(index) = self.values[i] else { return None };
                        let ordinal = index.checked_sub(self.first)? as usize;
                        if ordinal >= self.count {
                            return None;
                        }
                        self.read |= 1 << ordinal;
                        copy = Some(i);
                        Unknown
                    }
                    Loaded(_) => return None,
                    _ => Unknown,
                },
                34 => {
                    if self.types.get(a[2] as usize)?.as_ref()? == &self.void? {
                        return Some(());
                    }
                    match arg(4)? {
                        Int(217) => match arg(5)? {
                            TableBinding => {
                                copy = self.zero;
                                TableCreated
                            }
                            UserBinding => UserBinding,
                            _ => Unknown,
                        },
                        Int(216) => match arg(5)? {
                            TableCreated => {
                                copy = self.zero;
                                TableHandle
                            }
                            UserBinding => UserHandle,
                            _ => Unknown,
                        },
                        Int(59) if matches!(arg(5)?, UserHandle) => {
                            let Int(row) = arg(6)? else { return None };
                            Row(row)
                        }
                        Int(139) if matches!(arg(5)?, TableHandle) => {
                            self.raw_load = Some(abs(3)?);
                            let Address(i) = arg(6)? else { return None };
                            if !matches!(arg(8)?, Int(1)) {
                                return None;
                            }
                            copy = self.zero;
                            Loaded(i)
                        }
                        _ => Unknown,
                    }
                }
                3 | 16 | 20 | 28 | 29 | 38 | 43 | 46 => Unknown,
                _ => return None,
            };
            if let Some(src) = copy {
                // Dead handle/load definitions become integer identities.
                // The sole live operation is the original b0 extract.
                *code = 2;
                *a = vec![(id - src) as u64, (id - self.zero?) as u64, 0];
            }
            self.values.push(value);
            Some(())
        }

        fn strip_srv(&mut self, records: &mut [(u64, Vec<u64>)]) -> Option<()> {
            let Some(pos) = records.iter().position(|(k, a)| {
                *k == 4 && a.iter().copied().eq(b"dx.resources".iter().copied().map(u64::from))
            }) else {
                return Some(());
            };
            let root = *records.get(pos + 1)?.1.first()? as usize;
            let srvs = (*records.get(root)?.1.first()? as usize).checked_sub(1)?;
            let id = *records.get(srvs)?.1.get(self.list)?;
            // A positional match alone could silently strip an unrelated
            // SRV if the emitter ever changes its metadata ordering.
            let (3, srv) = records.get((id as usize).checked_sub(1)?)? else { return None };
            let i32_field = |i: usize| {
                let md = (*srv.get(i)? as usize).checked_sub(1)?;
                let (2, value) = records.get(md)? else { return None };
                let &[ty, id] = value.as_slice() else { return None };
                if ty as usize != self.int32? {
                    return None;
                }
                let ValueKind::Int(n) = self.values.get(id as usize)? else { return None };
                Some(*n)
            };
            if srv.len() != 9
                || i32_field(0)? as usize != self.list
                || i32_field(3)? != emit::ROOT_CBV_SPACE
                || i32_field(4)? != u32::from(SLOT_TABLES)
                || i32_field(5)? != 1
                || i32_field(6)? != 11
            {
                return None;
            }
            let entries = &mut records.get_mut(srvs)?.1;
            entries.remove(self.list);
            if entries.is_empty() {
                records[root].1[0] = 0;
            } else {
                let tail = entries[self.list..].to_vec();
                let mut previous = *records.get((id as usize).checked_sub(1)?)?.1.first()?;
                for next in tail {
                    let cur = records.get_mut((next as usize).checked_sub(1)?)?.1.first_mut()?;
                    std::mem::swap(cur, &mut previous);
                }
            }
            let pos = records.iter().position(|(k, a)| {
                *k == 4 && a.iter().copied().eq(b"dx.entryPoints".iter().copied().map(u64::from))
            })?;
            let entry = records[pos + 1].1[0] as usize;
            let props = (records[entry].1[4] as usize).checked_sub(1)?;
            let flags = (records[props].1[1] as usize).checked_sub(1)?;
            self.flags = Some(records[flags].1[1] as usize);
            self.removed = true;
            Some(())
        }

        fn block(&mut self, input: &mut Bits, out: &mut Bits, block: u64, width: usize) -> Option<()> {
            let mut metadata = Vec::new();
            loop {
                match input.read(width)? {
                    0 => break,
                    1 if block == 8 => {
                        let kind = input.vbr(8)?;
                        let bits = input.vbr(4)? as usize;
                        if !(2..=8).contains(&bits) {
                            return None;
                        }
                        input.at = input.at.next_multiple_of(32);
                        let end = input.at + 32 + input.words.get(input.at / 32)?.to_owned() as usize * 32;
                        input.at += 32;
                        out.write(width, 1);
                        out.put(8, kind);
                        out.put(4, bits as u64);
                        out.at = out.at.next_multiple_of(32);
                        let size = out.words.len();
                        out.words.push(0);
                        out.at += 32;
                        // Deleting the final use of rawBufferLoad also deletes
                        // its declaration. Fill the vacated ID before the first
                        // constant so only later callee and symbol IDs move.
                        if kind == 11 && self.skip_function.is_some() {
                            out.record(bits, 1, &[self.int32? as u64]);
                            out.record(bits, 4, &[0]);
                        }
                        self.block(input, out, kind, bits)?;
                        if input.at != end {
                            return None;
                        }
                        out.words[size] = (out.words.len() - size - 1) as u32;
                    }
                    3 => {
                        let mut code = input.vbr(6)?;
                        let n = input.vbr(6)? as usize;
                        if n > input.words.len() * 6 {
                            return None;
                        }
                        let mut args = (0..n).map(|_| input.vbr(6)).collect::<Option<Vec<_>>>()?;
                        if block == 15 {
                            metadata.push((code, args));
                        } else {
                            let id = self.values.len();
                            self.record(block, &mut code, &mut args)?;
                            if block == 8 && code == 8 && Some(id) == self.skip_function {
                                continue;
                            }
                            if block == 14
                                && code == 1
                                && let Some(f) = self.skip_function
                            {
                                if args[0] == f as u64 {
                                    continue;
                                }
                                if args[0] > f as u64 {
                                    args[0] -= 1
                                }
                            }
                            if block == 11 && code == 4 && Some(id) == self.clear_raw {
                                // Signed VBR carries the magnitude starting at bit 1.
                                // Do not modify potentially shared numeric constants.
                                if args[0] & (1 << 21) != 0 {
                                    return None;
                                }
                                args[0] &= !(1 << 5);
                            }
                            out.record(width, code, &args);
                        }
                    }
                    _ => return None,
                }
            }
            if block == 12 {
                for &id in &self.phi_inputs {
                    use ValueKind::*;
                    if matches!(self.values.get(id)?, TableBinding | TableCreated | TableHandle | Loaded(_)) {
                        return None;
                    }
                }
            }
            if block == 15 {
                self.strip_srv(&mut metadata)?;
                for (code, a) in metadata {
                    out.record(width, code, &a)
                }
            }
            input.at = input.at.next_multiple_of(32);
            out.write(width, 0);
            out.at = out.at.next_multiple_of(32);
            Some(())
        }
    }

    impl Bits {
        fn record(&mut self, width: usize, code: u64, args: &[u64]) {
            self.write(width, 3);
            self.put(6, code);
            self.put(6, args.len() as u64);
            for &v in args {
                self.put(6, v)
            }
        }
    }

    fn fold_lists(dxil: &[u8], first: u32, count: usize, list: usize) -> Option<Vec<u8>> {
        let c = Container::parse(dxil).ok()?;
        let shader = c.part(FourCC::DXIL)?;
        let psv = c.part(FourCC::PSV0)?;
        let word = |b: &[u8]| u32::from_le_bytes(b[..4].try_into().unwrap());
        if shader.offset + 8 + shader.data.len() != dxil.len()
            || shader.data.len() < 36
            || shader.data[24..28] != *b"BC\xc0\xde"
            || psv.data.len() < 60
            || word(psv.data) != 48
            || word(&psv.data[56..]) != 24
        {
            return None;
        }
        let mut input = Bits { words: shader.data[24..].chunks_exact(4).map(word).collect(), at: 32 };
        if input.read(2)? != 1 || input.vbr(8)? != 8 || input.vbr(4)? != 3 {
            return None;
        }
        input.at = 96;
        let mut out = Bits { words: input.words[..3].to_vec(), at: 96 };
        let mut fold = Fold { first, count, list, ..Fold::default() };
        fold.block(&mut input, &mut out, 8, 3)?;
        if input.at != input.words.len() * 32 || !fold.removed || fold.read != (1u64 << count) - 1 {
            return None;
        }
        let n = word(&psv.data[52..]);
        let skip_function = fold.raw_load.filter(|f| !fold.live_calls.contains(f));
        let bound_raw =
            psv.data[60..].chunks_exact(24).take(n as usize).filter(|b| matches!(word(b), 4 | 7)).count();
        let clear_raw = (bound_raw == 1).then_some(fold.flags?);
        if skip_function.is_some() || clear_raw.is_some() {
            input.at = 96;
            out.words.truncate(3);
            out.at = 96;
            Fold { first, count, list, skip_function, clear_raw, ..Fold::default() }
                .block(&mut input, &mut out, 8, 3)?;
        }
        out.words[2] = (out.words.len() - 3) as u32;
        let binding = psv.data[60..].chunks_exact(24).take(n as usize).position(|b| {
            word(b) == 4 && word(&b[4..]) == emit::ROOT_CBV_SPACE && word(&b[8..]) == u32::from(SLOT_TABLES)
        })?;
        let cut = psv.offset + 8 + 60 + 24 * binding;
        let mut bytes = dxil[..cut].to_vec();
        bytes.extend_from_slice(&dxil[cut + 24..shader.offset + 8 + 24]);
        for v in out.words {
            bytes.extend(v.to_le_bytes())
        }
        let mut set = |at: usize, n: usize| bytes[at..at + 4].copy_from_slice(&(n as u32).to_le_bytes());
        for (i, part) in c.parts.iter().enumerate().filter(|(_, p)| p.offset > cut) {
            set(32 + 4 * i, part.offset - 24);
        }
        set(psv.offset + 4, psv.data.len() - 24);
        set(psv.offset + 8 + 52, n as usize - 1);
        let len = out.at / 8;
        set(shader.offset - 24 + 4, 24 + len);
        set(shader.offset - 24 + 12, (24 + len) / 4);
        set(shader.offset - 24 + 28, len);
        set(24, shader.offset + 8 + len);
        let digest = emit::container_digest(&bytes);
        bytes[4..20].copy_from_slice(&digest);
        Some(bytes)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use larp_shader::native::{ComputeIo, StageIo, UsedResource};

        fn fixture(wave64: bool) -> NativeProgram {
            // An image_load through the SRV in s6, then a raw UAV store
            // through s4. Both descriptor loads are direct, no joins.
            let words: [u32; 13] = [
                0xbe85_0380,
                0xbe87_0380,
                0xf408_0202,
                125 << 25,
                0xf40c_0403,
                125 << 25,
                0x7e02_0200,
                0x7e04_0201,
                0xf000_0108,
                0x0004_0001,
                0xe070_0000,
                0x8002_0000,
                0xbf81_0000,
            ];
            let root = |slot, user_data, sgprs, root| RootParam {
                root,
                table_offset_dwords: 0,
                sgprs,
                base_register: 0,
                user_data,
                slot,
            };
            let used = |slot, user_data, dwords, kind| UsedResource {
                kind,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords,
                user_data,
                slot,
            };
            NativeProgram {
                stage: HwStage::Cs,
                wave64,
                vgprs: 8,
                layout: vec![
                    root(0, 0, 4, RootType::Constants),
                    root(1, 4, 1, RootType::Table),
                    root(2, 6, 1, RootType::Table),
                ],
                used: vec![used(1, 4, 4, ResourceType::Uav), used(2, 6, 8, ResourceType::Srv)],
                io: StageIo::Cs(ComputeIo { rsrc2: 7 << 1, threads: [64, 1, 1] }),
                code: words.into_iter().flat_map(u32::to_le_bytes).collect(),
            }
        }

        const EMPTY: Container<'static> =
            Container { digest: [0; 16], version: (0, 0), size: 0, parts: Vec::new(), raw: &[] };

        fn base(n: &NativeProgram) -> (HostShader, Program, Resources) {
            let p = larp_shader::spill::build(n).unwrap();
            let st = larp_shader::structure::structure(&p).unwrap();
            let r = resource::track(&p, &n.layout, n.stage, Some(&st)).unwrap();
            let io = larp_shader::io::raise(&p, n).unwrap();
            (emit::emit(&EMPTY, n, &p, &st, &io, &r).unwrap(), p, r)
        }

        #[test]
        fn inline_compute_water_resolve_keeps_static_ray_id_and_radiance_places() {
            // The fallback taps and integer ray-ID view both depend on
            // table_place. Even an otherwise ordinary CS must be excluded.
            assert!(!excluded_program(EMPTY.raw, "0000000000000000"));
            assert!(excluded_program(EMPTY.raw, "9a33a94e28209a2f"));
        }

        fn retrack_wave_form(lane_pairs: bool) {
            let mut n = fixture(true);
            let StageIo::Cs(cs) = &mut n.io else { unreachable!() };
            cs.rsrc2 |= 1 << 7; // s7 is the group X id, never an inline input.
            // v_cmpx_gt_u32 s0, v0 and s_cbranch_execz over the UAV
            // store. LanePairs widens this skip, WaveWide starts unseeded.
            let skip = [0x7da8_0000u32, 0xbf88_0002];
            n.code.splice(40..40, skip.into_iter().flat_map(u32::to_le_bytes));
            let (s, mut p, mut r) = base(&n);
            let (views, loads) = candidates(&s, &n, &p, &r).unwrap();
            let first = register_inputs(&mut n, &mut p, &mut r, views.len(), loads).unwrap();
            assert_eq!(first, 8);
            // Reproduce lane_pairs' seed and widen_loop's initial pass.
            // These re-trace the altered Program without the original r.params.
            let mut wide = std::collections::HashSet::new();
            if lane_pairs {
                let st = larp_shader::structure::structure(&p).unwrap();
                wide.extend((0..p.blocks.len()).filter(|&b| st.wave_any[b].is_some()));
                assert!(!wide.is_empty());
            }
            let st = larp_shader::structure::structure_wide(&p, &wide).unwrap();
            let retracked = resource::track(&p, &n.layout, n.stage, Some(&st)).unwrap();
            for (i, &param) in r.params.iter().rev().take(views.len()).rev().enumerate() {
                assert!(p.inputs.contains(&(Reg::S(first as u8 + i as u8), param.0)));
                assert!(retracked.params.contains(&param));
            }
            assert!(retracked.scalar.iter().any(|(_, a)| a.param == resource::MEMORY));
            assert!(candidates(&s, &n, &p, &retracked).is_none());
        }

        #[test]
        fn inline_compute_lane_pairs_retracking_refuses_non_table_inputs() {
            retrack_wave_form(true);
        }

        #[test]
        fn inline_compute_wave_wide_retracking_refuses_non_table_inputs() {
            retrack_wave_form(false);
        }

        #[test]
        fn inline_compute_fold_refuses_unexpected_list_handle_consumers() {
            use ValueKind::*;
            // Relative IDs for one callee, two opcodes and the list handle.
            let mut fold = Fold {
                types: vec![Some(1), Some(0)],
                void: Some(0),
                values: vec![Unknown, Int(139), Int(66), TableHandle],
                ..Fold::default()
            };
            assert!(fold.check_uses(34, &[0, 1 << 15, 0, 4, 3, 1]).is_some());
            for mut call in [
                vec![0, 1 << 15, 0, 4, 2, 1],    // unexpected dx.op
                vec![0, 1 << 15, 1, 4, 2, 1],    // void call
                vec![0, 1 << 15, 0, 4, 3, 4, 1], // wrong argument
            ] {
                assert!(fold.instruction(&mut 34, &mut call).is_none());
            }
            assert!(fold.instruction(&mut 29, &mut vec![4, 1, 4]).is_none());
        }

        #[test]
        fn inline_compute_fold_verifies_the_srv_space_and_register_before_removal() {
            let named = |name: &[u8]| (4, name.iter().copied().map(u64::from).collect::<Vec<_>>());
            // MD nodes use one-based references. Named nodes and the SSA
            // value in an MD_VALUE record use zero-based IDs.
            let records = vec![
                (2, vec![1, 0]),
                (2, vec![1, 1]),
                (2, vec![1, 2]),
                (2, vec![1, 3]),
                (2, vec![1, 4]),
                (3, vec![1, 0, 0, 2, 3, 4, 5, 1, 0]),
                (3, vec![6]),
                (3, vec![7, 0, 0, 0]),
                (3, vec![1, 2]),
                (3, vec![0, 0, 0, 0, 9]),
                named(b"dx.resources"),
                (10, vec![7]),
                named(b"dx.entryPoints"),
                (10, vec![9]),
            ];
            for (space, slot, valid) in [
                (emit::ROOT_CBV_SPACE, 252, true),
                (emit::ROOT_CBV_SPACE + 1, 252, false),
                (emit::ROOT_CBV_SPACE, 251, false),
            ] {
                let mut fold = Fold {
                    int32: Some(1),
                    values: [0, space, slot, 1, 11].map(ValueKind::Int).to_vec(),
                    ..Fold::default()
                };
                let mut md = records.clone();
                assert_eq!(fold.strip_srv(&mut md).is_some(), valid);
                assert_eq!(fold.removed, valid);
                if !valid {
                    assert_eq!(md, records)
                }
            }
        }

        #[test]
        fn inline_compute_rejects_joined_dynamic_half_and_spilled_sources() {
            let mut n = fixture(false);
            let (mut s, p, mut r) = base(&n);
            let original = r.descriptors[0].source.clone();
            r.descriptors[0].source = Source::Phi { block: 0, args: vec![original.clone(); 2] };
            assert!(candidates(&s, &n, &p, &r).is_none());
            r.descriptors[0].source = original;
            r.scalar[0].1.dynamic = Some(Value(0));
            assert!(candidates(&s, &n, &p, &r).is_none());
            r.scalar[0].1.dynamic = None;
            r.waterfall.loads.push(r.scalar[0].0);
            assert!(candidates(&s, &n, &p, &r).is_none());
            r.waterfall.loads.clear();
            s.half_views.push((1, 0));
            assert!(!eligible(&s));
            s.half_views.clear();
            n.layout[2].user_data = 16;
            assert!(candidates(&s, &n, &p, &r).is_none());
            assert!(!emit::with_promote_cbvs_disabled(enabled));
        }

        #[test]
        fn inline_compute_listed_raw_srv_keeps_fed_offsets_and_bounded_uav() {
            let mut n = fixture(false);
            n.used[1].dwords = 4;
            // s_load_dwordx4 s[16:19] followed by buffer_load_dword.
            for (i, word) in [(4, 0xf408_0403u32), (8, 0xe030_0000), (9, 0x8004_0000)] {
                n.code[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
            }
            let (_, p, mut r) = base(&n);
            // Suppress the original promotions to exercise an actual listed
            // translation without changing any process-wide emitter switches.
            for (_, addr) in &mut r.scalar {
                addr.dynamic = Some(Value(0));
            }
            let st = larp_shader::structure::structure(&p).unwrap();
            let io = larp_shader::io::raise(&p, &n).unwrap();
            let s = emit::emit(&EMPTY, &n, &p, &st, &io, &r).unwrap();
            assert!(s.root_srvs.contains(&SLOT_TABLES));
            let out = lower(&EMPTY, &n, &s).expect("both listed views converted");
            assert!(!out.root_srvs.contains(&SLOT_TABLES));
            let plan = super::super::host::InlinePlan::decode(&out).unwrap();
            assert!(plan.views[0].fed && !plan.views[1].fed);
            assert_eq!(plan.views[1].kind, ResourceType::Uav);
            if let Some(path) = emit::validator::Validator::default_path() {
                emit::validator::Validator::load(Some(&path))
                    .unwrap()
                    .validate(&mut out.dxil.clone())
                    .unwrap();
            }
        }

        #[test]
        fn inline_compute_lean_retry_keeps_the_original_list_contract() {
            let n = fixture(false);
            let s = base(&n).0;
            let out = lower(&EMPTY, &n, &s).unwrap();
            assert!(super::super::host::InlinePlan::decode(&out).is_some());
            let lean = emit::with_promote_cbvs_disabled(|| {
                assert!(!enabled());
                base(&n).0
            });
            assert!(lean.root_srvs.contains(&SLOT_TABLES) && !lean.has_promotions());
            assert!(super::super::host::InlinePlan::decode(&lean).is_none());
            assert!(s == base(&n).0);
        }

        #[test]
        fn inline_compute_cache_separates_derived_shader_and_checks_abi() {
            let n = fixture(false);
            let s = base(&n).0;
            let out = lower(&EMPTY, &n, &s).unwrap();
            let k = key(b"container", &s, &[0; 32]);
            let pipeline_key = |v: &HostShader| super::super::blobs::name("compute", b"root", &[&v.dxil], "");
            assert_ne!(pipeline_key(&s), pipeline_key(&out));
            assert_eq!(pipeline_key(&s), pipeline_key(&base(&n).0));
            let legacy = CacheKey::for_version("shader.dxil", 2, b"container");
            assert_ne!(k, legacy);
            assert_ne!(k, key(b"container", &s, &[1; 32]));
            assert_ne!(crate::shader_cache::abi_digest(&s), crate::shader_cache::abi_digest(&out));
            let mut bytes = encode(&k, &out).unwrap();
            assert_eq!(decode(&k, &s, &bytes), Some(out));
            assert_eq!(decode(&legacy, &s, &bytes), None);
            bytes[33] ^= 1;
            assert!(decode(&k, &s, &bytes).is_none());
        }

        #[test]
        #[ignore = "requires a local created-shaders.bin, D3D12 device and DXIL validator"]
        fn inline_compute_offline_native_corpus() {
            use std::sync::{Mutex, Once};

            #[derive(Default, Debug)]
            struct Report {
                tested: usize,
                untranslated: usize,
                replacements: usize,
                candidates: usize,
                unchanged: usize,
                converted: usize,
                writes: usize,
                lists: usize,
            }

            // Follow preparation in the application. The adapter and its
            // descriptor heap limit must be known before the first emission.
            let device = crate::shader_cache::pipeline_host().unwrap();
            crate::shader_replace::open().unwrap();
            let bytes = std::fs::read(std::env::var_os("LARP_INLINE_TEST_CONTAINERS").unwrap()).unwrap();
            assert_eq!(&bytes[..8], b"VICPSHD1");
            let mut tail = &bytes[8..];
            let mut records = Vec::new();
            while !tail.is_empty() {
                let size = u32::from_le_bytes(tail[..4].try_into().unwrap()) as usize;
                let (container, rest) = tail[4..].split_at(size);
                tail = rest;
                records.push(container);
            }
            let on = enabled();
            println!("records={} inline={on} wave32={}", records.len(), emit::host_uses_wave32());
            let pending = Mutex::new(records.into_iter());
            let reports = [Mutex::new(Report::default()), Mutex::new(Report::default())];
            let compare_live = Once::new();
            let worker = || {
                let mut validator =
                    emit::validator::Validator::load(emit::validator::Validator::default_path().as_deref())
                        .unwrap();
                loop {
                    let Some(bytes) = pending.lock().unwrap().next() else { break };
                    if emit::translation_stage(bytes) != Ok(HwStage::Cs) {
                        continue;
                    }
                    let hex = blake3::hash(bytes).to_hex();
                    let hash = &hex[..16];
                    let by_hash = emit::rules_for(bytes) != [0; 32];
                    // Check the recorded examples even when a replacement
                    // takes precedence over the native program on this GPU.
                    if matches!(hash, "9a33a94e28209a2f" | "804b342cb4b9d1e9" | "0a5ecfee6b79e13b") {
                        assert!(by_hash && excluded_program(bytes, hash), "{hash}");
                        println!("CS {hash} retains its hash-specific lowering");
                    }
                    let report = &reports[usize::from(by_hash)];
                    {
                        let mut r = report.lock().unwrap();
                        r.tested += 1;
                        if r.tested.is_multiple_of(500) {
                            println!("CS by_hash={by_hash} {r:?}");
                        }
                    }
                    if crate::shader_replace::has(hash, "compute") {
                        report.lock().unwrap().replacements += 1;
                        continue;
                    }
                    let Ok(s) = crate::shader_cache::warm_container(bytes) else {
                        report.lock().unwrap().untranslated += 1;
                        continue;
                    };
                    if !eligible(&s) {
                        continue;
                    }
                    report.lock().unwrap().candidates += 1;
                    let out = super::super::shader_for_preparation(bytes, hash, Ok(s.clone())).unwrap();
                    // Validate both paths, including programs retained because
                    // of hash-specific rules, retries or an incomplete proof.
                    if let Err(e) = validator.validate(&mut out.dxil.clone()) {
                        eprintln!("CS {hash} inline={} DXIL validation failed: {e}", out != s);
                        continue;
                    }
                    if let Err(e) = device.compute_pipeline(&out) {
                        eprintln!("CS {hash} inline={} pipeline creation failed: {e}", out != s);
                        continue;
                    }
                    if out == s {
                        report.lock().unwrap().unchanged += 1;
                        continue;
                    }
                    assert!(on && !by_hash && out.user_data.iter().any(|u| tagged(u.root)), "{hash}");
                    compare_live.call_once(|| {
                        let live = super::super::shader("compute", bytes);
                        let t = live.translated().unwrap();
                        assert!(t.plan().inline.is_some() && !t.plan().lists);
                        assert_eq!(
                            crate::shader_cache::abi_digest(&t.host),
                            crate::shader_cache::abi_digest(&out)
                        );
                        assert!(live.dxil_bytes(false, false).unwrap().as_ref() == out.dxil);
                        let old = super::super::blobs::name("compute", b"", &[&s.dxil], "");
                        let new = super::super::blobs::name("compute", b"", &[&out.dxil], "");
                        println!("CS {hash} base={old} inline={new}");
                        assert_ne!(old, new);
                    });
                    let k = key(bytes, &s, &[0; 32]);
                    assert!(decode(&k, &s, &encode(&k, &out).unwrap()).as_ref() == Some(&out), "{hash}");
                    assert!(out.root_dwords() <= 64);
                    let mut r = report.lock().unwrap();
                    r.converted += 1;
                    r.writes += usize::from(!s.promoted_table_uavs.is_empty());
                    r.lists += usize::from(s.root_srvs.contains(&SLOT_TABLES));
                }
            };
            std::thread::scope(|scope| {
                for _ in 0..std::thread::available_parallelism().map_or(1, usize::from).min(6) {
                    std::thread::Builder::new().stack_size(16 << 20).spawn_scoped(scope, worker).unwrap();
                }
            });
            let [plain, rules] = reports.map(|r| r.into_inner().unwrap());
            println!("CS plain {plain:?}\nCS by_hash {rules:?}");
            assert!(plain.tested > 0 && plain.candidates > 0);
            for r in [&plain, &rules] {
                assert_eq!(r.unchanged + r.converted, r.candidates);
            }
            assert_eq!(plain.writes > 0, on);
            assert_eq!(rules.converted, 0);
        }

        #[test]
        fn inline_compute_dxil_is_valid_and_has_no_list_or_bundle() {
            for wave64 in [false, true] {
                let n = fixture(wave64);
                let (s, p, r) = base(&n);
                assert!(
                    candidates(&s, &n, &p, &r).is_some(),
                    "{:?} {:?} {r:?}",
                    s.promoted_table_srvs,
                    s.promoted_table_uavs
                );
                let out = lower(&EMPTY, &n, &s).expect("inline lowering");
                assert!(out.promoted_table_srvs.is_empty() && out.promoted_table_uavs.is_empty());
                assert!(!out.root_srvs.contains(&SLOT_TABLES));
                assert_eq!(out.user_data.iter().filter(|u| tagged(u.root)).count(), 2);
                assert_ne!(s.dxil, out.dxil);
                assert!(out.root_dwords() <= 64);
                let path = emit::validator::Validator::default_path();
                if path.is_some() {
                    emit::validator::Validator::load(path.as_deref())
                        .unwrap()
                        .validate(&mut out.dxil.clone())
                        .expect("inline DXIL");
                }
            }
        }
    }
}

pub(crate) mod inline_v2;

/// A translated shader and the console resources its code reads.
pub(crate) struct Translated {
    pub(crate) host: larp_shader::emit::HostShader,
    pub(crate) used: Vec<larp_shader::UsedResource>,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]);
    /// true when its code is not known.
    pub(crate) stores_by_address: bool,
    /// Whether it can store to textures through unordered access
    /// ([`stores_images`]); true when its code is not known.
    pub(crate) stores_images: bool,
    /// A compute program's thread-group size on the console (`numthreads`;
    /// a host group runs one console group, whatever its own size).
    pub(crate) threads: Option<[u32; 3]>,
    /// Its code is a replacement's (`crate::shader_replace`), not the translation's.
    pub(crate) replaced: bool,
    /// Host DXIL bytecode; shed after warmup ([`shed_dxil`]) and reloaded from the on-disk shader cache on demand.
    dxil: Mutex<Option<Arc<[u8]>>>,
    plan: OnceLock<Arc<host::Plan>>,
}

impl Translated {
    /// Moves `host.dxil` into the sheddable slot and records its bytes in `KEPT`.
    fn store_dxil(&mut self) {
        let bytes: Arc<[u8]> = Arc::from(std::mem::take(&mut self.host.dxil));
        let len = bytes.len() as u64;
        *self.dxil.lock().unwrap_or_else(|e| e.into_inner()) = Some(bytes);
        KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        KEPT[3].fetch_add(len, std::sync::atomic::Ordering::Relaxed);
    }
    /// Returns the shared binding plan computed once for this translation.
    pub(crate) fn plan(&self) -> Arc<host::Plan> {
        Arc::clone(self.plan.get_or_init(|| Arc::new(host::Plan::of(self))))
    }
}

impl Shader {
    /// Returns whether this compute shader has a spilled user-data table
    /// (console ray-tracing structure builder), caching the result (#1700).
    pub(crate) fn is_builder_spilled(&self) -> bool {
        *self.builder_spilled.get_or_init(|| {
            use larp_shader::{Container, FourCC};
            if self.stage != "compute" {
                return false;
            }
            let Ok(c) = Container::parse(&self.container) else {
                return false;
            };
            c.part(FourCC::DXIL)
                .and_then(|part| larp_shader::native_programs(part.data).ok())
                .is_some_and(|programs| programs.iter().any(larp_shader::spill::is_spilled))
        })
    }

    /// Host DXIL for pipeline creation: held buffer, or reloaded from the shader cache once shed (without re-pinning). `fallback` mirrors `host::translation`'s unreplaced fallback selection.
    pub(crate) fn dxil_bytes(&self, quad: bool, fallback: bool) -> Option<Arc<[u8]>> {
        self.dxil_bytes_with(quad, fallback, &reload_dxil)
    }
    /// Like [`Self::dxil_bytes`], also selecting the unpromoted (`lean`) translation when
    /// requested by the 64-DWORD root-signature budget guard.
    pub(crate) fn dxil_bytes_for(&self, quad: bool, fallback: bool, lean: bool) -> Option<Arc<[u8]>> {
        if lean {
            let t = self.unpromoted_translated(quad)?;
            return t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(Arc::clone);
        }
        self.dxil_bytes(quad, fallback)
    }
    fn dxil_bytes_with(&self, quad: bool, fallback: bool, reload: &dyn Fn(&[u8], bool) -> Option<Arc<[u8]>>) -> Option<Arc<[u8]>> {
        let t = if quad { self.quad_translated()? } else if fallback && self.translated().is_some_and(|t| t.replaced) { self.unreplaced_translated()? } else { self.translated()? };
        if let Some(bytes) = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            return Some(Arc::clone(bytes));
        }
        if t.replaced || self.container.is_empty() {
            return None;
        }
        reload(&self.container, quad)
    }
    /// Sheds held DXIL when safely reloadable; returns bytes freed. Never sheds `container`.
    pub(crate) fn shed_dxil_if_safe(&self, quad: bool) -> Option<u64> {
        self.shed_dxil_if_safe_with(quad, shed_dxil_enabled(), &crate::shader_cache::cached_dxil)
    }
    fn shed_dxil_if_safe_with(
        &self,
        quad: bool,
        enabled: bool,
        probe: &dyn Fn(&[u8], bool) -> Option<Vec<u8>>,
    ) -> Option<u64> {
        if !enabled || self.container.is_empty() {
            return None;
        }
        let slot = if quad { &self.quad } else { &self.translated };
        shed_slot(slot, &self.container, quad, probe)
    }
    pub(crate) fn shed_unreplaced_if_safe(&self) -> Option<u64> {
        self.shed_unreplaced_if_safe_with(shed_dxil_enabled(), &crate::shader_cache::cached_dxil)
    }
    fn shed_unreplaced_if_safe_with(
        &self,
        enabled: bool,
        probe: &dyn Fn(&[u8], bool) -> Option<Vec<u8>>,
    ) -> Option<u64> {
        if !enabled || self.container.is_empty() {
            return None;
        }
        shed_slot(&self.unreplaced, &self.container, false, probe)
    }
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    #[inline(always)]
    pub(crate) fn translated(&self) -> Option<&Translated> {
        if let Some(t) = self.compile_started.translation.get() {
            return t.as_ref();
        }
        let result = self.translated.get().unwrap_or_else(|| self.translated_slow());
        // SAFETY: only shared_shader enables publication. SHADERS owns an
        // Arc permanently, and shedding only takes the inner DXIL bytes.
        unsafe { self.compile_started.translation.publish(result) };
        result.as_ref()
    }

    #[cold]
    #[inline(never)]
    fn translated_slow(&self) -> &Option<Translated> {
        timed_result(
            &self.translated,
            || {
                let spill_cell = (self.stage == "compute").then_some(&self.builder_spilled);
                let zone = larp_tracy::zone!("shader translation", "{} {}", self.stage, self.hash);
                let unpromoted = crate::shader_cache::replacement_abi(&self.container, &self.hash, Some(self.stage));
                let mut done = translate(&self.container, false, unpromoted, spill_cell);
                drop(zone);
                // A program that does not translate, with a replacement whose interface is made
                // from the console layout (`shader_replace::without_translation`).
                let mut without = false;
                if let Err(e) = &done
                    && let Some(t) = untranslated(&self.container, &self.hash, Some(self.stage), spill_cell)
                {
                    tracing::debug!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its replacement is used without a translation"
                    );
                    done = Ok(t);
                    without = true;
                }
                // `LARP_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("LARP_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                // Our own code for the program in place of the translation's, its bindings the
                // translation's (`shader_replace`); after the save, which keeps the translator's
                // output.
                match &mut done {
                    Ok(t) => {
                        match replace(&self.container, &self.hash, self.stage, &mut t.host, without) {
                            Ok(replaced) => t.replaced = replaced,
                            Err(e) => done = Err(e),
                        }
                    }
                    Err(_) => crate::shader_replace::untranslated(&self.hash, self.stage),
                }
                if let Ok(t) = &mut done {
                    crate::halves::translated(&self.hash, self.stage, &t.host);
                    #[cfg(feature = "diagnostics")]
                    if let [made, left] = t.host.lds_meetings
                        && made + left > 0
                    {
                        use std::sync::atomic::Ordering::Relaxed;
                        LDS_MEETINGS[0].fetch_add(1, Relaxed);
                        LDS_MEETINGS[1].fetch_add(u64::from(made), Relaxed);
                        LDS_MEETINGS[2].fetch_add(u64::from(left), Relaxed);
                        tracing::debug!(
                            hash = %self.hash,
                            made,
                            left,
                            "console waves in two host waves: LDS meetings made, and left out where no LDS write lies \
                             since they met"
                        );
                    }
                    t.store_dxil();
                }
                match &done {
                    Ok(t) => tracing::trace!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader: translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: does not translate, its pipelines' draws are dropped"
                    ),
                }
                if let Some(e) = larp_shader::emit::live_quads_fell_back() {
                    tracing::debug!(
                        hash = %self.hash,
                        error = %e,
                        "killed lanes: leave at the kill in this program, which does not translate with them going on \
                         with their quad"
                    );
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() && self.stage == "pixel" {
                    let kills = larp_shader::emit::live_quad_kills(&self.container);
                    if kills > 0 {
                        use std::sync::atomic::Ordering::Relaxed;
                        LIVE_QUADS[0].fetch_add(1, Relaxed);
                        LIVE_QUADS[1].fetch_add(kills as u64, Relaxed);
                        tracing::trace!(hash = %self.hash, kills, "killed lanes go on with their quad");
                    }
                }
                #[cfg(feature = "diagnostics")]
                if done.is_ok() {
                    use std::sync::atomic::Ordering::Relaxed;
                    for (k, n) in larp_shader::emit::lane_reads(&self.container).into_iter().enumerate() {
                        if n > 0 {
                            LANE_READS[2 * k].fetch_add(1, Relaxed);
                            LANE_READS[2 * k + 1].fetch_add(n as u64, Relaxed);
                        }
                    }
                }
                done.ok()
            },
        )
    }

    /// Pure translation of the console container without `shader_replace`,
    /// used only as a fallback if D3D12 refuses a pipeline built with a
    /// replaced shader (e.g. an incompatible third-party shader pack).
    #[inline(always)]
    pub(crate) fn unreplaced_translated(&self) -> Option<&Translated> {
        if let Some(t) = self.unreplaced.get() {
            return t.as_ref();
        }
        self.unreplaced_translated_slow()
    }

    #[cold]
    #[inline(never)]
    fn unreplaced_translated_slow(&self) -> Option<&Translated> {
        timed(&self.unreplaced, || {
            if self.container.is_empty() {
                return None;
            }
            let spill_cell = (self.stage == "compute").then_some(&self.builder_spilled);
            let zone = larp_tracy::zone!("shader translation (unreplaced fallback)", "{} {}", self.stage, self.hash);
            let done = translate(&self.container, false, false, spill_cell);
            drop(zone);
            match done {
                Ok(mut t) => { t.store_dxil(); Some(t) },
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: unreplaced fallback does not translate"
                    );
                    None
                }
            }
        })
    }

    /// The translation with no binding promoted out of its tables
    /// (`larp_shader::emit::with_promote_cbvs_disabled`) and no replacement:
    /// the stage's smallest set of root parameters. Stored in a side table so
    /// `struct Shader`'s layout stays unchanged across parallel workers.
    #[inline(always)]
    pub(crate) fn unpromoted_translated(&self, quad: bool) -> Option<&Translated> {
        if self.container.is_empty() {
            return self.translated();
        }
        static UNPROMOTED: std::sync::LazyLock<
            Mutex<HashMap<(String, &'static str, bool), &'static OnceLock<Option<Translated>>>>,
        > = std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));
        let slot: &'static OnceLock<Option<Translated>> = {
            let mut map = UNPROMOTED.lock().unwrap_or_else(|e| e.into_inner());
            let key = (self.hash.clone(), self.stage, quad);
            *map.entry(key).or_insert_with(|| Box::leak(Box::new(OnceLock::new())))
        };
        if let Some(t) = slot.get() {
            return t.as_ref();
        }
        self.unpromoted_translated_slow(slot, quad)
    }

    #[cold]
    #[inline(never)]
    fn unpromoted_translated_slow(
        &self,
        slot: &'static OnceLock<Option<Translated>>,
        quad: bool,
    ) -> Option<&'static Translated> {
        timed(slot, || {
            let spill_cell = (self.stage == "compute").then_some(&self.builder_spilled);
            let zone = larp_tracy::zone!(
                "shader translation (unpromoted fallback)",
                "{} {}",
                self.stage,
                self.hash
            );
            let done = translate(&self.container, quad, true, spill_cell);
            drop(zone);
            match done {
                Ok(mut t) => {
                    t.store_dxil();
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader: unpromoted fallback does not translate"
                    );
                    None
                }
            }
        })
    }

    /// A pixel program's quad mask variant, made on first use: its translation
    /// that begins by killing the pixels the draw's quad sample mask leaves out
    /// and is depth-tested after it runs
    /// (`larp_shader::emit::translate_quad_masked`). None for other stages, for
    /// a program that does not translate, and for one whose code is a
    /// replacement's (a replacement has no variant): its draws with a quad
    /// sample mask are drawn whole. Each is said once.
    #[inline(always)]
    pub(crate) fn quad_translated(&self) -> Option<&Translated> {
        if let Some(t) = self.quad.get() {
            return t.as_ref();
        }
        self.quad_translated_slow()
    }

    #[cold]
    #[inline(never)]
    fn quad_translated_slow(&self) -> Option<&Translated> {
        timed(
            &self.quad,
            || {
                if self.stage != "pixel" || self.translated()?.replaced {
                    if self.stage == "pixel" {
                        tracing::warn!(
                            hash = %self.hash,
                            "quad mask variant: none for a replaced pixel program, its draws with a quad sample \
                             mask are drawn whole"
                        );
                    }
                    return None;
                }
                let zone = larp_tracy::zone!("shader translation (quad mask variant)", "{}", self.hash);
                let done = translate(&self.container, true, false, None);
                drop(zone);
                match done {
                    Ok(mut t) => { t.store_dxil();
                        let first = depth_first(&self.container);
                        let stores = t.stores || t.stores_images;
                        tracing::trace!(
                            hash = %self.hash,
                            depth_tested_first_on_the_console = first,
                            stores,
                            "quad mask variant: translated"
                        );
                        #[cfg(feature = "diagnostics")]
                        crate::draw::quad_variant_translated(first, stores);
                        Some(t)
                    }
                    Err(e) => {
                        tracing::warn!(
                            hash = %self.hash,
                            error = %e,
                            "quad mask variant: does not translate, draws with a quad sample mask are drawn whole"
                        );
                        None
                    }
                }
            },
        )
    }
}

/// Only a read of the persisted variant can justify dropping the held bytes.
fn shed_slot(
    slot: &OnceLock<Option<Translated>>,
    container: &[u8],
    quad: bool,
    probe: &dyn Fn(&[u8], bool) -> Option<Vec<u8>>,
) -> Option<u64> {
    let t = slot.get()?.as_ref()?;
    if t.replaced {
        return None;
    }
    let held = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    if probe(container, quad).as_deref() != Some(&held[..]) {
        return None;
    }
    let taken = t.dxil.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let len = taken.len() as u64;
    KEPT[2].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    KEPT[3].fetch_sub(len, std::sync::atomic::Ordering::Relaxed);
    Some(len)
}
/// The time taken to have a shader's translation (or its quad mask
/// variant's), in ns since the start: by the thread that made it (with the
/// cache's read and the console program's parse; a variant's includes its
/// program's translation where that was made for it), and by threads that
/// waited for another's to be made. Read by the "host pipelines: all made" line.
pub(crate) static TRANSLATION_NS: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `cell`'s translation, made by `init` on first use, its time counted in
/// [`TRANSLATION_NS`] unless it was there already.
fn timed(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> Option<&Translated> {
    timed_result(cell, init).as_ref()
}

fn timed_result(cell: &OnceLock<Option<Translated>>, init: impl FnOnce() -> Option<Translated>) -> &Option<Translated> {
    if let Some(t) = cell.get() {
        return t;
    }
    let began = std::time::Instant::now();
    let mut made_here = false;
    let t = cell.get_or_init(|| {
        made_here = true;
        init()
    });
    let ns = u64::try_from(began.elapsed().as_nanos()).unwrap_or(u64::MAX);
    TRANSLATION_NS[usize::from(!made_here)].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    t
}

/// Whether the console depth-tests the pixel program of `container` before it
/// runs (its depth control's test-before-the-program bit, 12, with no depth,
/// stencil or coverage export, bits 0 to 2 and 8). For the diagnostics'
/// counts: the translation declares such a program early depth and stencil
/// to the host unless its outputs' kinds forbid it (`larp_shader`
/// `lower::early_depth`), and its quad mask variant does not.
fn depth_first(container: &[u8]) -> bool {
    use larp_shader::{Container, FourCC, HwStage, native::StageIo};
    let Some(programs) = Container::parse(container)
        .ok()
        .and_then(|c| larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok())
    else {
        return false;
    };
    programs.iter().any(|p| {
        matches!((p.stage, &p.io), (HwStage::Ps, StageIo::Ps { db_shader_control, .. })
            if db_shader_control & 1 << 12 != 0 && db_shader_control & (0b111 | 1 << 8) == 0)
    })
}

/// The pixel stage of the quad mask variant of a pipeline that has none, for
/// its first stage `first` (`larp_shader::emit::quad_mask_ps`): it reads
/// nothing of the title's and stores nothing.
pub(crate) fn quad_mask_stage(first: &Shader) -> Option<Arc<Shader>> {
    let first_dxil = first.dxil_bytes(false, false)?;
    let mut host = match larp_shader::emit::quad_mask_ps(&first_dxil) {
        Ok(host) => host,
        Err(e) => {
            tracing::warn!(first = %first.hash, error = %e, "quad mask variant: no pixel stage made");
            return None;
        }
    };
    let dxil = Arc::from(std::mem::take(&mut host.dxil));
    let translated = OnceLock::new();
    let _ = translated.set(Some(Translated {
        host,
        used: Vec::new(),
        stores: false,
        stores_by_address: false,
        stores_images: false,
        threads: None,
        replaced: false,
        dxil: Mutex::new(Some(dxil)),
        plan: OnceLock::new(),
    }));
    Some(Arc::new(Shader {
        stage: "pixel",
        // (not a program's hash: nothing is found by it)
        hash: format!("{}-quad-mask", first.hash),
        cull: false,
        container: Vec::new(),
        builder_spilled: OnceLock::new(),
        translated,
        compile_started: Default::default(),
        unreplaced: OnceLock::new(),
        quad: OnceLock::new(),
    }))
}

/// Select the same DXIL for offline pipeline checks and gameplay. A translation
/// that omits a screen effect must stay in use. For example, restoring the
/// gradient in the composite alone produces blocks the size of the exposure
/// grid. An interface-only replacement has no translation to strip or fall
/// back to, so it must actually supply code.
fn replace(
    container: &[u8],
    hash: &str,
    stage: &str,
    host: &mut larp_shader::emit::HostShader,
    without: bool,
) -> Result<bool, String> {
    let stripped = !without && crate::shader_cache::postfx_strips(container).any();
    if stripped && crate::shader_replace::has(hash, stage) {
        tracing::info!(
            stage,
            hash,
            "shader replacement not used: screen effects are left out of this program, \
             its replacement has them; the translation without them is used"
        );
    }
    let replaced = select_replacement(without, stripped, || crate::shader_replace::apply(hash, stage, host).is_some())?;
    if stage == "compute" && !without && !replaced && !stripped
        && let Some(s) = inline_cs::specialize(container, hash, host)
            .or_else(|| inline_v2::specialize(container, hash, host))
    {
        *host = s;
    }
    Ok(replaced)
}

fn select_replacement(
    without: bool,
    stripped: bool,
    apply: impl FnOnce() -> bool,
) -> Result<bool, String> {
    if !without && stripped {
        return Ok(false);
    }
    let replaced = apply();
    if without && !replaced {
        return Err("it does not translate, and its replacement was refused".to_owned());
    }
    Ok(replaced)
}

#[test]
fn offline_and_gameplay_share_replacement_and_fallback_rules() {
    assert!(!select_replacement(false, true, || panic!("stripped")).unwrap());
    assert!(select_replacement(false, false, || true).unwrap());
    assert!(!select_replacement(false, false, || false).unwrap());
    assert!(select_replacement(true, true, || true).unwrap());
    assert!(select_replacement(true, false, || false).is_err());
    let err = shader_for_preparation(b"not a container", "0000000000000000", Err("raw".into()));
    assert!(matches!(err, Err(e) if e == "raw"));
}

/// Use the discovered container hash and the owned result from
/// [`crate::shader_cache::warm_container`]. The raw disk entry stays reusable
/// when a replacement is updated, removed or rejected.
pub fn shader_for_preparation(
    container: &[u8],
    hash: &str,
    translated: Result<larp_shader::emit::HostShader, String>,
) -> Result<larp_shader::emit::HostShader, String> {
    let (mut host, without) = match translated {
        Ok(host) => (host, false),
        Err(e) => (untranslated(container, hash, None, None).ok_or(e)?.host, true),
    };
    if let Some(session) = evidence::session() && !without {
        session.prepared_shader(container, &host);
    }
    if let Some(stage) = crate::shader_replace::stage_name(host.stage) {
        replace(container, hash, stage, &mut host, without)?;
    }
    Ok(host)
}

/// For a program that does not translate, what its replacement binds when
/// the folder has one with an interface (`shader_replace::without_translation`),
/// and the console resources its code reads, as [`translate`] gives them.
fn untranslated(
    container: &[u8],
    hash: &str,
    stage: Option<&str>,
    builder_spilled: Option<&OnceLock<bool>>,
) -> Option<Translated> {
    use larp_shader::{Container, FourCC};
    let c = Container::parse(container).ok()?;
    let programs = larp_shader::native_programs(c.part(FourCC::DXIL)?.data).ok()?;
    if let Some(cell) = builder_spilled {
        let _ = cell.set(programs.iter().any(larp_shader::spill::is_spilled));
    }
    use larp_shader::HwStage;
    let native = programs.iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs))?;
    let stage = stage.or_else(|| crate::shader_replace::stage_name(native.stage))?;
    let host = crate::shader_replace::without_translation(hash, stage, native)?;
    Some(native_half(host, programs))
}

/// The translation of `container`, or with `quad_masked` its quad mask variant
/// (`larp_shader::emit::translate_quad_masked`).
fn translate(
    container: &[u8],
    quad_masked: bool,
    unpromoted: bool,
    builder_spilled: Option<&OnceLock<bool>>,
) -> Result<Translated, String> {
    use larp_shader::{Container, FourCC};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL) {
        Some(part) => larp_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    if let Some(cell) = builder_spilled {
        let _ = cell.set(programs.iter().any(larp_shader::spill::is_spilled));
    }
    let host = if quad_masked && unpromoted {
        crate::shader_cache::host_shader_quad_unpromoted(container)?
    } else if quad_masked {
        crate::shader_cache::host_shader_quad_masked(container)?
    } else if unpromoted {
        crate::shader_cache::host_shader_unpromoted(container)?
    } else {
        crate::shader_cache::host_shader(container)?
    };
    Ok(native_half(host, programs))
}

/// [`Translated`] of `host` and the console programs of its container.
fn native_half(host: larp_shader::emit::HostShader, programs: Vec<larp_shader::NativeProgram>) -> Translated {
    use larp_shader::HwStage;
    let (mut stores, mut stores_by_address, mut stores_images) = if programs.is_empty() {
        (true, true, true)
    } else {
        (false, false, false)
    };
    for program in &programs {
        if stores && stores_by_address && stores_images {
            break;
        }
        let (s, a, i) = store_flags(program);
        stores |= s;
        stores_by_address |= a;
        stores_images |= i;
    }
    let threads = programs.iter().find_map(|p| match p.io {
        larp_shader::native::StageIo::Cs(cs) => Some(cs.threads),
        _ => None,
    });
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    Translated { host, used, stores, stores_by_address, stores_images, threads, replaced: false, dxil: Mutex::new(None), plan: OnceLock::new() }
}

/// The console's ray-tracing structure builder (`XboxBvhBuilder.dll`; its programs are the
/// ones with a spilled user-data table) never runs: its calls are answered by host structures
/// (`crate::bvh`), so its stages are dispatched only when those calls are not hooked. Its
/// pipelines are created by the DLL as any other; none gets a host pipeline, and a dispatch of
/// one is dropped (`draw.rs`).
/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    let [shader] = shaders else { return false };
    shader.is_builder_spilled()
}

/// Whether the title's pipeline `this` is one of the structure builder's.
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// Classifies a console program's store capabilities in a single GFX10 decode pass (#1700):
/// `(stores, stores_by_address, stores_images)`. Unknown/undecodable programs or indirect
/// jumps fail closed (`true`). Scratch stores never count as buffer or address stores.
fn store_flags(program: &larp_shader::NativeProgram) -> (bool, bool, bool) {
    use larp_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return (true, true, true);
    };
    let (mut stores, mut by_address, mut images) = (false, false, false);
    for i in &code {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf | Encoding::Mtbuf => {
                if name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")) {
                    stores = true;
                }
            }
            Encoding::Smem | Encoding::Flat | Encoding::Global => {
                if name.is_none_or(|n| (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")) {
                    stores = true;
                    by_address = true;
                }
            }
            Encoding::Mimg => {
                if name.is_none_or(|n| n.contains("store") || n.contains("atomic")) {
                    images = true;
                }
            }
            Encoding::Sop1 => {
                if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                    stores = true;
                    by_address = true;
                }
            }
            _ => {}
        }
        if stores && by_address && images {
            break;
        }
    }
    (stores, by_address, images)
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    host: Arc<make::Pending>,
    /// Its quad mask variant's ([`quad_pipeline`]): the one queued at the
    /// start if the list had it (`make::listed`), else queued when a draw
    /// first asks for it.
    quad: OnceLock<Arc<make::Pending>>,
    /// One of the ray-tracing structure builder's ([`of_builder`]): never made nor run.
    builder: bool,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    use std::sync::atomic::Ordering::Relaxed;

    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    // Shared by recording workers. Only first use needs an exclusive cache
    // line. A racing first bind must still elect exactly one logger.
    if p.bound.load(Relaxed) || p.bound.swap(true, Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::trace!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "pipeline: first bind");
    }
}

/// Process-local diagnostic ID for a retained host pipeline's name. The
/// address is an opaque key only, never dereferenced or written to disk.
#[inline(always)]
pub(crate) fn pipeline_id(name: &Arc<str>) -> u64 {
    name.as_ptr() as u64
}

/// Resolve at report time only. Use the original Arc path when the hot
/// cache is disabled. A busy index can leave a diagnostic ID unresolved.
#[allow(dead_code)]
pub(crate) fn pipeline_name(id: u64) -> Option<Arc<str>> {
    make::pipeline_name(id)
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready(&pipeline(this).host)
}

/// Non-blocking peek of a title pipeline's host pipeline for read-only draw
/// probes so they never queue or trigger a pipeline wait before `prepare`.
pub(crate) fn peek_host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::peek(&pipeline(this).host)
}

/// The quad mask variant of a title pipeline's host pipeline: its pixel
/// program's variant in place of the program (`Shader::quad_translated`), or a
/// pixel stage that kills by the mask where it has none, and the sample mask
/// all enabled (the quad mask takes the pipeline's place). Queued on first use;
/// `None` while it is being made, or if it cannot be made.
pub(crate) fn quad_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    make::ready(p.quad.get_or_init(|| make::shared(make::Pending::quad_of(&p.host))))
}

/// Host pipelines queued and not made yet.
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Host pipelines, for the performance panel: made (compiled by the
/// driver) and loaded from the library since the start; being made now (our
/// translation and the driver's compile), and queued and not made yet.
pub(crate) fn host_counts() -> [u64; 4] {
    use std::sync::atomic::Ordering::Relaxed;
    [blobs::MADE.load(Relaxed), blobs::LOADED.load(Relaxed), make::making_now(), make::waiting()]
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(feature = "diagnostics")]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "LARP_SKIP_PIPELINES: expects 16-digit shader hashes, this one is ignored"
                );
                None
            }
        })
        .collect()
}

#[inline(always)]
fn skipped_shader(shaders: &[Arc<Shader>]) -> Option<&str> {
    static HAS_SKIPPED_SHADERS: AtomicU8 = AtomicU8::new(0);
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    // This byte only answers "empty". The cell still synchronizes all
    // accesses to the actual hashes, including racing first lookups.
    if HAS_SKIPPED_SHADERS.load(Ordering::Relaxed) == 1 {
        return None;
    }
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("LARP_SKIP_PIPELINES").unwrap_or_default();
        let hashes = parse_skip_hashes(&value);
        if hot_flags_cache() {
            HAS_SKIPPED_SHADERS.store(if hashes.is_empty() { 1 } else { 2 }, Ordering::Relaxed);
        }
        hashes
    });
    find_skipped(shaders, hashes)
}

fn find_skipped<'a>(shaders: &'a [Arc<Shader>], hashes: &[String]) -> Option<&'a str> {
    if hashes.is_empty() || shaders.iter().any(|shader| shader.cull) {
        return None;
    }
    shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[test]
fn hot_flags_follow_the_runtime_switch_and_preserve_terminal_results() {
    let enabled = std::env::var_os("LARP_HOT_FLAGS_CACHE").as_deref() != Some(std::ffi::OsStr::new("0"));
    assert_eq!(hot_flags_cache(), enabled);
    static SUCCESS: Option<u32> = Some(42);
    static FAILURE: Option<u32> = None;
    for result in [&SUCCESS, &FAILURE] {
        for cache in [false, true] {
            let slot = Published::new(cache);
            assert!(slot.get().is_none());
            // SAFETY: each slot publishes one immutable static value.
            unsafe { slot.publish(result) };
            assert_eq!(slot.get().is_some(), cache);
            assert!(std::ptr::eq(slot.get().unwrap_or(result), result));
        }
    }
}

pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(&pipeline(this).shaders).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(&p.shaders)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| {
                let why = make::missing(&p.host);
                if why.as_deref() == Some("being made") {
                    make::note_dropped(&p.host);
                }
                why
            })
    };
    if let Some(why) = why {
        note_why_of(this, why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why(why: String) {
    note_why_of(std::ptr::null_mut(), why);
}

/// [`note_why`] for a draw or dispatch of `this`: its listing line names
/// the pipeline's programs (and whether they are the structure builder's).
#[cfg(feature = "diagnostics")]
pub(crate) fn note_why_of(this: This, why: String) {
    crate::capture::op(0, || {
        let mut line = format!("DROPPED {why}");
        if !this.is_null() {
            let p = pipeline(this);
            for shader in &p.shaders {
                line.push_str(" | ");
                line.push_str(&shader.hash);
                if p.builder {
                    line.push_str(" (the structure builder's)");
                }
            }
        }
        line
    });
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops.get_or_insert_with(HashMap::new).entry(why).or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    graphics: Option<Arc<host::GraphicsState>>,
    mut record: created::Record,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline: created");
    let host = make::Pending::new(shaders.clone(), graphics);
    let builder = of_builder(&shaders);
    // The structure builder's are never made; every other is queued for
    // the workers now, and listed for the next start.
    let host = if builder || shaders.is_empty() {
        Arc::new(host)
    } else {
        for s in &shaders {
            record.shader(s);
        }
        created::note(host.key(), &record, &shaders);
        make::created(host)
    };
    let quad = OnceLock::new();
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host,
        quad,
        builder,
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

/// Device method.
pub(crate) extern "system" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    hand_out(shaders, None, created::Record::new(false), iid, out)
}

/// Device method.
pub(crate) extern "system" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        None,
        created::Record::new(false),
        iid,
        out,
    )
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "system" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "system" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    let mut graphics = host::GraphicsState::default();
    let mut record = created::Record::new(true);
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject: of unknown size, the rest of the description is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8 (may be unaligned; larp #5473).
            let code = unsafe { desc.stream.add(at + 8).cast::<Bytecode>().read_unaligned() };
            shaders.extend(copy(stage, &code));
        }
        // SAFETY: a whole subobject of this kind, `size` bytes, lies at `at`.
        unsafe {
            if graphics.read(kind, desc.stream.add(at)) {
                record.subobject(kind, desc.stream.add(at), size);
            }
        }
        at += size;
    }
    hand_out(shaders, Some(Arc::new(graphics)), record, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Pipeline>(this)
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

mod blobs;
pub(crate) mod evidence;
pub use evidence::{evidence_device, evidence_prepare, install_evidence};
mod created;
pub(crate) mod host;
pub(crate) mod samplers;
pub(crate) mod headroom;
mod make;
mod manifest;

pub use host::compiler_guard::with_offline_shader;

/// App-owned crash reporting. Only the request key identifies work at queue
/// admission. Blob name, descriptor kind and load/make belong to one attempt.
pub struct PsoObserver {
    pub defer: fn(u128) -> bool,
    pub attempt: fn(u128, bool, &str, &str, &str, &mut dyn FnMut()),
    pub drained: fn(),
}

static PSO_OBSERVER: OnceLock<PsoObserver> = OnceLock::new();

pub fn install_pso_observer(observer: PsoObserver) {
    let _ = PSO_OBSERVER.set(observer);
}

fn pso_observer() -> Option<&'static PsoObserver> {
    PSO_OBSERVER.get().filter(|_| crate::vendor::policy().journal_startup_psos && make::lazy_pipelines())
}

/// Called only after require_gameplay_device selected and published the host.
pub fn startup_journal_adapter() -> Option<u64> {
    pso_observer()?;
    // SAFETY: the initialized gameplay host owns the device.
    let luid = unsafe { crate::host::host()?.device.GetAdapterLuid() };
    Some((luid.HighPart as u64) << 32 | u64::from(luid.LowPart))
}

/// Has the blobs' writer append to the lists of the title's creations
/// (`blobs::save_soon`); called by the host's sweep.
pub(crate) fn save_lists_soon() {
    blobs::save_soon();
}

/// The pipelines' part of the report when the host device is removed
/// (`blobs::removal_note`).
pub(crate) fn removal_note() -> String {
    blobs::removal_note()
}

/// `dump` prints every thread's stack (`larp_loader::dump_stacks`); the
/// stall observer calls it once a run, at its second report of a stall
/// (`crate::stall`).
pub fn stacks_at_stall(dump: fn()) {
    crate::stall::stacks_with(dump);
}

/// Keeps compiled host pipelines, and the list of the pipelines the title
/// creates, in `dir` (a folder of the cache) across runs.
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    blobs::use_pipeline_cache(dir);
}

/// The title's watchdog heartbeat is at `at` (`larp_loader::watchdog_heartbeat`):
/// while the title's threads wait for pipelines it is fed ([`make`]).
pub fn feed_watchdog_at(at: usize) {
    make::feed_watchdog_at(at);
}

// Set once, before title code starts, only for builds with a verified loading
// barrier. An unknown build or a failed hook retains the original menu hold.
static PHASE_WAIT_INSTALLED: AtomicBool = AtomicBool::new(false);

pub fn render_phase_wait_installed() {
    PHASE_WAIT_INSTALLED.store(true, Ordering::Release);
}

fn gate_menu_input(startup: bool, phase_wait_installed: bool) -> bool {
    startup && !phase_wait_installed
}

/// All keyboard, controller and mouse paths consult the same gate. Background
/// compilation still uses its full startup worker pool until the queue drains.
pub fn holding_input() -> bool {
    gate_menu_input(make::startup_active(), PHASE_WAIT_INSTALLED.load(Ordering::Acquire))
}

pub(crate) fn startup_active() -> bool {
    make::startup_active()
}

/// Whether startup or loading holds the title for pipeline compiles.
pub(crate) fn bulk_building() -> bool {
    make::bulk_building()
}

pub(crate) use make::{
    avail_memory_headroom, drawn_preload_floor, memory_freed, recovering_preloads, resample_drawn_preloads,
};
pub use make::with_render_phase_preloads;

#[test]
fn only_a_working_render_phase_barrier_allows_input_during_startup() {
    assert!(gate_menu_input(true, false));
    assert!(!gate_menu_input(true, true));
    for installed in [false, true] {
        assert!(!gate_menu_input(false, installed));
    }
}

/// Holds the calling title thread until every queued pipeline is made
/// (`make::wait_until_all_made`).
pub fn wait_until_all_made() {
    make::wait_until_all_made();
}

/// How many of `max` threads compiling host pipelines may compile at once
/// with the available commit and physical memory (`make::effective_compile_slots`):
/// for an offline warm of the cache, by the same line a run's bulk
/// compile is throttled at.
pub fn compile_slots(max: usize) -> usize {
    compile_budget(max).0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryLimit {
    Commit,
    Ram,
}

impl MemoryLimit {
    fn tighter((commit, ram): (u64, u64)) -> Self {
        if commit < ram { Self::Commit } else { Self::Ram }
    }
}

/// Report the constraint from the same Windows sample used for admission.
pub fn compile_budget(max: usize) -> (usize, Option<MemoryLimit>) {
    budget_for(max, headroom::sample(headroom::MAX_AGE).map(|(commit, ram, _)| (commit, ram)))
}

fn budget_for(max: usize, sample: Option<(u64, u64)>) -> (usize, Option<MemoryLimit>) {
    let slots = make::effective_compile_slots(max, sample.map(|(c, p)| c.min(p)));
    (slots, sample.filter(|_| slots < max).map(MemoryLimit::tighter))
}

#[test]
fn offline_limit_only_reports_reduced_parallelism() {
    let low = Some((1917 << 20, 6527 << 20));
    assert_eq!(budget_for(8, low), (2, Some(MemoryLimit::Commit)));
    assert_eq!(budget_for(8, Some((8192 << 20, 800 << 20))), (1, Some(MemoryLimit::Ram)));
    assert_eq!(budget_for(2, low), (2, None));
    assert_eq!(budget_for(8, None), (8, None));
}

/// Graphics shader hashes worth a host pipeline check in balanced offline
/// preparation. No history is normal on the first run. Shader translation
/// and the actual in-game pipeline cache are independent of this hint.
pub fn drawn_shaders_to_prepare() -> std::collections::HashSet<String> {
    let drawn = created::drawn();
    if drawn.is_empty() {
        return Default::default();
    }
    // Hardware driver blobs cannot cover WARP validation. Retain the
    // draw list without probing a hardware adapter for a manifest.
    let hardware = !crate::shader_cache::offline_warp();
    if hardware {
        manifest::load();
    }
    // Take the union of shaders from *uncovered* draws. A shared shader is
    // still useful if even one of its previously used pipelines is missing.
    let mut needed = std::collections::HashSet::new();
    for item in created::list() {
        let key = item.key();
        if !drawn.contains(&key) {
            continue;
        }
        if hardware && manifest::mode() == manifest::Mode::On
            && let Some(name) = manifest::expected(&key)
            && blobs::valid_payload(&name)
        {
            continue;
        }
        needed.extend(item.shaders.into_iter().map(|(_, hash)| hash));
    }
    needed
}

/// Whether to omit the glass prepass for this program hash (16 hex digits)
/// under the same AMD driver policy used during live pipeline creation.
pub fn left_out_on_amd(hash: &str) -> bool {
    make::left_out_on_amd(hash)
}

/// Shader translation and pipeline creation can share a deferred list
/// worker's stack (#481). Reserve 8 MiB by default, or 64 MiB on Wine
/// for vkd3d's DXIL-to-SPIR-V compiler (PR #204). An explicit zero in
/// LARP_WORKER_STACK_MB leaves the stack size to Rust.
pub fn worker_builder() -> std::thread::Builder {
    let builder = std::thread::Builder::new();
    let mb = worker_stack_mb(crate::host::on_wine(), std::env::var("LARP_WORKER_STACK_MB").ok().as_deref());
    if mb == 0 { builder } else { builder.stack_size(mb << 20) }
}

fn worker_stack_mb(wine: bool, asked: Option<&str>) -> usize {
    asked.and_then(|s| s.trim().parse().ok()).unwrap_or(if wine { 64 } else { 8 }).min(1024)
}

#[test]
fn worker_stack_defaults_for_native_and_wine() {
    for asked in [None, Some(""), Some("invalid"), Some("-1")] {
        assert_eq!(worker_stack_mb(false, asked), 8);
        assert_eq!(worker_stack_mb(true, asked), 64);
    }
}

#[test]
fn worker_stack_override_preserves_zero_and_caps_large_requests() {
    for wine in [false, true] {
        assert_eq!(worker_stack_mb(wine, Some("0")), 0);
        assert_eq!(worker_stack_mb(wine, Some("1")), 1);
        assert_eq!(worker_stack_mb(wine, Some(" 32 ")), 32);
        assert_eq!(worker_stack_mb(wine, Some("4096")), 1024);
    }
}

/// Before the host device is made (`blobs::prepare_host`).
pub(crate) fn prepare_host() {
    blobs::prepare_host();
}

/// At the end of a run: the pipelines' blobs still queued are written
/// (`blobs::end`), and the title's creations the lists on disk lack
/// (`created::save`).
pub fn save_pipeline_cache() {
    blobs::end();
    blobs::save_created();
}

/// The diagnostics report's line of the pipeline blobs (`blobs::report`).
#[cfg(feature = "diagnostics")]
pub(crate) fn blobs_report() {
    blobs::report();
}

/// Pixel programs translated (or taken from the cache) whose killed lanes go on with their
/// quad, and their kills (`larp_shader::emit::live_quad_kills`).
#[cfg(feature = "diagnostics")]
static LIVE_QUADS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Compute programs translated (or taken from the cache), not replaced, whose console waves run
/// as two host waves that meet around their LDS accesses, with their meetings made and left out
/// (`larp_shader::emit::HostShader::lds_meetings`).
#[cfg(feature = "diagnostics")]
static LDS_MEETINGS: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// The diagnostics report's line of [`LDS_MEETINGS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lds_meetings_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "compute programs whose console waves are two host waves meeting around their LDS accesses: {} \
         translated since the start, {} meetings made in them and {} left out where no LDS write lies since \
         they met (each named in a line \"console waves in two host waves\")",
        LDS_MEETINGS[0].load(Relaxed),
        LDS_MEETINGS[1].load(Relaxed),
        LDS_MEETINGS[2].load(Relaxed)
    );
}

/// Programs translated (or taken from the cache) that read other lanes as the console's lanes, and
/// those instructions, by kind (`larp_shader::emit::lane_reads`): pixel reads within a quad,
/// compute samples with implicit derivatives, `ds_bpermute_b32` in a compute wave of 64.
#[cfg(feature = "diagnostics")]
static LANE_READS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The diagnostics report's line of [`LANE_READS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn lane_reads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = |k: usize| LANE_READS[k].load(Relaxed);
    tracing::debug!(
        "cross-lane reads as the console's, translated since the start: pixel programs reading within their \
         quads through quad operations (helper lanes included) {} ({} reads); compute programs sampling by \
         gradients from their quads {} ({} samples); compute programs permuting within each half of a wave of \
         64 {} ({} permutes)",
        n(0),
        n(1),
        n(2),
        n(3),
        n(4),
        n(5)
    );
}

/// The diagnostics report's line of [`LIVE_QUADS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn live_quads_report() {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "pixel programs whose killed lanes go on with their quad (structure::live_quad_sources): {} \
         translated since the start, {} kills in them (each named in a line \"killed lanes go on \
         with their quad\")",
        LIVE_QUADS[0].load(Relaxed),
        LIVE_QUADS[1].load(Relaxed)
    );
}
#[cfg(test)]
mod shed_tests {
    use super::*;
    // Each fixture changes the same process-wide retained blob and byte counts.
    // Keep the store/shed/cleanup sequences from overlapping the counter assertions.
    static DXIL_FIXTURES: Mutex<()> = Mutex::new(());

    // Ported from DarlingLucia 03ad2d8 (LARP_SHED_DXIL).
    fn host_shader(dxil: Vec<u8>) -> larp_shader::emit::HostShader {
        larp_shader::emit::HostShader {
            stage: larp_shader::HwStage::Ps,
            dxil,
            user_data: Vec::new(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
            promoted_cbvs: Vec::new(),
            promoted_srvs: Vec::new(),
            promoted_table_srvs: Vec::new(),
            promoted_bundle: 0,
            promoted_samplers: Vec::new(),
            promoted_table_uavs: Vec::new(),
            raw_uav_shift_base: 0,
            packed_shifts: false,
        }
    }
    fn translated(dxil: Vec<u8>, replaced: bool) -> Translated {
        let mut t = Translated { host: host_shader(dxil), used: Vec::new(), stores: false, stores_by_address: false, stores_images: false, threads: None, replaced, dxil: Mutex::new(None), plan: OnceLock::new() };
        t.store_dxil();
        t
    }
    fn shader(stage: &'static str, container: &[u8], normal: Option<Translated>, quad: Option<Translated>) -> Shader {
        let translated = OnceLock::new();
        let _ = translated.set(normal);
        let quad_lock = OnceLock::new();
        let _ = quad_lock.set(quad);
        Shader { stage, hash: "0123456789abcdef".to_owned(), cull: false, container: container.to_vec(), builder_spilled: OnceLock::new(), translated, compile_started: Default::default(), unreplaced: OnceLock::new(), quad: quad_lock }
    }
    fn rebalance(t: &Translated) {
        if let Some(bytes) = t.dxil.lock().unwrap().take() {
            KEPT[2].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[3].fetch_sub(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
    #[test]
    fn shared_translation_keeps_one_identity_across_readers_and_shedding() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let shader = super::shader("pixel", b"shared-translation-fixture");
        assert!(shader.translated.set(Some(translated(vec![1, 2], false))).is_ok());
        let original = shader.translated.get().unwrap().as_ref().unwrap();
        assert!(shader.compile_started.translation.get().is_none());
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| assert!(std::ptr::eq(shader.translated().unwrap(), original)));
            }
        });
        assert_eq!(shader.compile_started.translation.get().is_some(), hot_flags_cache());
        assert_eq!(shader.shed_dxil_if_safe_with(false, true, &|_, _| Some(vec![1, 2])), Some(2));
        assert!(std::ptr::eq(shader.translated().unwrap(), original));
        assert!(original.dxil.lock().unwrap().is_none());
    }

    #[test]
    fn shed_dxil_flag_parser_defaults_on_and_accepts_off_values() {
        assert!(shed_dxil_enabled_from(None));
        assert!(shed_dxil_enabled_from(Some("1")));
        assert!(shed_dxil_enabled_from(Some("true")));
        assert!(!shed_dxil_enabled_from(Some("0")));
        assert!(!shed_dxil_enabled_from(Some("off")));
        assert!(!shed_dxil_enabled_from(Some(" FALSE ")));
    }
    #[test]
    fn store_dxil_moves_host_dxil_into_sheddable_slot() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let mut t = Translated { host: host_shader(vec![1, 2, 3, 4]), used: Vec::new(), stores: false, stores_by_address: false, stores_images: false, threads: None, replaced: false, dxil: Mutex::new(None), plan: OnceLock::new() };
        let before = kept();
        t.store_dxil();
        assert!(t.host.dxil.is_empty());
        assert_eq!(t.dxil.lock().unwrap().as_deref(), Some(&[1u8, 2, 3, 4][..]));
        let after = kept();
        assert!(after[2] > before[2]);
        assert!(after[3] >= before[3] + 4);
        rebalance(&t);
    }
    #[test]
    fn shed_and_reload_round_trip_normal_and_quad_masked() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let s = shader("pixel", b"fake-container-normal", Some(translated(vec![1, 2, 3, 4], false)), None);
        let reload = |_: &[u8], quad: bool| {
            assert!(!quad);
            Some(Arc::from(&[1u8, 2, 3, 4][..]))
        };
        let probe = |_: &[u8], quad: bool| {
            assert!(!quad);
            Some(vec![1, 2, 3, 4])
        };
        assert_eq!(s.shed_dxil_if_safe_with(false, true, &probe), Some(4));
        assert_eq!(s.container, b"fake-container-normal".to_vec(), "container must never be shed");
        assert!(s.translated().unwrap().dxil.lock().unwrap().is_none());
        assert_eq!(s.dxil_bytes_with(false, false, &reload).as_deref(), Some(&[1u8, 2, 3, 4][..]));
        assert!(s.translated().unwrap().dxil.lock().unwrap().is_none(), "reload must not re-pin");
        let q = shader("pixel", b"fake-container-quad", None, Some(translated(vec![5, 6, 7], false)));
        let reload_q = |_: &[u8], quad: bool| {
            assert!(quad);
            Some(Arc::from(&[5u8, 6, 7][..]))
        };
        let probe_q = |_: &[u8], quad: bool| {
            assert!(quad);
            Some(vec![5, 6, 7])
        };
        assert_eq!(q.shed_dxil_if_safe_with(true, true, &probe_q), Some(3));
        assert_eq!(q.container, b"fake-container-quad".to_vec(), "container must never be shed");
        assert_eq!(q.dxil_bytes_with(true, false, &reload_q).as_deref(), Some(&[5u8, 6, 7][..]));
        assert!(q.quad_translated().unwrap().dxil.lock().unwrap().is_none(), "reload must not re-pin");
    }
    #[test]
    fn shed_dxil_opt_out_replaced_and_unpersisted_are_not_shed() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let probe = |_: &[u8], _: bool| Some(vec![1u8, 2]);
        let s = shader("pixel", b"fake-container-optout", Some(translated(vec![1, 2], false)), None);
        assert_eq!(s.shed_dxil_if_safe_with(false, false, &probe), None);
        assert!(s.translated().unwrap().dxil.lock().unwrap().is_some());
        rebalance(s.translated().unwrap());
        let r = shader("pixel", b"fake-container-replaced", Some(translated(vec![1, 2], true)), None);
        assert_eq!(r.shed_dxil_if_safe_with(false, true, &probe), None);
        assert!(r.translated().unwrap().dxil.lock().unwrap().is_some());
        rebalance(r.translated().unwrap());
        let u = shader("pixel", b"fake-container-unpersisted", Some(translated(vec![9, 9], false)), None);
        assert_eq!(u.shed_dxil_if_safe_with(false, true, &probe), None);
        assert!(u.translated().unwrap().dxil.lock().unwrap().is_some());
        rebalance(u.translated().unwrap());
    }

    #[test]
    fn missing_disk_entries_keep_normal_quad_and_unreplaced_dxil() {
        let _fixture = DXIL_FIXTURES.lock().unwrap_or_else(|e| e.into_inner());
        let s = shader(
            "pixel",
            b"missing",
            Some(translated(vec![1], false)),
            Some(translated(vec![2], false)),
        );
        let missing = |_: &[u8], _: bool| None;
        let unexpected = |_: &[u8], _: bool| -> Option<Arc<[u8]>> {
            panic!("resident bytes should avoid gameplay reload")
        };
        for (quad, expected) in [(false, 1u8), (true, 2)] {
            assert_eq!(s.shed_dxil_if_safe_with(quad, true, &missing), None);
            assert_eq!(s.dxil_bytes_with(quad, false, &unexpected).unwrap().as_ref(), &[expected]);
        }
        rebalance(s.translated().unwrap());
        rebalance(s.quad_translated().unwrap());

        let r = shader("pixel", b"fallback", Some(translated(vec![3], true)), None);
        assert!(r.unreplaced.set(Some(translated(vec![4], false))).is_ok());
        assert_eq!(r.shed_unreplaced_if_safe_with(true, &missing), None);
        assert_eq!(r.dxil_bytes_with(false, true, &unexpected).unwrap().as_ref(), &[4]);
        let persisted = |container: &[u8], quad: bool| {
            assert_eq!(container, b"fallback");
            assert!(!quad);
            Some(vec![4])
        };
        assert_eq!(r.shed_unreplaced_if_safe_with(true, &persisted), Some(1));
        rebalance(r.translated().unwrap());
    }
}
