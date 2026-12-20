//! Late carrier selection for native, fixed space2 bindings. Work from the
//! final host ABI, never re-run promotion, SGPR allocation or resource tracking.
//! The old t252 paths (even aliases of selected views) are completely opaque.
use super::{Shader, Translated, blobs, host, inline_cs};
use larp_pipeline::{Cache, CacheKey};
use larp_shader::{
    Container, FourCC, HwStage, RootType,
    emit::{self, HostShader, UserData},
};
use std::sync::{
    Arc, Mutex, OnceLock, Weak,
    atomic::{AtomicU64, Ordering},
};

mod dxil;

pub(crate) const SRV: u32 = 0x500;
pub(crate) const UAV: u32 = 0x600;

fn enabled(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
        && !std::env::var("LARP_UNIFIED_ABI_PLANNER")
            .is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false"))
        && emit::promote_bindings_enabled()
}
pub(crate) fn compute() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled("LARP_INLINE_COMPUTE_V2"))
}
pub(crate) fn graphics() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| enabled("LARP_INLINE_GRAPHICS_BIND"))
}
pub(crate) fn tagged(root: RootType) -> bool {
    matches!(root, RootType::Other(SRV..=0x6ff))
}
pub(super) fn valid_shape(class: u32, shape: u8) -> bool {
    matches!(class, SRV | UAV)
        && match shape & 0x7f {
            1 | 2 | 4 | 7 | 10 => true,
            5 => class == SRV,
            // Keep raw descriptors and their original shift ordinals together.
            _ => false,
        }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Ord, PartialOrd)]
enum Reason {
    Replacement,
    Rule,
    Special,
    HalfOrIndexed,
    NoTarget,
    NoUserBuffer,
    Shape,
    Capacity,
    Root,
    Abi,
    Bitcode,
    Validation,
    Link,
    Pipeline,
    Selected,
    #[cfg(test)]
    Translation,
}
// Stage conversions and graphics pipeline selections happen at creation,
// often before the first present. Report that window on the next sample.
const REASONS: &[Reason] = &[
    Reason::Replacement,
    Reason::Rule,
    Reason::Special,
    Reason::HalfOrIndexed,
    Reason::NoTarget,
    Reason::NoUserBuffer,
    Reason::Shape,
    Reason::Capacity,
    Reason::Root,
    Reason::Abi,
    Reason::Bitcode,
    Reason::Validation,
    Reason::Link,
    Reason::Pipeline,
    Reason::Selected,
];
type Counts = [AtomicU64; REASONS.len()];
static COMPUTE: Counts = [const { AtomicU64::new(0) }; REASONS.len()];
static GRAPHICS: Counts = [const { AtomicU64::new(0) }; REASONS.len()];

fn record(counts: &Counts, reason: Reason) {
    if crate::cardzones::times() {
        counts[reason as usize].fetch_add(1, Ordering::Relaxed);
    }
}
pub(crate) fn report() {
    for (name, counts) in [("compute stages", &COMPUTE), ("graphics pipelines", &GRAPHICS)] {
        let mut summary = String::new();
        for &reason in REASONS {
            let n = counts[reason as usize].swap(0, Ordering::Relaxed);
            if n != 0 {
                use std::fmt::Write;
                let _ = write!(summary, " {reason:?}={n}");
            }
        }
        if !summary.is_empty() {
            tracing::info!("inline v2 {name} since last sample:{summary}");
        }
    }
}

#[derive(Default)]
struct Census(u32);
impl Census {
    fn refusal(&self) -> Reason {
        [
            Reason::NoTarget,
            Reason::NoUserBuffer,
            Reason::Capacity,
            Reason::Root,
            Reason::Shape,
        ]
        .into_iter()
        .find(|r| self.0 & (1 << *r as u32) != 0)
        .unwrap_or(Reason::Abi)
    }
    fn mark(&mut self, r: Reason) {
        self.0 |= 1 << r as u32;
    }
    fn check(&mut self, r: Reason, failed: bool) {
        if failed {
            self.mark(r)
        }
    }
}
fn exclude(bytes: &[u8], hash: &str, stage: &str, base: &HostShader, c: &mut Census) -> Result<(), Reason> {
    let graphics = base.stage != HwStage::Cs;
    let special_word = |u: &UserData| {
        tagged(u.root)
            || inline_cs::tagged(u.root)
            || matches!(u.root,RootType::Other(t)
            if t==emit::USER_VIEW_ADDRESS || t==emit::USER_VIEW_ADDRESS+1
                || t==emit::USER_MEMORY_BASE || t==emit::USER_QUAD_MASK)
    };
    let checks = [
        (
            Reason::Replacement,
            crate::shader_replace::has(hash, stage) || crate::shader_cache::postfx_strips(bytes).any(),
        ),
        (
            Reason::Rule,
            matches!(hash, "2f03a2df10503cef" | "9991e29feaa26e3e" | "9a33a94e28209a2f")
                || crate::shader_replace::heap_structures(hash)
                || u64::from_str_radix(hash, 16).map_or(true, emit::sites::listed)
                || emit::rules_for(bytes) != [0; 32],
        ),
        (
            Reason::Special,
            bytes.is_empty()
                || !matches!(base.stage, HwStage::Cs | HwStage::Vs | HwStage::Ps | HwStage::Ms)
                || base
                    .root_srvs
                    .iter()
                    .any(|&r| r == emit::SLOT_MEMORY || emit::sites::is_rtas_slot(r))
                || base.root_uavs.contains(&emit::SLOT_FAULTS)
                || graphics && (!base.root_uavs.is_empty() || !base.promoted_table_uavs.is_empty())
                || base.user_data.iter().any(special_word),
        ),
        (
            Reason::HalfOrIndexed,
            !base.half_views.is_empty() || base.half_accesses != 0 || !base.root_indexed_views.is_empty(),
        ),
    ];
    for (r, failed) in checks {
        c.check(r, failed)
    }
    checks.into_iter().find(|x| x.1).map_or(Ok(()), |x| Err(x.0))
}

// The movable ranges are a suffix of standalone SRVs, the entire SRV
// bundle, and/or the entire UAV range. Consequently the only insertion
// points are immediately before the residual bundle and before UAVs.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
struct Choice {
    own: usize,
    bundle: usize,
    writes: usize,
    cost: u32,
}
impl Choice {
    fn count(self) -> usize {
        self.own + self.bundle + self.writes
    }
    fn benefit(self) -> (usize, usize) {
        (
            self.bundle + self.writes,
            self.own + usize::from(self.bundle > 0) + usize::from(self.writes > 0),
        )
    }
}
type Binding = (u8, u8, u32, u8);
fn choices(s: &HostShader, c: &mut Census) -> Vec<Choice> {
    let (own, bundle) = s.table_srv_split();
    let uavs = &s.promoted_table_uavs;
    let start = s.user_data.iter().map(|u| u.index.saturating_add(1)).max().unwrap_or(0);
    let mut options = vec![Choice {
        cost: s.root_dwords(),
        ..Default::default()
    }];
    c.check(Reason::NoTarget, own.is_empty() && bundle.is_empty() && uavs.is_empty());
    c.check(Reason::NoUserBuffer, start == 0);
    if start == 0 || start >= 64 || s.root_dwords() > 64 {
        c.check(Reason::Root, start >= 64 || s.root_dwords() > 64);
        return options;
    }
    let valid = |class, b: &Binding| valid_shape(class, b.3);
    let n = own.iter().rev().take_while(|b| valid(SRV, b)).count();
    let b = bundle.iter().all(|v| valid(SRV, v));
    let u = uavs.iter().all(|v| valid(UAV, v));
    c.check(Reason::Shape, n != own.len() || !b || !u);
    for own in 0..=n {
        for bundle in 0..=usize::from(b && !bundle.is_empty()) {
            for writes in 0..=usize::from(u && !uavs.is_empty()) {
                let mut x = Choice {
                    own,
                    bundle: bundle * s.table_srv_split().1.len(),
                    writes: writes * uavs.len(),
                    cost: 0,
                };
                if x.count() == 0 {
                    continue;
                }
                if x.count() > host::VIEW_INPUTS {
                    c.mark(Reason::Capacity);
                    continue;
                }
                x.cost = s.root_dwords() - (own + bundle + writes) as u32
                    + (start + x.count() as u32).next_multiple_of(4)
                    - s.user_data_dwords();
                if x.cost > 64 {
                    c.mark(Reason::Root);
                    continue;
                }
                options.push(x);
            }
        }
    }
    options.sort_by_key(|x| std::cmp::Reverse((x.benefit(), std::cmp::Reverse(x.cost))));
    options
}

#[derive(Debug, Clone, Copy)]
struct Move {
    reg: u8,
    uav: bool,
    shape: u8,
    word: u32,
}
fn plan(base: &HostShader, x: Choice) -> Option<(HostShader, Vec<Move>)> {
    if x.count() == 0 {
        return None;
    }
    let mut s = base.clone();
    s.dxil.clear();
    let mut moved = Vec::new();
    let mut word = s.user_data.iter().map(|u| u.index).max()?.checked_add(1)?;
    let (own, bundle) = base.table_srv_split();
    let start = own.len().checked_sub(x.own)?;
    let end = own.len() + x.bundle;
    if x.bundle != 0 && x.bundle != bundle.len() || x.writes != 0 && x.writes != base.promoted_table_uavs.len() {
        return None;
    }
    for (uav, range) in [
        (false, &base.promoted_table_srvs[start..end]),
        (true, &base.promoted_table_uavs[..x.writes]),
    ] {
        for &(reg, slot, entry, shape) in range {
            let class = if uav { UAV } else { SRV };
            if !valid_shape(class, shape) || word >= 64 {
                return None;
            }
            s.user_data.push(UserData {
                index: word,
                slot,
                dword: entry.checked_mul(8)?,
                root: RootType::Other(class + u32::from(shape)),
            });
            moved.push(Move { reg, uav, shape, word });
            word += 1;
        }
    }
    s.promoted_table_srvs.drain(start..end);
    if x.bundle != 0 {
        s.promoted_bundle = 0
    }
    s.promoted_table_uavs.drain(..x.writes);
    if s.root_dwords() != x.cost {
        return None;
    }
    host::InlinePlan::decode(&s)?;
    Some((s, moved))
}

// v1 keyed the entire parent file. Omit just the v2 wiring when computing
// that legacy fingerprint. Changes to the v1 pass still invalidate it.
pub(super) fn legacy_pass() -> blake3::Hash {
    let source = include_str!("../pipeline.rs");
    let crlf = source.contains("\r\n");
    let s = source
        .replace("\r\n", "\n")
        .replace(
            "super::inline_v2::legacy_pass()",
            r#"blake3::hash(include_bytes!("pipeline.rs"))"#,
        )
        .replace("pub(crate) mod inline_v2;\n\n", "")
        .replace("pub(crate) mod headroom;\n", "")
        .replace(
            "\n/// Whether startup or loading holds the title for pipeline compiles.\npub(crate) fn bulk_building() -> bool {\n    make::bulk_building()\n}\n",
            "",
        )
        .replace(
            "avail_memory_headroom, drawn_preload_floor, memory_freed, recovering_preloads, resample_drawn_preloads,",
            "avail_memory_headroom, drawn_preload_floor, recovering_preloads, resample_drawn_preloads,",
        )
        .replace(
            "budget_for(max, headroom::sample(headroom::MAX_AGE).map(|(commit, ram, _)| (commit, ram)))",
            "budget_for(max, make::avail_memory_headroom())",
        )
        .replace(
            "\n            .or_else(|| inline_v2::specialize(container, hash, host))",
            "",
        );
    blake3::hash(if crlf { s.replace('\n', "\r\n") } else { s }.as_bytes())
}

fn stage_identity(bytes: &[u8], base: &HostShader, dxil: &[u8]) -> [u8; 32] {
    static PASS: OnceLock<blake3::Hash> = OnceLock::new();
    let mut h = blake3::Hasher::new();
    h.update(
        PASS.get_or_init(|| {
            let mut h = blake3::Hasher::new();
            for source in [
                include_str!("inline_v2.rs"),
                include_str!("inline_v2/dxil.rs"),
                include_str!("host.rs"),
                include_str!("../draw/inline_bind.rs"),
                include_str!("../draw.rs"),
                include_str!("../pipeline.rs"),
            ] {
                h.update(blake3::hash(source.as_bytes()).as_bytes());
            }
            h.finalize()
        })
        .as_bytes(),
    );
    h.update(emit::key::SOURCES_DIGEST.as_bytes());
    h.update(&crate::shader_cache::translation_settings());
    h.update(&emit::rules_for(bytes));
    h.update(blake3::hash(bytes).as_bytes());
    h.update(&crate::shader_cache::abi_digest(base));
    h.update(blake3::hash(dxil).as_bytes());
    *h.finalize().as_bytes()
}

fn cache_key(identity: &[u8; 32], choice: Choice, out: &HostShader, moves: &[Move]) -> CacheKey {
    let mut h = blake3::Hasher::new();
    h.update(identity);
    h.update(&[choice.own as u8, choice.bundle as u8, choice.writes as u8]);
    h.update(&choice.cost.to_le_bytes());
    h.update(&crate::shader_cache::abi_digest(out));
    for m in moves {
        h.update(&[m.reg, m.uav as u8, m.shape, m.word as u8]);
    }
    CacheKey::for_version("shader.inline-v2.native", 2, h.finalize().as_bytes())
}
fn decode(key: &CacheKey, out: &HostShader, body: &[u8]) -> Option<Vec<u8>> {
    let (data, sum) = body.split_at_checked(body.len().checked_sub(32)?)?;
    if blake3::keyed_hash(key.as_bytes(), data).as_bytes() != sum {
        return None;
    }
    let (abi, code) = data.split_at_checked(32)?;
    let c = Container::parse(code).ok()?;
    if abi != crate::shader_cache::abi_digest(out)
        || c.size != code.len()
        || c.digest != emit::container_digest(code)
    {
        return None;
    }
    host::InlinePlan::decode(out)?;
    Some(code.to_vec())
}

// A missing optional SDK is different from a validator that rejected DXIL
// or a present library that could not initialize.
type Validator = emit::validator::Validator;
fn load_validator() -> Result<Option<Validator>, Reason> {
    load_validator_at(Validator::default_path().as_deref())
}

fn load_validator_at(path: Option<&std::path::Path>) -> Result<Option<Validator>, Reason> {
    match Validator::load(path) {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.starts_with("cannot load ") && path.is_none_or(|p| matches!(p.try_exists(), Ok(false))) => {
            Ok(None)
        }
        Err(e) => {
            tracing::debug!(%e, "inline v2 validator initialization failed");
            Err(Reason::Validation)
        }
    }
}

fn check_validation(result: Option<Result<(), String>>, strict: bool) -> Result<(), Reason> {
    match result {
        Some(Ok(())) => Ok(()),
        Some(Err(e)) => {
            #[cfg(test)]
            eprintln!("inline v2: {e}");
            tracing::debug!(%e, "inline v2 validation refused");
            Err(Reason::Validation)
        }
        None if strict => Err(Reason::Validation),
        None => {
            static NOTE: std::sync::Once = std::sync::Once::new();
            NOTE.call_once(|| tracing::info!("inline v2: external dxil.dll validation unavailable, using D3D12 pipeline creation and fallback"));
            Ok(())
        }
    }
}

fn validate(bytes: &[u8]) -> Result<(), Reason> {
    thread_local! {
        static VALIDATOR: std::cell::RefCell<Result<Option<Validator>, Reason>> =
            std::cell::RefCell::new(load_validator());
    }
    VALIDATOR.with_borrow_mut(|v| {
        let validator = v.as_mut().map_err(|r| *r)?;
        check_validation(validator.as_mut().map(|v| v.validate(&mut bytes.to_vec())), cfg!(test))
    })
}

fn derive(
    identity: &[u8; 32],
    base: &HostShader,
    dxil: &[u8],
    x: Choice,
    disk: Option<&Cache>,
) -> Result<HostShader, Reason> {
    let (mut out, moves) = plan(base, x).ok_or(Reason::Abi)?;
    let key = cache_key(identity, x, &out, &moves);
    if let Some(cache) = disk
        && let Ok(body) = std::fs::read(cache.path_for(&key))
        && let Some(code) = decode(&key, &out, &body)
    {
        // A different session may have populated this entry without the SDK.
        validate(&code)?;
        out.dxil = code;
        return Ok(out);
    }
    let zero = base
        .user_data
        .iter()
        .find(|u| u.root == RootType::Other(emit::USER_ZERO))
        .map(|u| u.index);
    if base.stage != HwStage::Cs && crate::vendor::dynamic_graphics_user_rows() && zero.is_none() {
        return Err(Reason::Abi);
    }
    out.dxil = dxil::rewrite(dxil, &moves, base.user_data_dwords(), out.user_data_dwords(), zero)
        .ok_or(Reason::Bitcode)?;
    validate(&out.dxil)?;
    if let Some(cache) = disk {
        let mut body = crate::shader_cache::abi_digest(&out).to_vec();
        body.extend(&out.dxil);
        body.extend(blake3::keyed_hash(key.as_bytes(), &body).as_bytes());
        if let Err(e) = cache.store(&key, &body) {
            tracing::debug!(%e,"inline v2 cache write failed")
        }
    }
    Ok(out)
}
fn disk() -> Option<&'static Cache> {
    static CACHE: OnceLock<Option<Cache>> = OnceLock::new();
    blobs::dir().and_then(|dir| {
        CACHE
            .get_or_init(|| Cache::open(dir.join("inline-v2-native-2")).ok())
            .as_ref()
    })
}
pub(super) fn specialize(bytes: &[u8], hash: &str, base: &HostShader) -> Option<HostShader> {
    if !compute() || base.stage != HwStage::Cs {
        return None;
    }
    let mut c = Census::default();
    let result = (|| {
        exclude(bytes, hash, "compute", base, &mut c)?;
        let x = choices(base, &mut c)[0];
        if x.count() == 0 {
            return Err(c.refusal());
        }
        let id = stage_identity(bytes, base, &base.dxil);
        derive(&id, base, &base.dxil, x, disk())
    })();
    record(&COMPUTE, result.as_ref().err().copied().unwrap_or(Reason::Selected));
    result.ok()
}

thread_local! {static TRYING:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};}
pub(super) fn trying_pair() -> bool {
    TRYING.get()
}

// The builder's device and logging adapters are outside its source-pinned
// root/PSO layout. Never drain the shared debug queue for a speculative
// pipeline. The normal retry retains the original warning and driver dump.
pub(super) mod diagnostics {
    pub(crate) use ::tracing::{debug, info, trace};

    pub(crate) struct PipelineHost(&'static crate::host::Host);
    pub(crate) fn pipeline_host() -> Option<PipelineHost> {
        crate::host::host().map(PipelineHost)
    }
    impl std::ops::Deref for PipelineHost {
        type Target = crate::host::Host;
        fn deref(&self) -> &Self::Target {
            self.0
        }
    }
    impl PipelineHost {
        pub(crate) fn log_messages(&self) {
            if !super::trying_pair() {
                self.0.log_messages();
            }
        }
    }

    // Demote only build failures. Unrelated warnings (e.g. unsupported
    // depth bounds) still belong to the normal diagnostic stream.
    macro_rules! pipeline_warning {
        (@refusal $($args:tt)*) => {{
            if $crate::pipeline::inline_v2::trying_pair() {
                ::tracing::debug!($($args)*);
            } else {
                ::tracing::warn!($($args)*);
            }
        }};
        (%$error:ident, ?$shaders:ident, $($args:tt)*) => {
            $crate::pipeline::inline_v2::diagnostics::warn!(@refusal %$error, ?$shaders, $($args)*)
        };
        (error = %$error:ident, ?$shaders:ident, $($args:tt)*) => {
            $crate::pipeline::inline_v2::diagnostics::warn!(@refusal error = %$error, ?$shaders, $($args)*)
        };
        ("host root signature: not serialized: {}", $text:expr) => {
            $crate::pipeline::inline_v2::diagnostics::warn!(@refusal "host root signature: not serialized: {}", $text)
        };
        ($($args:tt)*) => { ::tracing::warn!($($args)*) };
    }
    pub(crate) use pipeline_warning as warn;
}

fn pairs(a: &[Choice], b: &[Choice]) -> Vec<[Choice; 2]> {
    let mut r = Vec::new();
    for &left in a {
        for &right in b {
            if left.cost + right.cost <= 64 && left.count() + right.count() != 0 {
                r.push([left, right])
            }
        }
    }
    r.sort_by_key(|[a, b]| {
        let (x, y) = a.benefit();
        let (u, v) = b.benefit();
        std::cmp::Reverse((x + u, y + v, std::cmp::Reverse(a.cost + b.cost), b.count()))
    });
    r
}

// The native stage is immutable and linked variants never reach this cache.
// Serialize only producers for the same stage/choice. Keep weak references
// so releasing the last PSO also releases its container and derived DXIL.
type Entry = Arc<Mutex<Result<Weak<Shader>, Reason>>>;
#[derive(Default)]
struct Variants(Mutex<std::collections::HashMap<([u8; 32], Choice), Entry>>);
impl Variants {
    fn get(
        &self,
        identity: [u8; 32],
        choice: Choice,
        create: impl FnOnce() -> Result<Arc<Shader>, Reason>,
    ) -> Result<Arc<Shader>, Reason> {
        let entry = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry((identity, choice))
            .or_insert_with(|| Arc::new(Mutex::new(Ok(Weak::new()))))
            .clone();
        let mut slot = entry.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(live) = slot.as_ref().map_err(|r| *r)?.upgrade() {
            return Ok(live);
        }
        let stage = create();
        *slot = stage.as_ref().map(Arc::downgrade).map_err(|r| *r);
        stage
    }
}

fn owned(shader: &Shader, t: &Translated, mut host: HostShader) -> Arc<Shader> {
    let dxil = Arc::from(std::mem::take(&mut host.dxil));
    let selected = Translated {
        host,
        used: t.used.clone(),
        stores: t.stores,
        stores_by_address: t.stores_by_address,
        stores_images: t.stores_images,
        threads: t.threads,
        replaced: false,
        dxil: Mutex::new(Some(dxil)),
        plan: OnceLock::new(),
    };
    Arc::new(Shader {
        stage: shader.stage,
        hash: shader.hash.clone(),
        cull: shader.cull,
        container: shader.container.clone(),
        builder_spilled: OnceLock::new(),
        compile_started: Default::default(),
        translated: OnceLock::from(Some(selected)),
        unreplaced: OnceLock::new(),
        quad: OnceLock::new(),
    })
}

// Keep the successful half alive while trying a smaller choice on its
// partner. A negative proof belongs only to the exact failed choice.
fn select(
    stages: &[&Arc<Shader>],
    candidates: Vec<[Choice; 2]>,
    mut variant: impl FnMut(usize, Choice) -> Result<Arc<Shader>, Reason>,
) -> Result<Vec<Arc<Shader>>, Reason> {
    let mut retained: [Option<(Choice, Arc<Shader>)>; 2] = [None, None];
    let mut failure = Reason::Root;
    'pair: for candidate in candidates {
        let mut selected = Vec::with_capacity(stages.len());
        for (i, &s) in stages.iter().enumerate() {
            let x = candidate[i];
            if x.count() == 0 {
                selected.push(Arc::clone(s));
            } else if let Some((_, stage)) = retained[i].as_ref().filter(|(choice, _)| *choice == x) {
                selected.push(Arc::clone(stage));
            } else {
                match variant(i, x) {
                    Ok(stage) => {
                        retained[i] = Some((x, Arc::clone(&stage)));
                        selected.push(stage);
                    }
                    Err(reason) => {
                        failure = reason;
                        continue 'pair;
                    }
                }
            }
        }
        return Ok(selected);
    }
    Err(failure)
}

fn graphics_stages(shaders: &[Arc<Shader>]) -> Result<Vec<Arc<Shader>>, Reason> {
    static VARIANTS: std::sync::LazyLock<Variants> = std::sync::LazyLock::new(Default::default);
    let first = shaders
        .iter()
        .find(|s| matches!(s.stage, "mesh" | "vertex"))
        .ok_or(Reason::Special)?;
    let pixel = shaders.iter().find(|s| s.stage == "pixel");
    if shaders.len() != 1 + usize::from(pixel.is_some()) {
        return Err(Reason::Special);
    }
    let stages = std::iter::once(first).chain(pixel).collect::<Vec<_>>();
    let mut options = [vec![Choice::default()], vec![Choice::default()]];
    let mut bases = Vec::new();
    let mut refusal = Reason::NoTarget;
    for (i, s) in stages.iter().enumerate() {
        let t = s.translated().ok_or(Reason::Abi)?;
        if t.replaced {
            return Err(Reason::Replacement);
        }
        if t.stores
            || t.stores_by_address
            || t.stores_images
            || crate::shader_replace::stage_name(t.host.stage) != Some(s.stage)
        {
            return Err(Reason::Special);
        }
        let mut c = Census::default();
        exclude(&s.container, &s.hash, s.stage, &t.host, &mut c)?;
        options[i] = choices(&t.host, &mut c);
        if options[i].len() == 1 && c.refusal() != Reason::NoTarget {
            refusal = c.refusal();
        }
        bases.push(t);
    }
    if bases.iter().map(|t| t.host.root_dwords()).sum::<u32>() > 64 {
        return Err(Reason::Root);
    }
    let candidates = pairs(&options[0], &options[1]);
    if candidates.is_empty() {
        return Err(if options.iter().any(|o| o.len() > 1) {
            Reason::Root
        } else {
            refusal
        });
    }
    // Share the held bytecode, including across attempts with smaller budgets.
    let dxils = stages
        .iter()
        .map(|s| s.dxil_bytes(false, false).ok_or(Reason::Abi))
        .collect::<Result<Vec<_>, _>>()?;
    if first.stage == "mesh"
        && pixel.is_some()
        && emit::link_mesh(&first.container, &dxils[0], &dxils[1], false)
            .map_err(|_| Reason::Link)?
            .is_some()
    {
        return Err(Reason::Link);
    }
    let mut identities = [None, None];
    select(&stages, candidates, |i, choice| {
        let shader = stages[i];
        let t = bases[i];
        let id = *identities[i].get_or_insert_with(|| stage_identity(&shader.container, &t.host, &dxils[i]));
        VARIANTS.get(id, choice, || {
            let out = derive(&id, &t.host, &dxils[i], choice, disk())?;
            Ok(owned(shader, t, out))
        })
    })
}

pub(super) fn try_pair<T>(shaders: &[Arc<Shader>], build: impl FnOnce(&[Arc<Shader>]) -> Option<T>) -> Option<T> {
    let selected = match graphics_stages(shaders) {
        Ok(stages) => stages,
        Err(reason) => {
            record(&GRAPHICS, reason);
            return None;
        }
    };
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            TRYING.set(self.0)
        }
    }
    let _reset = Reset(TRYING.replace(true));
    let built = build(&selected);
    if !blobs::passed_over() {
        record(
            &GRAPHICS,
            if built.is_some() {
                Reason::Selected
            } else {
                Reason::Pipeline
            },
        );
    }
    built
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn legacy_v1_fingerprint() {
        assert_eq!(
            legacy_pass().to_hex().as_str(),
            if include_str!("../pipeline.rs").contains("\r\n") {
                "132debd2d2b73f6eed995268295d82ad271b02f9d297ac87bd41eb5322460754"
            } else {
                "2ebcfeb20d3a289478bd2821699bcedeba3cfb8d6bbb940eb7219c3ad381c42b"
            }
        );
    }
    #[test]
    fn missing_validator_only_relaxes_runtime_availability() {
        let absent = std::env::temp_dir().join("larp-inline-missing-sdk").join("dxil.dll");
        assert!(load_validator_at(Some(&absent)).unwrap().is_none());
        assert_eq!(check_validation(None, false), Ok(()));
        assert_eq!(check_validation(None, true), Err(Reason::Validation));
        for strict in [false, true] {
            assert_eq!(
                check_validation(Some(Err("invalid DXIL".into())), strict),
                Err(Reason::Validation)
            );
            assert_eq!(check_validation(Some(Ok(())), strict), Ok(()));
        }
    }

    #[test]
    fn graphics_partners_share_success_and_refuse_only_one_choice() {
        let cache = Variants::default();
        let fixture = |stage, name: &[u8]| {
            let mut shader = host::tests::binding_stage(false).shader;
            let s = Arc::get_mut(&mut shader).unwrap();
            s.stage = crate::shader_replace::stage_name(stage).unwrap();
            s.hash = blake3::hash(name).to_hex()[..16].to_owned();
            s.container = name.to_vec();
            let t = s.translated.get_mut().unwrap().as_mut().unwrap();
            t.host.stage = stage;
            if stage == HwStage::Vs {
                t.host.user_data.push(UserData {
                    index: 0,
                    slot: 1,
                    dword: 0,
                    root: RootType::Table,
                });
                t.host.promoted_table_srvs = vec![(0, 1, 1, 2), (1, 1, 2, 7)];
            }
            shader
        };
        let vertex = fixture(HwStage::Vs, b"shared");
        let a = fixture(HwStage::Ps, b"partner a");
        let b = fixture(HwStage::Ps, b"partner b");
        let base = &vertex.translated().unwrap().host;
        let identity = stage_identity(&vertex.container, base, b"native");
        let options = choices(base, &mut Census::default());
        let (large, small) = (options[0], options[1]);
        assert_eq!((large.count(), small.count()), (2, 1));
        let mut attempts = 0;
        let mut pipeline = |partner: &Arc<Shader>| {
            select(
                &[&vertex, partner],
                pairs(
                    &options,
                    &choices(&partner.translated().unwrap().host, &mut Census::default()),
                ),
                |i, x| {
                    assert_eq!(i, 0);
                    cache.get(identity, x, || {
                        attempts += 1;
                        if x == large {
                            return Err(Reason::Bitcode);
                        }
                        let (out, _) = plan(base, x).unwrap();
                        Ok(owned(&vertex, vertex.translated().unwrap(), out))
                    })
                },
            )
            .unwrap()
        };
        let left = pipeline(&a);
        let right = pipeline(&b);
        assert_ne!(left[1].hash, right[1].hash);
        assert_eq!(
            left[0]
                .translated()
                .unwrap()
                .plan()
                .inline
                .as_ref()
                .unwrap()
                .views
                .len(),
            1
        );
        assert!(Arc::ptr_eq(&left[0], &right[0]));
        assert!(!Arc::ptr_eq(&left[0], &vertex));
        assert_eq!(attempts, 2);
        assert_ne!(
            cache_key(&identity, large, base, &[]),
            cache_key(&identity, small, base, &[])
        );
        assert_ne!(identity, stage_identity(b"shared", base, b"different"));
    }

    #[test]
    fn malformed_v2_stage_keeps_its_plan_requirement() {
        let mut t = host::tests::binding_stage(false);
        let mut shader = t.translated().host.clone();
        shader.user_data.push(UserData {
            root: RootType::Other(SRV + 5),
            index: 64,
            slot: 0,
            dword: 0,
        });
        t.shader = owned(&t.shader, t.translated(), shader);
        let plan = t.translated().plan();
        assert!(plan.needs_inline_v2 && plan.inline.is_none());
    }

    #[test]
    fn pair_fits_actual_shared_budget() {
        let x = |cost, bundle| Choice {
            cost,
            bundle,
            ..Default::default()
        };
        let a = [x(28, 0), x(37, 3)];
        let b = [x(26, 0), x(25, 2)];
        assert_eq!(pairs(&a, &b)[0], [a[1], b[1]]);
        assert_eq!(pairs(&a, &[x(27, 0)]).len(), 1);
        assert!(pairs(&a, &[x(28, 0)]).is_empty());
        assert_eq!(
            pairs(&[x(26, 0), x(25, 3)], &[x(35, 0), x(42, 8)]),
            [[x(25, 3), x(35, 0)]]
        );
    }
    fn mixed() -> HostShader {
        let mut s = host::tests::binding_stage(false).translated().host.clone();
        s.stage = HwStage::Cs;
        s.root_srvs.push(emit::SLOT_TABLES);
        s.user_data.push(UserData {
            index: 0,
            slot: 4,
            dword: 0,
            root: RootType::Table,
        });
        s.promoted_table_srvs = vec![(0, 4, 3, 11), (1, 4, 4, 10), (2, 4, 5, 5), (3, 4, 6, 7)];
        s.raw_uav_shift_base = 1;
        s.promoted_bundle = 2;
        s.promoted_table_uavs.push((0, 4, 8, 0x8a));
        s
    }
    #[test]
    fn mixed_preserves_list_and_raw_ordinal() {
        let s = mixed();
        let x = choices(&s, &mut Census::default())[0];
        let (mut out, m) = plan(&s, x).unwrap();
        assert_eq!(m.len(), 4);
        assert_eq!(out.root_srvs, s.root_srvs);
        assert_eq!(out.user_data[0], s.user_data[0]);
        assert_eq!(out.promoted_table_srvs, [(0, 4, 3, 11)]);
        assert_eq!(out.raw_uav_shift_base, 1);
        assert_eq!(out.promoted_bundle, 0);
        let decoded = host::InlinePlan::decode(&out).unwrap();
        assert!(decoded.v2);
        assert_eq!(decoded.reads.len(), 3);
        assert!(decoded.views.iter().all(|v| !v.fed));
        out.user_data[1].dword = 3 * 8;
        assert!(host::InlinePlan::decode(&out).is_none());
        out.user_data[1].dword = 4 * 8;
        out.user_data[1].index = 16;
        assert!(host::InlinePlan::decode(&out).is_none());
    }
    #[test]
    fn bounded_partial_keeps_oversize_bundle() {
        let mut s = mixed();
        s.promoted_table_srvs = (0..34).map(|r| (r, 4, r.into(), 7)).collect();
        s.promoted_bundle = 33;
        s.promoted_table_uavs.clear();
        s.raw_uav_shift_base = 0;
        let mut c = Census::default();
        let x = choices(&s, &mut c)[0];
        assert_eq!(x.count(), 1);
        assert_ne!(c.0 & (1 << Reason::Capacity as u32), 0);
        let (out, _) = plan(&s, x).unwrap();
        assert_eq!(out.table_srv_split().1, s.table_srv_split().1);
        s.promoted_table_srvs.pop();
        s.promoted_bundle = 32;
        let x = choices(&s, &mut c)[0];
        assert_eq!(x.count(), 32);
        assert_eq!(plan(&s, x).unwrap().0.promoted_table_srvs, [(0, 4, 0, 7)]);
    }
    #[test]
    fn cache_rejects_wrong_key_and_malformed_payload() {
        let k = CacheKey::for_version("inline", 2, b"variant");
        let s = mixed();
        for n in 0..=100 {
            assert!(decode(&k, &s, &vec![0; n]).is_none());
        }
        let mut body = crate::shader_cache::abi_digest(&s).to_vec();
        body.extend(blake3::keyed_hash(k.as_bytes(), &body).as_bytes());
        assert!(decode(&k, &s, &body).is_none());
    }
    #[test]
    fn shape_and_class() {
        for shape in [5, 7, 10, 0x85, 0x87, 0x8a] {
            assert!(valid_shape(SRV, shape));
            assert_eq!(valid_shape(UAV, shape), shape & 127 != 5);
        }
        for shape in [0, 6, 9, 11, 0x4a] {
            assert!(!valid_shape(SRV, shape))
        }
    }
    #[test]
    #[ignore = "CPU-only native container census and DXIL validation"]
    fn inline_v2_native_corpus() {
        use std::collections::BTreeMap;
        let bytes = std::fs::read(std::env::var_os("LARP_INLINE_TEST_CONTAINERS").unwrap()).unwrap();
        crate::shader_replace::open().unwrap();
        let wave64 = std::env::var_os("LARP_INLINE_TEST_WAVE64").is_some_and(|v| v == "1");
        emit::set_host_nvidia(!wave64);
        emit::set_host_amd(wave64);
        emit::set_host_max_wave(if wave64 { 64 } else { 32 });
        assert_eq!(&bytes[..8], b"VICPSHD1");
        let limit = std::env::var("LARP_INLINE_TEST_LIMIT")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(100);
        let mut tail = &bytes[8..];
        let mut counts = BTreeMap::new();
        let mut seen = [0; 4];
        let mut mixed = 0;
        let mut shapes = BTreeMap::new();
        let mut n = 0;
        while !tail.is_empty() {
            let size = u32::from_le_bytes(tail[..4].try_into().unwrap()) as usize;
            let (bytes, rest) = tail[4..].split_at(size);
            tail = rest;
            let Ok(stage) = emit::translation_stage(bytes) else {
                continue;
            };
            let i = match stage {
                HwStage::Cs => 0,
                HwStage::Ps => 1,
                HwStage::Ms => 2,
                HwStage::Vs => 3,
                _ => continue,
            };
            if seen[i] >= limit {
                continue;
            }
            seen[i] += 1;
            let id = blake3::hash(bytes).to_hex();
            let hash = &id[..16];
            let Ok(s) = emit::translate(bytes) else {
                *counts.entry((i, Reason::Translation)).or_insert(0usize) += 1;
                continue;
            };
            let mut c = Census::default();
            let options = choices(&s, &mut c);
            let x = options[0];
            let result = (|| {
                exclude(
                    bytes,
                    hash,
                    crate::shader_replace::stage_name(stage).unwrap(),
                    &s,
                    &mut c,
                )?;
                if stage != HwStage::Cs {
                    let container = Container::parse(bytes).unwrap();
                    let programs =
                        larp_shader::native_programs(container.part(FourCC::DXIL).unwrap().data).unwrap();
                    let t = super::super::native_half(s.clone(), programs);
                    if t.stores || t.stores_by_address || t.stores_images {
                        return Err(Reason::Special);
                    }
                }
                if x.count() == 0 {
                    return Err(c.refusal());
                }
                let identity = stage_identity(bytes, &s, &s.dxil);
                let out = derive(&identity, &s, &s.dxil, x, None)?;
                assert_eq!(out.root_srvs, s.root_srvs);
                assert_eq!(out.root_dwords(), x.cost);
                let original = Container::parse(&s.dxil).unwrap();
                let derived = Container::parse(&out.dxil).unwrap();
                for signature in [FourCC::ISG1, FourCC::OSG1, FourCC::PSG1] {
                    assert_eq!(
                        original.part(signature).map(|p| p.data),
                        derived.part(signature).map(|p| p.data)
                    );
                }
                let (abi, moves) = plan(&s, x).unwrap();
                let key = cache_key(&identity, x, &abi, &moves);
                let mut body = crate::shader_cache::abi_digest(&out).to_vec();
                body.extend(&out.dxil);
                body.extend(blake3::keyed_hash(key.as_bytes(), &body).as_bytes());
                assert_eq!(decode(&key, &abi, &body).as_deref(), Some(out.dxil.as_slice()));
                let other = cache_key(&identity, Choice::default(), &abi, &moves);
                assert!(decode(&other, &abi, &body).is_none());
                body[32] ^= 1;
                assert!(decode(&key, &abi, &body).is_none());
                if stage == HwStage::Cs && compute() && !inline_cs::enabled() {
                    assert_eq!(
                        super::super::shader_for_preparation(bytes, hash, Ok(s.clone())).unwrap(),
                        out
                    );
                    let mut live = s.clone();
                    assert!(!super::super::replace(bytes, hash, "compute", &mut live, false).unwrap());
                    assert_eq!(live, out);
                }
                if matches!(stage, HwStage::Vs | HwStage::Ms) && graphics() {
                    let live = super::super::shader(crate::shader_replace::stage_name(stage).unwrap(), bytes);
                    // Seed the precise translation under test. A lazy live
                    // translation would probe adapter limits and change the
                    // emission profile in the middle of a CPU-only run.
                    if live.translated.get().is_none() {
                        let c = Container::parse(bytes).unwrap();
                        let programs = larp_shader::native_programs(c.part(FourCC::DXIL).unwrap().data).unwrap();
                        let mut t = super::super::native_half(s.clone(), programs);
                        t.store_dxil();
                        assert!(live.translated.set(Some(t)).is_ok());
                    }
                    let mut attempts = 0;
                    let failed: Option<()> = try_pair(std::slice::from_ref(&live), |selected| {
                        attempts += 1;
                        assert!(trying_pair());
                        let stage = &selected[0];
                        assert!(!Arc::ptr_eq(stage, &live));
                        let plan = stage.translated().unwrap().plan();
                        assert!(plan.inline.as_ref().is_some_and(|p| p.v2));
                        assert_eq!(plan.lists, s.root_srvs.contains(&emit::SLOT_TABLES));
                        // The base cache can only reload the unmodified program.
                        assert!(
                            stage
                                .shed_dxil_if_safe_with(false, true, &|_, _| Some(s.dxil.clone()))
                                .is_none()
                        );
                        assert!(stage.dxil_bytes(false, false).unwrap().as_ref() == out.dxil, "{hash}");
                        None
                    });
                    assert!(failed.is_none() && attempts == 1 && !trying_pair());
                    assert!(live.translated().unwrap().plan().inline.is_none());
                    assert!(live.dxil_bytes(false, false).unwrap().as_ref() == s.dxil, "{hash}");
                }
                mixed += usize::from(s.root_srvs.contains(&emit::SLOT_TABLES));
                for v in host::InlinePlan::decode(&out).unwrap().views.iter() {
                    *shapes
                        .entry((i, v.kind == larp_shader::ResourceType::Uav, v.shape & 127))
                        .or_insert(0usize) += 1;
                }
                n += 1;
                Ok(Reason::Selected)
            })();
            let r = result.unwrap_or_else(|e| {
                c.mark(e);
                e
            });
            *counts.entry((i, r)).or_insert(0usize) += 1;
            if std::env::var_os("LARP_INLINE_TEST_VERBOSE").is_some() {
                println!(
                    "{stage:?} {hash} {r:?} bits={:x} old={} lists={} proposal={x:?}",
                    c.0,
                    s.root_dwords(),
                    s.root_srvs.contains(&emit::SLOT_TABLES)
                )
            }
        }
        println!("wave64={wave64} CS PS MS VS {seen:?} validated={n} mixed={mixed} {counts:?} {shapes:?}");
        assert!(n > 0);
        assert!(!counts.keys().any(|(_, r)| *r == Reason::Validation));
    }
}
