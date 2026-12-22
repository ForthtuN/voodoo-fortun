//! The card's memory as one budget for the whole layer: what the system
//! allows, what the layer aims to stay under, and what each pool may be
//! asked to give up for it.
//!
//! The system accounts a budget of the card's own memory to the process and
//! does not refuse what goes past it: it moves the excess to the PC's
//! memory, the card then reads it from there, and frames take seconds until
//! the device is removed (two release runs on a card with a budget of
//! 7.1 GB, as a Series S: 11.8 and 13.6 GB in use at the removal). Nothing
//! of the title's sizes itself by the host's card (its budgets are constants
//! by console), so the bound is the layer's to keep. `crate::hostmem` is
//! the account of what each pool holds; this module is what is done with it.
//!
//! **The figures.** The system's budget and use ([`figures`]) are asked once
//! a frame and held: every reader in a frame goes by the same figures, and
//! a copy made on a title thread costs no call into the system. The launch
//! may name a lower budget (`larp run --card-budget`, [`ask`]): for a
//! card other programs share, and for a run on a large card that is to
//! behave as a small one.
//!
//! **The target** is the budget less a margin ([`Figures::target`]): the
//! system's budget moves by hundreds of MB while a title runs, and what no
//! pool names (the runtime's and the driver's own) grows with it. The layer
//! aims to keep the use at or under the target.
//!
//! **The classes.** A pool is of one class ([`Class`]), which says what is
//! done with it when the use nears the target, in this order:
//! - a cache is dropped (the kept mip textures, `crate::mips` `Store::trim`;
//!   free space of the layer's heaps);
//! - what can be placed in the PC's memory instead is placed there
//!   ([`may_place`], asked when a copy is made);
//! - the title's own demand is left to the title, which bounds it by its
//!   stream budget: that budget stepped down while the world ran had the
//!   title retry refused loads tens of thousands of times a frame and shed
//!   slowly, so nothing here moves it; the player can ask for coarser
//!   streamed textures (the texture detail, [`ask_texture_drop`]), and the
//!   streaming pressure ([`Pressure`]) thins far textures first while the
//!   pool refuses or the card is past its target, which the title then
//!   streams by its own level choice;
//! - the rest is required and is never refused.
//!
//! What was given up is counted in every build and said with the account's
//! line ([`line`]).

use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

use crate::hostmem::Pool;

pub(crate) mod placeline;
mod observed;
pub use observed::observe_settings;
pub(crate) use observed::{observe_adapter, observed_vendor, vram_settings};
mod heap_budget;
pub(crate) use heap_budget::{perf_5496_enabled, PlacedGuard, reserve_under_target, reserve_under_target_known, over_target};

/// What may be done with a pool's memory when the use nears the target
/// (module comment), in the order it is done.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Class {
    /// Held to save work, made again from what the title or the layer still
    /// has: dropped first.
    Cache = 0,
    /// On the card for speed, with a variant in the PC's memory.
    Placeable,
    /// What the title streams, bounded by its own stream budget.
    TitleDemand,
    /// What the title's frame cannot do without.
    Required,
}

/// Every class, in [`Class`]'s order, with its name in the line.
pub(crate) const CLASSES: [(Class, &str); 4] = [
    (Class::Cache, "cache"),
    (Class::Placeable, "placeable"),
    (Class::TitleDemand, "the title's streaming"),
    (Class::Required, "required"),
];

/// The class of `pool`'s memory on the card. The streamed textures are two
/// classes in one pool: the kept ones are a cache, counted apart by the
/// caller (`crate::mips::kept_bytes`).
pub(crate) fn class(pool: Pool) -> Class {
    match pool {
        Pool::Streamed | Pool::Geometry => Class::TitleDemand,
        Pool::Copies | Pool::Bind => Class::Placeable,
        Pool::Textures
        | Pool::FedHeap
        | Pool::RayTracing
        | Pool::FrameGen
        | Pool::Sharpen
        | Pool::RayReconstruction
        | Pool::Upload
        | Pool::ReadBack
        | Pool::Diagnostics
        | Pool::AliasPool => Class::Required,
    }
}

/// The budget the launch asked for, in bytes; 0: the system's.
static ASKED: AtomicU64 = AtomicU64::new(0);

/// Configured card budget without querying the driver or taking LOOK.
pub(crate) fn configured_budget() -> u64 {
    ASKED.load(Relaxed)
}

/// The launch names a budget of the card's memory (`larp run
/// --card-budget`), in bytes: it takes the place of the system's where it
/// is lower. Call before the title runs.
pub fn ask(budget: Option<u64>) {
    ASKED.store(budget.unwrap_or(0), Relaxed);
    if let Some(b) = budget {
        tracing::info!("card memory: budget {} MB (--card-budget); the lower of it and the system's holds", b >> 20);
    }
}

/// The card's memory as the layer goes by it, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Figures {
    /// The budget: the system's, or the launch's where that is lower.
    pub(crate) budget: u64,
    /// The system's own budget.
    pub(crate) system: u64,
    /// The card's own memory in use, by the system's count.
    pub(crate) used: u64,
}

// Leave room for a map load and the first generated frames on resume.
// The copy admission reserve separately accounts for resident SDK resources.
fn fg_headroom(generated: u32) -> u64 {
    match generated {
        0 => 0,
        n => (384 + 64 * u64::from(n - 1)) << 20,
    }
}

/// Keep the larger of a thirty-second of the budget and [`MARGIN_LEAST`]
/// (LarpCity PR #5691), plus any frame generation headroom.
fn target_for(budget: u64, headroom: u64) -> u64 {
    budget.saturating_sub((budget / 32).max(MARGIN_LEAST)).saturating_sub(headroom)
}

#[cfg(test)]
thread_local! {
    // Exercise real budget consumers without changing the process-wide FG settings.
    pub(super) static TEST_GENERATED_EACH: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

fn configured_fg_headroom() -> u64 {
    #[cfg(test)]
    if let Some(generated) = TEST_GENERATED_EACH.get() {
        return fg_headroom(generated);
    }
    fg_headroom(crate::dlssfg::generated_each().max(crate::xefg::reserved_generated_each()))
}

impl Figures {
    /// Target after the ordinary budget margin, before reserving FG burst room.
    pub(crate) fn base_target(&self) -> u64 {
        target_for(self.budget, 0)
    }

    /// The usual margin plus burst room at the configured rate, even when
    /// a menu temporarily stops generation. XeSS reports its SDK-clamped count.
    pub(crate) fn target(&self) -> u64 {
        target_for(self.budget, configured_fg_headroom())
    }

    /// Respect a lower launch budget. A zero DXGI budget gives no usable limit.
    pub(crate) fn over_budget(&self) -> bool {
        self.budget != 0 && self.used > self.budget
    }

    /// The free space the streamed textures' heaps are held at while the
    /// use is near the target (`crate::mips` `Store::trim`): what the
    /// textures of the next frames take with no heap made. A sixteenth of
    /// the budget, between [`RESERVE_LEAST`] and [`RESERVE_MOST`].
    pub(crate) fn reserve(&self) -> u64 {
        (self.budget / 16).clamp(RESERVE_LEAST, RESERVE_MOST)
    }
}

/// The least margin between the budget and the target. (A sixteenth of the
/// budget, at least 256 MB, held a 6 GB card at 4.7-4.8 GB of a budget of
/// 5226 MB that never moved, with streamed textures thinned for want of
/// room.)
/// (LarpCity PR #5691.)
const MARGIN_LEAST: u64 = 160 << 20;
/// The bounds of [`Figures::reserve`].
const RESERVE_LEAST: u64 = 256 << 20;
const RESERVE_MOST: u64 = 1 << 30;

/// How long figures are held when no frame begins (a load).
const HELD: Duration = Duration::from_millis(50);

/// The last look at the system: the frame and the time of it, what it
/// gave, and the published texture and copy heap bytes then.
#[derive(Clone, Copy, Default)]
struct Look {
    frame: u64,
    at: Option<Instant>,
    figures: Option<Figures>,
    heaps: u64,
    slabs: u64,
    placed: u64,
    // Far thinning and demotion include FG burst room. Only time inside
    // the ordinary budget margin counts toward sustained pressure.
    over_since: Option<u64>,
    margin_since: Option<u64>,
}

/// Looks taken since the start. Separate from [`LOOKS`], which the log line
/// resets.
static SAMPLE: AtomicU64 = AtomicU64::new(0);

/// The id of the last shared look: tells a new one apart without taking
/// [`LOOK`] on every texture release.
pub(crate) fn sample_id() -> u64 {
    SAMPLE.load(Relaxed)
}

static LOOK: Mutex<Look> = Mutex::new(Look {
    frame: 0, at: None, figures: None, heaps: 0, slabs: 0, placed: 0, over_since: None, margin_since: None,
});

/// The figures of this frame and the streamed textures' heaps' bytes at the
/// look that gave them, plus copies admitted since. Ask the system on the
/// first call of a frame and after [`HELD`] where none begins.
fn look() -> Look {
    *locked_look()
}

fn locked_look() -> std::sync::MutexGuard<'static, Look> {
    let mut l = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut l);
    l
}

fn refresh_look(l: &mut Look) {
    let frame = crate::frame::current();
    if l.at.is_some_and(|at| l.frame == frame && at.elapsed() < HELD) {
        return;
    }
    // Reconcile committed bytes before the query; keep in-flight scratch
    // reservations. Preserve Vodka's own target and pressure policy.
    if perf_5496_enabled() {
        heap_budget::refresh();
    }
    // Only published slabs may be absorbed by this sample. Reservations
    // still in CreateHeap remain charged across a frame boundary.
    l.slabs = crate::ownedslab::stats().1;
    l.record(frame, fresh_figures());
    l.heaps = crate::texheap::bytes().map_or(0, |[heaps, _]| heaps);
    l.placed = 0;
    l.at = Some(Instant::now());
    SAMPLE.fetch_add(1, Relaxed);
    add(LOOKS, 1);
    if pressure_figures(l.figures).is_some_and(|f| f.used > f.target()) {
        add(LOOKS_OVER, 1);
    }
}

/// A zero budget gives no pressure signal. Keep the raw sample for accounting.
pub(crate) fn pressure_figures(card: Option<Figures>) -> Option<Figures> {
    card.filter(|f| f.budget != 0)
}

/// The system's local-memory budget as limited by the launch setting.
pub(crate) fn effective_budget(system: u64) -> u64 {
    capped_budget(system, ASKED.load(Relaxed))
}

fn capped_budget(system: u64, asked: u64) -> u64 {
    if asked == 0 { system } else { system.min(asked) }
}

/// Sample after a large allocation without resetting this frame's placement accounting.
pub(crate) fn fresh_figures() -> Option<Figures> {
    crate::host::host().and_then(|h| h.video_memory()).map(|[system, used, ..]| Figures {
        budget: effective_budget(system),
        system,
        used,
    })
}

/// The figures with the id of the look that gave them, paired under
/// [`LOOK`]. Includes a look taken by this call.
pub(crate) fn sampled_figures() -> (u64, Option<Figures>) {
    let l = locked_look();
    (sample_id(), l.figures)
}

/// The card's memory as the layer goes by it this frame; `None`: the
/// system reports no figures.
pub(crate) fn figures() -> Option<Figures> {
    look().figures
}

/// Reporting must not trigger a new DXGI sample.
pub(crate) fn last_figures() -> Option<Figures> {
    LOOK.try_lock().ok()?.figures
}

/// The texture detail the player asked for (`larp_game` `settings.rs`
/// `Target::TextureDetail`): how many levels below the title's choice every
/// streamed texture is asked for, 0 to 2. The title's own band choice is
/// replaced whole by one that takes this many bands off its answer
/// (`apps/larp` `hooks.rs` `stream_band`); the title then drops the
/// levels through its own jobs and sets its own views. Textures loaded
/// whole with their resource have no bands and keep every level.
static TEXTURE_DROP: AtomicU64 = AtomicU64::new(0);

/// Whether the title's band choice is the layer's (`stream_band` placed).
static TEXTURE_DROP_PLACED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The player's texture detail: `levels` below the title's choice.
pub fn ask_texture_drop(levels: u32) {
    let levels = levels.min(MOST_TEXTURE_DROP);
    if TEXTURE_DROP.swap(u64::from(levels), Relaxed) != u64::from(levels) {
        tracing::info!("card memory: streamed textures {levels} levels below the title's choice");
    }
}

/// The most levels [`ask_texture_drop`] takes: the bands are four, and the
/// coarsest stays.
const MOST_TEXTURE_DROP: u32 = 2;

/// The levels below the title's choice; read at every band the title
/// chooses.
pub fn texture_drop() -> u32 {
    TEXTURE_DROP.load(Relaxed) as u32
}

/// The levels below the title's choice for a texture the title put in
/// `band` (0 the coarsest, 3 the finest and nearest): the player's texture
/// detail, or the streaming pressure's where that asks for more
/// ([`Pressure`]). Called at every band the title chooses; the pressure is
/// stepped by the frame ([`pressure_tick`]), not here: the title chooses
/// bands only when it looks at a texture again, which may be seldom.
/// (LarpCity PR #5691.)
pub fn band_drop(band: u32) -> u32 {
    BAND_CALLS.fetch_add(1, Relaxed);
    texture_drop().max(adaptive_drop(PRESSURE_LEVEL.load(Relaxed) as u32, band))
}

/// Bands chosen since the start, for the pressure's periodic line.
static BAND_CALLS: AtomicU64 = AtomicU64::new(0);

/// The levels the streaming pressure `level` takes off a texture in `band`:
/// the farthest bands first, the nearest last, so what is in front of the
/// camera keeps its detail longest.
///
/// Each step changes the request by at most one mip per band. The
/// stream_band hook saturates at band 0. Only emergency pressure takes
/// two mips off band 3 (#1905).
pub(crate) fn adaptive_drop(level: u32, band: u32) -> u32 {
    const DROPS: [[u32; 4]; MOST_PRESSURE as usize + 1] = [
        [0, 0, 0, 0],
        [1, 1, 0, 0],
        [2, 1, 1, 0],
        [3, 2, 1, 1],
        [3, 2, 2, 2],
    ];
    DROPS[level.min(MOST_PRESSURE) as usize][band.min(3) as usize]
}

/// The streaming pressure: how far the streamed textures are thinned below
/// the title's choice, by distance ([`adaptive_drop`]), so the title's
/// streamed pool and the card hold what is near and needed now.
///
/// The title's streaming is sized for a console's memory. On a small card
/// its pool fills, and the title then retries the loads refused at the
/// pool's budget without end: tens of millions of refusals a minute, each
/// under its pager's lock, the CPU spent on them and the refused models
/// (roads, faces) and their lighting left out (#3080). Thinning far textures
/// gives that room back to what is near, which the title then streams by its
/// own jobs; its own priorities and prefetch by motion stay its own.
///
/// Stepped once a frame: up one level after [`RAISE_FRAMES`] frames in a row
/// with refusals the elastic budget cannot absorb or below the card's
/// [pressure floor](CardPressure::floor). Down one after a calm of
/// [`LOWER_FRAMES`] frames without uncovered refusals above the card's
/// floor. Emergency levels need confirmed room below the usual margin.
/// Using only the FG reserve allows recovery to level 2, even with a
/// busy pool. The calm doubles when a lowering is undone within its
/// bounce window, up to [`MOST_BOUNCES`] doublings, and halves for each full
/// window a lowering holds. Emergency levels use a longer window to
/// cover sustained pressure. A card with room stays at level 0.
/// (LarpCity PR #5691.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pressure {
    pub(crate) level: u32,
    /// Frames in a row under pressure, and calm.
    hot: u32,
    calm: u32,
    /// Lowerings undone soon after, which lengthen the calm asked for.
    bounces: u32,
    /// Frames since the last lowering (saturating); `u32::MAX` once it was
    /// undone, or before the first.
    since_lower: u32,
    /// Whether the last lowering stepped down from an emergency level.
    lowered_emergency: bool,
}

/// One frame's figures for [`Pressure::step`].
/// (LarpCity PR #5691.)
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sample {
    /// Refusals remaining after accounting for an increase in the pool budget.
    pub(crate) refused: u64,
    /// The pool's use in thousandths of its budget.
    pub(crate) pool_milli: u64,
    card: CardPressure,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CardPressure {
    Unknown,
    Clear,
    FgReserve,
    Margin,
    Sustained,
    OverBudget,
}

impl CardPressure {
    fn floor(self) -> u32 {
        match self {
            Self::Unknown | Self::Clear => 0,
            Self::FgReserve | Self::Margin => CARD_OVER,
            Self::Sustained => EMERGENCY,
            Self::OverBudget => MOST_PRESSURE,
        }
    }
}

pub(crate) const MOST_PRESSURE: u32 = 4;
/// Keep the nearest band whole for short excursions into the margin.
const CARD_OVER: u32 = 2;
const EMERGENCY: u32 = 3;
const SUSTAINED_FRAMES: u64 = 300;
const RAISE_FRAMES: u32 = 8;
const LOWER_FRAMES: u32 = 150;
const BOUNCE_FRAMES: u32 = 300;
// Leaving level 3 resets the margin streak. Returning on sustained
// pressure takes SUSTAINED_FRAMES + RAISE_FRAMES - 1 frames (307).
const EMERGENCY_BOUNCE_FRAMES: u32 = 600;
const MOST_BOUNCES: u32 = 3;

impl Default for Pressure {
    fn default() -> Self {
        Self::NEW
    }
}

impl Pressure {
    /// At level 0, with no lowering behind it.
    const NEW: Pressure = Pressure {
        level: 0, hot: 0, calm: 0, bounces: 0, since_lower: u32::MAX, lowered_emergency: false,
    };

    /// Steps by one frame's figures; the new level if it changed.
    pub(crate) fn step(&mut self, s: Sample) -> Option<u32> {
        self.since_lower = self.since_lower.saturating_add(1);
        // The first raise undoes the last lowering. Use the same window for
        // both decisions so an expired lowering cannot count on a later raise.
        let bounce_frames = if self.lowered_emergency { EMERGENCY_BOUNCE_FRAMES } else { BOUNCE_FRAMES };
        // The lowering held: ask for less calm again, at any level. A small
        // card rarely reaches level 0.
        if self.since_lower != u32::MAX && self.since_lower.is_multiple_of(bounce_frames) {
            self.bounces = self.bounces.saturating_sub(1);
        }
        let floor = if s.refused > 0 { MOST_PRESSURE } else { s.card.floor() };
        if self.level < floor {
            self.calm = 0;
            self.hot += 1;
            if self.hot >= RAISE_FRAMES {
                self.hot = 0;
                if self.since_lower < bounce_frames {
                    self.bounces = (self.bounces + 1).min(MOST_BOUNCES);
                    // One lowering is undone once, and earns no decay.
                    self.since_lower = u32::MAX;
                }
                self.level += 1;
                return Some(self.level);
            }
            return None;
        }
        self.hot = 0;
        // Neither an unknown budget nor a brief dip out of sustained
        // pressure confirms enough room to restore near mips.
        let needs_room = self.level >= EMERGENCY || s.pool_milli >= 900;
        let has_room = matches!(s.card, CardPressure::Clear | CardPressure::FgReserve);
        if self.level == floor || (needs_room && !has_room) {
            self.calm = 0;
            return None;
        }
        self.calm += 1;
        if self.level > 0 && self.calm >= LOWER_FRAMES << self.bounces {
            self.calm = 0;
            self.lowered_emergency = self.level >= EMERGENCY;
            self.level -= 1;
            self.since_lower = 0;
            return Some(self.level);
        }
        None
    }
}

/// [`Pressure::level`], read at every band.
static PRESSURE_LEVEL: AtomicU64 = AtomicU64::new(0);
/// The frame the pressure was last stepped in.
static PRESSURE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// The pressure, cumulative refusal counts and observations since the last summary.
static PRESSURE: Mutex<(Pressure, Refusals, BudgetWindow)> =
    Mutex::new((Pressure::NEW, Refusals { budget: 0, space: 0 }, BudgetWindow::EMPTY));

/// A brief spike or budget cut can be gone by the next summary (#1236, #1239).
/// Adapted from hodenbaer's VODKA #1201 (1d8e69f1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct BudgetWindow {
    world: observed::Window,
    samples: u64,
    over_target: u64,
    at_budget: u64,
    min_headroom_mb: Option<i64>,
    refused: u64,
}

impl BudgetWindow {
    const EMPTY: Self = Self { world: observed::Window::EMPTY, samples: 0, over_target: 0, at_budget: 0, min_headroom_mb: None, refused: 0 };

    fn observe(&mut self, frame: u64, card: Option<Figures>, refused: u64) -> Option<(Figures, Self)> {
        // Count all pool refusals, including ones the elastic budget can absorb.
        // Keep the interval if DXGI has no usable budget on the summary frame.
        self.refused = self.refused.saturating_add(refused);
        let f = card.filter(|f| f.budget != 0)?;
        self.samples += 1;
        self.over_target += u64::from(f.used > f.target());
        self.at_budget += u64::from(f.used >= f.budget);
        // Pair usage with this sample's effective budget. Subtract before
        // rounding down to MiB so even a one-byte overrun stays negative.
        let room = ((i128::from(f.budget) - i128::from(f.used)) >> 20) as i64;
        self.min_headroom_mb = Some(self.min_headroom_mb.map_or(room, |min| min.min(room)));
        frame.is_multiple_of(SUMMARY_FRAMES).then(|| (f, std::mem::replace(self, Self::EMPTY)))
    }
}

#[derive(Default)]
struct Refusals {
    budget: u64,
    space: u64,
}

impl Refusals {
    // The same budget delta drives the elastic step and its pressure decision.
    fn sample(&mut self, budget: u64, space: u64) -> Self {
        let delta = Self { budget: budget.saturating_sub(self.budget), space: space.saturating_sub(self.space) };
        *self = Self { budget, space };
        delta
    }
}

/// A budget refusal while the pool is growing can be retried with more room.
/// An allocation that did not fit the arena still needs relief. Use the actual
/// increase, including the last step to the ceiling (adapted from Ki4o112's
/// VODKA #1174 and #1199 for #962).
fn shortage(refused: u64, space: u64, budget: u64, next_budget: Option<u64>) -> u64 {
    if next_budget.is_some_and(|next| next > budget) { space } else { refused }
}

/// Steps the pressure once for the title's frame `frame`; called as the
/// frame begins (`crate::frame`). A second call for the same frame does
/// nothing.
/// (LarpCity PR #5691: compaction cadence hook.)
pub(crate) fn pressure_tick(frame: u64) {
    let last = PRESSURE_FRAME.load(Relaxed);
    if last == frame || PRESSURE_FRAME.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let sample = look();
    let card = sample.figures;
    // Only this function accesses PRESSURE, always by try_lock. Serialize
    // the sample and elastic step so two ticks cannot consume the same event.
    let Ok(mut g) = PRESSURE.try_lock() else { return };
    let Some((budget_total, space_total, used, budget)) = crate::pager::pressure_sample() else { return };
    let (p, seen, window) = &mut *g;
    let delta = seen.sample(budget_total, space_total);
    let refused = delta.budget.saturating_add(delta.space);
    // Without a usable budget, keep the pool size and count real refusals.
    let valid_card = pressure_figures(card);
    let next_budget = valid_card
        .and_then(|f| crate::pager::elastic_tick(f.used, texture_heap_room(), f.target(), delta.budget));
    let pressure = sample.pressure();
    let pool_milli = if budget == 0 { 0 } else { (u128::from(used) * 1000 / u128::from(budget)) as u64 };
    let shortage = shortage(refused, delta.space, budget, next_budget);
    if let Some(level) = p.step(Sample { refused: shortage, pool_milli, card: pressure }) {
        PRESSURE_LEVEL.store(u64::from(level), Relaxed);
        tracing::info!(
            level,
            pool_mb = used >> 20,
            budget_mb = budget >> 20,
            refused,
            shortage,
            card_over = pressure.floor() != 0,
            card_over_budget = pressure == CardPressure::OverBudget,
            "streaming pressure: far streamed textures thinned to level {level} of {MOST_PRESSURE} (0: as the title \
             chooses); the nearest keep their detail longest"
        );
    }
    if let Some(f) = card {
        window.world.sample(f, p.level);
    }
    if let Some((f, interval)) = window.observe(frame, card, refused) {
        let level = p.level;
        drop(g);
        interval.world.publish();
        summary(level, used, budget, refused, f, interval);
    }
}

/// Free space in the texture heaps the pool's next textures are placed in,
/// less one heap (the allocator keeps one empty): room under the card's
/// target for the elastic budget (`crate::pager`).
/// (LarpCity PR #5691.)
fn texture_heap_room() -> u64 {
    crate::texheap::bytes().map_or(0, |[heaps, taken]| {
        heaps.saturating_sub(taken).saturating_sub(crate::texheap::block())
    })
}

/// Frames between two [`summary`] lines (about half a minute at 30).
const SUMMARY_FRAMES: u64 = 900;

// Adapted from readmet3xt-lab/Beer-by-Foxhound 8605958 (GPL-3.0-or-later).
// Sample only for the periodic summary. Missing counters must not look like
// zero headroom when a query is unsupported.
#[cfg(windows)]
fn host_memory_mb() -> [Option<u64>; 4] {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    let mut process = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    let mut system = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    // SAFETY: our current process and two writable structures of the declared sizes.
    let process_ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut process, process.cb) } != 0;
    // SAFETY: dwLength names the size of the provided output structure.
    let system_ok = unsafe { GlobalMemoryStatusEx(&mut system) } != 0;
    [
        process_ok.then_some(process.WorkingSetSize as u64 >> 20),
        process_ok.then_some(process.PagefileUsage as u64 >> 20),
        system_ok.then_some(system.ullAvailPhys >> 20),
        system_ok.then_some(system.ullAvailPageFile >> 20),
    ]
}

// Includes holes and retained capacity. This is neither a placement limit
// nor a pressure input. Keep this out of refresh_look and the LOOK lock.
fn pool_free_mb(pools: crate::texheap::PoolBytes) -> [u64; 5] {
    pools.map(|[heap, taken]| heap.saturating_sub(taken) >> 20)
}

/// The card's memory in one line, in every build: the use against the
/// budget and target, the streamed textures' heaps and what they hold, the
/// compaction (`crate::mips` `compact`), the pool and the pressure. The
/// figures a run on a small card is judged by.
/// (LarpCity PR #5691.)
fn summary(level: u32, pool: u64, pool_budget: u64, refused: u64, f: Figures, interval: BudgetWindow) {
    let mb = |b: u64| b >> 20;
    let (heaps, taken, pool_free_mb) = crate::texheap::block_usage()
        .map_or((0, 0, None), |([_, pooled, all, taken], pools)| {
            (pooled, taken.saturating_sub(all.saturating_sub(pooled)), Some(pool_free_mb(pools)))
        });
    let [moved, moved_bytes, dropped, no_room] = crate::mips::compacted();
    let a = crate::hostmem::now();
    let pools = a
        .largest(crate::hostmem::Place::Card)
        .iter()
        .map(|(pool, bytes)| format!("{pool:?} {}", mb(*bytes)))
        .collect::<Vec<_>>()
        .join(", ");
    let free = mb(a.free[crate::hostmem::Place::Card as usize]);
    let [placed_card_free_mb, placed_fixed_tiles_free_mb, placed_geometry_tiles_free_mb] =
        crate::heaps::card_free_mb();
    let (slab_live, slab_kept) = crate::ownedslab::stats();
    let rt = crate::rt::memory();
    #[cfg(windows)]
    let [ram_mb, committed_mb, pc_ram_free_mb, pc_commit_free_mb] = host_memory_mb();
    #[cfg(not(windows))]
    let [ram_mb, committed_mb, pc_ram_free_mb, pc_commit_free_mb] = [None::<u64>; 4];
    let [live, placed_count, placed, held_count, held] = crate::resource::texture_memory_summary();
    let [idle_lowered, idle_raised, idle_max_us] = crate::resource::priority_counts();
    tracing::info!(
        pools = %pools,
        idle_lowered,
        idle_raised,
        idle_max_us,
        host_textures_mb = mb(live),
        placed_textures = placed_count,
        placed_textures_mb = mb(placed),
        evicted_held = held_count,
        evicted_held_mb = mb(held),
        ram_mb,
        committed_mb,
        pc_ram_free_mb,
        pc_commit_free_mb,
        free_in_layer_heaps_mb = free,
        placed_card_free_mb,
        placed_fixed_tiles_free_mb,
        placed_geometry_tiles_free_mb,
        pool_free_mb = ?pool_free_mb,
        pool_order = "medium,targets,4KiB,large,huge",
        card_mb = mb(f.used),
        budget_mb = mb(f.budget),
        target_mb = mb(f.target()),
        budget_samples = interval.samples,
        over_target_samples = interval.over_target,
        at_budget_samples = interval.at_budget,
        min_headroom_mb = interval.min_headroom_mb,
        window_refused = interval.refused,
        heaps_mb = mb(heaps),
        taken_mb = mb(taken),
        kept_mb = mb(crate::mips::kept_bytes()),
        moved,
        moved_mb = mb(moved_bytes),
        dropped,
        no_room,
        pool_mb = mb(pool),
        pool_budget_mb = mb(pool_budget),
        refused,
        level,
        // (Each host pipeline's code lies in the card's memory in no pool:
        // what the driver holds grows with them.)
        pipelines = { let [made, loaded, ..] = crate::pipeline::host_counts(); made + loaded },
        // Logical copies overlap their physical heaps. Never add these gauges.
        copies_owned_mb = mb(crate::shadow::owned_copies()[1] + crate::shadow::uploaded_copies()[1]),
        copies_mapped_win_mb = mb(crate::shadow::MAPPED[0].load(Relaxed)),
        copies_slab_live_mb = mb(slab_live),
        copies_slab_kept_mb = mb(slab_kept),
        rt_slabs = mb(rt.slabs),
        rt_leased = mb(rt.leased),
        rt_slab_count = rt.slab_count,
        rt_own_slabs = rt.own_slabs,
        rt_title_in_slabs = mb(rt.title_in_slabs),
        rt_positions_held = mb(rt.positions_held),
        rt_positions_used = mb(rt.positions_used),
        rt_blocks_held = mb(rt.blocks_held),
        rt_transient = mb(rt.transient),
        rt_live_tables = mb(rt.live_tables),
        compact_unread = rt.compact_unread,
        title_compacted = rt.title_compacted,
        prebuilt_compacted = rt.prebuilt_compacted,
        compacted_from_mb = mb(rt.compacted_from),
        compacted_to_mb = mb(rt.compacted_to),
        compactions_abandoned = rt.compactions_abandoned,
        "card memory summary"
    );
    // LARP_LOG_STREAM_PRESSURE=1 adds placement counters to the regular
    // pressure diagnostics without changing the pressure policy.
    #[cfg(feature = "diagnostics")]
    placeline::pressure_log::summary();
}

/// The streaming pressure's level now, for the menu and the panel.
/// (LarpCity PR #5691.)
pub fn pressure_level() -> u32 {
    PRESSURE_LEVEL.load(Relaxed) as u32
}

/// The title's band choice is the layer's: [`ask_texture_drop`] reaches it.
pub fn texture_drop_placed() {
    TEXTURE_DROP_PLACED.store(true, Relaxed);
}

/// The texture detail's line for the menu: empty when it takes effect.
pub fn texture_drop_status() -> String {
    if TEXTURE_DROP_PLACED.load(Relaxed) {
        String::new()
    } else {
        "not in effect: the title's band choice is not the layer's on this build".to_owned()
    }
}

/// Price both texture and DEFAULT copy heap growth since the DXGI sample.
/// Published and in-flight slab capacity are counted once in reserved().
pub(crate) fn may_grow(bytes: u64) -> bool {
    let snapshot = {
        let mut current = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        refresh_look(&mut current);
        let mut snapshot = *current;
        if perf_5496_enabled() {
            // Pair the ledger with the same DXGI sample under LOOK.
            snapshot.placed = heap_budget::total();
        }
        snapshot
    };
    may_grow_after(snapshot, crate::texheap::bytes().map(|[heaps, _]| heaps), crate::ownedslab::reserved(), bytes)
}

fn may_grow_after(l: Look, heaps: Option<u64>, slabs: u64, bytes: u64) -> bool {
    let Some(f) = l.figures else { return true };
    let grown = heaps.map_or(0, |heaps| heaps.saturating_sub(l.heaps));
    fits_growth(f.target(), f.used, l.placed, grown, slabs.saturating_sub(l.slabs), bytes)
}

fn fits_growth(target: u64, used: u64, placed: u64, grown: u64, slabs: u64, bytes: u64) -> bool {
    u128::from(used) + u128::from(placed) + u128::from(grown) + u128::from(slabs) + u128::from(bytes)
        <= u128::from(target)
}

/// Whether a copy of title memory of `bytes` may be made in the card's
/// memory instead of the PC's (`crate::shadow`): with it the use stays
/// under the copy admission limit ([`copy_placement_cap`]). Copies are made as
/// the world loads, before its textures and targets are on the card: the
/// fifth is theirs.
/// With no figures, it may. What was allowed since the frame's look is
/// counted with the use: a load makes many copies between two looks.
pub(crate) fn may_place(bytes: u64) -> bool {
    let mut look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut look);
    let Some(f) = look.figures else { return true };
    if perf_5496_enabled() {
        return heap_budget::admit_copy(f, bytes, look.copy_cap(f).saturating_sub(look.slab_growth()));
    }
    if bytes > look.room(f) {
        return false;
    }
    look.placed += bytes;
    true
}

impl Look {
    fn record(&mut self, frame: u64, figures: Option<Figures>) {
        self.record_with_headroom(frame, figures, configured_fg_headroom());
    }

    fn record_with_headroom(&mut self, frame: u64, figures: Option<Figures>, headroom: u64) {
        let consecutive = frame == self.frame || frame == self.frame.saturating_add(1);
        let streak = |since: Option<u64>, active: bool| {
            active.then_some(if consecutive { since.unwrap_or(frame) } else { frame })
        };
        let card = pressure_figures(figures);
        let above_target = |room| card.is_some_and(|f| f.used > target_for(f.budget, room));
        self.over_since = streak(self.over_since, above_target(headroom));
        self.margin_since = streak(self.margin_since, above_target(0));
        self.frame = frame;
        self.figures = figures;
    }

    /// Adapted from Testgithub-cpu's VODKA #1377 and VGLALALA's vodka-rdna
    /// 9cd83d07. Only a real budget overrun asks for level 4 without refusals.
    fn pressure(&self) -> CardPressure {
        let Some(f) = pressure_figures(self.figures) else { return CardPressure::Unknown };
        if f.over_budget() {
            return CardPressure::OverBudget;
        }
        match self.margin_since {
            Some(first) if self.frame.saturating_sub(first) >= SUSTAINED_FRAMES - 1 => CardPressure::Sustained,
            Some(_) => CardPressure::Margin,
            None if self.over_since.is_some() => CardPressure::FgReserve,
            None => CardPressure::Clear,
        }
    }

    fn demote_due(&self, pending: u64, force: bool) -> bool {
        let Some(f) = pressure_figures(self.figures) else { return false };
        let sustained = self.over_since.is_some_and(|first| self.frame.saturating_sub(first) >= 2);
        (force || f.budget < SHARE_UNDER)
            && (f.used >= f.budget || sustained)
            && f.used.saturating_sub(pending) > f.target().saturating_sub(128 << 20)
    }

    fn copy_cap(&self, f: Figures) -> u64 {
        static RESERVE: std::sync::LazyLock<Option<u64>> = std::sync::LazyLock::new(|| {
            std::env::var("LARP_COPY_ADMIT_RESERVE_MB").ok()?.trim().parse::<u64>().ok()
                .map(|mib| mib.saturating_mul(1 << 20))
        });
        // Keep the configured floor through loading and pauses. Only stack
        // reserves for live features, reading published state under LOOK.
        if RESERVE.is_some() {
            copy_placement_cap(f.budget, upscaler_on(), 0, *RESERVE)
        } else {
            let rr = crate::dlss::rr_resident();
            let fg = crate::dlssfg::reserved_generated_each().max(crate::xefg::reserved_generated_each());
            let features = feature_reserve_bytes(rr, crate::dlss::nr::reserve_active(), fg, crate::framewarp::reserve_active());
            copy_placement_cap(f.budget, upscaler_on() || crate::xefg::presents(), features, None)
        }
    }

    fn slab_growth(&self) -> u64 {
        crate::ownedslab::reserved().saturating_sub(self.slabs)
    }

    fn room(&self, f: Figures) -> u64 {
        let placed = if perf_5496_enabled() { heap_budget::total() } else { self.placed };
        self.copy_cap(f).saturating_sub(f.used).saturating_sub(placed).saturating_sub(self.slab_growth())
    }
}

const NR_ROOM: u64 = 768 << 20;
const FG_BASE_ROOM: u64 = 512 << 20;
const FG_EXTRA_FRAME_ROOM: u64 = 128 << 20;
const FRAME_WARP_ROOM: u64 = 256 << 20;

/// Combined VRAM reserve for initialized NGX/Streamline/XeFG/Frame Warp
/// features whose internal runtime allocations are outside `hostmem` pools.
/// Stacked features add up (e.g. RR + NR + 4x MFG + Frame Warp = 2,304 MiB)
/// while idle/off runs reserve 0 bytes.
fn feature_reserve_bytes(rr: bool, nr: bool, fg_generated_each: u32, frame_warp: bool) -> u64 {
    let mut reserve = 0u64;
    if rr {
        reserve += UPSCALER_ROOM;
    }
    if nr {
        reserve += NR_ROOM;
    }
    if fg_generated_each > 0 {
        let extra = u64::from(fg_generated_each.saturating_sub(1).min(2));
        reserve += FG_BASE_ROOM + extra * FG_EXTRA_FRAME_ROOM;
    }
    if frame_warp {
        reserve += FRAME_WARP_ROOM;
    }
    reserve
}

/// Keep the placement reserve separate from texture pressure and compaction.
/// An explicit zero restores the original cap, including its RR/FG allowance.
fn copy_placement_cap(budget: u64, upscaler: bool, features: u64, reserve: Option<u64>) -> u64 {
    let room = match reserve {
        Some(0) => return placement_cap(budget, upscaler),
        Some(bytes) => bytes,
        None if budget >= SHARE_UNDER => features,
        None if upscaler => features.max(768 << 20),
        None => features.max(512 << 20),
    };
    (budget / 10 * 8).saturating_sub(room).max(budget / 2)
}

/// Nonblocking recheck for the shadow owner. The caller owns the mode
/// switch and supplies bytes already scheduled for release.
#[allow(dead_code)]
pub(crate) fn demote_due(pending: u64, force: bool) -> bool {
    LOOK.try_lock().is_ok_and(|l| {
        l.frame == crate::frame::current() && l.at.is_some_and(|at| at.elapsed() < HELD) && l.demote_due(pending, force)
    })
}

/// Arm the promotion cooldown after publishing a cold mirror demotion.
#[allow(dead_code)]
pub(crate) fn note_demotion(frame: u64) {
    placeline::COOLDOWN_UNTIL.fetch_max(frame.saturating_add(600), Relaxed);
}

/// What the copies leave on a card under [`SHARE_UNDER`] for Ray
/// Reconstruction or frame generation, past the fifth: their own targets
/// and input copies, and what NGX and Streamline make for themselves, which
/// no pool names. An estimate, not a measurement: at a 1440p render the
/// guides are about 100 MB and frame generation's input copies 30 to 45 MB
/// a frame held, and the runtimes' own share is not reported.
const UPSCALER_ROOM: u64 = 512 << 20;

/// The legacy placement limit, still used for texture compaction: four
/// fifths of the budget, less [`UPSCALER_ROOM`] on a card under
/// [`SHARE_UNDER`] with Ray Reconstruction or frame generation on. A copy
/// past it is placed in the PC's memory, which costs reads over the bus;
/// past the budget the system pages and the device is removed.
fn placement_cap(budget: u64, upscaler: bool) -> u64 {
    let cap = budget / 10 * 8;
    if upscaler && budget < SHARE_UNDER { cap.saturating_sub(UPSCALER_ROOM) } else { cap }
}

/// Whether Ray Reconstruction or frame generation is on, so takes card
/// memory of its own ([`placement_cap`]).
fn upscaler_on() -> bool {
    crate::rr::ready() || crate::dlssfg::generated_each() > 0
}

/// Start checking for stranded texture memory once sampled use passes the
/// legacy placement cap, or sooner if the card is within 256 MiB of its target.
/// A copy can still spill earlier because [`may_place`] also counts the
/// request and placements since the sample. Adapted from Arkenoz's VODKA #1008.
pub(crate) fn compaction_threshold(f: Figures) -> u64 {
    compaction_threshold_for(f, upscaler_on())
}

pub(crate) fn compaction_threshold_for(f: Figures, upscaler: bool) -> u64 {
    f.target().saturating_sub(256 << 20).min(placement_cap(f.budget, upscaler))
}

fn placement_room() -> u64 {
    let mut look = LOOK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    refresh_look(&mut look);
    look.figures.map_or(0, |f| look.room(f))
}

/// Whether the host copies of the title's alias pool share memory as the
/// title's resources share pages (`crate::poolheap`): on a card whose
/// budget is under [`SHARE_UNDER`]. Sharing saves memory and nothing else,
/// so a card with room keeps a host copy of its own for each resource.
/// `LARP_ALIAS_SHARE=1` or `0` says it for the run, whatever the card.
pub(crate) fn share_pool() -> bool {
    static ASKED: std::sync::LazyLock<Option<bool>> =
        std::sync::LazyLock::new(|| match std::env::var("LARP_ALIAS_SHARE").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        });
    // By the first usable figures, and then for the run: the budget
    // moves while the title runs, and a pool laid out is not taken apart.
    static BY_BUDGET: OnceLock<bool> = OnceLock::new();
    ASKED.unwrap_or_else(|| cached_tight_budget(&BY_BUDGET, figures))
}

/// Whether the card's budget is under [`SHARE_UNDER`] (e.g. 8 GB GPUs),
/// independent of `LARP_ALIAS_SHARE`: used to pick smaller streamed-texture
/// pool blocks to curb heap slack and WDDM paging near the VRAM budget.
pub(crate) fn tight_budget() -> bool {
    static TIGHT: OnceLock<bool> = OnceLock::new();
    cached_tight_budget(&TIGHT, figures)
}

fn cached_tight_budget(cache: &OnceLock<bool>, sample: impl FnOnce() -> Option<Figures>) -> bool {
    match cache.get() {
        Some(&tight) => tight,
        None => pressure_figures(sample()).is_some_and(|f| *cache.get_or_init(|| f.budget < SHARE_UNDER)),
    }
}

/// The budget under which the alias pool's host copies share memory
/// ([`share_pool`]): as a Series S, with a host copy each, the layer held
/// 9.4 to 9.7 GB on the card. (The system's budget is under the card's
/// size: a card of 10 GB has about 9.)
const SHARE_UNDER: u64 = 10 << 30;

// What was given up and what went past the target, since the last line.
const LOOKS: usize = 0;
const LOOKS_OVER: usize = 1;
/// Kept textures dropped for the target, and their bytes.
pub(crate) const KEPT_DROPPED: usize = 2;
pub(crate) const KEPT_DROPPED_BYTES: usize = 3;
/// Textures placed in a heap made past the target (no room in the heaps
/// there were), and textures larger than a heap, given one of their own.
pub(crate) const PAST_TARGET: usize = 4;
pub(crate) const OWN_HEAP: usize = 5;
/// Streamed textures placed; those of them placed on 4 KiB, and the bytes
/// that took less than the default alignment would have
/// (`crate::texheap`).
pub(crate) const PLACED: usize = 6;
pub(crate) const PLACED_SMALL: usize = 7;
pub(crate) const PLACED_SMALL_SAVED: usize = 8;
const COUNTS: usize = 9;

static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

/// Counts `n` of `what` (one of the constants above).
pub(crate) fn add(what: usize, n: u64) {
    COUNT[what].fetch_add(n, Relaxed);
}

/// The budget's part of the account's line (`crate::hostmem` `line`), with
/// `kept` bytes of kept textures and the account `a`; the counts are since
/// the last call.
pub(crate) fn line(a: &crate::hostmem::Account, kept: u64) -> String {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed));
    let mb = |b: u64| b >> 20;
    let Some(f) = figures() else {
        return "; the card's budget: the system reports no figures, so nothing is bounded".to_owned();
    };
    let mut by = [0u64; CLASSES.len()];
    for (pool, bytes) in a.largest(crate::hostmem::Place::Card) {
        by[class(pool) as usize] += bytes;
    }
    // The kept textures are the streamed pool's cache; the heaps' free
    // space is nobody's.
    let kept = kept.min(by[Class::TitleDemand as usize]);
    by[Class::TitleDemand as usize] -= kept;
    by[Class::Cache as usize] += kept + a.free[crate::hostmem::Place::Card as usize];
    let named: u64 = by.iter().sum();
    by[Class::Required as usize] += f.used.saturating_sub(named);
    let classes = CLASSES.iter().map(|&(class, name)| format!("{name} {}", mb(by[class as usize]))).collect::<Vec<_>>().join(", ");
    let heaps = crate::texheap::blocks().map_or(String::new(), |[blocks, pooled, all]| {
        let taken = crate::texheap::bytes().map_or(0, |[_, taken]| taken.saturating_sub(all.saturating_sub(pooled)));
        let [moved, moved_bytes, dropped, no_room] = crate::mips::compacted();
        format!(
            "; the streamed textures' heaps: {blocks} blocks ({} MB pooled, {} MB of them taken), {} MB in heaps of one \
             texture; compacted since the start: {moved} textures moved ({} MB), {dropped} kept ones dropped from \
             sparse heaps, {no_room} moves with no room",
            mb(pooled),
            mb(taken),
            mb(all.saturating_sub(pooled)),
            mb(moved_bytes)
        )
    });
    format!(
        "; the card's budget: target {} of a budget of {}{}, the use {} it by {}; by class: {classes} (what no pool names \
         is with the required){heaps}; since the last line: {} of {} looks over the target, {} kept textures dropped for \
         it ({} MB), {} textures placed in a heap made past it, {} given a heap of their own; of {} streamed textures \
         placed {} on 4 KiB, {} MB less than at 64 KiB",
        mb(f.target()),
        mb(f.budget),
        if f.budget < f.system { " (--card-budget)" } else { "" },
        if f.used > f.target() { "over" } else { "under" },
        mb(f.used.abs_diff(f.target())),
        c[LOOKS_OVER],
        c[LOOKS],
        c[KEPT_DROPPED],
        mb(c[KEPT_DROPPED_BYTES]),
        c[PAST_TARGET],
        c[OWN_HEAP],
        c[PLACED],
        c[PLACED_SMALL],
        mb(c[PLACED_SMALL_SAVED]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_free_space_preserves_all_five_indices_and_saturates() {
        let mib = 1 << 20;
        let pools = [[2 * mib, 1], [4 * mib, 2 * mib], [3 * mib, 0], [mib, mib + 1], [7 * mib, 2 * mib]];
        assert_eq!(pool_free_mb(pools), [1, 2, 3, 0, 5]);
        assert_eq!(pool_free_mb([[0, 0]; 5]), [0; 5]);
    }

    const GIB: u64 = 1 << 30;
    /// A Series S-like budget: what the system gives an 8 GB card.
    const EIGHT_GB_BUDGET: u64 = 71 * GIB / 10;

    #[test]
    fn zero_budget_skips_pressure_sampling_but_keeps_refusals() {
        let invalid = Figures { budget: 0, system: 0, used: 4 * GIB };
        let sample = pressure_figures(Some(invalid));
        assert!(sample.is_none());
        assert_eq!(shortage(7, 2, GIB, sample.map(|f| f.target())), 7);
        let valid = Figures { budget: 3 * GIB, system: 3 * GIB, ..invalid };
        assert!(pressure_figures(Some(valid)).is_some_and(|f| f.used > f.target()));
    }

    #[test]
    fn launch_cap_can_only_lower_a_known_budget() {
        assert_eq!(capped_budget(0, 7 * GIB), 0);
        assert_eq!(capped_budget(14 * GIB, 0), 14 * GIB);
        assert_eq!(capped_budget(14 * GIB, 7 * GIB), 7 * GIB);
        assert_eq!(capped_budget(7 * GIB, 14 * GIB), 7 * GIB);
    }

    #[test]
    fn caches_only_the_first_usable_budget() {
        let roomy = Figures { budget: 14 * GIB, system: 14 * GIB, used: 4 * GIB };
        let unknown = Figures { budget: 0, system: 0, ..roomy };
        let tight = Figures { budget: 7 * GIB, system: 7 * GIB, ..roomy };
        for (initial, expected) in [(roomy, false), (tight, true)] {
            let cache = OnceLock::new();
            assert!(!cached_tight_budget(&cache, || None));
            assert!(!cached_tight_budget(&cache, || Some(unknown)));
            assert_eq!(cache.get(), None);
            assert_eq!(cached_tight_budget(&cache, || Some(initial)), expected);
            assert_eq!(cached_tight_budget(&cache, || panic!("valid budget already latched")), expected);
        }
    }

    #[test]
    fn growth_counts_copies_since_sample() {
        assert!(fits_growth(100, 70, 10, 15, 0, 5));
        assert!(!fits_growth(100, 70, 10, 15, 0, 6));
        assert!(fits_growth(100, 70, 0, 15, 0, 6));
        assert!(!fits_growth(u64::MAX, u64::MAX, 1, 0, 0, 1));
    }

    #[test]
    fn heap_growth_check_counts_copies_admitted_since_the_look() {
        let f = Figures { budget: 8 * GIB, system: 8 * GIB, used: 6 * GIB };
        let room = f.target() - f.used;
        // 64 MiB of heap growth since the look, and copies admitted since.
        let grown = 64 << 20;
        let at_look = GIB;
        let heaps = Some(at_look + grown);
        let mut l = Look { figures: Some(f), heaps: at_look, ..Look::default() };
        assert!(may_grow_after(l, heaps, 0, room - grown));
        l.placed = 1;
        assert!(!may_grow_after(l, heaps, 0, room - grown));
        assert!(may_grow_after(l, heaps, 0, room - grown - 1));
        assert!(may_grow_after(Look::default(), heaps, u64::MAX, u64::MAX));
    }

    #[test]
    fn slab_growth_and_in_flight_capacity_are_priced_once() {
        let slab = 16 << 20;
        let mut f = Figures { budget: 8 * GIB, system: 8 * GIB, used: 0 };
        f.used = f.target() - slab - 3;
        let l = Look { figures: Some(f), slabs: GIB, heaps: GIB, placed: 1, ..Look::default() };
        assert!(may_grow_after(l, Some(GIB + 2), GIB, slab));
        assert!(!may_grow_after(l, Some(GIB + 2), GIB + slab, slab));
        assert!(may_grow_after(l, Some(GIB + 2), GIB + slab, 0));
        assert!(!may_grow_after(l, Some(GIB + 2), GIB + slab, 1));
        assert!(may_grow_after(l, Some(GIB + 2), 0, slab));
    }

    #[cfg(windows)]
    #[test]
    fn summary_samples_process_and_system_memory() {
        let [ram, committed, ram_free, commit_free] = host_memory_mb();
        assert!(ram.is_some_and(|mb| mb > 0));
        assert!(committed.is_some());
        assert!(ram_free.is_some());
        assert!(commit_free.is_some());
    }

    #[test]
    fn budget_window_pairs_each_use_with_its_effective_budget_and_resets_after_reporting() {
        let mut window = BudgetWindow::EMPTY;
        let f = Figures { budget: 7 * GIB, system: 8 * GIB, used: 7 * GIB - (16 << 20) };
        assert!(window.observe(1, Some(f), 2).is_none());
        assert_eq!(window.min_headroom_mb, Some(16));
        let capped = Figures { budget: 5 * GIB, used: 5 * GIB, ..f };
        assert!(window.observe(2, Some(capped), 0).is_none());
        assert_eq!(window.min_headroom_mb, Some(0));
        assert!(window.observe(3, Some(Figures { used: capped.used + 1, ..capped }), 4).is_none());
        let recovered = Figures { used: f.target(), ..f };
        let (last, report) = window.observe(SUMMARY_FRAMES, Some(recovered), 1).unwrap();
        assert_eq!(last.used, f.target());
        assert_eq!(report.min_headroom_mb, Some(-1));
        assert_eq!((report.samples, report.over_target, report.at_budget, report.refused), (4, 3, 2, 7));
        assert_eq!(window, BudgetWindow::EMPTY);
        let (_, next) = window.observe(2 * SUMMARY_FRAMES, Some(f), 0).unwrap();
        assert_eq!((next.samples, next.min_headroom_mb, next.refused), (1, Some(16), 0));
    }

    #[test]
    fn budget_window_retains_refusals_and_prior_samples_until_a_valid_summary() {
        let mut window = BudgetWindow::EMPTY;
        let f = Figures { budget: 7 * GIB, system: 8 * GIB, used: 7 * GIB + 1 };
        assert!(window.observe(1, Some(f), 0).is_none());
        assert!(window.observe(SUMMARY_FRAMES, None, 12).is_none());
        assert!(window.observe(2 * SUMMARY_FRAMES, Some(Figures { budget: 0, ..f }), 3).is_none());
        let (_, report) = window.observe(3 * SUMMARY_FRAMES, Some(Figures { used: 0, ..f }), 0).unwrap();
        assert_eq!((report.samples, report.over_target, report.at_budget, report.refused), (2, 1, 1, 15));
        assert_eq!(report.min_headroom_mb, Some(-1));
    }

    #[test]
    fn an_eight_gb_card_keeps_room_for_the_upscaler_and_frame_generation() {
        let plain = placement_cap(EIGHT_GB_BUDGET, false);
        let upscaled = placement_cap(EIGHT_GB_BUDGET, true);
        assert_eq!(plain, EIGHT_GB_BUDGET / 10 * 8, "with neither on, as before");
        assert_eq!(plain - upscaled, UPSCALER_ROOM);
        assert_eq!(copy_placement_cap(EIGHT_GB_BUDGET, true, 0, Some(0)), upscaled);
        assert_eq!(copy_placement_cap(EIGHT_GB_BUDGET, false, 0, Some(0)), plain);
    }

    #[test]
    fn demotion_needs_consecutive_samples_and_stops_at_projected_headroom() {
        let mut l = Look::default();
        let mut f = Figures { budget: 6 * GIB, system: 6 * GIB, used: 0 };
        f.used = f.target() + 1;
        for frame in [1, 1, 2, 4, 5] {
            l.record(frame, Some(f));
            assert!(!l.demote_due(0, false));
        }
        l.record(6, Some(f));
        assert!(l.demote_due(128 << 20, false));
        assert!(!l.demote_due((128 << 20) + 1, false));
        l.record(7, None);
        assert!(!l.demote_due(0, true));
        l.record(8, Some(Figures { used: f.budget, ..f }));
        assert!(l.demote_due(0, false));
        l.record(9, Some(Figures { used: SHARE_UNDER, budget: SHARE_UNDER, ..f }));
        assert!(!l.demote_due(0, false));
        assert!(l.demote_due(0, true));
        l.record(10, Some(Figures { budget: 0, ..f }));
        assert!(!l.demote_due(0, true));
    }

    #[test]
    fn tight_copy_reserve_does_not_move_pressure_or_compaction() {
        for budget in [5226 << 20, 7064 << 20, SHARE_UNDER, 11500 << 20] {
            let f = Figures { budget, system: budget, used: 0 };
            let base = budget / 10 * 8;
            for upscaler in [false, true] {
                let tight = budget < SHARE_UNDER;
                let reserve = if !tight { 0 } else if upscaler { 768 << 20 } else { 512 << 20 };
                let legacy = base - if tight && upscaler { UPSCALER_ROOM } else { 0 };
                assert_eq!(copy_placement_cap(budget, upscaler, 0, None), base - reserve);
                assert_eq!(copy_placement_cap(budget, upscaler, 0, Some(0)), legacy);
                assert_eq!(copy_placement_cap(budget, upscaler, 0, Some(u64::MAX)), budget / 2);
                assert_eq!(copy_placement_cap(budget, upscaler, 0, Some(1 << 20)), base - (1 << 20));
                assert_eq!(compaction_threshold_for(f, upscaler), legacy);
                assert_eq!(f.target(), budget - budget / 32);
            }
        }
        assert_eq!(copy_placement_cap(GIB, true, 0, None), GIB / 2);
    }

    #[test]
    fn eight_gb_copy_floor_survives_loading_before_rr_or_fg_initializes() {
        let base = EIGHT_GB_BUDGET / 10 * 8;
        let idle = feature_reserve_bytes(false, false, 0, false);
        assert_eq!(copy_placement_cap(EIGHT_GB_BUDGET, true, idle, None), base - (768 << 20));
        assert_eq!(copy_placement_cap(EIGHT_GB_BUDGET, false, idle, None), base - (512 << 20));
    }

    #[test]
    fn feature_reserve_scales_across_stacked_ngx_and_fg_features() {
        assert_eq!(feature_reserve_bytes(false, false, 0, false), 0);
        assert_eq!(feature_reserve_bytes(true, false, 0, false), 512 << 20);
        assert_eq!(feature_reserve_bytes(false, true, 0, false), 768 << 20);
        assert_eq!(feature_reserve_bytes(false, false, 1, false), 512 << 20);
        assert_eq!(feature_reserve_bytes(false, false, 2, false), 640 << 20);
        assert_eq!(feature_reserve_bytes(false, false, 3, false), 768 << 20);
        assert_eq!(feature_reserve_bytes(false, false, 0, true), 256 << 20);
        // Stacked RR + NR + 4x MFG + Frame Warp reserves 2,304 MiB.
        assert_eq!(feature_reserve_bytes(true, true, 3, true), 2304 << 20);
    }

    #[test]
    fn feature_reserve_applies_to_12gb_and_16gb_cards_and_respects_floor_and_env() {
        let stacked = feature_reserve_bytes(true, true, 3, true);
        for budget in [11 * GIB, 15 * GIB, 16 * GIB, 24 * GIB] {
            let base = budget / 10 * 8;
            assert_eq!(copy_placement_cap(budget, false, 0, None), base);
            assert_eq!(copy_placement_cap(budget, true, stacked, None), base - stacked);
            // Explicit LARP_COPY_ADMIT_RESERVE_MB=0 restores stock placement_cap.
            assert_eq!(copy_placement_cap(budget, true, stacked, Some(0)), base);
            assert_eq!(
                copy_placement_cap(budget, true, stacked, Some(1024 << 20)),
                base - (1024 << 20)
            );
        }
        // Tight cards keep at least the 512 / 768 MiB floor and clamp at budget / 2.
        let small = 6 * GIB;
        assert_eq!(copy_placement_cap(small, false, 256 << 20, None), small / 10 * 8 - (512 << 20));
        assert_eq!(copy_placement_cap(small, true, stacked, None), small / 2);
    }

    #[test]
    fn cards_with_room_place_as_before_with_the_upscaler_on() {
        for budget in [SHARE_UNDER, 15 * GIB, 16 * GIB, 22 * GIB, 24 * GIB] {
            assert_eq!(placement_cap(budget, true), budget / 10 * 8, "budget {} MB", budget >> 20);
            assert_eq!(placement_cap(budget, false), budget / 10 * 8);
        }
    }

    #[test]
    fn the_target_is_unchanged_by_the_upscaler_room() {
        // (LarpCity PR #5691: the margin is a thirty-second now.)
        let f = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 0 };
        assert_eq!(f.target(), EIGHT_GB_BUDGET - EIGHT_GB_BUDGET / 32);
    }

    #[test]
    fn compaction_threshold_aligns_with_placement_cap() {
        let card = |budget| Figures { budget, system: budget, used: 0 };
        let f = card(EIGHT_GB_BUDGET);
        let plain = compaction_threshold_for(f, false);
        assert_eq!(plain, placement_cap(f.budget, false));
        assert!(plain < f.target() - (256 << 20));
        assert_eq!(compaction_threshold_for(f, true), plain - UPSCALER_ROOM);
        for budget in [SHARE_UNDER, 16 * GIB] {
            assert_eq!(compaction_threshold_for(card(budget), true), placement_cap(budget, false));
        }
        // On a small budget the existing target margin can be tighter.
        let tiny = card(2 * GIB);
        assert_eq!(compaction_threshold_for(tiny, false), tiny.target() - (256 << 20));
        assert_eq!(compaction_threshold_for(card(256 << 20), false), 0);
    }

    // LarpCity PR #5691: the streaming pressure.
    const PRESSED: Sample = Sample { refused: 1000, pool_milli: 1000, card: CardPressure::Clear };
    const CALM: Sample = Sample { refused: 0, pool_milli: 700, card: CardPressure::Clear };
    const OVER_TARGET: Sample = Sample { card: CardPressure::Margin, ..CALM };

    fn first_pressure(f: Figures) -> CardPressure {
        let mut look = Look::default();
        look.record(1, Some(f));
        look.pressure()
    }

    fn run(p: &mut Pressure, s: Sample, frames: u32) -> Vec<u32> {
        (0..frames).filter_map(|_| p.step(s)).collect()
    }

    #[test]
    fn far_bands_are_thinned_first_and_the_nearest_last() {
        let bands = [0_u32, 1, 2, 3];
        for (level, expected, effective) in [
            (0, [0, 0, 0, 0], [0, 1, 2, 3]),
            (1, [1, 1, 0, 0], [0, 0, 2, 3]),
            (2, [2, 1, 1, 0], [0, 0, 1, 3]),
            (3, [3, 2, 1, 1], [0, 0, 1, 2]),
            (4, [3, 2, 2, 2], [0, 0, 0, 1]),
        ] {
            let drops = bands.map(|band| adaptive_drop(level, band));
            assert_eq!(drops, expected, "level {level}");
            assert!(drops.windows(2).all(|pair| pair[0].abs_diff(pair[1]) <= 1));
            if level > 0 {
                for band in bands {
                    let previous = adaptive_drop(level - 1, band);
                    assert!((previous..=previous + 1).contains(&drops[band as usize]));
                }
            }
            // Mirror stream_band's saturating subtraction at the call site.
            assert_eq!(bands.map(|band| band.saturating_sub(drops[band as usize])), effective);
        }
    }

    #[test]
    fn a_card_with_room_is_never_thinned() {
        let mut p = Pressure::default();
        assert!(run(&mut p, CALM, 10_000).is_empty());
        assert!(run(&mut p, Sample { pool_milli: 950, ..CALM }, 10_000).is_empty());
        assert_eq!(p.level, 0);
    }

    #[test]
    fn budget_growth_prevents_thinning_until_the_pool_stops_growing() {
        let mut p = Pressure::default();
        let mut budget = 3977 << 20;
        for _ in 0..RAISE_FRAMES * MOST_PRESSURE {
            let next = budget + (32 << 20);
            let refused = shortage(102, 0, budget, Some(next));
            assert_eq!(p.step(Sample { refused, ..PRESSED }), None);
            budget = next;
        }
        assert_eq!(p.level, 0);
        let refused = shortage(102, 0, budget, None);
        assert_eq!(run(&mut p, Sample { refused, ..PRESSED }, RAISE_FRAMES), [1]);
        assert_eq!(shortage(102, 0, budget, Some(budget)), 102);
        assert_eq!(shortage(102, 0, budget, Some(budget - 1)), 102);
    }

    #[test]
    fn a_space_refusal_is_counted_once_across_growing_and_steady_frames() {
        for grows_first in [true, false] {
            let mut seen = Refusals::default();
            for delayed in [false, true] {
                let mut charges = 0;
                for i in 0..2 {
                    let grows = grows_first == (i == 0);
                    let budget = seen.budget + u64::from(grows);
                    let space = seen.space + u64::from(delayed == (i == 1));
                    let d = seen.sample(budget, space);
                    let next = (d.budget > 0).then_some(2);
                    charges += shortage(d.budget + d.space, d.space, 1, next);
                }
                assert_eq!(charges, 1);
            }
        }
    }

    #[test]
    fn pool_growth_does_not_hide_arena_or_card_pressure() {
        let mut p = Pressure::default();
        let mixed = shortage(102, 2, 4 * GIB, Some(4 * GIB + (32 << 20)));
        assert_eq!(mixed, 2);
        assert_eq!(run(&mut p, Sample { refused: mixed, ..PRESSED }, RAISE_FRAMES), [1]);
        let covered = shortage(102, 0, 4 * GIB, Some(4 * GIB + (32 << 20)));
        let over = Sample { refused: covered, card: CardPressure::Margin, ..PRESSED };
        assert_eq!(run(&mut p, over, RAISE_FRAMES * MOST_PRESSURE), [CARD_OVER]);
    }

    #[test]
    fn refusals_raise_fast_and_calm_lowers_slowly() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        // Held at the most.
        assert!(run(&mut p, PRESSED, 1000).is_empty());
        // Without a usable card budget a full pool still holds the level.
        assert!(run(&mut p, Sample { pool_milli: 990, card: CardPressure::Unknown, ..CALM }, 10_000).is_empty());
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES - 1), Vec::<u32>::new());
        assert_eq!(run(&mut p, CALM, 1), [3]);
        // The card past its target presses as refusals do.
        let mut q = Pressure::default();
        assert_eq!(run(&mut q, OVER_TARGET, RAISE_FRAMES), [1]);
    }

    #[test]
    fn a_busy_pool_recovers_every_150_calm_frames_at_or_below_target() {
        let card = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 0 };
        let sample = |used| Sample {
            pool_milli: 920,
            card: first_pressure(Figures { used, ..card }),
            ..CALM
        };
        for used in [card.target(), card.target() - 1] {
            let mut p = Pressure::default();
            assert_eq!(run(&mut p, sample(card.budget + 1), RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
            assert_eq!(adaptive_drop(p.level, 3), 2);
            assert!(run(&mut p, sample(card.target() + 1), 600).is_empty());
            for (level, near_drop) in [(3, 1), (2, 0), (1, 0), (0, 0)] {
                assert!(run(&mut p, sample(used), 149).is_empty());
                assert_eq!(p.step(sample(used)), Some(level));
                assert_eq!(adaptive_drop(p.level, 3), near_drop);
            }
        }
    }

    #[test]
    fn fg_headroom_lowers_the_target_only() {
        let budget = 10_837 << 20;
        let plain = target_for(budget, fg_headroom(0));
        assert_eq!(plain, budget - budget / 32);
        assert_eq!(plain >> 20, 10_498);
        for (generated, mib) in [(1, 384), (2, 448), (3, 512)] {
            let headroom = fg_headroom(generated);
            assert_eq!(headroom, mib << 20);
            assert_eq!(target_for(budget, headroom), plain - headroom);
            assert_eq!(target_for(256 << 20, headroom), 0);
        }
        assert_eq!(target_for(budget, fg_headroom(1)) >> 20, 10_114);
        let f = Figures { budget, system: budget, used: budget };
        assert!(!f.over_budget());
        assert!(Figures { used: budget + 1, ..f }.over_budget());
    }

    #[test]
    fn map_step_fits_with_fg() {
        let budget = 10_837 << 20;
        // Level-2 hover, opening the map, then resuming generation.
        let burst = (290 + 176 + 104) << 20;
        assert!(target_for(budget, 0) + burst > budget);
        assert!(target_for(budget, fg_headroom(1)) + burst <= budget);
    }

    #[test]
    fn a_small_cards_target_leaves_a_thirty_second_of_its_budget() {
        let f = |budget: u64| Figures { budget, system: budget, used: 0 };
        // A 6 GB laptop's budget: 5226 MB, the target 163 MB under it.
        assert_eq!(f(5226 << 20).target() >> 20, 5226 - 5226 / 32 - 1);
        // A small budget keeps the least margin.
        assert_eq!(f(4096 << 20).target(), (4096 - 160) << 20);
        // A large one a thirty-second.
        assert_eq!(f(16 << 30).target(), (16 << 30) - (512 << 20));
    }

    fn run_fg(look: &mut Look, p: &mut Pressure, f: Figures, refused: u64, frames: u32) -> Vec<u32> {
        (0..frames)
            .filter_map(|_| {
                look.record_with_headroom(look.frame + 1, Some(f), fg_headroom(1));
                p.step(Sample { card: look.pressure(), refused, ..FULL })
            })
            .collect()
    }

    #[test]
    fn fg_reserve_holds_far_thinning_through_map_pause_without_charging_near_mips() {
        // #4928: 12 GiB RTX, 2x configured even while the menu pauses generation.
        let budget = 10_770 << 20;
        let target = target_for(budget, fg_headroom(1));
        let base = target_for(budget, 0);
        assert_eq!((target >> 20, base >> 20), (10_049, 10_433));
        let mut look = Look::default();
        let mut p = Pressure::default();
        let card = |used| Figures { budget, system: budget, used };
        assert_eq!(run_fg(&mut look, &mut p, card(target + 1), 0, 900), [1, 2]);
        for used in [10_326 << 20, base, target + 1] {
            assert!(run_fg(&mut look, &mut p, card(used), 0, 900).is_empty());
            assert_eq!(look.pressure(), CardPressure::FgReserve);
            assert_eq!(look.over_since, Some(1));
            assert_eq!(adaptive_drop(p.level, 3), 0);
        }
        // Recover far mips only once the full reserve is free.
        assert_eq!(run_fg(&mut look, &mut p, card(target), 0, LOWER_FRAMES * 2), [1, 0]);
    }

    #[test]
    fn fg_margin_streak_starts_fresh_even_when_continuously_over_target() {
        for budget in [EIGHT_GB_BUDGET, 10_770 << 20] {
            let mut look = Look::default();
            let mut p = Pressure::default();
            let base = Figures { budget, system: budget, used: target_for(budget, 0) };
            let margin = Figures { used: base.used + 1, ..base };
            assert_eq!(run_fg(&mut look, &mut p, base, 0, 900), [1, 2]);
            for _ in 0..2 {
                assert!(run_fg(&mut look, &mut p, margin, 0, SUSTAINED_FRAMES as u32 - 1).is_empty());
                assert_eq!(look.pressure(), CardPressure::Margin);
                assert!(run_fg(&mut look, &mut p, base, 0, 1).is_empty());
            }
            let before_raise = SUSTAINED_FRAMES as u32 + RAISE_FRAMES - 2;
            assert!(run_fg(&mut look, &mut p, margin, 0, before_raise).is_empty());
            assert_eq!(look.pressure(), CardPressure::Sustained);
            assert_eq!(run_fg(&mut look, &mut p, margin, 0, 1), [3]);
            assert_eq!(run_fg(&mut look, &mut p, base, 0, LOWER_FRAMES), [2]);
        }
    }

    #[test]
    fn fg_emergencies_require_calm_and_confirmed_base_margin_to_restore_near_mips() {
        for budget in [EIGHT_GB_BUDGET, 10_770 << 20] {
            let base = Figures { budget, system: budget, used: target_for(budget, 0) };
            let margin = Figures { used: base.used + 1, ..base };
            let spike = Figures { used: budget + 1, ..base };
            for (hot, refused) in [(spike, 0), (base, 1)] {
                let mut look = Look::default();
                let mut p = Pressure::default();
                assert_eq!(run_fg(&mut look, &mut p, base, 0, 900), [1, 2]);
                assert_eq!(run_fg(&mut look, &mut p, hot, refused, RAISE_FRAMES * 2), [3, 4]);
                assert!(run_fg(&mut look, &mut p, margin, 0, 900).is_empty());
                for level in [3, 2] {
                    assert!(run_fg(&mut look, &mut p, base, 0, LOWER_FRAMES - 1).is_empty());
                    assert!(run_fg(&mut look, &mut p, base, 1, 1).is_empty());
                    assert!(run_fg(&mut look, &mut p, base, 0, LOWER_FRAMES - 1).is_empty());
                    assert_eq!(run_fg(&mut look, &mut p, base, 0, 1), [level]);
                }
                assert!(run_fg(&mut look, &mut p, base, 0, 900).is_empty());
                assert_eq!(adaptive_drop(p.level, 3), 0);
            }
        }
    }

    #[test]
    fn sustained_over_target_reaches_level_3_without_crossing_budget() {
        let mut look = Look::default();
        let mut p = Pressure::default();
        let budget = 10_837 << 20;
        let mut f = Figures { budget, system: budget, used: 0 };
        f.used = f.target() + 1;
        assert!(!f.over_budget());
        // A skipped frame breaks the streak. Repeated samples do not advance it.
        look.record(1, Some(f));
        for elapsed in 0..(SUSTAINED_FRAMES + 100) {
            let frame = 3 + elapsed;
            look.record(frame, Some(f));
            look.record(frame, Some(f));
            let card = look.pressure();
            assert_eq!(card.floor(), if elapsed < 299 { 2 } else { 3 });
            p.step(Sample { card, ..CALM });
            if elapsed == 298 {
                assert_eq!(p.level, 2);
            }
        }
        assert_eq!(p.level, 3);
        look.record(look.frame + 1, Some(Figures { used: f.target(), ..f }));
        assert_eq!(look.pressure(), CardPressure::Clear);
        look.record(look.frame + 1, Some(f));
        assert_eq!(look.pressure(), CardPressure::Margin);
    }

    #[test]
    fn sustained_level_3_reraise_damps_instead_of_cycling() {
        // The first emergency sample also counts as the first hot frame.
        let reraise = SUSTAINED_FRAMES as u32 - 1 + RAISE_FRAMES;
        assert_eq!(reraise, 307);
        let mut p = Pressure { level: 3, ..Pressure::default() };
        let mut look = Look::default();
        let mut f = Figures { budget: 8 * GIB, system: 8 * GIB, used: 0 };
        f.used = f.target() + 1;
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [2]);
        for bounce in 1..=2 {
            look.record(look.frame + 1, Some(Figures { used: f.target(), ..f }));
            assert_eq!(look.pressure(), CardPressure::Clear);
            for frame in 1..=reraise {
                look.record(look.frame + 1, Some(f));
                let sample = Sample { card: look.pressure(), ..CALM };
                assert_eq!(p.step(sample), (frame == reraise).then_some(3));
            }
            assert_eq!(p.bounces, bounce);
            assert!(run(&mut p, CALM, (LOWER_FRAMES << bounce) - 1).is_empty());
            assert_eq!(p.step(CALM), Some(2));
        }

        // #3040: a 2 -> 1 lowering held this long loses its previous bounce.
        let mut p = Pressure { level: 2, bounces: 1, ..Pressure::default() };
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES * 2), [1]);
        let hold = Sample { card: CardPressure::Unknown, ..FULL };
        assert!(run(&mut p, hold, reraise - RAISE_FRAMES).is_empty());
        assert_eq!(p.bounces, 1);
        assert_eq!(run(&mut p, OVER_TARGET, RAISE_FRAMES), [2]);
        assert_eq!(p.bounces, 0);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [1]);
    }

    #[test]
    fn emergency_levels_hold_inside_the_margin() {
        for level in [3, 4] {
            let mut p = Pressure::default();
            run(&mut p, PRESSED, RAISE_FRAMES * level);
            assert_eq!(p.level, level);
            for card in [CardPressure::Margin, CardPressure::Sustained, CardPressure::Unknown] {
                assert!(run(&mut p, Sample { card, ..CALM }, LOWER_FRAMES * 2).is_empty());
            }
            assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
            assert_eq!(p.step(CALM), Some(level - 1));
        }
    }

    #[test]
    fn levels_up_to_2_still_decay_as_3040() {
        for level in [1, 2] {
            for (pool_milli, card, recovers) in [
                (899, CardPressure::Unknown, true),
                (900, CardPressure::Unknown, false),
                (950, CardPressure::Clear, true),
            ] {
                let mut p = Pressure { level, ..Pressure::default() };
                let sample = Sample { pool_milli, card, ..CALM };
                assert!(run(&mut p, sample, LOWER_FRAMES - 1).is_empty());
                assert_eq!(p.step(sample), recovers.then_some(level - 1));
            }
        }
    }

    #[test]
    fn only_usage_past_a_valid_budget_immediately_requests_emergency_pressure() {
        for budget in [EIGHT_GB_BUDGET, 16 * GIB] {
            let f = Figures { budget, system: budget, used: 0 };
            for (used, floor) in [
                (0, 0),
                (f.target(), 0),
                (f.target() + 1, 2),
                (budget, 2),
                (budget + 1, 4),
            ] {
                assert_eq!(first_pressure(Figures { used, ..f }).floor(), floor);
            }
        }
        assert_eq!(first_pressure(Figures { budget: 0, system: 0, used: GIB }), CardPressure::Unknown);
    }

    #[test]
    fn sustained_card_overruns_raise_to_four_then_recover_at_target() {
        // #1905: both the moving DXGI budget and a lower launch cap.
        for (budget, used) in [(6629_u64, 6813_u64), (5800, 6377)] {
            let f = Figures { budget: budget << 20, system: 6629 << 20, used: used << 20 };
            let over = Sample { card: first_pressure(f), ..CALM };
            let mut p = Pressure::default();
            for level in 1..=4 {
                assert!(run(&mut p, over, RAISE_FRAMES - 1).is_empty());
                assert_eq!(p.step(over), Some(level));
            }
            assert!(run(&mut p, over, 10_000).is_empty());
            let margin = Sample { card: first_pressure(Figures { used: f.budget, ..f }), ..CALM };
            assert!(run(&mut p, margin, LOWER_FRAMES * 3).is_empty());
            assert_eq!(run(&mut p, CALM, LOWER_FRAMES * 4), [3, 2, 1, 0]);
        }
    }

    #[test]
    fn brief_budget_crossings_reset_the_raise_and_recovery_timers() {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, OVER_TARGET, RAISE_FRAMES * 2), [1, 2]);
        let over = Sample { card: CardPressure::OverBudget, ..CALM };
        for _ in 0..10 {
            assert!(run(&mut p, over, RAISE_FRAMES - 1).is_empty());
            assert_eq!(p.step(OVER_TARGET), None);
        }
        assert_eq!(run(&mut p, over, RAISE_FRAMES * 2), [3, 4]);
        assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
        assert_eq!(p.step(OVER_TARGET), None);
        assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
        assert_eq!(p.step(CALM), Some(3));
        assert_eq!(run(&mut p, over, RAISE_FRAMES), [4]);
        assert!(run(&mut p, CALM, LOWER_FRAMES * 2 - 1).is_empty());
        assert_eq!(p.step(CALM), Some(3));
    }

    #[test]
    fn a_lowering_undone_soon_after_asks_for_a_longer_calm() {
        let mut p = Pressure::default();
        run(&mut p, PRESSED, RAISE_FRAMES * 2);
        assert_eq!(p.level, 2);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [1]);
        // Pressed again at once: a bounce.
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [2]);
        assert_eq!(p.bounces, 1);
        assert!(run(&mut p, CALM, LOWER_FRAMES * 2 - 1).is_empty());
        assert_eq!(run(&mut p, CALM, 1), [1]);
        // Bounces are bounded.
        for _ in 0..10 {
            run(&mut p, PRESSED, RAISE_FRAMES);
            run(&mut p, CALM, LOWER_FRAMES << MOST_BOUNCES);
        }
        assert!(p.bounces <= MOST_BOUNCES);
    }

    /// At the most pressure with the longest calm asked for: every lowering
    /// so far was undone at once.
    fn bounced() -> Pressure {
        let mut p = Pressure::default();
        run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE);
        for _ in 0..MOST_BOUNCES {
            while p.step(CALM).is_none() {}
            run(&mut p, PRESSED, RAISE_FRAMES);
        }
        assert_eq!((p.level, p.bounces), (MOST_PRESSURE, MOST_BOUNCES));
        p
    }

    /// A full pool with nothing refused; `card` says what the card reports.
    const FULL: Sample = Sample { refused: 0, pool_milli: 950, card: CardPressure::Clear };

    #[test]
    fn a_full_pool_with_confirmed_room_recovers_faster_as_lowerings_hold() {
        let mut p = bounced();
        // Both emergency lowerings need 600 frames to lose a bounce.
        // After leaving level 2 the ordinary 300-frame window applies again.
        for (level, calm) in [(3, 1200), (2, 600), (1, 600), (0, 300)] {
            assert!(run(&mut p, FULL, calm - 1).is_empty());
            assert_eq!(p.step(FULL), Some(level));
        }
        assert_eq!(p.bounces, 0);
    }

    #[test]
    fn a_full_pool_without_telemetry_holds_the_level() {
        let unknown = Sample { card: CardPressure::Unknown, ..FULL };
        let mut p = bounced();
        assert!(run(&mut p, unknown, 10_000).is_empty());
        // No lowering has held, so nothing decays either.
        assert_eq!((p.level, p.bounces), (MOST_PRESSURE, MOST_BOUNCES));
        // Part of the way down, losing the telemetry holds it there.
        assert_eq!(run(&mut p, FULL, LOWER_FRAMES << MOST_BOUNCES), [3]);
        assert!(run(&mut p, unknown, 10_000).is_empty());
        assert_eq!(p.level, 3);
        // Calm counts from when room is confirmed again.
        assert!(run(&mut p, FULL, LOWER_FRAMES - 1).is_empty());
        assert_eq!(p.step(FULL), Some(2));
    }

    #[test]
    fn fresh_refusals_stop_a_full_pools_recovery() {
        let refusing = Sample { refused: 1, ..FULL };
        // Soon after a lowering they undo it: back up, the longest calm again.
        let mut p = bounced();
        assert_eq!(run(&mut p, FULL, LOWER_FRAMES << MOST_BOUNCES), [3]);
        assert_eq!(run(&mut p, refusing, RAISE_FRAMES), [4]);
        assert_eq!(p.bounces, MOST_BOUNCES);
        assert!(run(&mut p, FULL, (LOWER_FRAMES << MOST_BOUNCES) - 1).is_empty());
        assert_eq!(p.step(FULL), Some(3));
        // A raise exactly at the end of the emergency window is no bounce.
        assert!(run(&mut p, FULL, EMERGENCY_BOUNCE_FRAMES - RAISE_FRAMES).is_empty());
        assert_eq!(p.bounces, MOST_BOUNCES);
        assert_eq!(run(&mut p, refusing, RAISE_FRAMES), [4]);
        assert_eq!(p.bounces, MOST_BOUNCES - 1);
    }

    #[test]
    fn one_undone_lowering_is_one_bounce_however_far_it_is_raised() {
        let mut p = Pressure::default();
        run(&mut p, PRESSED, RAISE_FRAMES);
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [0]);
        assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
        assert_eq!(p.bounces, 1);
        assert!(run(&mut p, PRESSED, 10_000).is_empty());
        assert_eq!(p.bounces, 1);
    }
}
