//! Native stage inline words. The existing promotion resolver owns all view
//! validation, ordered readable/write actions, copies and descriptor holds.
//! Only the final carrier changes. Never replay a stage from equal words.

use super::*;
use crate::pipeline::host::{InlinePlan, InlineView};
use larp_shader::emit::{BYTES_IN_HEAP, SHIFT_PACK_SHIFT, TABLE_SLOT_MASK};

static DISPATCHES: AtomicU64 = AtomicU64::new(0);
static VIEWS: AtomicU64 = AtomicU64::new(0);
static TABLES: AtomicU64 = AtomicU64::new(0);

static BINDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static REUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static LISTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn bound(p: &HostPipeline, compute: bool) {
    if p.stages.iter().any(|s| s.plan.inline.as_ref().is_some_and(|i| i.v2)) {
        BINDS[usize::from(compute)].fetch_add(1, Ordering::Relaxed);
    }
}

// An actual standing-list hit with no new placement. Do not count an
// inline source slot as an avoided list: promotions never needed t252.
pub(super) fn list(compute: bool, reused: bool) {
    LISTS[usize::from(compute)].fetch_add(1, Ordering::Relaxed);
    if reused {
        REUSED[usize::from(compute)].fetch_add(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(super) struct Tokens(smallvec::SmallVec<[u32; VIEW_INPUTS]>);
impl Tokens {
    pub(super) fn write(&self, plan: &InlinePlan, words: &mut [u32]) -> bool {
        if plan.views.len() != self.0.len()
            || plan.views.last().is_none_or(|v| usize::from(v.index) >= words.len())
        {
            return false;
        }
        // V2 decode proves the destinations are an increasing, dense tail.
        for (view, &word) in plan.views.iter().zip(&self.0) {
            words[usize::from(view.index)] = word
        }
        true
    }
}

pub(super) fn presented() {
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    if !crate::cardzones::times()
        || !(crate::pipeline::inline_cs::opted_in()
            || crate::pipeline::inline_v2::compute()
            || crate::pipeline::inline_v2::graphics())
        || FRAMES.fetch_add(1, Ordering::Relaxed) % 60 != 59
    {
        return;
    }
    let frames = 60.0;
    if crate::pipeline::inline_v2::compute() || crate::pipeline::inline_v2::graphics() {
        crate::pipeline::inline_v2::report();
        let rate = |a: &AtomicU64| a.swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "inline v2 per frame: cs={:.1} graphics={:.1} cs_lists={:.1} graphics_lists={:.1} cs_builds_avoided_by_reuse={:.1} graphics_builds_avoided_by_reuse={:.1}",
            rate(&BINDS[1]),
            rate(&BINDS[0]),
            rate(&LISTS[1]),
            rate(&LISTS[0]),
            rate(&REUSED[1]),
            rate(&REUSED[0])
        );
    }
    if !crate::pipeline::inline_cs::opted_in() {
        return;
    }
    let dispatches = DISPATCHES.swap(0, Ordering::Relaxed);
    let views = VIEWS.swap(0, Ordering::Relaxed);
    let tables = TABLES.swap(0, Ordering::Relaxed);
    tracing::info!(
        "inline compute (LARP_CARD_TIMES), per frame: inline_cs_dispatches={:.1} \
         inline_cs_views={:.1} inline_cs_tables_skipped={:.1}",
        dispatches as f64 / frames,
        views as f64 / frames,
        tables as f64 / frames
    );
}

fn staged(view: &InlineView, slot: u32, bias: u32) -> Option<u32> {
    if slot > TABLE_SLOT_MASK || bias > 12 || bias % 4 != 0 || (view.shape != 11 && bias != 0) {
        return None;
    }
    Some(slot | ((bias >> 2) << SHIFT_PACK_SHIFT))
}

fn fed(view: &InlineView, word: u32) -> Option<u32> {
    (view.fed && view.kind == ResourceType::Srv && view.shape == 11 && word & !TABLE_SLOT_MASK == BYTES_IN_HEAP)
        .then_some(word)
}

fn semantic_null(view: &InlineView, allocate: impl FnOnce(u8, ResourceType) -> Option<u32>) -> Option<u32> {
    staged(view, allocate(view.shape, view.kind)?, 0)
}

/// Preserve promotion order even when two arguments alias. Nothing
/// consults Sent until all actions succeed, including on a repeat bind.
fn fill(
    views: &[InlineView],
    words: &mut [u32],
    mut resolve: impl FnMut(usize, &InlineView) -> Option<u32>,
) -> bool {
    for (i, view) in views.iter().enumerate() {
        let Some(token) = resolve(i, view) else { return false };
        words[usize::from(view.index)] = token;
    }
    true
}

type ViewContext<'a> = (
    &'a crate::descriptor::Heap,
    &'a crate::descriptor::host::HostHeap,
    usize,
    Option<(u32, u32)>,
    u64,
    u64,
);

impl State {
    /// Inline-only stages have no promoted ranges left to enter the normal
    /// table preamble. Refresh their shared resolver caches on every bind.
    fn prepare_inline_views(&mut self, refresh: (u64, u64), seq: u64, moved: u64) {
        self.staged_memo.observe_move(moved);
        self.prepare_table_srv_cache(refresh, seq, moved);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn inline_views(
        &mut self,
        list: &HostList,
        context: Option<ViewContext<'_>>,
        compute: bool,
        plan: &InlinePlan,
        tokens: &mut Tokens,
        inputs: &mut ResolveOnce,
        uses: &[ViewUse],
        writes: bool,
    ) -> bool {
        let (reads, uavs) = plan.views.split_at(plan.reads.len());
        let views = if writes { uavs } else { reads };
        if views.is_empty() {
            return true;
        }
        let Some((heap, host, key, region, _, _)) = context else {
            return false;
        };
        if writes {
            inputs.invalidate();
        }
        let batch = inputs.gather(self, list, compute, Some(heap), uses);
        for (i, view) in views.iter().enumerate() {
            // A missing or overflowed shared input takes the ordinary
            // promotion path, including typed nulls and checked allocation.
            let Some((slot, bias)) = self.promoted_table_view_slot(
                list,
                host,
                heap,
                key,
                region,
                compute,
                view.slot,
                view.entry,
                view.shape,
                view.kind,
                false,
                batch.and_then(|b| b.input(i)),
                &mut false,
                &mut false,
            ) else {
                return false;
            };
            let Some(token) = staged(view, slot, bias) else {
                return false;
            };
            tokens.0.push(token);
        }
        true
    }

    pub(super) fn inline_compute(
        &mut self,
        list: &HostList,
        context: Option<ViewContext<'_>>,
        plan: &InlinePlan,
        words: &mut [u32],
        inputs: &mut ResolveOnce,
        counting: bool,
    ) -> bool {
        use crate::descriptor::stage;
        let Some((heap, host, key, region, _, _)) = context else {
            return false;
        };
        self.seen.textures_now(list);
        self.prepare_inline_views(list.refresh_key(), stage::seq(), stage::moved());
        // The local ordinals are disjoint from the pipeline's other consumer
        // groups. Only share transient reads, never the result of a UAV action.
        inputs.invalidate();
        if self.flags.unified && !plan.reads.is_empty() {
            inputs.scope = Some(ResolveOnce::scope(self, list));
        }
        let batch = inputs.gather(self, list, true, Some(heap), &plan.reads);
        let ok = fill(&plan.views, words, |i, view| {
            let input = if i < plan.reads.len() {
                batch.and_then(|b| b.input(i))
            } else {
                None
            };
            let input = input.or_else(|| {
                let &Root::Table(table) = self.compute.get(usize::from(view.slot))? else {
                    return None;
                };
                if table == 0
                    || heap.handle(heap.index(table)?)? != table
                    || view.entry >= view_records_in(heap, table)
                {
                    return None;
                }
                let handle = table.checked_add(u64::from(view.entry) * 32)?;
                Some(ResolvedInput::of(crate::descriptor::record_words(handle)))
            });
            let Some(input) = input else {
                return semantic_null(view, |shape, kind| self.null_view_of_shape(key, host, shape, kind));
            };
            if view.fed
                && let Some((at, len)) = input.bytes
                && len != 0
                && at.checked_add(u64::from(len)).is_some()
                && let Some(word) = bytes_word_from_span(list, host, &mut self.fed_held, input.bytes)
                && let Some(token) = fed(view, word)
            {
                return Some(token);
            }
            // Force current readiness checks after each preceding action.
            // A missed upload/allocation aborts the command. A described null
            // goes through the same dimension-specific resolver as space2.
            let (slot, bias) = self.promoted_table_view_slot(
                list,
                host,
                heap,
                key,
                region,
                true,
                view.slot,
                view.entry,
                view.shape,
                view.kind,
                false,
                Some(input),
                &mut false,
                &mut false,
            )?;
            staged(view, slot, bias)
        });
        inputs.invalidate();
        if ok && counting {
            DISPATCHES.fetch_add(1, Ordering::Relaxed);
            VIEWS.fetch_add(plan.views.len() as u64, Ordering::Relaxed);
            TABLES.fetch_add(u64::from(plan.tables), Ordering::Relaxed);
        }
        ok
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(index: u8, kind: ResourceType) -> InlineView {
        InlineView {
            slot: 0,
            entry: index.into(),
            index,
            shape: 11,
            kind,
            fed: kind == ResourceType::Srv,
        }
    }

    #[test]
    fn inline_v2_typed_tokens_leave_residual_words_alone() {
        let read = InlineView {
            shape: 5,
            fed: false,
            ..view(2, ResourceType::Srv)
        };
        let write = InlineView {
            shape: 0x8a,
            ..view(3, ResourceType::Uav)
        };
        for v in [read, write] {
            assert_eq!(staged(&v, 42, 4), None);
            assert_eq!(fed(&v, 0x8000_0001), None);
            assert_eq!(
                semantic_null(&v, |shape, kind| (shape == v.shape && kind == v.kind).then_some(99)),
                Some(99)
            );
        }
        let plan = InlinePlan {
            v2: true,
            views: Box::new([read, write]),
            reads: Box::new([]),
            tables: 1,
        };
        let mut tokens = Tokens::default();
        tokens.0.push(42);
        let mut words = [31, 32, 0, 0];
        assert!(!tokens.write(&plan, &mut words));
        tokens.0.push(99);
        assert!(!tokens.write(&plan, &mut words[..3]));
        assert_eq!(words, [31, 32, 0, 0]);
        assert!(tokens.write(&plan, &mut words));
        assert_eq!(words, [31, 32, 42, 99]);
        tokens.0.push(100);
        assert!(!tokens.write(&plan, &mut words));
        assert_eq!(words, [31, 32, 42, 99]);
    }

    #[test]
    fn inline_cs_rebind_refreshes_slots_and_retries_published_placeholders() {
        use crate::descriptor::stage;
        let mut state = State::default();
        let key = (7, 3, 1, 11);
        let missing = (7, 4, 1, 11);
        let bind = |s: &mut State, refresh, moved| s.prepare_inline_views((12, refresh), 2, moved);
        bind(&mut state, 4, 1);
        state.table_srv_slot_cache.insert(key, PromotedTableSlot::buffer(17, 4));
        state
            .placeholder_slots
            .insert(missing, PlaceholderSlot { slot: 18, bias: 0 });
        let epoch = state.staged_memo.epoch;
        // Publication retires placeholders even without a refresh or move.
        stage::note_published();
        bind(&mut state, 4, 1);
        assert!(state.placeholder_slots.is_empty());
        assert_eq!(state.table_srv_slot_cache[&key].slot, 17);
        assert_eq!(state.staged_memo.epoch, epoch);

        state
            .placeholder_slots
            .insert(missing, PlaceholderSlot { slot: 19, bias: 0 });
        bind(&mut state, 5, 1);
        assert!(state.placeholder_slots.is_empty() && state.table_srv_slot_cache.is_empty());
        state.table_srv_slot_cache.insert(key, PromotedTableSlot::buffer(20, 8));
        bind(&mut state, 5, 2);
        assert_ne!(state.staged_memo.epoch, epoch);
        assert!(state.table_srv_slot_cache.is_empty());
    }

    #[test]
    fn inline_cs_staged_bias_fed_reads_and_bounded_uavs() {
        let read = view(0, ResourceType::Srv);
        let write = view(1, ResourceType::Uav);
        for bias in [0, 4, 8, 12] {
            let token = staged(&write, 0x34567, bias).unwrap();
            assert_eq!(token & TABLE_SLOT_MASK, 0x34567);
            assert_eq!(token >> 28, bias / 4);
        }
        assert_eq!(staged(&read, TABLE_SLOT_MASK + 1, 0), None);
        assert_eq!(staged(&write, 2, 2), None);
        assert_eq!(staged(&write, 2, 16), None);
        assert_eq!(staged(&InlineView { shape: 2, ..read }, 4, 4), None);
        assert_eq!(fed(&read, 0x8000_0123), Some(0x8000_0123));
        assert_eq!(fed(&read, 0x9000_0123), None);
        assert_eq!(fed(&write, 0x8000_0123), None);
        assert_eq!(fed(&InlineView { fed: false, ..read }, 0x8000_0123), None);
    }

    #[test]
    fn inline_cs_semantic_null_requires_the_typed_descriptor() {
        let write = InlineView {
            shape: 0x82,
            ..view(1, ResourceType::Uav)
        };
        assert_eq!(
            semantic_null(&write, |shape, kind| {
                assert_eq!((shape, kind), (0x82, ResourceType::Uav));
                Some(37)
            }),
            Some(37)
        );
        assert_eq!(semantic_null(&write, |_, _| None), None);
        assert_eq!(semantic_null(&write, |_, _| Some(TABLE_SLOT_MASK + 1)), None);
    }

    #[test]
    fn inline_cs_equal_tokens_repeat_ordered_alias_effects_and_refusal_aborts() {
        let views = [view(2, ResourceType::Srv), view(1, ResourceType::Uav)];
        let mut actions = Vec::new();
        let mut words = [7, 0, 0, 8];
        for _ in 0..2 {
            assert!(fill(&views, &mut words, |_, v| {
                actions.push(v.kind);
                staged(v, if v.kind == ResourceType::Srv { 41 } else { 42 }, 0)
            }));
            assert_eq!(words, [7, 42, 41, 8]);
        }
        assert_eq!(actions, [ResourceType::Srv, ResourceType::Uav].repeat(2));
        assert!(!fill(&views, &mut words, |i, _| {
            assert_eq!(i, 0);
            None
        }));
    }
}
