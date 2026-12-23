//! The cut each scene pane draws of the world (S25, `TASK-S25-63`): what the streaming wants for a
//! camera and what the renderer draws for it, one list, from `cav_sim::world::cut`.
//!
//! A pane that shows the scene through its camera (not a tower's or towers' LOD view, whose list
//! the read makes) is given a [`PaneCut`]: its eye, a nominal pane (1080 rows at the engine's field
//! of view and 16:9, as the clipmap's nominal pixel was: the engine does not know a window's size),
//! `τ = world.lod.error_px`, a [`Budget`] of [`MAX_CUT_NODES`] nodes, and the [`CutState`] of last
//! frame, so that a node changes level once (the dead band) and the budget's `τ_eff` moves smoothly.
//! The list is a partition of what the world holds (`cut::select`); the streaming wants its entries
//! nearest first and the renderer draws them by the list path it already has for a tower's cut.
//!
//! **Off the frame's critical path.** A node's `E` is a coarse brick built from the chunks under it;
//! a command (a camera drag) asks the cut with no allowance, so it makes nothing and draws what is
//! known (a node whose `E` is not known is a leaf, [`LiveRun::provisional`]), and
//! [`PaneCuts::step`] makes the unknown ones, a few at a time within a time, and says when the list
//! changed. A client that takes one picture ([`PaneCuts::complete`]) makes them all.
//!
//! Frames and units: the world's frame (x east, y north, z up); metres at the pane's eye.
//!
//! Allowed dependencies: `cav-sim`, `cav-core`, `cav-prof`.

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::voxel::world::{ChunkKey, WorldGrid};
use cav_sim::world::World;
use cav_sim::world::clipmap::lod_centre;
use cav_sim::world::cut::{Budget, CutOptions, CutState, View};
use cav_sim::world::handover::{Handover, HandoverOptions};
use cav_sim::world::live_cut::{CutMemory, LiveCut, LiveRun, MAX_CUT_NODES};
use cav_sim::world::lod_view::{CutHandover, GpuReady};
use cav_sim::{PaneContent, Projection, ViewSpec};

/// One drawn node: `(level, key)`, level 0 a chunk.
pub type Entry = (u8, ChunkKey);

/// The most coarse bricks one [`PaneCuts::step`] may make however long they take: the first is
/// always made (a step with work to do does some), the rest while the time lasts.
const MOST_BUILDS_A_STEP: u64 = 64;
/// How many nodes one `select` pass of a timed step makes: `1` ensures `PaneCuts::step` checks
/// the frame deadline after every single coarse brick build (each can take 1 to 250 ms) instead of
/// stacking multiple multi-hundred-millisecond builds past the budget.
const TIMED_BATCH: u64 = 1;
/// How many nodes one `select` pass of [`PaneCuts::complete`] makes.
const COMPLETE_BATCH: u64 = 256;

/// Rows of the nominal pane the cut is measured on.
pub const NOMINAL_ROWS: f64 = 1080.0;
/// Its aspect (width over height).
pub const NOMINAL_ASPECT: f64 = 16.0 / 9.0;
/// Active world resident byte budget (`LT-9`, §10.7: `60 MiB`): above this ceiling, [`PaneCuts`]
/// tightens its per-pane [`Budget`] so `τ_app` (`1 -> 2 px`) degrades before geometry `τ_eff` rises.
pub const WORLD_RESIDENT_BUDGET_BYTES: usize = 60 * 1024 * 1024;

/// The nominal pane for `view` at `tau_px` pixels (perspective: the eye; orthographic: the target,
/// `distance` of picture's half height at the engine's field of view, as the camera has it).
#[must_use]
pub fn pane_view(grid: &WorldGrid, view: &ViewSpec, tau_px: f64) -> View {
    let eye = lod_centre(view);
    match view.projection {
        Projection::Perspective => {
            View::perspective(grid, eye, NOMINAL_ROWS, cav_sim::FOV_Y_DEGREES, NOMINAL_ASPECT, tau_px)
        }
        Projection::Orthographic => {
            let height = 2.0 * view.distance * (0.5 * cav_sim::FOV_Y_DEGREES).to_radians().tan();
            View::orthographic(grid, eye, NOMINAL_ROWS, height, tau_px)
        }
    }
}

/// One pane's cut and its streaming-side [`Handover`] (`TASK-S25-64`).
#[derive(Clone, Debug)]
struct PaneCut {
    view: Option<View>,
    centre: Vec3,
    state: CutState,
    app_cap_milli: u64,
    tau_app_eff_milli: u64,
    list: Vec<Entry>,
    needed: Vec<Entry>,
    cost: u64,
    handover: Handover,
    waiting: Vec<Entry>,
    held: usize,
    gpu_ready: GpuReady,
    provisional: u64,
    provisional_nodes: Vec<Entry>,
    limited: bool,
    fast_forward_unattached: bool,
    fast_forward_cache: Option<(HandoverOptions, Handover, u64)>,
    /// Cache key for skipping redundant `live.cut` when `View`, budget, options, and cut knowledge are unchanged.
    last_refresh_key: Option<(View, u64, CutOptions, usize)>,
    /// Cache key for skipping redundant `handover.step_checking_change` when inputs haven't
    /// changed (`handover_stamp`, `handover_options`, `known`, `check_gpu`, `gpu_gen`, `cpu_rev`).
    settled_handover_key: Option<(u64, HandoverOptions, usize, bool, u64, Option<u64>)>,
    /// Monotonic stamp bumped whenever `CutHandover` inputs (`list`, `needed`, `handover`, `tau_*`,
    /// `limited`, or `view`) change for this pane.
    handover_stamp: u64,
    /// Monotonic stamp bumped whenever `list` or `needed` changes for this pane.
    list_stamp: u64,
    /// Monotonic stamp bumped whenever `waiting` changes for this pane.
    waiting_stamp: u64,
}

impl Default for PaneCut {
    fn default() -> Self {
        Self {
            view: None,
            centre: Vec3::ZERO,
            state: CutState::default(),
            app_cap_milli: 2000,
            tau_app_eff_milli: 0,
            list: Vec::new(),
            needed: Vec::new(),
            cost: 0,
            handover: Handover::new(),
            waiting: Vec::new(),
            held: 0,
            gpu_ready: GpuReady::new(),
            provisional: 0,
            provisional_nodes: Vec::new(),
            limited: false,
            fast_forward_unattached: false,
            fast_forward_cache: None,
            last_refresh_key: None,
            settled_handover_key: None,
            handover_stamp: 1,
            list_stamp: 1,
            waiting_stamp: 1,
        }
    }
}

fn advance_stamp(cursor: &mut u64) -> u64 {
    let stamp = *cursor;
    let next = stamp.wrapping_add(1);
    *cursor = if next < 2 { 2 } else { next };
    stamp
}

/// Every pane's cut, over one world's [`LiveCut`].
pub struct PaneCuts {
    live: Option<LiveCut>,
    live_id: u64,
    next_handover_stamp: u64,
    next_pane: usize,
    world: Option<Arc<World>>,
    panes: Vec<PaneCut>,
    /// Coarse bricks made, in all (the `cut.builds` counter's total).
    pub built: u64,
    /// The rule's switches: the whole rule ([`CutOptions::default`]) unless a test asks for a control
    /// arm (no dead band, no balance). Never set in the application.
    pub options: CutOptions,
    /// The handover's switches: the whole rule ([`HandoverOptions::default`]) unless a test asks for
    /// a control arm (non-atomic refine, no waiting, no balance). Never set in the application.
    pub handover_options: HandoverOptions,
    /// The most nodes a pane's cut may draw (the node [`Budget`]): [`MAX_CUT_NODES`], the renderer's
    /// slots, unless a test asks for less. Never raised past it.
    pub budget: u64,
    /// Soft world resident byte budget ([`WORLD_RESIDENT_BUDGET_BYTES`] = `60 MiB`).
    pub byte_budget: usize,
    resident_bytes: usize,
    byte_node_cap: Option<u64>,
    brick_sink: Option<cav_sim::world::live_cut::BrickSink>,
    chunk_sink: Option<cav_sim::world::live_cut::ChunkSink>,
}

impl Default for PaneCuts {
    fn default() -> Self {
        Self {
            live: None,
            live_id: 0,
            next_handover_stamp: 2,
            next_pane: 0,
            world: None,
            panes: Vec::new(),
            built: 0,
            options: CutOptions::default(),
            handover_options: HandoverOptions::default(),
            budget: MAX_CUT_NODES,
            byte_budget: WORLD_RESIDENT_BUDGET_BYTES,
            resident_bytes: 0,
            byte_node_cap: None,
            brick_sink: None,
            chunk_sink: None,
        }
    }
}

impl std::fmt::Debug for PaneCuts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PaneCuts")
            .field("panes", &self.panes.iter().map(|p| p.list.len()).collect::<Vec<_>>())
            .field("provisional", &self.provisional())
            .finish_non_exhaustive()
    }
}

impl PaneCuts {
    /// Connects a one-way shared coarse-brick deposit hook to the active [`LiveCut`] (`TASK-S25-59`, `I5`).
    pub fn set_brick_sink(&mut self, sink: Option<cav_sim::world::live_cut::BrickSink>) {
        self.brick_sink = sink;
        if let Some(live) = &mut self.live {
            live.set_brick_sink(self.brick_sink.clone());
        }
    }

    /// Connects a one-way shared level-0 chunk deposit hook to the active [`LiveCut`] (`I5`).
    pub fn set_chunk_sink(&mut self, sink: Option<cav_sim::world::live_cut::ChunkSink>) {
        self.chunk_sink = sink;
        if let Some(live) = &mut self.live {
            live.set_chunk_sink(self.chunk_sink.clone());
        }
    }

    /// Enables or clears self-clearing headless fast-forward on panes that have **no** attached GPU
    /// renderer (`!gpu_ready.is_attached()`, `I4`). Automatically clears itself per pane as soon as
    /// that pane's target cut becomes CPU-ready or a GPU renderer attaches.
    pub fn set_unattached_fast_forward(&mut self, on: bool) {
        for p in &mut self.panes {
            p.fast_forward_unattached = on && p.view.is_some() && !p.gpu_ready.is_attached();
            if !p.fast_forward_unattached {
                p.fast_forward_cache = None;
            }
        }
    }

    #[must_use]
    pub(super) fn any_fast_forwarding(&self) -> bool {
        self.panes.iter().any(|p| p.fast_forward_unattached)
    }

    #[cfg(test)]
    pub(crate) fn is_fast_forwarding(&self, pane: usize) -> bool {
        self.panes.get(pane).is_some_and(|p| p.fast_forward_unattached)
    }

    /// Records the latest active world resident byte total for `60 MiB` [`Budget`] feedback.
    pub fn set_resident_bytes(&mut self, bytes: usize) {
        self.resident_bytes = bytes;
    }

    fn pane_budget(&mut self, pane: usize) -> Budget {
        let base = self.budget.min(MAX_CUT_NODES);
        let total_nodes: usize = self.panes.iter().map(|p| p.list.len()).sum();
        let held = self.resident_bytes;
        let handover_idle = self.panes.iter().all(|p| p.waiting.is_empty());
        if self.byte_budget == 0 || total_nodes == 0 || self.panes[pane].provisional > 0 {
            return Budget { cost: base };
        }
        if held > self.byte_budget && handover_idle {
            let pane_cost = self.panes[pane].cost.max(1);
            let scaled = ((pane_cost as u128 * self.byte_budget as u128) / held as u128).max(1) as u64;
            let prev = self.byte_node_cap.unwrap_or(base).min(base);
            let tightened = prev.min(scaled).max(1);
            self.byte_node_cap = Some(tightened);
            Budget { cost: tightened }
        } else if let Some(cap) = self.byte_node_cap {
            if held <= self.byte_budget.saturating_mul(7) / 8 && handover_idle {
                // Release gradually (`<= +2 %` per refresh) once cleanly below `7/8 * 60 MiB`
                // so climbing away from a budget crunch never snaps `cap -> base` and oscillates.
                let next = (cap.saturating_mul(102) / 100).max(cap + 1).min(base);
                if next >= base {
                    self.byte_node_cap = None;
                    Budget { cost: base }
                } else {
                    self.byte_node_cap = Some(next);
                    Budget { cost: next }
                }
            } else {
                Budget { cost: base.min(cap) }
            }
        } else {
            Budget { cost: base }
        }
    }

    /// Re-runs cut selection when resident world bytes exceed `byte_budget`, so settled steps
    /// enforce the `60 MiB` ceiling immediately without waiting for another `refresh`.
    pub(crate) fn enforce_byte_budget(&mut self) -> bool {
        if self.byte_budget == 0
            || self.resident_bytes <= self.byte_budget
            || !self.panes.iter().all(|p| p.waiting.is_empty())
        {
            return false;
        }
        let mut changed = false;
        for pane in 0..self.panes.len() {
            let Some(view) = self.panes[pane].view else { continue };
            if self.panes[pane].list.is_empty() || self.panes[pane].provisional > 0 {
                continue;
            }
            let budget = self.pane_budget(pane);
            let Some(live) = &self.live else { break };
            let app_cap = self.panes[pane].app_cap_milli;
            let prev_app = self.panes[pane].tau_app_eff_milli;
            let grid = live.world().grid;
            let run = live.cut_with_app_until(
                &view,
                app_cap,
                prev_app,
                Some(budget),
                self.options,
                &self.panes[pane].state,
                0,
                None,
            );
            changed |=
                Self::keep(&mut self.panes[pane], view, None, &grid, run, &mut self.next_handover_stamp);
        }
        changed
    }

    /// Makes each eligible pane's cut again for `world` (which the cuts are kept for: another world
    /// forgets what was known). `eligible(pane)` says whether the pane takes a cut. No coarse brick is
    /// made here. True when a pane's list changed.
    pub fn refresh(
        &mut self,
        world: &Arc<World>,
        tau_px: f64,
        views: &[ViewSpec],
        contents: &[PaneContent],
        eligible: impl Fn(usize) -> bool,
    ) -> bool {
        if self.world.as_ref().is_none_or(|w| !Arc::ptr_eq(w, world)) {
            let mut live = LiveCut::new(Arc::clone(world));
            if let Some(l) = &mut live {
                l.set_brick_sink(self.brick_sink.clone());
                l.set_chunk_sink(self.chunk_sink.clone());
            }
            self.live = live;
            self.live_id = self.live_id.wrapping_add(1).max(1);
            self.world = Some(Arc::clone(world));
            self.panes.clear();
            self.byte_node_cap = None;
        }
        self.panes.resize_with(views.len(), PaneCut::default);
        let mut changed = false;
        for pane in 0..views.len() {
            let take = contents.get(pane) == Some(&PaneContent::Scene) && eligible(pane);
            if !take || self.live.is_none() {
                changed |= !self.panes[pane].list.is_empty();
                self.panes[pane] = PaneCut::default();
                self.panes[pane].handover_stamp = advance_stamp(&mut self.next_handover_stamp);
                self.panes[pane].list_stamp = advance_stamp(&mut self.next_handover_stamp);
                self.panes[pane].waiting_stamp = advance_stamp(&mut self.next_handover_stamp);
                continue;
            }
            let budget = self.pane_budget(pane);
            let Some(live) = &self.live else { continue };
            // A cut over thousands of nodes takes far more than a span's grain (5 µs): only a pane
            // that takes one is timed, not the refresh that finds none.
            cav_prof::span!(L2, "world.cut");
            let centre = lod_centre(&views[pane]);
            let view = pane_view(&world.grid, &views[pane], tau_px);
            let app_cap_milli = if tau_px <= cav_sim::world::DEFAULT_CUT_APP_MAX_PX {
                (view.tau_milli * 2).max(2000)
            } else {
                view.tau_milli
            };
            self.panes[pane].app_cap_milli = app_cap_milli;
            let decaying = self.panes[pane].state.tau_eff_milli > view.tau_milli
                || self.panes[pane].tau_app_eff_milli > view.tau_milli;
            let refresh_key = (view, budget.cost, self.options, live.known());
            if !decaying && self.panes[pane].last_refresh_key.as_ref() == Some(&refresh_key) {
                self.panes[pane].centre = centre;
                continue;
            }
            let run = live.cut_with_app_until(
                &view,
                app_cap_milli,
                self.panes[pane].tau_app_eff_milli,
                Some(budget),
                self.options,
                &self.panes[pane].state,
                0,
                None,
            );
            changed |= Self::keep(
                &mut self.panes[pane],
                view,
                Some(centre),
                &world.grid,
                run,
                &mut self.next_handover_stamp,
            );
            self.panes[pane].last_refresh_key = Some(refresh_key);
        }
        cav_prof::count!(work, "cut.nodes", self.panes.iter().map(|p| p.list.len() as u64).sum());
        changed
    }

    /// Stores `run` as `slot`'s cut while keeping `slot`'s [`Handover`] and [`GpuReady`] across
    /// frames. True when its `drawn` or `needed` list differs from before.
    fn keep(
        slot: &mut PaneCut,
        view: View,
        centre: Option<Vec3>,
        grid: &WorldGrid,
        run: LiveRun,
        stamp_cursor: &mut u64,
    ) -> bool {
        let state = run.cut.state();
        let list: Vec<Entry> = run.cut.drawn;
        let needed: Vec<Entry> = run.cut.needed;
        let changed = slot.list != list || slot.needed != needed;
        let payload_changed = changed
            || slot.view != Some(view)
            || slot.state.tau_eff_milli != state.tau_eff_milli
            || slot.tau_app_eff_milli != run.tau_app_eff_milli
            || slot.limited != run.cut.limited;
        slot.view = Some(view);
        if let Some(c) = centre {
            slot.centre = c;
        }
        slot.state = state;
        slot.tau_app_eff_milli = run.tau_app_eff_milli;
        slot.cost = run.cut.cost;
        slot.list = list;
        slot.needed = needed;
        slot.provisional = run.provisional;
        slot.provisional_nodes = if run.provisional == 0 {
            Vec::new()
        } else {
            let eye = slot.centre;
            let mut keyed: Vec<(Entry, f64)> = run
                .provisional_nodes
                .into_iter()
                .map(|entry| {
                    let (lvl, k) = entry;
                    let b = grid.brick_box(lvl, k);
                    let dx = (b.lo.x - eye.x).max(eye.x - b.hi.x).max(0.0);
                    let dy = (b.lo.y - eye.y).max(eye.y - b.hi.y).max(0.0);
                    let dz = (b.lo.z - eye.z).max(eye.z - b.hi.z).max(0.0);
                    let d = (dx * dx + dy * dy + dz * dz).sqrt();
                    let side = grid.brick_side(lvl);
                    let norm = if side > 0.0 { d / side } else { 0.0 };
                    (entry, norm)
                })
                .collect();
            keyed.sort_by(|&(ea, na), &(eb, nb)| {
                na.total_cmp(&nb).then(eb.0.cmp(&ea.0)).then(ea.1.cmp(&eb.1))
            });
            keyed.into_iter().map(|(entry, _)| entry).collect()
        };
        slot.limited = run.cut.limited;
        slot.last_refresh_key = None;
        slot.settled_handover_key = None;
        if changed {
            slot.list_stamp = advance_stamp(stamp_cursor);
        }
        if payload_changed {
            slot.handover_stamp = advance_stamp(stamp_cursor);
        }
        if changed || run.provisional > 0 {
            slot.fast_forward_cache = None;
        }
        changed
    }

    /// Makes unknown nodes' `E`, a few at a time: at least one when any is unknown, then more while
    /// `milliseconds` last (and under [`MOST_BUILDS_A_STEP`]). True when a pane's list changed.
    pub fn step(&mut self, milliseconds: f64) -> bool {
        let deadline = milliseconds.is_finite().then(|| {
            web_time::Instant::now() + web_time::Duration::from_secs_f64(milliseconds.max(0.0) * 1e-3)
        });
        self.run(milliseconds, TIMED_BATCH, MOST_BUILDS_A_STEP, deadline)
    }

    /// The steps' loop: each pass is one `select` per pane that makes up to `batch` unknown nodes
    /// (one `select` over thousands of nodes costs far more than a build of one of them, so a build a
    /// pass made a settle of N nodes N passes: 87 s over the town, measured, TASK-S25-63), until
    /// `most` are made or, after the first, `milliseconds` or `deadline` have passed.
    fn run(&mut self, milliseconds: f64, batch: u64, most: u64, deadline: Option<web_time::Instant>) -> bool {
        if self.provisional() == 0 {
            return false;
        }
        cav_prof::span!(L2, "world.cut_step");
        let started = web_time::Instant::now();
        let mut changed = false;
        let mut made = 0u64;
        while self.provisional() > 0 && made < most {
            if made > 0
                && (started.elapsed().as_secs_f64() * 1e3 > milliseconds
                    || deadline.is_some_and(|d| web_time::Instant::now() >= d))
            {
                break;
            }
            let budgets: Vec<Budget> = (0..self.panes.len()).map(|p| self.pane_budget(p)).collect();
            let Some(live) = &self.live else { break };
            let mut progressed = false;
            let count = self.panes.len();
            let start_pane = if count == 0 { 0 } else { self.next_pane % count };
            for offset in 0..count {
                if made > 0
                    && (started.elapsed().as_secs_f64() * 1e3 > milliseconds
                        || deadline.is_some_and(|d| web_time::Instant::now() >= d))
                {
                    break;
                }
                let pane = (start_pane + offset) % count;
                let Some(view) = self.panes[pane].view else { continue };
                let prev_prov = self.panes[pane].provisional;
                if prev_prov == 0 {
                    continue;
                }
                self.next_pane = (pane + 1) % count;
                let remaining = deadline.map(|d| d.saturating_duration_since(web_time::Instant::now()));
                let grid = live.world().grid;
                let run = live.cut_with_app_until(
                    &view,
                    self.panes[pane].app_cap_milli,
                    self.panes[pane].tau_app_eff_milli,
                    Some(budgets[pane]),
                    self.options,
                    &self.panes[pane].state,
                    batch.min(most - made).max(1),
                    remaining,
                );
                made += run.built;
                progressed |= run.built > 0 || run.provisional < prev_prov;
                changed |=
                    Self::keep(&mut self.panes[pane], view, None, &grid, run, &mut self.next_handover_stamp);
            }
            if !progressed {
                // Nothing could be made (a node over its caps): what is left is drawn as it is.
                for p in &mut self.panes {
                    p.provisional = 0;
                    p.provisional_nodes.clear();
                }
                break;
            }
        }
        self.built += made;
        cav_prof::count!(work, "cut.builds", made);
        changed
    }

    /// What the cuts have learnt of the world, to hand to another run of the same world
    /// ([`Self::recall`]); `None` before a world is given.
    #[must_use]
    pub fn remember(&self) -> Option<CutMemory> {
        self.live.as_ref().map(LiveCut::remember)
    }

    /// Adopts what another run of **this world** learnt; the next [`Self::refresh`] counts fewer nodes
    /// as unknown.
    pub fn recall(&self, memory: &CutMemory) {
        if let Some(live) = &self.live {
            live.recall(memory);
        }
    }

    /// Makes every unknown node's `E` and settles the lists (for a client that takes one picture).
    /// True when a pane's list changed.
    pub fn complete(&mut self) -> bool {
        self.run(f64::INFINITY, COMPLETE_BATCH, u64::MAX, None)
    }

    /// As [`Self::complete`], stopping once `deadline` has passed (after at least one batch).
    pub fn complete_until(&mut self, deadline: Option<web_time::Instant>) -> bool {
        self.run(f64::INFINITY, 4096, u64::MAX, deadline)
    }

    /// How many drawn nodes, over the panes, are drawn only because their `E` is not made yet.
    #[must_use]
    pub fn provisional(&self) -> u64 {
        self.panes.iter().map(|p| p.provisional).sum()
    }

    /// Whether `node`'s error metrics have already been memoized (or recalled) in `LiveCut`.
    #[must_use]
    pub(super) fn is_known(&self, node: Entry) -> bool {
        self.live.as_ref().is_some_and(|l| l.is_known(node))
    }

    /// Collects up to `cap` distinct unknown `level > 0` nodes recorded by `LiveCut` during cut
    /// selection (sorted nearest-to-camera first by `distance / brick_side`, ties coarsest-first)
    /// across active panes, round-robin starting at `self.next_pane`.
    #[must_use]
    pub(super) fn provisional_nodes(&mut self, cap: usize) -> Vec<Entry> {
        let Some(live) = &self.live else {
            return Vec::new();
        };
        if cap == 0 || self.panes.is_empty() || self.provisional() == 0 {
            return Vec::new();
        }
        let count = self.panes.len();
        let start = self.next_pane % count;
        let mut cursors = vec![0usize; count];
        let mut out = Vec::with_capacity(cap.min(64));
        let mut seen = std::collections::HashSet::with_capacity(cap.min(64));
        while out.len() < cap {
            let mut any_in_pass = false;
            for offset in 0..count {
                if out.len() >= cap {
                    break;
                }
                let pane = (start + offset) % count;
                let slot = &self.panes[pane];
                if slot.provisional == 0 {
                    continue;
                }
                let list = &slot.provisional_nodes;
                let cur = &mut cursors[pane];
                while *cur < list.len() {
                    let entry = list[*cur];
                    *cur += 1;
                    if !live.is_known(entry) && seen.insert(entry) {
                        out.push(entry);
                        any_in_pass = true;
                        break;
                    }
                }
            }
            if !any_in_pass {
                break;
            }
        }
        self.next_pane = (start + 1) % count;
        out
    }

    /// Records externally evaluated coarse nodes (via worker `KIND_CUT_ERROR`) in `self.built`.
    pub(super) fn record_external_builds(&mut self, count: u64) {
        self.built += count;
        if count > 0 {
            cav_prof::count!(work, "cut.builds", count);
        }
    }

    /// Re-evaluates all panes that currently have provisional nodes with zero synchronous brick
    /// builds after external [`CutMemory`] has been recalled into [`LiveCut`].
    #[cfg(test)]
    pub(super) fn refresh_known(&mut self) -> bool {
        self.refresh_known_until(None).0
    }

    /// Re-evaluates provisional panes up to `deadline` (always checking at least one provisional
    /// pane when any exist), returning `(changed, completed_all)`.
    pub(super) fn refresh_known_until(&mut self, deadline: Option<web_time::Instant>) -> (bool, bool) {
        if self.provisional() == 0 {
            return (false, true);
        }
        let count = self.panes.len();
        if count == 0 {
            return (false, true);
        }
        let start_pane = self.next_pane % count;
        let mut changed = false;
        let mut checked = 0usize;
        for offset in 0..count {
            let pane = (start_pane + offset) % count;
            let Some(view) = self.panes[pane].view else { continue };
            if self.panes[pane].provisional == 0 {
                continue;
            }
            if checked > 0 && deadline.is_some_and(|d| web_time::Instant::now() >= d) {
                self.next_pane = pane;
                return (changed, false);
            }
            checked += 1;
            let budget = self.pane_budget(pane);
            let Some(live) = &self.live else { break };
            let grid = live.world().grid;
            let run = live.cut_with_app_until(
                &view,
                self.panes[pane].app_cap_milli,
                self.panes[pane].tau_app_eff_milli,
                Some(budget),
                self.options,
                &self.panes[pane].state,
                0,
                None,
            );
            changed |=
                Self::keep(&mut self.panes[pane], view, None, &grid, run, &mut self.next_handover_stamp);
        }
        (changed, true)
    }

    /// Pane `pane`'s list: the nodes its cut wants drawn, `(level, key)`, a partition of the
    /// world's matter; `None` when the pane takes no cut.
    #[must_use]
    pub fn list(&self, pane: usize) -> Option<&[Entry]> {
        self.panes.get(pane).filter(|p| p.view.is_some()).map(|p| p.list.as_slice())
    }

    /// Pane `pane`'s memoryless target cut (`Cut::needed`), or `None` when the pane takes no cut.
    #[must_use]
    pub fn needed(&self, pane: usize) -> Option<&[Entry]> {
        self.panes.get(pane).filter(|p| p.view.is_some()).map(|p| p.needed.as_slice())
    }

    /// Pane `pane`'s streaming-side [`Handover::drawn`] partition, or `None` when the pane takes no
    /// cut.
    #[must_use]
    pub fn handover_drawn(&self, pane: usize) -> Option<Vec<Entry>> {
        self.panes.get(pane).filter(|p| p.view.is_some()).map(|p| p.handover.drawn())
    }

    /// Writes pane `pane`'s streaming-side [`Handover::drawn`] partition into `out` (reusing
    /// capacity), returning `false` when the pane takes no cut.
    pub fn handover_drawn_into(&self, pane: usize, out: &mut Vec<Entry>) -> bool {
        let Some(p) = self.panes.get(pane).filter(|p| p.view.is_some()) else {
            out.clear();
            return false;
        };
        p.handover.drawn_into(out);
        true
    }

    /// Pane `pane`'s streaming-side `Step::waiting` queue and camera centre, or `None` when the
    /// pane takes no cut.
    #[must_use]
    pub fn handover_waiting(&self, pane: usize) -> Option<(&[Entry], Vec3)> {
        self.panes.get(pane).filter(|p| p.view.is_some()).map(|p| (p.waiting.as_slice(), p.centre))
    }

    /// Pane `pane`'s GPU-side drawn partition reported via [`GpuReady`], or `None` when the pane
    /// takes no cut.
    #[must_use]
    pub fn gpu_drawn(&self, pane: usize) -> Option<Vec<Entry>> {
        self.panes.get(pane).filter(|p| p.view.is_some()).map(|p| p.gpu_ready.drawn())
    }

    /// Read-only view of pane `pane`'s streaming-side [`Handover::drawn`] `BTreeSet`, or `None`
    /// when the pane takes no cut.
    #[must_use]
    pub fn handover_drawn_set(&self, pane: usize) -> Option<&std::collections::BTreeSet<Entry>> {
        self.panes.get(pane).filter(|p| p.view.is_some()).map(|p| p.handover.drawn_set())
    }

    /// Monotonic stamps identifying pane `pane`'s current handover/cut/waiting/gpu state
    /// (`(live_id, handover_stamp, waiting_stamp, list_stamp, gpu_gen)`), or `None` when no cut.
    #[must_use]
    pub fn pane_stamps(&self, pane: usize) -> Option<(u64, u64, u64, u64, u64)> {
        self.panes.get(pane).filter(|p| p.view.is_some()).map(|p| {
            (self.live_id, p.handover_stamp, p.waiting_stamp, p.list_stamp, p.gpu_ready.generation())
        })
    }

    /// Writes pane `pane`'s GPU-side drawn partition into `out` (reusing capacity), returning
    /// `false` when the pane takes no cut.
    pub fn gpu_drawn_into(&self, pane: usize, out: &mut Vec<Entry>) -> bool {
        let Some(p) = self.panes.get(pane).filter(|p| p.view.is_some()) else {
            out.clear();
            return false;
        };
        p.gpu_ready.drawn_into(out);
        true
    }

    /// Whether any active pane's cut has an attached GPU renderer reporting into [`GpuReady`].
    #[must_use]
    pub fn any_gpu_attached(&self) -> bool {
        self.panes.iter().any(|p| p.view.is_some() && p.gpu_ready.is_attached())
    }

    /// Monotonic readiness stamp across all active panes' [`GpuReady`] handles.
    #[must_use]
    pub fn gpu_readiness_stamp(&self) -> u64 {
        self.panes
            .iter()
            .filter(|p| p.view.is_some())
            .fold(0u64, |acc, p| acc.wrapping_add(p.gpu_ready.generation()))
    }

    /// Total drawn nodes held across active panes while their replacements wait (`Step::held`).
    #[must_use]
    pub fn held(&self) -> usize {
        self.panes.iter().filter(|p| p.view.is_some()).map(|p| p.held).sum()
    }

    /// Steps every active pane's streaming-side [`Handover`] toward its cut (`list` and `needed`).
    /// When `check_gpu` is `true`, a node is ready only when `cpu_ready(node)` holds **and** any
    /// attached renderer has reported it meshed and uploaded on the GPU. Returns `true` when any
    /// pane's `handover.drawn()` or `Step::waiting` changed.
    pub fn step_handover(&mut self, check_gpu: bool, cpu_ready: impl Fn(Entry) -> bool) -> bool {
        self.step_handover_with_empty(check_gpu, |_| false, cpu_ready)
    }

    /// As [`Self::step_handover`], treating nodes where `is_empty(node)` holds as immediately
    /// ready on both CPU and GPU without requiring `frame.empty` entries inside [`GpuReady`].
    pub fn step_handover_with_empty(
        &mut self,
        check_gpu: bool,
        is_empty: impl Fn(Entry) -> bool,
        cpu_ready: impl Fn(Entry) -> bool,
    ) -> bool {
        self.step_handover_with_state(check_gpu, None, is_empty, cpu_ready)
    }

    /// As [`Self::step_handover_with_empty`], also accepting a monotonic `cpu_rev` stamp covering
    /// `is_empty` and `cpu_ready`. When `Some(rev)` is supplied and `step` was not capped,
    /// subsequent steps with identical inputs skip re-running `Handover::step_checking_change`.
    pub fn step_handover_with_state(
        &mut self,
        check_gpu: bool,
        cpu_rev: Option<u64>,
        is_empty: impl Fn(Entry) -> bool,
        cpu_ready: impl Fn(Entry) -> bool,
    ) -> bool {
        let Some(live) = &self.live else { return false };
        let tree = live.tree();
        let mut changed = false;
        let mut moves = 0u64;
        let stamp_cursor = &mut self.next_handover_stamp;
        for pane in &mut self.panes {
            if pane.view.is_none() {
                continue;
            }
            pane.handover.set_options(self.handover_options);
            if pane.gpu_ready.is_attached() {
                pane.fast_forward_unattached = false;
                pane.fast_forward_cache = None;
            }
            if pane.fast_forward_unattached && !pane.gpu_ready.is_attached() && pane.provisional == 0 {
                let before_drawn = pane.handover.drawn();
                let recomputed = pane
                    .fast_forward_cache
                    .as_ref()
                    .is_none_or(|(opts, _, _)| *opts != self.handover_options);
                if recomputed {
                    let mut dry = pane.handover.clone();
                    dry.set_options(HandoverOptions { wait: false, ..self.handover_options });
                    let mut dry_moves = 0u64;
                    let cap = Handover::pass_cap(cav_sim::world::cut::CutSource::top_level(&tree));
                    for _ in 0..cap {
                        let s = dry.step(&tree, &pane.list, &pane.needed, &|_| true);
                        dry_moves += s.moves.len() as u64;
                        if s.moves.is_empty() {
                            break;
                        }
                    }
                    let target = dry.drawn();
                    if target != pane.waiting {
                        pane.waiting_stamp = advance_stamp(stamp_cursor);
                        changed = true;
                    }
                    pane.held = before_drawn.len();
                    pane.waiting = target;
                    pane.fast_forward_cache = Some((self.handover_options, dry, dry_moves));
                }
                if pane.waiting.iter().all(|&n| is_empty(n) || cpu_ready(n)) {
                    if let Some((_, mut dry, dry_moves)) = pane.fast_forward_cache.take() {
                        dry.set_options(self.handover_options);
                        pane.handover = dry;
                        moves += dry_moves;
                    }
                    pane.fast_forward_unattached = false;
                    let after_drawn = pane.handover.drawn();
                    if after_drawn != before_drawn || !pane.waiting.is_empty() {
                        changed = true;
                    }
                    if after_drawn != before_drawn {
                        pane.handover_stamp = advance_stamp(stamp_cursor);
                    }
                    if !pane.waiting.is_empty() {
                        pane.waiting.clear();
                        pane.waiting_stamp = advance_stamp(stamp_cursor);
                    }
                    pane.held = 0;
                }
                continue;
            }
            let known = live.known();
            let gpu_gen = pane.gpu_ready.generation();
            let gpu_key = if check_gpu { gpu_gen } else { 0 };
            let settled_key =
                (pane.handover_stamp, self.handover_options, known, check_gpu, gpu_key, cpu_rev);
            if (cpu_rev.is_some() || (pane.waiting.is_empty() && pane.held == 0))
                && pane.settled_handover_key == Some(settled_key)
            {
                continue;
            }
            let gpu_ready = &pane.gpu_ready;
            let (step, drawn_changed) =
                pane.handover.step_checking_change(&tree, &pane.list, &pane.needed, &|node| {
                    is_empty(node) || (cpu_ready(node) && (!check_gpu || gpu_ready.is_ready(node)))
                });
            moves += step.moves.len() as u64;
            if drawn_changed {
                pane.handover_stamp = advance_stamp(stamp_cursor);
            }
            let waiting_changed = step.waiting != pane.waiting;
            if waiting_changed {
                pane.waiting_stamp = advance_stamp(stamp_cursor);
            }
            if drawn_changed || waiting_changed {
                changed = true;
            }
            pane.waiting = step.waiting;
            pane.held = step.held as usize;
            if !step.capped && (cpu_rev.is_some() || (pane.waiting.is_empty() && pane.held == 0)) {
                pane.settled_handover_key =
                    Some((pane.handover_stamp, self.handover_options, known, check_gpu, gpu_key, cpu_rev));
            } else {
                pane.settled_handover_key = None;
            }
        }
        if moves > 0 {
            cav_prof::count!(work, "handover.moves", moves);
        }
        changed
    }

    /// Stamp identifying `pane`'s current `cut_list` / `CutHandover` payload (`(live_id,
    /// handover_stamp, live_known)`), or `None` when the pane takes no cut.
    #[must_use]
    pub fn cut_stamp(&self, pane: usize) -> Option<(u64, u64, usize)> {
        let live = self.live.as_ref()?;
        let p = self.panes.get(pane).filter(|p| p.view.is_some())?;
        Some((self.live_id, p.handover_stamp, live.known()))
    }

    /// Updates `dst_cut` and `dst_handover` in place for `pane`, reusing existing `Vec` heap
    /// capacities across refreshes to avoid allocation churn.
    pub fn handover_frame_into(
        &self,
        pane: usize,
        dst_cut: &mut Option<Vec<Entry>>,
        dst_handover: &mut Option<CutHandover>,
    ) {
        let Some(live) = self.live.as_ref() else {
            *dst_cut = None;
            *dst_handover = None;
            return;
        };
        let Some(p) = self.panes.get(pane).filter(|p| p.view.is_some()) else {
            *dst_cut = None;
            *dst_handover = None;
            return;
        };
        match dst_cut {
            Some(buf) => {
                buf.clear();
                buf.extend_from_slice(&p.list);
            }
            None => *dst_cut = Some(p.list.clone()),
        }
        let tau_milli = p.view.map_or(1000, |v| v.tau_milli);
        let tau_eff_milli = p.state.tau_eff_milli.max(tau_milli);
        let tau_app_eff_milli = p.tau_app_eff_milli.max(tau_eff_milli);
        let morph_scale = p.view.map_or(0.0, |v| v.morph_scale_f32(tau_app_eff_milli));
        match dst_handover {
            Some(h) => {
                h.tree = live.tree();
                h.wanted.clear();
                h.wanted.extend_from_slice(&p.list);
                h.needed.clear();
                h.needed.extend_from_slice(&p.needed);
                p.handover.drawn_into(&mut h.initial);
                h.morph_scale = morph_scale;
                h.tau_milli = tau_milli;
                h.tau_eff_milli = tau_eff_milli;
                h.tau_app_eff_milli = tau_app_eff_milli;
                h.limited = p.limited;
                h.gpu_ready = p.gpu_ready.clone();
            }
            None => {
                *dst_handover = Some(CutHandover {
                    tree: live.tree(),
                    wanted: p.list.clone(),
                    needed: p.needed.clone(),
                    initial: p.handover.drawn(),
                    morph_scale,
                    tau_milli,
                    tau_eff_milli,
                    tau_app_eff_milli,
                    limited: p.limited,
                    gpu_ready: p.gpu_ready.clone(),
                });
            }
        }
    }

    /// Returns whether `prev` has the exact same [`cav_sim::world::live_cut::CutTree`] snapshot as
    /// the current [`LiveCut`] for `pane` (using O(1) `Arc::ptr_eq` on `world` and `empty`).
    #[must_use]
    pub fn cut_tree_matches(&self, pane: usize, prev: &CutHandover) -> bool {
        let Some(live) = self.live.as_ref() else { return false };
        if self.panes.get(pane).is_none_or(|p| p.view.is_none()) {
            return false;
        }
        live.tree() == prev.tree
    }

    /// Pane `pane`'s [`CutHandover`] payload for the renderer's [`Handover`], or `None` when the
    /// pane takes no cut.
    #[must_use]
    pub fn handover_frame(&self, pane: usize) -> Option<CutHandover> {
        let live = self.live.as_ref()?;
        let p = self.panes.get(pane).filter(|p| p.view.is_some())?;
        let tau_milli = p.view.map_or(1000, |v| v.tau_milli);
        let tau_eff_milli = p.state.tau_eff_milli.max(tau_milli);
        let tau_app_eff_milli = p.tau_app_eff_milli.max(tau_eff_milli);
        let morph_scale = p.view.map_or(0.0, |v| v.morph_scale_f32(tau_app_eff_milli));
        Some(CutHandover {
            tree: live.tree(),
            wanted: p.list.clone(),
            needed: p.needed.clone(),
            initial: p.handover.drawn(),
            morph_scale,
            tau_milli,
            tau_eff_milli,
            tau_app_eff_milli,
            limited: p.limited,
            gpu_ready: p.gpu_ready.clone(),
        })
    }

    /// The [`LiveCut`] source, when a world has been given (for tests checking partition coverage).
    #[must_use]
    pub const fn live(&self) -> Option<&LiveCut> {
        self.live.as_ref()
    }

    /// The largest `τ_eff` of the panes, in thousandths of a pixel (the budget's reached `τ`), and
    /// whether the budget set any pane's cut.
    #[must_use]
    pub fn tau_eff_milli(&self) -> (u64, bool) {
        (
            self.panes.iter().map(|p| p.state.tau_eff_milli).max().unwrap_or(0),
            self.panes.iter().any(|p| p.limited),
        )
    }

    /// `(tau_milli, tau_eff_milli, tau_app_eff_milli, limited)` across active panes, in thousandths
    /// of a pixel.
    #[must_use]
    pub fn tau_detail(&self) -> (u64, u64, u64, bool) {
        let mut tau = 0u64;
        let mut tau_eff = 0u64;
        let mut tau_app_eff = 0u64;
        let mut limited = false;
        for p in self.panes.iter().filter(|p| p.view.is_some()) {
            let t = p.view.map_or(0, |v| v.tau_milli);
            tau = tau.max(t);
            tau_eff = tau_eff.max(p.state.tau_eff_milli);
            tau_app_eff = tau_app_eff.max(p.tau_app_eff_milli);
            limited |= p.limited;
        }
        (tau, tau_eff, tau_app_eff, limited)
    }

    /// Heap bytes held (the live cut's memo and pyramid, the lists, and the handovers).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_prof::memory::btreemap_heap_bytes;
        self.live.as_ref().map_or(0, LiveCut::resident_bytes)
            + self.panes.capacity() * size_of::<PaneCut>()
            + self
                .panes
                .iter()
                .map(|p| {
                    (p.list.capacity() + p.needed.capacity() + p.waiting.capacity()) * size_of::<Entry>()
                        + btreemap_heap_bytes::<Entry, ()>(p.state.drawn.len())
                        + p.handover.resident_bytes()
                        + p.fast_forward_cache.as_ref().map_or(0, |(_, h, _)| h.resident_bytes())
                        + p.gpu_ready.resident_bytes()
                })
                .sum::<usize>()
    }
}

#[cfg(test)]
pub(super) mod tests {
    //! Tests of [`PaneCuts`] on a small world. Criteria, written before the first run:
    //!
    //! * **LT-1 in the application (b)**: a camera that hovers ±10 % of its distance across the
    //!   switch of a node changes the level over a probe chunk 0 times in 400 steps; control: with the
    //!   dead band off ([`PaneCuts::options`]) it changes it more than 0 times.
    //! * **LT-2 in the application**: face neighbours in a pane's list differ by at most one level
    //!   over the eyes tried; control: the checker reads two in a planted list. **Measured, and a
    //!   limit** (the review of PR 419): with balance off the lists are *identical* to the balanced
    //!   ones over about forty eyes and `τ` of 1 to 64 px, on terrain and house and on a flat plain
    //!   with a 0.2 m pole; the real `E` is about proportional to a node's size, so the Euclidean
    //!   rule is 2:1 without the pass, and balance binds only where `E` jumps (the `wire` source of
    //!   `cav-sim`'s `lt2_..._balance_is_what_does_it`, whose control is live). The engine passes
    //!   `CutOptions` whole to `select` (the hover test's dead-band control proves the pass), so
    //!   `balance` is evidenced by that test and not by an engine world.
    //! * **LT-13 in the application**: with a budget of 40 nodes the list has at most 40 nodes, `τ_eff`
    //!   is above `τ` and the list is still a partition; control: with the full budget the list is
    //!   longer and `τ_eff` is not above `τ`.
    //! * **A pane that takes no cut gets none**: a tower's LOD view, an unlisted pane, a scene with
    //!   no scene content; control: an eligible pane gets one.

    use std::collections::HashSet;

    use cav_core::voxel::world::ChunkKey;
    use cav_sim::world::PieceKind;
    use cav_sim::world::clipmap::ancestor;
    use cav_sim::{DrawStyle, NamedView, SceneSpec};

    use super::*;

    /// Terrain 60 m across at 0.2 m, a house on it (about 100 chunks, five levels), `τ` of 1 px.
    pub(crate) fn test_world() -> cav_sim::world::WorldSpec {
        let piece = |label: &str, material: usize, kind: PieceKind| cav_sim::world::PieceSpec {
            label: label.into(),
            material,
            kind,
        };
        cav_sim::world::WorldSpec {
            pitch: 0.2,
            supersample: 1,
            origin: [0.0; 3],
            materials: vec![
                cav_sim::MaterialSpec::plain("soil", 1800.0, "#78b45a"),
                cav_sim::MaterialSpec::plain("concrete", 2400.0, "#c8bebb"),
            ],
            pieces: vec![
                piece("house", 1, PieceKind::Box { centre: [7.0, 6.0, 1.3], size: [3.4, 3.6, 2.6] }),
                piece(
                    "ground",
                    0,
                    PieceKind::Terrain {
                        lo: [-30.0, -30.0],
                        hi: [30.0, 30.0],
                        bottom: -2.0,
                        level: 0.5,
                        relief: 0.4,
                        wavelength: 9.0,
                        seed: 5,
                    },
                ),
            ],
            stream: cav_sim::world::StreamSpec::default(),
            read: cav_sim::world::WorldReadSpec::default(),
            lod: cav_sim::world::LodSpec { error_px: 1.0, cut_error_px: None },
            base: cav_sim::world::BaseSpec::Patch,
            hills_frame: [0.0; 2],
            recipe: None,
            prefabs: Default::default(),
            instances: Vec::new(),
        }
    }

    fn world() -> Arc<World> {
        Arc::new(World::new(&test_world()))
    }

    fn view_at(target: [f64; 3], distance: f64) -> ViewSpec {
        let mut view = ViewSpec::framing(
            &SceneSpec::room(),
            NamedView::Top,
            cav_sim::Projection::Perspective,
            DrawStyle::Shaded,
        );
        view.target = target;
        view.distance = distance;
        view
    }

    /// Refreshes and completes `cuts` for `view` (as the engine's polls do), returning the list.
    fn settled(cuts: &mut PaneCuts, world: &Arc<World>, view: &ViewSpec) -> Vec<Entry> {
        let views = std::slice::from_ref(view);
        cuts.refresh(world, 1.0, views, &[PaneContent::Scene], |_| true);
        cuts.complete();
        cuts.refresh(world, 1.0, views, &[PaneContent::Scene], |_| true);
        cuts.list(0).expect("a cut").to_vec()
    }

    /// The level of the node of `list` that holds chunk `key`.
    fn level_over(list: &[Entry], key: ChunkKey) -> Option<u8> {
        list.iter().find(|&&(l, k)| ancestor(0, key, l) == k).map(|n| n.0)
    }

    #[test]
    fn a_hover_across_a_switch_changes_nothing_and_the_raw_rule_does() {
        let world = world();
        let probe = ChunkKey::new(-3, 2, 0);
        // The distance at which the probe's level changes: found from the cut itself, as the lowest
        // eye height at which the node over it is level 0, searched over heights.
        let height_for = |cuts: &mut PaneCuts, h: f64| {
            level_over(&settled(cuts, &world, &view_at([-9.6, 6.4, 0.0], h)), probe)
        };
        let mut probe_cuts = PaneCuts::default();
        // The raw switch (no dead band), so that the hover is across it and not inside the band.
        probe_cuts.options.hysteresis = false;
        let mut switch = None;
        for h in (10..400).map(|h| f64::from(h) * 2.0) {
            if height_for(&mut probe_cuts, h) != Some(0) {
                switch = Some(h);
                break;
            }
        }
        let switch = switch.expect("the probe changes level somewhere under 800 m");
        let hover = |dead_band: bool| {
            let mut cuts = PaneCuts::default();
            cuts.options.hysteresis = dead_band;
            let mut last = None;
            let mut changes = 0;
            for step in 0..400 {
                let h = switch * (1.0 + 0.1 * (f64::from(step) * 0.7).sin());
                let level = level_over(&settled(&mut cuts, &world, &view_at([-9.6, 6.4, 0.0], h)), probe);
                if last.is_some_and(|l| l != level) {
                    changes += 1;
                }
                last = Some(level);
            }
            changes
        };
        // The first change into the hover's band is the node's one refinement: counted from the start,
        // so the bound is 1 (the arrival), not 0, for the rule; the control changes every pass.
        let (rule, raw) = (hover(true), hover(false));
        assert!(rule <= 1, "the dead band changed the level {rule} times");
        assert!(raw > 4, "the raw rule changed it {raw} times: the control is dead");
    }

    /// The most levels two face neighbours of a list are apart: for each node, the drawn node
    /// over each neighbouring cell of its own level (found at its level or above).
    fn max_level_step(list: &[Entry]) -> u8 {
        let set: HashSet<Entry> = list.iter().copied().collect();
        let mut worst = 0u8;
        for &(level, key) in list {
            for (dx, dy, dz) in [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                let n = ChunkKey::new(key.x + dx, key.y + dy, key.z + dz);
                if let Some((l2, _)) = (level..cav_sim::world::clipmap::MAX_LEVELS)
                    .map(|to| (to, ancestor(level, n, to)))
                    .find(|item| set.contains(item))
                {
                    worst = worst.max(l2.abs_diff(level));
                }
            }
        }
        worst
    }

    #[test]
    fn a_recalled_cut_settles_with_no_builds_to_the_same_list() {
        // Pass criterion, written first (the gpu flight tests settle the town's first view 9 times, 28 s
        // each): a second run of the same world that adopts what the first learnt makes **no** brick to
        // settle the same view and settles to the same list. Control: without recall it builds as the
        // first did (so zero builds is the memory's doing), and a recall of an empty memory changes
        // nothing.
        let world = world();
        let views = [view_at([7.0, 6.0, 0.0], 60.0)];
        let settle = |memory: Option<&CutMemory>| {
            let mut cuts = PaneCuts::default();
            cuts.refresh(&world, 1.0, &views, &[PaneContent::Scene], |_| true);
            if let Some(m) = memory {
                cuts.recall(m);
                cuts.refresh(&world, 1.0, &views, &[PaneContent::Scene], |_| true);
            }
            cuts.complete();
            cuts.refresh(&world, 1.0, &views, &[PaneContent::Scene], |_| true);
            (cuts.list(0).unwrap().to_vec(), cuts.built, cuts.remember().unwrap())
        };
        let (first, built, memory) = settle(None);
        assert!(built > 5, "the first run builds ({built}): else this proves nothing");
        let (again, none, _) = settle(Some(&memory));
        assert_eq!(again, first, "the recalled settle differs");
        assert_eq!(none, 0, "a recalled run built {none}");
        let (cold, rebuilt, _) = settle(Some(&CutMemory::default()));
        assert_eq!((cold, rebuilt), (first, built), "an empty memory changed the run");
    }

    #[test]
    fn a_batched_settle_is_the_one_build_a_pass_settle() {
        // Pass criterion, written first (the PC run of PR 419: a settle of N nodes cost N full
        // `select`s, 87 s over the town): `complete()` makes up to `COMPLETE_BATCH` nodes a `select`
        // pass, and the cut it settles to is the list the old one-build-a-pass loop settles to, over
        // an approach and a climb (eye heights from near to far), with the same nodes built.
        // Control: the unsettled list (allowance 0) differs from the settled one, so equality is not
        // two empty settles; and the one-build loop does need more passes than the batch (counted).
        let world = world();
        let eyes = [
            view_at([7.0, 6.0, 0.0], 12.0),
            view_at([7.0, 6.0, 0.0], 60.0),
            view_at([-9.0, 6.0, 0.0], 400.0),
        ];
        let (mut one, mut many) = (PaneCuts::default(), PaneCuts::default());
        let mut passes = (0u64, 0u64);
        let mut changed = 0;
        for eye in &eyes {
            let views = std::slice::from_ref(eye);
            for cuts in [&mut one, &mut many] {
                cuts.refresh(&world, 1.0, views, &[PaneContent::Scene], |_| true);
            }
            let unsettled = many.list(0).unwrap().to_vec();
            while one.provisional() > 0 {
                one.run(f64::INFINITY, 1, 1, None);
                passes.0 += 1;
            }
            many.complete();
            passes.1 += 1;
            for cuts in [&mut one, &mut many] {
                cuts.refresh(&world, 1.0, views, &[PaneContent::Scene], |_| true);
            }
            let (a, b) = (one.list(0).unwrap().to_vec(), many.list(0).unwrap().to_vec());
            assert_eq!(a, b, "the batched settle differs from the one-build-a-pass settle");
            changed += usize::from(b != unsettled);
            assert_eq!(one.built, many.built, "different nodes were built");
        }
        assert!(changed > 0, "no eye's list changed on settling: the equality is of two empty settles");
        assert!(
            passes.0 > 20 * passes.1,
            "the old loop took {} passes against {} settles",
            passes.0,
            passes.1
        );
    }

    #[test]
    fn the_application_runs_the_whole_rule() {
        // Pass criterion: a pane's default options are the whole rule (balance and the dead band),
        // which the tests that turn one off then differ from (the review of PR 419).
        let whole = PaneCuts::default().options;
        assert!(whole.balance && whole.hysteresis, "the default is not the whole rule: {whole:?}");
        let mut off = PaneCuts::default();
        off.options.balance = false;
        assert_ne!(off.options, whole, "the control does not differ");
    }

    #[test]
    fn neighbours_differ_by_one_level() {
        // Pass criterion, written first: for every eye tried, no two face neighbours of the
        // settled cut are more than one level apart (the 2:1 balance of the cut).
        // Control: the checker finds two levels in a planted list, a level-0 chunk beside a
        // level-2 node, so that a pass is not the checker seeing nothing.
        let planted = [(0u8, ChunkKey::new(4, 0, 0)), (2u8, ChunkKey::new(0, 0, 0))];
        assert_eq!(max_level_step(&planted), 2, "the checker is dead");
        let world = world();
        for h in [10.0, 40.0, 90.0, 200.0, 400.0] {
            let mut cuts = PaneCuts::default();
            let list = settled(&mut cuts, &world, &view_at([7.0, 6.0, 0.0], h));
            assert!(max_level_step(&list) <= 1, "{} levels apart at {h} m", max_level_step(&list));
        }
    }

    #[test]
    fn a_budget_of_nodes_raises_the_error_not_holes() {
        let world = world();
        let view = view_at([0.0, 0.0, 0.0], 20.0);
        let views = std::slice::from_ref(&view);
        let run = |budget: u64| {
            let mut cuts = PaneCuts { budget, ..PaneCuts::default() };
            cuts.refresh(&world, 1.0, views, &[PaneContent::Scene], |_| true);
            cuts.complete();
            cuts.refresh(&world, 1.0, views, &[PaneContent::Scene], |_| true);
            (cuts.list(0).unwrap().to_vec(), cuts.tau_eff_milli())
        };
        let (full, (tau_full, limited_full)) = run(MAX_CUT_NODES);
        let (tight, (tau_tight, limited_tight)) = run(40);
        assert!(tight.len() <= 40 && full.len() > 40, "{} nodes in 40, {} in all", tight.len(), full.len());
        assert!(limited_tight && tau_tight > 1000, "tau_eff {tau_tight}");
        assert!(!limited_full && tau_full <= 1000, "the full budget is not limited: {tau_full}");
        // A partition: no node holds another.
        let set: HashSet<Entry> = tight.iter().copied().collect();
        for &(level, key) in &tight {
            for to in level + 1..cav_sim::world::clipmap::MAX_LEVELS {
                assert!(!set.contains(&(to, ancestor(level, key, to))), "{:?} is held", (level, key));
            }
        }
    }

    #[test]
    fn a_pane_that_takes_no_cut_gets_none() {
        let world = world();
        let views =
            [view_at([0.0, 0.0, 0.0], 20.0), view_at([0.0, 0.0, 0.0], 20.0), view_at([0.0, 0.0, 0.0], 20.0)];
        let contents = [PaneContent::Scene, PaneContent::Scene, PaneContent::Signal];
        let mut cuts = PaneCuts::default();
        cuts.refresh(&world, 1.0, &views, &contents, |pane| pane != 1);
        assert!(cuts.list(0).is_some_and(|l| !l.is_empty()), "an eligible scene pane has a cut");
        assert!(cuts.list(1).is_none(), "an ineligible pane (a tower's LOD view) has none");
        assert!(cuts.list(2).is_none(), "a pane that is not a scene has none");
    }

    #[test]
    fn unattached_fast_forward_matches_stepwise_handover_self_clears_and_respects_attached_gpu() {
        // `I4`: Verify `PaneCuts::set_unattached_fast_forward`:
        //   1. Produces the exact same final `handover.drawn()` partition as step-by-step `Handover`
        //      while queuing the target leaf wave directly (skipping intermediate ancestor waves),
        //   2. Automatically clears `fast_forward_unattached` to `false` once `target` is CPU-ready
        //      (so direct `Streaming` callers without `end_settle` never stay in fast-forward mode),
        //   3. Control: when a GPU renderer is attached (`gpu_ready.is_attached()`), `set_unattached_fast_forward(true)`
        //      refuses to activate and `step_handover(true, ...)` preserves the GPU-readiness gate!
        let world = world();
        let view = view_at([0.0, 0.0, 0.0], 18.0);
        let views = std::slice::from_ref(&view);

        // Reference stepwise handover (`fast_forward_unattached = false`):
        let mut stepwise = PaneCuts::default();
        stepwise.refresh(&world, 1.0, views, &[PaneContent::Scene], |_| true);
        stepwise.complete();
        let mut step_resident: HashSet<Entry> = HashSet::new();
        let mut step_waves = 0usize;
        for _ in 0..16 {
            stepwise.step_handover(true, |n| step_resident.contains(&n));
            let waiting = stepwise.handover_waiting(0).unwrap().0.to_vec();
            if waiting.is_empty() {
                break;
            }
            step_waves += 1;
            step_resident.extend(waiting);
        }
        let step_final = stepwise.handover_drawn(0).unwrap();

        // Unattached fast-forward handover:
        let mut fast = PaneCuts::default();
        fast.refresh(&world, 1.0, views, &[PaneContent::Scene], |_| true);
        fast.complete();
        fast.set_unattached_fast_forward(true);
        assert!(fast.is_fast_forwarding(0), "unattached pane must enter fast-forward");
        let mut fast_resident: HashSet<Entry> = HashSet::new();
        fast.step_handover(true, |n| fast_resident.contains(&n));
        let first_wave = fast.handover_waiting(0).unwrap().0.to_vec();
        assert!(!first_wave.is_empty());
        assert!(
            fast.is_fast_forwarding(0),
            "fast-forward stays active while target items are still building"
        );
        fast_resident.extend(first_wave);
        fast.step_handover(true, |n| fast_resident.contains(&n));
        assert!(
            !fast.is_fast_forwarding(0),
            "fast-forward must automatically clear itself as soon as target items are ready"
        );
        assert_eq!(fast.handover_waiting(0).unwrap().0.len(), 0);
        assert_eq!(fast.handover_drawn(0).unwrap(), step_final, "fast-forward must match stepwise handover");
        assert!(
            step_waves >= 2,
            "control: stepwise handover takes {step_waves} >= 2 ancestor waves vs 1 fast-forward wave"
        );

        // Attached-GPU control (`I4`): simulate an attached renderer that has only uploaded the initial
        // coarse roots (`initial_roots`), NOT the refined target leaves!
        let mut attached = PaneCuts::default();
        attached.refresh(&world, 1.0, views, &[PaneContent::Scene], |_| true);
        attached.complete();
        attached.step_handover(true, |_| false); // initialize `handover` to coarse roots
        let initial_roots = attached.handover_drawn(0).unwrap();
        let hf = attached.handover_frame(0).expect("handover frame");
        let root_set: std::collections::BTreeSet<Entry> = initial_roots.iter().copied().collect();
        hf.gpu_ready.report(1, root_set, initial_roots.clone());
        assert!(attached.any_gpu_attached());
        attached.set_unattached_fast_forward(true);
        assert!(!attached.is_fast_forwarding(0), "attached GPU pane must refuse unattached fast-forward");
        // Even though every node is CPU-ready (`|_| true`), GPU only has `initial_roots`, so `check_gpu = true`
        // MUST hold `initial_roots` drawn and refuse to advance prematurely!
        attached.step_handover(true, |_| true);
        assert_eq!(
            attached.handover_drawn(0).unwrap(),
            initial_roots,
            "control (I4): attached GPU pane must preserve the GPU-readiness gate during settle/refresh"
        );
    }

    #[test]
    fn lt9_default_one_px_cut_and_forty_px_control() {
        let town_cut = cav_sim::dev::cut_down(&cav_sim::dev::town(), 40.0);
        let lod = town_cut.world.as_ref().expect("world").lod;
        let world = Arc::new(World::new(town_cut.world.as_ref().expect("world")));
        let views = [view_at([0.0, 0.0, 0.0], 80.0)];
        let mut cuts = PaneCuts::default();
        cuts.refresh(&world, lod.cut_tau_px(), &views, &[PaneContent::Scene], |_| true);
        cuts.complete();
        cuts.refresh(&world, lod.cut_tau_px(), &views, &[PaneContent::Scene], |_| true);
        let (tau, tau_eff, tau_app_eff, _) = cuts.tau_detail();
        assert_eq!(tau, 1000, "default town cut threshold must be 1.0 px (1000 mpx)");
        assert!(tau_eff <= 1000, "town geometry tau_eff {tau_eff} exceeds 1000 mpx");
        assert!(tau_app_eff <= 2000, "town appearance tau_app_eff {tau_app_eff} exceeds 2000 mpx");
        assert!(
            cuts.resident_bytes() <= WORLD_RESIDENT_BUDGET_BYTES,
            "cuts held {} bytes > 60 MiB",
            cuts.resident_bytes()
        );

        // Exceeding the 60 MiB resident budget tightens `PaneCuts`'s Budget automatically, raising
        // `tau_app_eff` before geometry `tau_eff` rises.
        let full_nodes = cuts.list(0).expect("cut list").len();
        cuts.set_resident_bytes(WORLD_RESIDENT_BUDGET_BYTES * 2);
        cuts.refresh(&world, lod.cut_tau_px(), &views, &[PaneContent::Scene], |_| true);
        let (_, _, _, byte_limited) = cuts.tau_detail();
        assert!(byte_limited, "exceeding 60 MiB resident budget must trigger limited budget cut");
        assert!(
            cuts.list(0).expect("limited cut").len() < full_nodes,
            "byte budget feedback must shed nodes (had {full_nodes}, got {})",
            cuts.list(0).unwrap().len()
        );

        // Paired control: overriding cut threshold to 4.0 px fails the 1.0 px ceiling.
        let mut control_lod = lod;
        control_lod.cut_error_px = Some(4.0);
        let mut ctrl = PaneCuts::default();
        ctrl.refresh(&world, control_lod.cut_tau_px(), &views, &[PaneContent::Scene], |_| true);
        ctrl.complete();
        ctrl.refresh(&world, control_lod.cut_tau_px(), &views, &[PaneContent::Scene], |_| true);
        let (_, ctrl_eff, _, _) = ctrl.tau_detail();
        assert_eq!(ctrl_eff, 4000, "control: 4 px override must reach tau_eff == 4000 mpx");
        assert!(ctrl_eff > 1000, "control: 4 px fails <= 1.0 px ceiling");
    }

    #[test]
    fn cuts_step_respects_tight_budget_without_batching_past_deadline() {
        let world = world();
        // Multi-pane setup: verifies neither TIMED_BATCH nor multi-pane iteration over-batches
        // 4 nodes past a tight budget (`step(0.0)`).
        let views = [view_at([7.0, 6.0, 0.0], 20.0), view_at([-7.0, -6.0, 0.0], 20.0)];
        let contents = [PaneContent::Scene, PaneContent::Scene];
        let mut cuts = PaneCuts::default();
        cuts.refresh(&world, 1.0, &views, &contents, |_| true);
        assert!(cuts.provisional() > 1, "must start with multiple provisional nodes");

        let before = cuts.built;
        cuts.step(0.0);
        let built_on_zero = cuts.built - before;
        assert_eq!(
            built_on_zero, 1,
            "tight step(0.0) must make exactly 1 coarse build before breaking (not 4 or 2*4), got {built_on_zero}"
        );

        // Round-robin fairness: successive tight steps must advance across both panes rather
        // than starving pane 1 behind pane 0.
        let p0_after_1 = cuts.panes[0].provisional;
        let p1_after_1 = cuts.panes[1].provisional;
        cuts.step(0.0);
        assert!(
            cuts.panes[1].provisional < p1_after_1 || cuts.panes[0].provisional == p0_after_1,
            "second tight step must advance pane 1 instead of starving it behind pane 0"
        );

        // Control: offline `complete()` uses COMPLETE_BATCH and finishes the remaining builds in one call.
        cuts.complete();
        assert_eq!(cuts.provisional(), 0);
        assert!(cuts.built > 5, "complete() must finish all remaining provisional nodes");
    }
}
