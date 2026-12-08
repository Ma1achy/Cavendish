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

use cav_core::voxel::world::{ChunkKey, WorldGrid};
use cav_sim::world::World;
use cav_sim::world::clipmap::lod_centre;
use cav_sim::world::cut::{Budget, CutOptions, CutState, View};
use cav_sim::world::live_cut::{LiveCut, LiveRun, MAX_CUT_NODES};
use cav_sim::{PaneContent, Projection, ViewSpec};

/// One drawn node: `(level, key)`, level 0 a chunk.
pub type Entry = (u8, ChunkKey);

/// The most coarse bricks one [`PaneCuts::step`] may make however long they take: the first is
/// always made (a step with work to do does some), the rest while the time lasts.
const MOST_BUILDS_A_STEP: u64 = 64;

/// The rows of the nominal pane the cut is measured on.
pub const NOMINAL_ROWS: f64 = 1080.0;
/// Its aspect (width over height).
pub const NOMINAL_ASPECT: f64 = 16.0 / 9.0;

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

/// One pane's cut.
#[derive(Clone, Debug, Default)]
struct PaneCut {
    view: Option<View>,
    state: CutState,
    list: Vec<Entry>,
    provisional: u64,
    limited: bool,
}

/// Every pane's cut, over one world's [`LiveCut`].
#[derive(Default)]
pub struct PaneCuts {
    live: Option<LiveCut>,
    world: Option<Arc<World>>,
    panes: Vec<PaneCut>,
    /// Coarse bricks made, in all (the `cut.builds` counter's total).
    pub built: u64,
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
            self.live = LiveCut::new(Arc::clone(world));
            self.world = Some(Arc::clone(world));
            self.panes.clear();
        }
        self.panes.resize_with(views.len(), PaneCut::default);
        let mut changed = false;
        for pane in 0..views.len() {
            let take = contents.get(pane) == Some(&PaneContent::Scene) && eligible(pane);
            let (Some(live), true) = (&self.live, take) else {
                changed |= !self.panes[pane].list.is_empty();
                self.panes[pane] = PaneCut::default();
                continue;
            };
            // A cut over thousands of nodes takes far more than a span's grain (5 µs): only a pane
            // that takes one is timed, not the refresh that finds none.
            cav_prof::span!(L2, "world.cut");
            let view = pane_view(&world.grid, &views[pane], tau_px);
            let run = live.cut(&view, Some(Budget { cost: MAX_CUT_NODES }), CutOptions::default(), &self.panes[pane].state, 0);
            changed |= Self::keep(&mut self.panes[pane], view, run);
        }
        cav_prof::count!(work, "cut.nodes", self.panes.iter().map(|p| p.list.len() as u64).sum());
        changed
    }

    /// Stores `run` as `slot`'s cut. True when its list differs from before.
    fn keep(slot: &mut PaneCut, view: View, run: LiveRun) -> bool {
        let list: Vec<Entry> = run.cut.drawn.clone();
        let changed = slot.list != list;
        *slot = PaneCut {
            view: Some(view),
            state: run.cut.state(),
            list,
            provisional: run.provisional,
            limited: run.cut.limited,
        };
        changed
    }

    /// Makes unknown nodes' `E`, a few at a time: at least one when any is unknown, then more while
    /// `milliseconds` last (and under [`MOST_BUILDS_A_STEP`]). True when a pane's list changed.
    pub fn step(&mut self, milliseconds: f64) -> bool {
        if self.provisional() == 0 {
            return false;
        }
        cav_prof::span!(L2, "world.cut_step");
        let started = web_time::Instant::now();
        let mut changed = false;
        let mut made = 0u64;
        while self.provisional() > 0 && made < MOST_BUILDS_A_STEP {
            if made > 0 && started.elapsed().as_secs_f64() * 1e3 > milliseconds {
                break;
            }
            let Some(live) = &self.live else { break };
            let mut progressed = false;
            for pane in 0..self.panes.len() {
                let Some(view) = self.panes[pane].view else { continue };
                if self.panes[pane].provisional == 0 {
                    continue;
                }
                let run = live.cut(
                    &view,
                    Some(Budget { cost: MAX_CUT_NODES }),
                    CutOptions::default(),
                    &self.panes[pane].state,
                    1,
                );
                made += run.built;
                progressed |= run.built > 0;
                changed |= Self::keep(&mut self.panes[pane], view, run);
            }
            if !progressed {
                // Nothing could be made (a node over its caps): what is left is drawn as it is.
                for p in &mut self.panes {
                    p.provisional = 0;
                }
                break;
            }
        }
        self.built += made;
        cav_prof::count!(work, "cut.builds", made);
        changed
    }

    /// Makes every unknown node's `E` and settles the lists (for a client that takes one picture).
    /// True when a pane's list changed.
    pub fn complete(&mut self) -> bool {
        let mut changed = false;
        let mut rounds = 0;
        while self.provisional() > 0 && rounds < 1_000_000 {
            changed |= self.step(f64::INFINITY);
            rounds += 1;
        }
        changed
    }

    /// How many drawn nodes, over the panes, are drawn only because their `E` is not made yet.
    #[must_use]
    pub fn provisional(&self) -> u64 {
        self.panes.iter().map(|p| p.provisional).sum()
    }

    /// Pane `pane`'s list: the nodes it draws, `(level, key)`, a partition of the world's matter;
    /// `None` when the pane takes no cut.
    #[must_use]
    pub fn list(&self, pane: usize) -> Option<&[Entry]> {
        self.panes.get(pane).filter(|p| p.view.is_some()).map(|p| p.list.as_slice())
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

    /// Heap bytes held (the live cut's memo and pyramid, the lists).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.live.as_ref().map_or(0, LiveCut::resident_bytes)
            + self
                .panes
                .iter()
                .map(|p| {
                    p.list.capacity() * size_of::<Entry>()
                        + p.state.drawn.len() * (size_of::<Entry>() + 24)
                })
                .sum::<usize>()
    }
}
