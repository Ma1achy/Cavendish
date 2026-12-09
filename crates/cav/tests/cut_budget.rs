//! The cut's node budget and the renderer's slot pools (TASK-S25-63, the review of PR 419).
//!
//! Pass criterion, written first: `cav_sim::world::live_cut::MAX_CUT_NODES` is no more than either
//! of the renderer's two slot pools (`MAX_CHUNK_SLOTS`, `MAX_BRICK_SLOTS`), so that a cut never asks
//! the renderer for more room than it has. Control: the same check on a budget one over a pool
//! refuses it, so a pass is not the check accepting everything.

use cav_render::world::{MAX_BRICK_SLOTS, MAX_CHUNK_SLOTS};
use cav_sim::world::live_cut::MAX_CUT_NODES;

/// Whether a cut of `nodes` fits both pools.
fn fits(nodes: usize) -> bool {
    nodes <= MAX_CHUNK_SLOTS && nodes <= MAX_BRICK_SLOTS
}

#[test]
fn the_cut_budget_fits_the_renderer_s_slots() {
    let cut = usize::try_from(MAX_CUT_NODES).expect("a count");
    assert!(fits(cut), "{cut} cut nodes against {MAX_CHUNK_SLOTS} chunk and {MAX_BRICK_SLOTS} brick slots");
    assert!(!fits(MAX_CHUNK_SLOTS.min(MAX_BRICK_SLOTS) + 1), "the check accepts a budget over the pools");
}
