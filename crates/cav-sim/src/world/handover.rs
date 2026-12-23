//! The one-way handover: what the world draws is a partition of its brick octree that changes only
//! by **atomic refine** and **atomic coarsen** (S25, `TASK-S25-60`;
//! `docs/research/lod-transitions.md` §5.5, `LT-7`).
//!
//! **The rule.** [`crate::world::cut::select`] says what *should* be drawn (the wanted cut, a
//! balanced partition). The [`Handover`] holds what *is* drawn, also a balanced partition, and
//! moves it toward the wanted one a step at a time:
//!
//! * **Refine** a drawn node `D` (a strict ancestor of wanted nodes) into its children **only when
//!   every non-empty child is ready** (resident, meshed and uploaded: the caller's word) **and**
//!   the 2:1 rule still holds with the children in. Until then `D` keeps drawing *as it did*.
//! * **Coarsen** the drawn children of a parent `P` into `P` (the wanted cut has a node above them)
//!   **only when `P` is ready** and every non-empty child of `P` is drawn (a child that is itself
//!   refined coarsens first, in an earlier pass of the same step) and the 2:1 rule holds with `P` in.
//! * Nothing else changes the drawn set. So every node of the picture is ready, no two overlap, no
//!   place is left bare, and there is no stand-in over something ready: the budget (the cut's
//!   `ε` order) decides what is *refined*, never what is *drawn*. A node is replaced at most once
//!   per approach, because the wanted cut only refines on an approach (its dead band,
//!   [`crate::world::cut`]).
//!
//! The first frame draws the roots, as each becomes ready ("a first appearance", not a swap: the
//! [`crate::world::swap_log::SwapLog`] never counts it as a change of level).
//!
//! **What the caller does with a step.** [`Step::waiting`] is what the handover is waiting for: the
//! children to make and upload, the parent to bring back. The streaming makes those first. What
//! [`Handover::drawn`] holds is to stay resident (it is what is on the screen). Nothing here makes,
//! meshes or uploads anything; `ready` is a closure.
//!
//! **Deterministic.** The same wanted cuts and readiness give the same drawn sets and moves on
//! every platform: sets are `BTreeSet`s, passes run in node order, no float is read.
//!
//! The `*_options` of [`HandoverOptions`] exist as the **control arms** of the tests (`LT-7`): an
//! engine uses [`HandoverOptions::default`].
//!
//! Frames and units: node keys are those of [`crate::world::cut`] (level, key in that level's bricks
//! of `32 · 2^level` finest cells); a step is one frame.
//!
//! Allowed dependencies: `std`, `cav-core`, [`crate::world::cut`], [`crate::world::clipmap`].

use std::collections::{BTreeMap, BTreeSet, HashSet};

use cav_core::voxel::world::ChunkKey;

use super::clipmap::ancestor;
use super::cut::{CutSource, NodeKey, children, holder};

/// Switches that make the handover into something else. Each is the control arm of a test; an
/// engine does not set them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HandoverOptions {
    /// Replace a node by all its children at once. Off: replace it by whichever children are
    /// ready, leaving the others bare (a hole until they are made).
    pub atomic: bool,
    /// Refine and coarsen only where the 2:1 rule still holds. Off: refine without looking.
    pub balance: bool,
    /// Wait for [`Handover::step`]'s `ready`. Off: draw what the wanted cut says at once, ready or
    /// not (a picture of unmade nodes).
    pub wait: bool,
}

impl Default for HandoverOptions {
    fn default() -> Self {
        Self { atomic: true, balance: true, wait: true }
    }
}

/// Which way a node changed level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveKind {
    /// A node was replaced by its children.
    Refine,
    /// A node's children were replaced by it.
    Coarsen,
}

/// One atomic change of the drawn set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Move {
    /// The step (frame) it happened in, counted from 0.
    pub frame: u64,
    /// Refine or coarsen.
    pub kind: MoveKind,
    /// The coarser node of the two levels: the one that was replaced by its children (a refine)
    /// or that replaced them (a coarsen).
    pub parent: NodeKey,
}

/// What one [`Handover::step`] did and still waits for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Step {
    /// The changes made, in the order they were made.
    pub moves: Vec<Move>,
    /// The nodes that are not ready and are needed for a refine or a coarsen (or for a root),
    /// ascending: the streaming makes these first.
    pub waiting: Vec<NodeKey>,
    /// How many nodes that the wanted cut still wants changed are unchanged at the end of the step: a
    /// drawn node to refine (a child not ready, or 2:1 not yet holding), or a parent to coarsen to (not
    /// ready, or a child still refined, or 2:1). Counted once per node, after the last pass.
    pub held: u32,
    /// Whether the passes hit [`Handover::pass_cap`] with moves still being made: `wanted` was not a
    /// partition (a node and one of its descendants), so a refine and a coarsen undo each other. The
    /// picture is still a partition; the rest is left for the next step.
    pub capped: bool,
}

/// The drawn partition and its changes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Handover {
    drawn: BTreeSet<NodeKey>,
    frame: u64,
    options: HandoverOptions,
}

impl Default for Handover {
    fn default() -> Self {
        Self::new()
    }
}

/// Every strict ancestor of a node of `nodes`, up to `top`.
fn strict_ancestors(nodes: &HashSet<NodeKey>, top: u8) -> HashSet<NodeKey> {
    let mut out = HashSet::with_capacity(nodes.len().saturating_mul(2));
    for &(mut level, mut key) in nodes {
        while level < top {
            key = key.parent();
            level += 1;
            if !out.insert((level, key)) {
                break;
            }
        }
    }
    out
}

/// Whether some strict ancestor of `node` is in `set`.
fn under(set: &HashSet<NodeKey>, node: NodeKey, top: u8) -> bool {
    (node.0 + 1..=top).any(|m| set.contains(&(m, ancestor(node.0, node.1, m))))
}

/// Whether `node` breaks the 2:1 rule against its face neighbours in `drawn`: one drawn two or more
/// levels coarser, or one whose side of the shared face is two or more levels finer. Exact for a
/// partition; a neighbour under a root that is bare (not drawn and not refined: at start, before a
/// root is ready) reads as finer, so it blocks rather than passes; a cell outside every root is not
/// a neighbour.
fn crowded(source: &dyn CutSource, drawn: &BTreeSet<NodeKey>, node: NodeKey) -> bool {
    let top = source.top_level();
    let (level, key) = node;
    for (axis, sign) in (0..3).flat_map(|a| [(a, -1i64), (a, 1)]) {
        let mut at = [key.x, key.y, key.z];
        at[axis] += sign;
        let next = ChunkKey::new(at[0], at[1], at[2]);
        if holder(drawn, level, next, level + 2, top).is_some() {
            return true;
        }
        // A neighbour cell that is neither drawn nor under a drawn node of its level or coarser is
        // refined (or bare): of the four children against the face, one that is not drawn is
        // refined, and any non-empty one of the four grandchildren of it against the face is two
        // levels finer than `node`.
        if level >= 2
            && holder(drawn, level, next, level, top).is_none()
            && source.roots().contains(&ancestor(level, next, top))
            && !source.info(level, next).empty
        {
            let against = |cell: ChunkKey, at_level: u8| {
                children(at_level, cell).filter(move |c| {
                    let bit = [c.1.x, c.1.y, c.1.z][axis] & 1;
                    if sign < 0 { bit == 1 } else { bit == 0 }
                })
            };
            for child in against(next, level) {
                if source.info(child.0, child.1).empty || drawn.contains(&child) {
                    continue;
                }
                if against(child.1, child.0).any(|g| !source.info(g.0, g.1).empty) {
                    return true;
                }
            }
        }
    }
    false
}

impl Handover {
    /// The most passes a step makes. A partition needs at most one pass a level to settle (a node
    /// moves one level a pass) and one more to see nothing change; past that the input is not a
    /// partition, and the step stops instead of hanging the frame.
    #[must_use]
    pub const fn pass_cap(top: u8) -> usize {
        top as usize + 2
    }

    /// A handover that draws nothing yet; the first [`Handover::step`] draws the roots.
    #[must_use]
    pub fn new() -> Self {
        Self { drawn: BTreeSet::new(), frame: 0, options: HandoverOptions::default() }
    }

    /// A handover with some switches off (the controls of the tests).
    #[must_use]
    pub fn with_options(options: HandoverOptions) -> Self {
        Self { options, ..Self::new() }
    }

    /// Its rule switches ([`HandoverOptions`]).
    #[must_use]
    pub const fn options(&self) -> HandoverOptions {
        self.options
    }

    /// Sets its rule switches (for the control arms of tests).
    pub fn set_options(&mut self, options: HandoverOptions) {
        self.options = options;
    }

    /// Clears the drawn set and frame counter while keeping [`Self::options`].
    pub fn clear(&mut self) {
        self.drawn.clear();
        self.frame = 0;
    }

    /// Whether node `node` is currently in [`Self::drawn`].
    #[must_use]
    pub fn contains(&self, node: NodeKey) -> bool {
        self.drawn.contains(&node)
    }

    /// Whether nothing is drawn yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.drawn.is_empty()
    }

    /// Resident heap bytes held by the handover's drawn `BTreeSet`.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        cav_prof::memory::btreemap_heap_bytes::<NodeKey, ()>(self.drawn.len())
    }

    /// Adopts `partition` (the drawn list of another [`Handover`] on the same `source`, such as the
    /// engine's settled handover on the renderer's first frame) when this handover has drawn
    /// nothing yet, every node of `partition` is non-empty and ready (or `!options.wait`), and
    /// `partition` is a balanced partition of `source`. Returns `true` when adopted.
    pub fn adopt(
        &mut self,
        source: &dyn CutSource,
        partition: &[NodeKey],
        ready: &dyn Fn(NodeKey) -> bool,
    ) -> bool {
        if !self.drawn.is_empty() || partition.is_empty() {
            return false;
        }
        let drawable = |node: NodeKey| !self.options.wait || ready(node);
        if !partition.iter().all(|&n| !source.info(n.0, n.1).empty && drawable(n)) {
            return false;
        }
        if Coverage::new().defects(source, partition) != (0, 0)
            || (self.options.balance && unbalanced(source, partition) != 0)
        {
            return false;
        }
        self.drawn = partition.iter().copied().collect();
        true
    }

    /// The drawn nodes, ascending: a balanced partition of what has been drawn so far.
    #[must_use]
    pub fn drawn(&self) -> Vec<NodeKey> {
        self.drawn.iter().copied().collect()
    }

    /// Writes the drawn nodes in ascending order into `out`, reusing its allocation.
    pub fn drawn_into(&self, out: &mut Vec<NodeKey>) {
        out.clear();
        out.extend(self.drawn.iter().copied());
    }

    /// Iterates the drawn nodes in ascending order without allocating.
    pub fn drawn_iter(&self) -> impl Iterator<Item = NodeKey> + '_ {
        self.drawn.iter().copied()
    }

    /// Read-only reference to the drawn node set.
    #[must_use]
    pub const fn drawn_set(&self) -> &BTreeSet<NodeKey> {
        &self.drawn
    }

    /// The number of steps taken.
    #[must_use]
    pub fn frames(&self) -> u64 {
        self.frame
    }

    /// One frame: moves the drawn set toward `wanted` (the balanced cut of
    /// [`crate::world::cut::select`], any order) by every atomic refine and coarsen that is ready
    /// and balanced, and reports what it waits for. `needed` is [`crate::world::cut::Cut::needed`]:
    /// a node is refined only where it is finer than the picture (a node the dead band merely holds
    /// refined, which the picture never refined, stays as it is: refining it late would be a pop
    /// undone a few frames after). `ready(node)` says whether a node can be drawn
    /// this frame: resident, meshed and uploaded.
    pub fn step(
        &mut self,
        source: &dyn CutSource,
        wanted: &[NodeKey],
        needed: &[NodeKey],
        ready: &dyn Fn(NodeKey) -> bool,
    ) -> Step {
        self.step_checking_change(source, wanted, needed, ready).0
    }

    /// As [`Self::step`], also returning whether `self.drawn` changed during this step without
    /// cloning the drawn set.
    pub fn step_checking_change(
        &mut self,
        source: &dyn CutSource,
        wanted: &[NodeKey],
        needed: &[NodeKey],
        ready: &dyn Fn(NodeKey) -> bool,
    ) -> (Step, bool) {
        let top = source.top_level();
        let options = self.options;
        let mut step = Step::default();
        let mut waiting = BTreeSet::new();
        let mut held = BTreeSet::new();
        let drawable = |node: NodeKey| !options.wait || ready(node);

        // Drop any previously provisional node that `source` has since proved holds no matter.
        let before_retain_len = self.drawn.len();
        self.drawn.retain(|&(l, k)| !source.info(l, k).empty);
        let mut drawn_changed = self.drawn.len() != before_retain_len;

        // The roots, as each becomes ready.
        let mut covered: HashSet<ChunkKey> = HashSet::with_capacity(source.roots().len().max(16));
        for &(l, k) in &self.drawn {
            covered.insert(ancestor(l, k, top));
        }
        for key in source.roots() {
            let node = (top, key);
            if covered.contains(&key) || source.info(top, key).empty {
                continue;
            }
            if drawable(node) {
                drawn_changed |= self.drawn.insert(node);
            } else {
                waiting.insert(node);
            }
        }

        let wanted_set: HashSet<NodeKey> = wanted.iter().copied().collect();
        let above = strict_ancestors(&wanted_set, top);
        let needed_set: HashSet<NodeKey> = needed.iter().copied().collect();
        let worth = strict_ancestors(&needed_set, top);
        let mut passes = 0;
        loop {
            if passes >= Self::pass_cap(top) {
                step.capped = true;
                break;
            }
            passes += 1;
            let mut changed = false;

            // Refine: a drawn node with wanted nodes below it.
            let candidates: Vec<NodeKey> =
                self.drawn.iter().filter(|n| above.contains(n) && worth.contains(n)).copied().collect();
            for node in candidates {
                let kids: Vec<NodeKey> =
                    children(node.0, node.1).filter(|&(l, k)| !source.info(l, k).empty).collect();
                if kids.is_empty() {
                    continue;
                }
                let ready_kids: Vec<NodeKey> = kids.iter().copied().filter(|&k| drawable(k)).collect();
                for kid in kids.iter().filter(|k| !ready_kids.contains(k)) {
                    waiting.insert(*kid);
                }
                let put = if options.atomic {
                    if ready_kids.len() < kids.len() {
                        held.insert(node);
                        continue;
                    }
                    kids
                } else if ready_kids.is_empty() {
                    held.insert(node);
                    continue;
                } else {
                    ready_kids
                };
                self.drawn.remove(&node);
                self.drawn.extend(put.iter().copied());
                if options.balance && put.iter().any(|&k| crowded(source, &self.drawn, k)) {
                    for k in &put {
                        self.drawn.remove(k);
                    }
                    self.drawn.insert(node);
                    held.insert(node);
                    continue;
                }
                held.remove(&node);
                step.moves.push(Move { frame: self.frame, kind: MoveKind::Refine, parent: node });
                changed = true;
            }

            // Coarsen: the children of a parent that a wanted node covers.
            let parents: BTreeSet<NodeKey> = self
                .drawn
                .iter()
                .filter(|&&n| n.0 < top && under(&wanted_set, n, top))
                .map(|&(l, k)| (l + 1, k.parent()))
                .collect();
            for parent in parents {
                let kids: Vec<NodeKey> =
                    children(parent.0, parent.1).filter(|&(l, k)| !source.info(l, k).empty).collect();
                if kids.iter().any(|k| !self.drawn.contains(k)) {
                    // A child is refined and not yet coarsened: it goes first (an earlier pass).
                    held.insert(parent);
                    continue;
                }
                if !drawable(parent) {
                    waiting.insert(parent);
                    held.insert(parent);
                    continue;
                }
                for k in &kids {
                    self.drawn.remove(k);
                }
                self.drawn.insert(parent);
                if options.balance && crowded(source, &self.drawn, parent) {
                    self.drawn.remove(&parent);
                    self.drawn.extend(kids.iter().copied());
                    held.insert(parent);
                    continue;
                }
                held.remove(&parent);
                step.moves.push(Move { frame: self.frame, kind: MoveKind::Coarsen, parent });
                changed = true;
            }
            if !changed {
                break;
            }
        }
        // What was held at the end of the last pass and has moved since is not held.
        step.held = held
            .iter()
            .filter(|n| self.drawn.contains(n) || above.contains(n) || under(&wanted_set, **n, top))
            .count() as u32;
        // What is waited for and became unneeded (its parent moved on) is not waited for.
        step.waiting = waiting.into_iter().filter(|n| !self.drawn.contains(n)).collect();
        self.frame += 1;
        drawn_changed |= !step.moves.is_empty();
        (step, drawn_changed)
    }
}

/// How the drawn set stands against the occupied octree: the occupied level-0 bricks under every
/// node are counted once and remembered.
#[derive(Clone, Debug, Default)]
pub struct Coverage {
    memo: BTreeMap<NodeKey, u64>,
}

impl Coverage {
    /// An empty memo.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The occupied level-0 bricks at or under `node`.
    pub fn bricks(&mut self, source: &dyn CutSource, node: NodeKey) -> u64 {
        if let Some(&n) = self.memo.get(&node) {
            return n;
        }
        let n = if source.info(node.0, node.1).empty {
            0
        } else if node.0 == 0 {
            1
        } else {
            children(node.0, node.1).map(|c| self.bricks(source, c)).sum()
        };
        self.memo.insert(node, n);
        n
    }

    /// `(holes, overlaps)` of `drawn`: the occupied level-0 bricks no drawn node covers, and the
    /// drawn nodes that lie under another drawn node. Both 0 for a partition. Costs the size of the
    /// drawn set (and of the occupied tree once), where [`crate::world::cut::partition_defects`]
    /// walks every level-0 brick each call.
    pub fn defects(&mut self, source: &dyn CutSource, drawn: &[NodeKey]) -> (u64, u64) {
        let top = source.top_level();
        let set: HashSet<NodeKey> = drawn.iter().copied().collect();
        let mut overlaps = 0;
        let mut covered = 0;
        for &node in &set {
            if under(&set, node, top) {
                overlaps += 1;
            } else {
                covered += self.bricks(source, node);
            }
        }
        let total: u64 = source.roots().into_iter().map(|k| self.bricks(source, (top, k))).sum();
        (total.saturating_sub(covered), overlaps)
    }
}

/// How many drawn nodes break the 2:1 rule against a neighbour (0 for a balanced partition).
#[must_use]
pub fn unbalanced(source: &dyn CutSource, drawn: &[NodeKey]) -> u64 {
    let set: BTreeSet<NodeKey> = drawn.iter().copied().collect();
    drawn.iter().filter(|&&n| crowded(source, &set, n)).count() as u64
}

#[cfg(test)]
mod tests;
