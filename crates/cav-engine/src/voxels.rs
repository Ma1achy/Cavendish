//! What the panes draw of voxel bodies: each body's tree, kept while its shape and mass stay the
//! same, and each scene pane's [`VoxelFrame`] (cubes, overlays, the legend's range).
//!
//! Trees are made here when a body's shape or mass changes (a drag moves the body, not its
//! tree), within the voxeliser's caps and within what the scene's other trees leave of
//! [`TREE_CACHE_BYTES`], and kept in a cache of at most that, the oldest dropped first
//! (`docs/slices/S3.md` §3.1, V10). A tree is made on the thread that
//! applies the command: that is milliseconds for the dev scenes and at most the voxeliser's work
//! cap for any scene (a call worth a second look: it could move to a worker).

use std::sync::{Arc, Mutex, Weak};

use cav_core::time::Time;
use cav_core::voxel::VoxTree;
use cav_core::voxel::ray::Occupancy;
use cav_sim::voxel_view::{BodyDraw, Extras, Look, PieceSurface, Surface, VoxelFrame, voxel_frame_drawn};
use cav_sim::{SceneSpec, ShapeSpec, ViewSpec};

use crate::MAX_PANES;

/// The most bytes of trees kept for drawing: the scene's own ([`cav_sim::shape::MAX_SCENE_TREE_BYTES`])
/// and any kept from before, together.
pub const TREE_CACHE_BYTES: usize = cav_sim::shape::MAX_SCENE_TREE_BYTES;

/// The most bytes of body ray occupancies kept for picking (`docs/slices/S25.md` §3.1, X8).
pub const OCCUPANCY_CACHE_BYTES: usize = 64 << 20;

/// Cached per-pane refresh inputs so unchanged camera views skip `voxel_frame_drawn`.
#[derive(Debug, PartialEq)]
struct PaneRefreshKey {
    rev: u64,
    time: Option<Time>,
    any: bool,
    colour: cav_sim::voxel_view::Colouring,
    overlay: cav_sim::voxel_view::Overlay,
    section: Option<(cav_sim::shape::Axis, u64)>,
    angles: [u64; 2],
    body_draw: BodyDraw,
    hidden: Vec<String>,
}

/// The voxel bodies' trees and the panes' frames of them.
#[derive(Debug)]
pub struct Voxels {
    /// The most bytes of trees kept: [`TREE_CACHE_BYTES`], or less for a test.
    budget: usize,
    /// The most bytes of body ray occupancies kept: [`OCCUPANCY_CACHE_BYTES`], or less for a test.
    occupancy_budget: usize,
    /// Trees by what they were made from (the shape and the mass, as JSON), oldest first.
    cache: Vec<(String, Arc<VoxTree>)>,
    /// Each body's tree, in the scene's order; None for a body that is not made of voxels.
    trees: Vec<Option<Arc<VoxTree>>>,
    /// Ray occupancies built on demand for the scene's voxel bodies, oldest first, keyed by
    /// `Weak<VoxTree>` so this cache never keeps an evicted or removed `VoxTree` alive.
    occupancies: Mutex<Vec<(Weak<VoxTree>, Arc<Occupancy>)>>,
    /// Each pane's frame, when the scene has voxel bodies.
    frames: [Option<VoxelFrame>; MAX_PANES],
    /// Shapes already said to be refused, so that a drag does not say it every step.
    said: Vec<String>,
    /// Shapes refused for want of room, with the room there was: not tried again with no more.
    refused: Vec<(String, usize)>,
    /// What each body's draw modes need beyond its tree, in the scene's order: its surface when a
    /// pane draws surfaces, its cut cells' pieces when one draws pieces.
    extras: Vec<Extras>,
    /// Pieces made, by the tree they are of (at most [`KEPT_SURFACES`], oldest first; None for a
    /// tree whose pieces could not be made: not tried again).
    kept_pieces: Vec<(Arc<VoxTree>, Option<Pieces>)>,
    /// Each body's tree clipped exactly, for the draw modes that shade by the exact fill when the
    /// body's own tree has no pieces; None otherwise.
    clipped: Vec<Option<Arc<VoxTree>>>,
    /// Surfaces made, by the shape's kind as JSON, at most [`KEPT_SURFACES`], oldest first (None
    /// for one that could not be made: not tried again).
    kept_surfaces: Vec<(String, Option<Arc<Surface>>)>,
    /// Revision of `SceneSpec` used to build the current `trees` vector (`None` if not yet built).
    trees_spec_rev: Option<u64>,
    /// `(spec_rev, body_draw_bits)` for `extras` / `clipped`.
    extras_key: Option<(u64, Vec<BodyDraw>)>,
    /// Cached per-pane refresh inputs so unchanged camera views skip `voxel_frame_drawn`.
    pane_keys: Vec<Option<PaneRefreshKey>>,
}

/// A tree's cut cells' pieces, as drawn.
type Pieces = Arc<Vec<PieceSurface>>;

/// The most surfaces kept for drawing (a scene's bodies' and a few from before).
pub const KEPT_SURFACES: usize = 64;

impl Default for Voxels {
    fn default() -> Self {
        Self::with_budget(TREE_CACHE_BYTES)
    }
}

impl Voxels {
    /// Voxels whose scene's trees, and all the trees they keep, weigh at most `budget` bytes
    /// (the engine's is [`TREE_CACHE_BYTES`]; a smaller one is for tests of the budget).
    #[must_use]
    pub fn with_budget(budget: usize) -> Self {
        Self::with_budgets(budget, OCCUPANCY_CACHE_BYTES)
    }

    /// [`Self::with_budget`], also setting the byte cap on kept body ray occupancies.
    #[must_use]
    pub fn with_budgets(budget: usize, occupancy_budget: usize) -> Self {
        Self {
            budget,
            occupancy_budget,
            cache: Vec::new(),
            trees: Vec::new(),
            occupancies: Mutex::new(Vec::new()),
            frames: Default::default(),
            said: Vec::new(),
            refused: Vec::new(),
            extras: Vec::new(),
            kept_pieces: Vec::new(),
            clipped: Vec::new(),
            kept_surfaces: Vec::new(),
            trees_spec_rev: None,
            extras_key: None,
            pane_keys: Vec::new(),
        }
    }

    /// How many trees are kept, in use or not.
    #[must_use]
    pub fn kept(&self) -> usize {
        self.cache.len()
    }

    /// Brings the trees and the frames up to `spec` at `time`, for `views` (the panes in use).
    /// Returns what a person should be told: a body whose shape could not be voxelised, once.
    ///
    /// The scene's trees together weigh at most the budget: each is made, or taken from the
    /// cache, only within what the bodies before it (in the scene's order) left, and a body past
    /// it is not drawn as voxels and is named with the numbers. Trees no longer in use are then
    /// dropped, oldest first, until all those kept are within the budget too.
    pub fn refresh(&mut self, spec: &SceneSpec, time: impl Into<Time>, views: &[ViewSpec]) -> Vec<String> {
        self.refresh_with_rev(spec, None, time, views)
    }

    /// [`Self::refresh`], skipping tree/extra/frame rebuilds when `spec_rev` and relevant pane look
    /// parameters are unchanged since the previous call.
    pub(crate) fn refresh_with_rev(
        &mut self,
        spec: &SceneSpec,
        spec_rev: Option<u64>,
        time: impl Into<Time>,
        views: &[ViewSpec],
    ) -> Vec<String> {
        let time = time.into();
        if let Some(rev) = spec_rev
            && self.trees_spec_rev == Some(rev)
            && spec.bodies.is_empty()
            && self.frames.iter().all(Option::is_none)
        {
            return Vec::new();
        }
        let mut notes = Vec::new();
        let rebuild_trees = match (spec_rev, self.trees_spec_rev) {
            (Some(rev), Some(prev)) => rev != prev,
            _ => true,
        };
        if rebuild_trees {
            self.trees.clear();
            let mut in_use = 0usize;
            for body in &spec.bodies {
                let Some(shape) = &body.shape else {
                    self.trees.push(None);
                    continue;
                };
                // A body of materials is also what its materials are: a scene's own lead may change.
                let materials = shape.materials(&spec.materials, "").unwrap_or_default();
                let key = format!(
                    "{}|{}|{}",
                    serde_json::to_string(shape).unwrap_or_default(),
                    body.mass.to_bits(),
                    serde_json::to_string(&materials).unwrap_or_default()
                );
                let left = self.budget - in_use;
                let refuse = |why: String, notes: &mut Vec<String>, said: &mut Vec<String>| {
                    if !said.contains(&key) {
                        notes.push(format!("`{}` is not drawn as voxels: {why}", body.label));
                        said.push(key.clone());
                    }
                };
                if let Some(at) = self.cache.iter().position(|(k, _)| *k == key) {
                    let bytes = self.cache[at].1.bytes();
                    if bytes > left {
                        refuse(self.over(bytes, in_use), &mut notes, &mut self.said);
                        self.trees.push(None);
                        continue;
                    }
                    // Used again: it is the newest now.
                    let kept = self.cache.remove(at);
                    in_use += bytes;
                    self.trees.push(Some(Arc::clone(&kept.1)));
                    self.cache.push(kept);
                    continue;
                }
                // A tree refused for want of room is not tried again until there is more room.
                if self.refused.iter().any(|(k, room)| *k == key && left <= *room) {
                    self.trees.push(None);
                    continue;
                }
                match shape.tree_within(body.mass, &spec.materials, left) {
                    Ok(tree) => {
                        in_use += tree.bytes();
                        let tree = Arc::new(tree);
                        self.cache.push((key, Arc::clone(&tree)));
                        self.trees.push(Some(tree));
                    }
                    Err(why) => {
                        let why = if left < self.budget {
                            format!(
                                "{why} (the scene's trees may weigh {} bytes together, and {in_use} are in use)",
                                self.budget
                            )
                        } else {
                            why
                        };
                        self.refused.retain(|(k, _)| *k != key);
                        self.refused.push((key.clone(), left));
                        refuse(why, &mut notes, &mut self.said);
                        self.trees.push(None);
                    }
                }
            }
            self.trees_spec_rev = spec_rev;
            self.extras_key = None;
            self.pane_keys.clear();
        }
        // What the draw modes ask for beyond the trees: the shapes' surfaces, and trees clipped
        // exactly for a body whose own has no pieces (made once, kept as the trees are).
        let draws_vec: Vec<BodyDraw> = views.iter().map(|v| v.body_draw).collect();
        let rebuild_extras = match (spec_rev, &self.extras_key) {
            (Some(rev), Some((prev_rev, prev_draws))) => *prev_rev != rev || *prev_draws != draws_vec,
            _ => true,
        };
        if rebuild_extras {
            let wants = |test: fn(BodyDraw) -> bool| views.iter().any(|v| test(v.body_draw));
            self.extras.clear();
            self.clipped.clear();
            let trees = self.trees.clone();
            for (body, tree) in spec.bodies.iter().zip(&trees) {
                let shape = body.shape.as_ref().filter(|_| tree.is_some());
                let surface = match shape {
                    Some(shape) if wants(BodyDraw::draws_surface) => {
                        self.surface(&body.label, shape, &mut notes)
                    }
                    _ => None,
                };
                let clipped = match (shape, tree) {
                    (Some(shape), Some(tree)) if wants(BodyDraw::wants_cuts) && tree.cuts.is_empty() => {
                        self.clipped_tree(spec, body, shape, &mut notes)
                    }
                    _ => None,
                };
                // The pieces of the tree a pieces mode draws (the clipped one, or the body's own when
                // it has pieces).
                let drawn = clipped.clone().or_else(|| tree.clone().filter(|t| !t.cuts.is_empty()));
                let pieces = match (shape, drawn) {
                    (Some(shape), Some(drawn)) if wants(BodyDraw::draws_pieces) => {
                        self.pieces(&body.label, shape, &drawn, &mut notes)
                    }
                    _ => None,
                };
                self.clipped.push(clipped);
                self.extras.push(Extras { surface, pieces, glow: None });
            }
            self.extras_key = spec_rev.map(|rev| (rev, draws_vec));
            self.pane_keys.clear();
        }
        // The cache's budget: the oldest trees go first, never one in use now (a body's, or one
        // clipped for a draw mode). The bodies' own are within the budget by construction; a
        // clipped one is made within what they leave, so this ends within it.
        if rebuild_trees || rebuild_extras {
            let mut bytes: usize = self.cache.iter().map(|(_, t)| t.bytes()).sum();
            while bytes > self.budget {
                let used = |t: &Arc<VoxTree>| {
                    self.trees.iter().chain(&self.clipped).flatten().any(|u| Arc::ptr_eq(t, u))
                };
                let Some(at) = self.cache.iter().position(|(_, t)| !used(t)) else {
                    break;
                };
                bytes -= self.cache.remove(at).1.bytes();
            }
            // Prune ray occupancies of bodies removed, changed to point masses, or replaced by a load
            // or shape edit, so stale occupancies never linger after the scene moves on.
            self.occupancies
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .retain(|(w, _)| self.trees.iter().flatten().any(|t| Weak::ptr_eq(w, &Arc::downgrade(t))));
        }
        let any = self.trees.iter().any(Option::is_some);
        let any_moving = spec.bodies.iter().any(|b| {
            !matches!(b.motion, cav_sim::Motion::Static { .. })
                || b.appears.is_some()
                || b.vanishes.is_some()
                || b.orientation.is_some()
        });
        if self.pane_keys.len() < self.frames.len() {
            self.pane_keys.resize_with(self.frames.len(), || None);
        }
        let t_key = any_moving.then_some(time);
        for (pane, slot) in self.frames.iter_mut().enumerate() {
            let cached_key = views.get(pane).and_then(|view| {
                spec_rev.map(|rev| {
                    let angles = if view.section.is_some() {
                        [view.yaw.to_bits(), view.pitch.to_bits()]
                    } else {
                        [0, 0]
                    };
                    PaneRefreshKey {
                        rev,
                        time: t_key,
                        any,
                        colour: view.colour,
                        overlay: view.overlay,
                        section: view.section.map(|s| (s.axis, s.offset.to_bits())),
                        angles,
                        body_draw: view.body_draw,
                        hidden: view.hidden.clone(),
                    }
                })
            });
            if cached_key.is_some() && self.pane_keys[pane] == cached_key {
                continue;
            }
            *slot = match views.get(pane) {
                Some(view) if any => {
                    let cutting = view.section.map(|section| cav_sim::voxel_view::Cutting {
                        section,
                        eye: cav_sim::voxel_view::eye_direction(view.yaw, view.pitch),
                    });
                    // A body the view hides has no cubes in it either. In a mode that wants exact
                    // pieces, a body's clipped tree stands in for its sampled one.
                    let trees: Vec<_> = self
                        .trees
                        .iter()
                        .zip(&self.clipped)
                        .zip(&spec.bodies)
                        .map(|((t, c), b)| {
                            let t = if view.body_draw.wants_cuts() {
                                c.clone().or_else(|| t.clone())
                            } else {
                                t.clone()
                            };
                            t.filter(|_| !view.hidden.contains(&b.label))
                        })
                        .collect();
                    let look =
                        Look { colouring: view.colour, overlay: view.overlay, cutting, draw: view.body_draw };
                    let mut frame = voxel_frame_drawn(spec, &trees, &self.extras, look, time);
                    if view.body_draw.wants_cuts() {
                        for (n, tree) in trees.iter().enumerate() {
                            if tree.as_ref().is_some_and(|t| t.cuts.is_empty() && !t.leaves.is_empty())
                                && !spec.bodies[n].shape.as_ref().is_some_and(|s| s.representation.is_cut())
                            {
                                frame.notes.push(format!(
                                    "`{}` is shaded by its sampled fill: it has no exact pieces to draw",
                                    spec.bodies[n].label
                                ));
                            }
                        }
                    }
                    Some(frame)
                }
                _ => None,
            };
            self.pane_keys[pane] = cached_key;
        }
        notes
    }

    /// Body `label`'s surface for drawing, made or taken from the kept ones; None, and said once,
    /// when it cannot be made.
    fn surface(&mut self, label: &str, shape: &ShapeSpec, notes: &mut Vec<String>) -> Option<Arc<Surface>> {
        let key = serde_json::to_string(&shape.kind).unwrap_or_default();
        if let Some((_, kept)) = self.kept_surfaces.iter().find(|(k, _)| *k == key) {
            return kept.clone();
        }
        let made = match cav_sim::body_draw::surface(&shape.kind) {
            Ok(surface) => Some(Arc::new(surface)),
            Err(why) => {
                notes.push(format!("`{label}` is drawn without its surface: {why}"));
                None
            }
        };
        // A few kept: the surfaces of the scene's bodies, not of every shape ever drawn.
        if self.kept_surfaces.len() >= KEPT_SURFACES {
            self.kept_surfaces.remove(0);
        }
        self.kept_surfaces.push((key, made.clone()));
        made
    }

    /// The pieces of `tree`'s cut cells (body `label`'s, of `shape`), for drawing, made or taken
    /// from the kept ones, at most [`cav_sim::body_draw::MAX_DRAWN_TRIANGLES`] triangles; None,
    /// and said once, when they cannot be made (a curved solid's, or too many).
    fn pieces(
        &mut self,
        label: &str,
        shape: &ShapeSpec,
        tree: &Arc<VoxTree>,
        notes: &mut Vec<String>,
    ) -> Option<Pieces> {
        if let Some((_, kept)) = self.kept_pieces.iter().find(|(t, _)| Arc::ptr_eq(t, tree)) {
            return kept.clone();
        }
        let all: Vec<usize> = (0..tree.cuts.len()).collect();
        let made = shape.kind.solid().and_then(|solid| {
            cav_core::voxel::cut::piece_surfaces(
                solid.as_ref(),
                tree,
                &all,
                cav_sim::body_draw::MAX_DRAWN_TRIANGLES,
            )
            .map_err(|e| e.0)
        });
        let made = match made {
            Ok(pieces) => Some(Arc::new(pieces)),
            Err(why) => {
                notes.push(format!("`{label}` is drawn by its fill, not its pieces: {why}"));
                None
            }
        };
        if self.kept_pieces.len() >= KEPT_SURFACES {
            self.kept_pieces.remove(0);
        }
        self.kept_pieces.push((Arc::clone(tree), made.clone()));
        made
    }

    /// Body `body`'s tree clipped exactly ([`cav_sim::Representation::Fill`]), for a mode that
    /// shades by the exact fill when its own tree has no pieces; made within the trees' budget and
    /// kept with them. None when the shape cannot be clipped (it has parts, or no clipper): the
    /// frame then shows its sampled fill and says so.
    fn clipped_tree(
        &mut self,
        spec: &SceneSpec,
        body: &cav_sim::BodySpec,
        shape: &ShapeSpec,
        notes: &mut Vec<String>,
    ) -> Option<Arc<VoxTree>> {
        if !shape.parts.is_empty() {
            return None;
        }
        let clipped = ShapeSpec { representation: cav_sim::Representation::Fill, ..shape.clone() };
        let key = format!(
            "{}|{}|clipped",
            serde_json::to_string(&clipped).unwrap_or_default(),
            body.mass.to_bits()
        );
        if let Some(at) = self.cache.iter().position(|(k, _)| *k == key) {
            let kept = self.cache.remove(at);
            let tree = Arc::clone(&kept.1);
            self.cache.push(kept);
            return Some(tree);
        }
        if self.said.contains(&key) {
            return None;
        }
        let in_use: usize = self.trees.iter().flatten().map(|t| t.bytes()).sum();
        match clipped.tree_within(body.mass, &spec.materials, self.budget.saturating_sub(in_use)) {
            Ok(tree) => {
                let tree = Arc::new(tree);
                self.cache.push((key, Arc::clone(&tree)));
                Some(tree)
            }
            Err(why) => {
                notes.push(format!(
                    "`{}` is shaded by its sampled fill: clipping it exactly: {why}",
                    body.label
                ));
                self.said.push(key);
                None
            }
        }
    }

    /// Why a kept tree of `bytes` bytes is not used: it does not fit beside `in_use`.
    fn over(&self, bytes: usize, in_use: usize) -> String {
        format!(
            "its tree weighs {bytes} bytes, and the scene's trees may weigh {} together, {in_use} of them in use",
            self.budget
        )
    }

    /// Pane `pane`'s frame of the voxel bodies, if the scene has any.
    #[must_use]
    pub fn frame(&self, pane: usize) -> Option<&VoxelFrame> {
        self.frames.get(pane).and_then(Option::as_ref)
    }

    /// Each body's tree as last made, in the scene's order.
    #[must_use]
    pub fn trees(&self) -> &[Option<Arc<VoxTree>>] {
        &self.trees
    }

    /// Body `n`'s ray occupancy (built on demand from its tree and kept within
    /// [`OCCUPANCY_CACHE_BYTES`], oldest dropped first); `None` when body `n` has no voxel tree.
    #[must_use]
    pub fn occupancy(&self, n: usize) -> Option<Arc<Occupancy>> {
        let tree = self.trees.get(n)?.as_ref()?;
        let weak = Arc::downgrade(tree);
        let mut kept = self.occupancies.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        kept.retain(|(w, _)| w.strong_count() > 0);
        if let Some(at) = kept.iter().position(|(w, _)| Weak::ptr_eq(w, &weak)) {
            let entry = kept.remove(at);
            let out = Arc::clone(&entry.1);
            kept.push(entry);
            return Some(out);
        }
        drop(kept);
        let made = Arc::new(Occupancy::of_tree(tree));
        let cost = made.bytes();
        if cost <= self.occupancy_budget {
            let mut kept = self.occupancies.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            kept.retain(|(w, _)| w.strong_count() > 0 && !Weak::ptr_eq(w, &weak));
            let mut bytes: usize = kept.iter().map(|(_, o)| o.bytes()).sum();
            while bytes + cost > self.occupancy_budget && !kept.is_empty() {
                bytes -= kept.remove(0).1.bytes();
            }
            kept.push((weak, Arc::clone(&made)));
        }
        Some(made)
    }

    /// How many body ray occupancies are kept.
    #[must_use]
    pub fn kept_occupancies(&self) -> usize {
        self.occupancies.lock().unwrap_or_else(std::sync::PoisonError::into_inner).len()
    }

    /// The bytes of body ray occupancies kept.
    #[must_use]
    pub fn cached_occupancy_bytes(&self) -> usize {
        self.occupancies
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .iter()
            .map(|(_, o)| o.bytes())
            .sum()
    }

    /// The bytes of trees kept.
    #[must_use]
    pub fn cached_bytes(&self) -> usize {
        self.cache.iter().map(|(_, t)| t.bytes()).sum()
    }

    /// Resident heap bytes split into `(trees_and_frames_bytes, occupancy_bytes)`.
    #[must_use]
    pub fn resident_split_bytes(&self) -> (usize, usize) {
        let mut seen_ptrs: Vec<*const VoxTree> = Vec::with_capacity(self.cache.len() + self.clipped.len());
        let mut tree_heap = self.cache.capacity() * size_of::<(String, Arc<VoxTree>)>()
            + self.trees.capacity() * size_of::<Option<Arc<VoxTree>>>()
            + self.clipped.capacity() * size_of::<Option<Arc<VoxTree>>>()
            + self.said.capacity() * size_of::<String>()
            + self.said.iter().map(String::capacity).sum::<usize>()
            + self.refused.capacity() * size_of::<(String, usize)>()
            + self.refused.iter().map(|(s, _)| s.capacity()).sum::<usize>();
        for (key, tree) in &self.cache {
            tree_heap += key.capacity();
            let p = Arc::as_ptr(tree);
            if !seen_ptrs.contains(&p) {
                seen_ptrs.push(p);
                tree_heap += 16 + size_of::<VoxTree>() + tree.resident_bytes();
            }
        }
        for tree in self.trees.iter().flatten().chain(self.clipped.iter().flatten()) {
            let p = Arc::as_ptr(tree);
            if !seen_ptrs.contains(&p) {
                seen_ptrs.push(p);
                tree_heap += 16 + size_of::<VoxTree>() + tree.resident_bytes();
            }
        }
        for vf in self.frames.iter().flatten() {
            tree_heap += vf.bodies.capacity() * size_of::<cav_sim::voxel_view::BodyCubes>()
                + vf.boxes.capacity() * size_of::<cav_sim::voxel_view::OverlayBox>()
                + vf.bodies
                    .iter()
                    .map(|b| {
                        b.cubes.capacity() * size_of::<cav_sim::voxel_view::Cube>()
                            + b.cells.capacity() * size_of::<cav_sim::voxel_view::Cell>()
                    })
                    .sum::<usize>()
                + vf.notes.capacity() * size_of::<String>()
                + vf.notes.iter().map(String::capacity).sum::<usize>();
        }

        let occ_guard = self.occupancies.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let occ_heap = occ_guard.capacity() * size_of::<(Weak<VoxTree>, Arc<Occupancy>)>()
            + occ_guard.iter().map(|(_, o)| 16 + size_of::<Occupancy>() + o.resident_bytes()).sum::<usize>();
        (tree_heap, occ_heap)
    }

    /// Reports resident voxel-tree and occupancy bytes and their budgets (`PR-M4`) into `ledger`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        let (trees_bytes, occ_bytes) = self.resident_split_bytes();
        ledger.record("voxels.trees", trees_bytes as u64, Some(self.budget as u64));
        ledger.record("voxels.occupancy", occ_bytes as u64, Some(self.occupancy_budget as u64));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_sim::{BodySpec, Motion, ShapeKind, ShapeSpec, dev};

    /// The void with one voxel sphere of `radius` metres.
    fn ball(radius: f64) -> SceneSpec {
        let mut scene = dev::void();
        let shape = ShapeSpec::new(ShapeKind::Sphere { radius }, 0.05, 2);
        scene.bodies.push(BodySpec::shaped(
            "ball",
            10.0,
            shape,
            Motion::Static { position: [2.0, 0.0, 2.0] },
        ));
        scene
    }

    #[test]
    fn a_draw_mode_gets_what_it_draws() {
        // `draw fill` shades a body read Sampled by a tree clipped for the picture (its read's own
        // tree unchanged), and `draw mesh` gives each body its surface; `draw voxels` neither.
        let scene = ball(0.3);
        let mut view = ViewSpec::home(&scene);
        let mut voxels = Voxels::default();
        voxels.refresh(&scene, 0.0, std::slice::from_ref(&view));
        let own = voxels.frame(0).unwrap();
        assert!(own.bodies[0].surface.is_none());
        let sampled = own.bodies[0].cubes.clone();
        assert!(voxels.trees()[0].as_ref().unwrap().cuts.is_empty(), "the body is read Sampled");
        view.body_draw = BodyDraw::Fill;
        let notes = voxels.refresh(&scene, 0.0, std::slice::from_ref(&view));
        assert!(notes.is_empty(), "{notes:?}");
        let fill = voxels.frame(0).unwrap();
        assert!(fill.notes.is_empty(), "{:?}", fill.notes);
        assert!(voxels.trees()[0].as_ref().unwrap().cuts.is_empty(), "its own tree is the read's");
        // The clipped tree's cells are not the sampled one's fills.
        assert!(fill.bodies[0].cubes.iter().any(|c| c.value < 1.0));
        assert_ne!(fill.bodies[0].cubes, sampled);
        assert_eq!(voxels.kept(), 2, "the read's tree and the picture's");
        view.body_draw = BodyDraw::Mesh;
        voxels.refresh(&scene, 0.0, std::slice::from_ref(&view));
        let surface = voxels.frame(0).unwrap().bodies[0].surface.clone().expect("a surface");
        assert!(surface.tessellated);
        assert!(voxels.frame(0).unwrap().notes.iter().any(|n| n.contains("tessellated")));
        // A ball's pieces are not polyhedra: `draw pieces` shades it by its fill, and says why once.
        view.body_draw = BodyDraw::Pieces;
        let said = voxels.refresh(&scene, 0.0, std::slice::from_ref(&view));
        assert!(said.iter().any(|n| n.contains("not polyhedra")), "{said:?}");
        assert!(voxels.frame(0).unwrap().bodies[0].pieces.is_none());
        assert!(voxels.refresh(&scene, 0.0, std::slice::from_ref(&view)).is_empty(), "said once");
    }

    #[test]
    fn the_tree_cache_stays_within_its_budget() {
        let views = [ViewSpec::home(&dev::void())];
        let (small, large) = (ball(0.3), ball(0.6));
        // The budget: what the larger tree weighs, and a little: one tree no longer in use fits
        // beside it only if it is the smaller.
        let mut probe = Voxels::default();
        probe.refresh(&large, 0.0, &views);
        let large_bytes = probe.cached_bytes();
        probe.refresh(&small, 0.0, &views);
        let small_bytes = probe.cached_bytes() - large_bytes;
        assert!(small_bytes > 0 && large_bytes > small_bytes);
        let budget = large_bytes + small_bytes / 2;
        let mut voxels = Voxels::with_budget(budget);
        voxels.refresh(&small, 0.0, &views);
        voxels.refresh(&large, 0.0, &views);
        // The small tree, no longer in use, was dropped to bring the cache within its budget;
        // the large one, in use, was kept.
        assert_eq!(voxels.kept(), 1);
        assert_eq!(voxels.cached_bytes(), large_bytes);
        assert!(voxels.cached_bytes() <= budget);
        assert!(voxels.trees()[0].is_some());
        // A tree that does not fit the scene's budget is not made, and is named with the numbers.
        let mut tight = Voxels::with_budget(large_bytes - 1);
        let notes = tight.refresh(&large, 0.0, &views);
        assert_eq!((tight.kept(), tight.cached_bytes()), (0, 0));
        assert!(tight.trees()[0].is_none());
        assert!(notes.len() == 1 && notes[0].contains(&format!("{}", large_bytes - 1)), "{notes:?}");
        // … and is said once, not at every refresh.
        assert!(tight.refresh(&large, 0.0, &views).is_empty());
        // Two bodies whose trees each fit but not together: the second in the scene's order is
        // refused, and the scene's trees stay within the budget.
        let mut both = large.clone();
        both.bodies.push(small.bodies[0].clone());
        let mut pair = Voxels::with_budget(large_bytes + small_bytes - 1);
        let notes = pair.refresh(&both, 0.0, &views);
        assert!(pair.trees()[0].is_some() && pair.trees()[1].is_none(), "{notes:?}");
        assert!(pair.cached_bytes() < large_bytes + small_bytes);
        assert!(notes[0].contains("in use"), "{notes:?}");
        // Control: the engine's budget keeps both.
        let mut roomy = Voxels::default();
        roomy.refresh(&small, 0.0, &views);
        roomy.refresh(&large, 0.0, &views);
        assert_eq!(roomy.kept(), 2);
        assert_eq!(roomy.cached_bytes(), large_bytes + small_bytes);
    }

    #[test]
    fn the_occupancy_cache_prunes_stale_trees_and_stays_within_its_budget() {
        // I3 (TASK-S25-32): (1) Body occupancies are keyed by `Weak<VoxTree>`, pruned when bodies
        // leave the scene (removed, made a point mass, or replaced by loading `void`), and never
        // keep an evicted `VoxTree` alive past `TREE_CACHE_BYTES`. Control: a strong `Arc` held
        // outside `Voxels` keeps the `VoxTree` alive. (2) Kept occupancies stay within
        // `occupancy_budget`, oldest dropped first.
        let views = [ViewSpec::home(&dev::void())];
        let (small, large) = (ball(0.25), ball(0.6));
        let mut probe = Voxels::default();
        probe.refresh(&small, 0.0, &views);
        let small_tree_bytes = probe.cached_bytes();
        let small_occ_bytes = probe.occupancy(0).unwrap().bytes();
        probe.refresh(&large, 0.0, &views);
        let large_tree_bytes = probe.cached_bytes() - small_tree_bytes;
        let large_occ_bytes = probe.occupancy(0).unwrap().bytes();
        assert_eq!(probe.kept_occupancies(), 1, "replacing the scene pruned the old body's occupancy");

        // `Weak<VoxTree>` never defeats `TREE_CACHE_BYTES` eviction.
        let mut bounded = Voxels::with_budget(large_tree_bytes + small_tree_bytes / 2);
        bounded.refresh(&small, 0.0, &views);
        let weak_small = Arc::downgrade(bounded.trees()[0].as_ref().unwrap());
        let strong_control = Arc::clone(bounded.trees()[0].as_ref().unwrap());
        let _ = bounded.occupancy(0).unwrap();
        bounded.refresh(&large, 0.0, &views);
        assert_eq!(bounded.kept_occupancies(), 0, "pruned when `small` left the scene");
        assert!(weak_small.upgrade().is_some(), "control: a strong Arc keeps the evicted VoxTree alive");
        drop(strong_control);
        assert!(weak_small.upgrade().is_none(), "without a strong Arc, the evicted VoxTree is freed");

        // Loading `void` (0 bodies) drops all cached occupancies immediately.
        let _ = bounded.occupancy(0).unwrap();
        assert_eq!(bounded.kept_occupancies(), 1);
        bounded.refresh(&dev::void(), 0.0, &views);
        assert_eq!((bounded.kept_occupancies(), bounded.cached_occupancy_bytes()), (0, 0));

        // Occupancy byte cap: two bodies in one scene, budget fits the larger plus half the smaller.
        let mut both = small.clone();
        both.bodies.push(large.bodies[0].clone());
        both.bodies[1].label = "big".into();
        let occ_cap = large_occ_bytes.max(small_occ_bytes) + small_occ_bytes.min(large_occ_bytes) / 2;
        assert!(occ_cap < small_occ_bytes + large_occ_bytes);
        let mut capped = Voxels::with_budgets(TREE_CACHE_BYTES, occ_cap);
        capped.refresh(&both, 0.0, &views);
        let first = capped.occupancy(0).unwrap();
        let again = capped.occupancy(0).unwrap();
        assert!(Arc::ptr_eq(&first, &again), "reused while within the cap");
        let _ = capped.occupancy(1).unwrap();
        assert_eq!(capped.kept_occupancies(), 1, "the older occupancy was evicted to stay within cap");
        assert!(capped.cached_occupancy_bytes() <= occ_cap);
    }
}
