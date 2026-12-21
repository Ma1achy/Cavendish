//! Incremental relight edit tracking, cut-off dirty-box calculation (`E_min = 2⁻¹⁰ · π`),
//! six-neighbour cover/uncover updates, and `T10` paired failing controls
//! (`docs/research/emissive-light.md` §4.1, §5, §8 `T10`, `TASK-S21-13`).

use std::collections::{BTreeMap, BTreeSet};

use cav_core::voxel::emitter::EmitterSummary;
use cav_core::voxel::light::cut_off_radius;
use cav_core::voxel::ray::Occupancy;
use cav_core::voxel::world::ChunkKey;

use super::super::emitters::{EmitterField, EmitterTree, chunk_of, touched};
use super::super::octree::NodeKey;
use super::{
    ChunkLeaves, Counts, Leaf, LightParams, LightScene, SIDE, UNIT, build_chunk_leaves, morton,
    recompute_ancestor_node,
};

/// Default maximum shadow-block shift (`outer_shift = 2`, `4`-voxel shadow blocks at level 2).
pub const DEFAULT_MAX_BLOCK_SHIFT: u8 = 2;

/// Default conservative voxel padding when clipping shadow-affected sub-boxes behind an occluder
/// (`(1 << 3) + 2 = 10` voxels, covering `outer_shift <= 3`; helpers also enforce `pad >= (1 << max_block_shift) + 2`).
pub const DEFAULT_SHADOW_PAD_VOXELS: i64 = 10;

/// Kind of voxel edit for incremental relighting (`T10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelightEditKind {
    /// An emitter cell was added, removed, or recoloured.
    Emitter,
    /// A solid occluder cell was placed or removed (may also cover/uncover adjacent emitters).
    Occluder,
}

/// A single finest-cell edit applied to an incremental light scene (`T10`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelightEdit {
    /// Finest-cell coordinates on the world grid.
    pub cell: [i64; 3],
    /// Whether the edit directly touched an emitter or an occluder.
    pub kind: RelightEditKind,
}

impl RelightEdit {
    /// Creates an emitter edit at finest cell `cell`.
    #[must_use]
    pub const fn emitter(cell: [i64; 3]) -> Self {
        Self { cell, kind: RelightEditKind::Emitter }
    }

    /// Creates an occluder edit at finest cell `cell`.
    #[must_use]
    pub const fn occluder(cell: [i64; 3]) -> Self {
        Self { cell, kind: RelightEditKind::Occluder }
    }
}

/// Control arms for incremental relighting (`T10`, `docs/research/emissive-light.md` §8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RelightControl {
    /// Normal incremental relight: updates changed cells and their `6` face-adjacent neighbours,
    /// dirtying minimal boxes bounded by `cut_off_radius(E_MIN)`.
    #[default]
    None,
    /// Failing control (`T10`): skips dirty-box invalidation so stale irradiance and stale shadows
    /// remain after edits.
    SkipDirtyControl,
    /// Failing control (`T10`): ignores a changed cell's `6` face-adjacent neighbours during
    /// incremental updates so covering/uncovering a lamp face leaves stale flux and irradiance.
    IgnoreSixNeighboursControl,
}

/// Finest-voxel and world-metre bounding boxes dirtied by an incremental relight step (`T10`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirtyRegion {
    /// Half-open finest-voxel lower bound `[lo, hi)` relative to the world grid origin.
    pub voxel_lo: [i64; 3],
    /// Exclusive finest-voxel upper bound relative to the world grid origin.
    pub voxel_hi: [i64; 3],
    /// World-metre lower bound.
    pub world_lo: [f64; 3],
    /// World-metre upper bound.
    pub world_hi: [f64; 3],
}

impl DirtyRegion {
    /// Constructs a dirty region from half-open finest-voxel bounds `[lo, hi)`.
    #[must_use]
    pub fn from_voxels(voxel_lo: [i64; 3], voxel_hi: [i64; 3], pitch: f64, origin: [f64; 3]) -> Self {
        Self {
            voxel_lo,
            voxel_hi,
            world_lo: [0, 1, 2].map(|a| origin[a] + voxel_lo[a] as f64 * pitch),
            world_hi: [0, 1, 2].map(|a| origin[a] + voxel_hi[a] as f64 * pitch),
        }
    }
}

/// Summary of an incremental relight update (`T10`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RelightReport {
    /// Chunks whose leaf summaries were rebuilt.
    pub dirty_chunks: Vec<ChunkKey>,
    /// Dirty bounding boxes bounded by affected emitters' `cut_off_radius(E_MIN)`.
    /// Empty under [`RelightControl::SkipDirtyControl`] or when no emitters are in range.
    pub dirty_regions: Vec<DirtyRegion>,
    /// Distinct emitters whose flux, exposed faces, or shadow reach intersected the edits.
    pub affected_emitters: usize,
}

impl RelightReport {
    /// Returns the dirty regions as half-open finest-voxel `([lo, hi))` pairs.
    #[must_use]
    pub fn voxel_boxes(&self) -> Vec<([i64; 3], [i64; 3])> {
        self.dirty_regions.iter().map(|r| (r.voxel_lo, r.voxel_hi)).collect()
    }
}

/// Maximum normal-incidence intensity `L * A` (`flux_over_pi`) of any leaf in `leaves` at `cell`.
fn cell_max_flux_over_pi(leaves: &ChunkLeaves, cell: [i64; 3], pitch: f64) -> f64 {
    let a2 = pitch * pitch;
    let mut max_w = 0.0f64;
    for ch in leaves {
        for (lobe, list) in ch.iter().enumerate() {
            for leaf in list {
                if leaf.cell == cell {
                    let rad = leaf.flux as f64 * UNIT;
                    let w = if lobe == 6 { 0.25 * rad * a2 } else { rad * a2 };
                    max_w = max_w.max(w);
                }
            }
        }
    }
    max_w
}

/// Collects each distinct emitting cell in `leaves` with its maximum `L * A` (`flux_over_pi`).
fn collect_chunk_emitter_intensities(leaves: &ChunkLeaves, pitch: f64, out: &mut BTreeMap<[i64; 3], f64>) {
    let a2 = pitch * pitch;
    for ch in leaves {
        for (lobe, list) in ch.iter().enumerate() {
            let scale = if lobe == 6 { 0.25 * UNIT * a2 } else { UNIT * a2 };
            for leaf in list {
                let w = leaf.flux as f64 * scale;
                let entry = out.entry(leaf.cell).or_insert(0.0);
                if w > *entry {
                    *entry = w;
                }
            }
        }
    }
}

/// Aligns half-open voxel box `[lo, hi)` to the enclosing `b`-voxel shadow block (`b = 1 << max_block_shift`)
/// and returns `(b, (b_lo, b_hi))`.
fn align_occ_box(lo: [i64; 3], hi: [i64; 3], max_block_shift: u8) -> (i64, ([i64; 3], [i64; 3])) {
    let b = 1i64 << max_block_shift.min(30);
    let b_lo = lo.map(|v| v.div_euclid(b).saturating_mul(b));
    let b_hi = hi.map(|v| (v.saturating_sub(1).div_euclid(b) + 1).saturating_mul(b));
    (b, (b_lo, b_hi))
}

/// Computes the cut-off dirty region `[cell - r_cut, cell + 1 + r_cut]` in finest voxels for a
/// single emitter cell with peak `flux_over_pi = L * A`. Returns `None` when `flux_over_pi <= 0`.
#[must_use]
pub fn emitter_cut_off_region(
    cell: [i64; 3],
    max_flux_over_pi: f64,
    pitch: f64,
    origin: [f64; 3],
) -> Option<DirtyRegion> {
    let r_cut = cut_off_radius(max_flux_over_pi);
    if r_cut <= 0.0 || !pitch.is_finite() || pitch <= 0.0 {
        return None;
    }
    let r_vox = r_cut / pitch;
    // Surface emitter faces sit on both cell boundaries [c, c + 1], so include +/- r_vox from
    // each face rather than clipping 0.5 voxels from the cell centre.
    let voxel_lo = cell.map(|c| ((c as f64) - r_vox).floor() as i64);
    let mut voxel_hi = cell.map(|c| (((c as f64) + 1.0) + r_vox).ceil() as i64);
    for a in 0..3 {
        voxel_hi[a] = voxel_hi[a].max(voxel_lo[a].saturating_add(1));
    }
    Some(DirtyRegion::from_voxels(voxel_lo, voxel_hi, pitch, origin))
}

/// Computes the dirty region for an occluder box `[occ_lo, occ_hi)` relative to an emitter cell:
/// returns `None` if its enclosing `2^max_block_shift`-voxel shadow block lies strictly outside
/// the emitter's `cut_off_radius(E_MIN)`, otherwise returns the emitter's cut-off region clipped to
/// the shadow-affected half-spaces behind that shadow block (`pad >= b + 2`).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn shadow_dirty_region(
    emitter_cell: [i64; 3],
    max_flux_over_pi: f64,
    pitch: f64,
    origin: [f64; 3],
    occ_lo: [i64; 3],
    occ_hi: [i64; 3],
    shadow_pad_voxels: i64,
    max_block_shift: u8,
) -> Option<DirtyRegion> {
    let r_cut = cut_off_radius(max_flux_over_pi);
    if r_cut <= 0.0 || !pitch.is_finite() || pitch <= 0.0 || (0..3).any(|a| occ_hi[a] <= occ_lo[a]) {
        return None;
    }
    let (b, (b_lo, b_hi)) = align_occ_box(occ_lo, occ_hi, max_block_shift);
    let pad = shadow_pad_voxels.max(b.saturating_add(2));
    let mut d2_vox = 0.0f64;
    for a in 0..3 {
        let e = emitter_cell[a] as f64 + 0.5;
        let clamped = e.clamp(b_lo[a] as f64, b_hi[a] as f64);
        let diff = e - clamped;
        d2_vox += diff * diff;
    }
    if d2_vox.sqrt() * pitch > r_cut + pitch {
        return None;
    }
    let base = emitter_cut_off_region(emitter_cell, max_flux_over_pi, pitch, origin)?;
    let mut lo = base.voxel_lo;
    let mut hi = base.voxel_hi;
    for a in 0..3 {
        if emitter_cell[a].saturating_add(1) < b_lo[a].saturating_sub(pad) {
            lo[a] = lo[a].max(b_lo[a].saturating_sub(pad));
        } else if emitter_cell[a] > b_hi[a].saturating_add(pad) {
            hi[a] = hi[a].min(b_hi[a].saturating_add(pad));
        }
    }
    if (0..3).any(|a| hi[a] <= lo[a]) {
        return None;
    }
    Some(DirtyRegion::from_voxels(lo, hi, pitch, origin))
}

/// Computes the `r_cut`-bounded and shadow-block-aligned dirty voxel box `[vlo, vhi)` of an
/// emitter bounding box `[elo, ehi)` against an edited occupancy box `[occ_lo, occ_hi)`.
#[allow(clippy::too_many_arguments)]
fn box_shadow_dirty_voxel_box(
    elo: [i64; 3],
    ehi: [i64; 3],
    max_w: f64,
    pitch: f64,
    occ_lo: [i64; 3],
    occ_hi: [i64; 3],
    shadow_pad_voxels: i64,
    max_block_shift: u8,
) -> Option<([i64; 3], [i64; 3])> {
    if (0..3).any(|a| ehi[a] <= elo[a] || occ_hi[a] <= occ_lo[a]) || !pitch.is_finite() || pitch <= 0.0 {
        return None;
    }
    let r_cut = cut_off_radius(max_w);
    if r_cut <= 0.0 {
        return None;
    }
    let (b, (b_lo, b_hi)) = align_occ_box(occ_lo, occ_hi, max_block_shift);
    let pad = shadow_pad_voxels.max(b.saturating_add(2));
    let mut d2_vox = 0.0f64;
    for a in 0..3 {
        let d = if b_hi[a] <= elo[a] {
            (elo[a] - b_hi[a]) as f64
        } else if b_lo[a] >= ehi[a] {
            (b_lo[a] - ehi[a]) as f64
        } else {
            0.0
        };
        d2_vox += d * d;
    }
    if d2_vox.sqrt() * pitch > r_cut + pitch {
        return None;
    }
    let r_vox = (r_cut / pitch).ceil() as i64 + 1;
    let mut vlo = elo.map(|v| v.saturating_sub(r_vox));
    let mut vhi = ehi.map(|v| v.saturating_add(r_vox));
    for a in 0..3 {
        if ehi[a] < b_lo[a].saturating_sub(pad) {
            vlo[a] = vlo[a].max(b_lo[a].saturating_sub(pad));
        } else if elo[a] >= b_hi[a].saturating_add(pad) {
            vhi[a] = vhi[a].min(b_hi[a].saturating_add(pad));
        }
    }
    if (0..3).all(|a| vhi[a] > vlo[a]) { Some((vlo, vhi)) } else { None }
}

/// Computes the bounding finest-voxel box and peak single-channel intensity `L * A` of an
/// `EmitterSummary` at level-0 chunk `key`.
fn summary_chunk_bounds_and_intensity(
    key: ChunkKey,
    summary: &EmitterSummary,
    pitch: f64,
) -> Option<([i64; 3], [i64; 3], f64)> {
    let a2 = pitch * pitch;
    let mut max_w = 0.0f64;
    for (lobe, row) in summary.flux.iter().enumerate() {
        let scale = if lobe == 6 { 0.25 * UNIT * a2 } else { UNIT * a2 };
        for &f in row {
            max_w = max_w.max(f as f64 * scale);
        }
    }
    if max_w <= 0.0 {
        return None;
    }
    let base = key.to_array().map(|k| k * SIDE);
    let mut lo = [i64::MAX; 3];
    let mut hi = [i64::MIN; 3];
    let mut any = false;
    let corner_half = EmitterTree::corner(NodeKey::chunk(key));
    for b in summary.channel_bounds.iter().flatten() {
        any = true;
        for a in 0..3 {
            let vlo = (corner_half[a] + b.lo[a].saturating_sub(1)).div_euclid(2);
            let vhi = (corner_half[a] + b.hi[a].saturating_add(1)).div_euclid(2) + 1;
            lo[a] = lo[a].min(vlo);
            hi[a] = hi[a].max(vhi);
        }
    }
    if !any {
        lo = base;
        hi = base.map(|v| v + SIDE);
    }
    Some((lo, hi, max_w))
}

/// Computes conservative `r_cut` dirty finest-voxel boxes for occupancy changes `occ_boxes`
/// against `tree` without rebuilding the full clipmap (`TASK-S21-13`).
#[must_use]
pub fn dirty_boxes_from_tree_and_occ_boxes(
    tree: &EmitterTree,
    params: LightParams,
    occ_boxes: &[([i64; 3], [i64; 3])],
    shadow_pad_voxels: i64,
    max_block_shift: u8,
) -> Vec<([i64; 3], [i64; 3])> {
    if occ_boxes.is_empty() || tree.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (node, summary) in tree.level(0) {
        let Some((elo, ehi, max_w)) = summary_chunk_bounds_and_intensity(node.key, summary, params.pitch)
        else {
            continue;
        };
        for &(olo, ohi) in occ_boxes {
            if let Some(v_box) = box_shadow_dirty_voxel_box(
                elo,
                ehi,
                max_w,
                params.pitch,
                olo,
                ohi,
                shadow_pad_voxels,
                max_block_shift,
            ) {
                out.push(v_box);
            }
        }
    }
    coalesce_voxel_boxes(out, 32)
}

/// Coalesces overlapping/adjacent finest-voxel boxes and caps count at `max_boxes` to keep
/// [`Clipmap`](crate) pending lists compact.
#[must_use]
pub fn coalesce_voxel_boxes(
    mut boxes: Vec<([i64; 3], [i64; 3])>,
    max_boxes: usize,
) -> Vec<([i64; 3], [i64; 3])> {
    boxes.retain(|&(lo, hi)| (0..3).all(|a| hi[a] > lo[a]));
    boxes.sort_unstable();
    if boxes.len() <= 1 {
        return boxes;
    }
    let mut changed = true;
    while changed && boxes.len() > 1 {
        changed = false;
        let mut i = 0;
        while i < boxes.len() {
            let mut j = i + 1;
            while j < boxes.len() {
                let (a_lo, a_hi) = boxes[i];
                let (b_lo, b_hi) = boxes[j];
                let touches = (0..3).all(|a| a_lo[a] <= b_hi[a] && b_lo[a] <= a_hi[a]);
                if touches {
                    boxes[i] =
                        ([0, 1, 2].map(|a| a_lo[a].min(b_lo[a])), [0, 1, 2].map(|a| a_hi[a].max(b_hi[a])));
                    boxes.swap_remove(j);
                    changed = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
    }
    boxes.sort_unstable();
    if max_boxes > 0 && boxes.len() > max_boxes {
        let mut lo = boxes[0].0;
        let mut hi = boxes[0].1;
        for &(blo, bhi) in &boxes[1..] {
            for a in 0..3 {
                lo[a] = lo[a].min(blo[a]);
                hi[a] = hi[a].max(bhi[a]);
            }
        }
        return vec![(lo, hi)];
    }
    boxes
}

/// Updates only `only_cells` inside `leaves` of `key` from `field`, leaving all other cells in
/// `key` untouched (for [`RelightControl::IgnoreSixNeighboursControl`]).
fn update_chunk_leaves_cells_only(
    field: &dyn EmitterField,
    key: ChunkKey,
    prev: Option<&ChunkLeaves>,
    only_cells: &BTreeSet<[i64; 3]>,
) -> Result<(ChunkLeaves, Counts), String> {
    let mut leaves: ChunkLeaves = prev.cloned().unwrap_or_default();
    for ch in &mut leaves {
        for lobe_list in ch {
            lobe_list.retain(|leaf| !only_cells.contains(&leaf.cell));
        }
    }
    for emitting in field.emitters_in(key)? {
        if emitting.emission.is_dark() || !only_cells.contains(&emitting.cell) {
            continue;
        }
        let mut put = |lobe_idx: usize, flux: [u64; 3]| {
            for c in 0..3 {
                if flux[c] > 0 {
                    leaves[c][lobe_idx].push(Leaf { cell: emitting.cell, flux: flux[c] });
                }
            }
        };
        if emitting.emission.volume {
            put(6, emitting.emission.face_flux.map(|f| 6 * f));
            continue;
        }
        for (lobe_idx, lobe) in super::Lobe::FACES.into_iter().enumerate() {
            let n = lobe.normal();
            let front = [0, 1, 2].map(|a| emitting.cell[a] + n[a]);
            if !field.solid(front)? {
                put(lobe_idx, emitting.emission.face_flux);
            }
        }
    }
    let base = key.to_array().map(|k| k * SIDE);
    let mut n = [[0u32; 7]; 3];
    for c in 0..3 {
        for l in 0..7 {
            leaves[c][l].sort_unstable_by_key(|f| (morton([0, 1, 2].map(|a| f.cell[a] - base[a])), f.cell));
            n[c][l] = leaves[c][l].len() as u32;
        }
    }
    Ok((leaves, n))
}

/// Intermediate owned state produced by [`LightScene::prepare_relight`] before rebuilding or
/// updating [`EmitterTree`].
pub struct StagedRelight {
    params: LightParams,
    chunks: BTreeMap<ChunkKey, ChunkLeaves>,
    counts: BTreeMap<NodeKey, Counts>,
    unloaded: BTreeMap<NodeKey, [bool; 3]>,
    top: u8,
    changed_cells: Vec<[i64; 3]>,
    dirty_chunk_summaries: Vec<(ChunkKey, EmitterSummary)>,
}

impl StagedRelight {
    /// Updates `prev_tree` consistently with the staged relight step and `control`.
    ///
    /// # Errors
    /// Propagates [`super::super::emitters::EmitterTreeError`] or field errors.
    pub fn update_tree(
        &self,
        prev_tree: &EmitterTree,
        field: &dyn EmitterField,
        control: RelightControl,
        threads: usize,
    ) -> Result<EmitterTree, String> {
        if prev_tree.levels() == 0 {
            let mut keys: Vec<ChunkKey> = self.chunks.keys().copied().collect();
            keys.sort_unstable();
            keys.dedup();
            return EmitterTree::build(field, &keys, self.top, threads).map_err(|e| e.to_string());
        }
        match control {
            RelightControl::IgnoreSixNeighboursControl => prev_tree
                .replace_chunks(&self.dirty_chunk_summaries)
                .map(|(t, _)| t)
                .map_err(|e| e.to_string()),
            RelightControl::None | RelightControl::SkipDirtyControl => prev_tree
                .update(field, &self.changed_cells, threads)
                .map(|(t, _)| t)
                .map_err(|e| e.to_string()),
        }
    }

    /// Finalises a [`LightScene`] bound to `next_tree` and `next_occupancy`.
    ///
    /// # Errors
    /// Returns an error if `next_occupancy` uses a different grid than `self.params`.
    pub fn finish<'b>(
        mut self,
        next_tree: &'b EmitterTree,
        next_occupancy: Option<&'b Occupancy>,
    ) -> Result<LightScene<'b>, String> {
        if let Some(o) = next_occupancy {
            let g = o.grid();
            if g.pitch != self.params.pitch || g.origin.to_array() != self.params.origin {
                return Err("the occupancy is on another grid than the light's".to_owned());
            }
        }
        let next_top = u8::try_from(next_tree.levels().saturating_sub(1)).unwrap_or(self.top);
        self.top = self.top.max(next_top);
        let dirty_chunks: Vec<ChunkKey> = self.dirty_chunk_summaries.iter().map(|(k, _)| *k).collect();
        recompute_dirty_ancestors(next_tree, &dirty_chunks, self.top, &mut self.counts, &mut self.unloaded);
        Ok(LightScene {
            params: self.params,
            tree: next_tree,
            occupancy: next_occupancy,
            chunks: self.chunks,
            counts: self.counts,
            unloaded: self.unloaded,
            top: self.top,
        })
    }
}

fn recompute_dirty_ancestors(
    tree: &EmitterTree,
    dirty_chunks: &[ChunkKey],
    top: u8,
    counts: &mut BTreeMap<NodeKey, Counts>,
    unloaded: &mut BTreeMap<NodeKey, [bool; 3]>,
) {
    let mut keys: Vec<ChunkKey> = dirty_chunks.to_vec();
    keys.sort_unstable();
    keys.dedup();
    for level in 1..=top {
        let mut parents: Vec<ChunkKey> = keys.iter().map(|k| k.parent()).collect();
        parents.sort_unstable();
        parents.dedup();
        for &parent in &parents {
            let node = NodeKey { level, key: parent };
            recompute_ancestor_node(tree, node, counts, unloaded);
        }
        keys = parents;
    }
}

impl<'a> LightScene<'a> {
    /// Returns conservative `r_cut`-bounded dirty finest-voxel boxes for occupancy edits
    /// `occ_boxes` against every loaded emitter leaf and unloaded coarse node in this scene.
    #[must_use]
    pub fn dirty_boxes_for_occupancy_changes(
        &self,
        occ_boxes: &[([i64; 3], [i64; 3])],
        shadow_pad_voxels: i64,
        max_block_shift: u8,
    ) -> Vec<([i64; 3], [i64; 3])> {
        if occ_boxes.is_empty() {
            return Vec::new();
        }
        let mut regions = Vec::new();
        let mut shadow_cells = BTreeSet::new();
        let _ = self.collect_shadow_dirty_regions(
            occ_boxes,
            shadow_pad_voxels,
            max_block_shift,
            &mut regions,
            &mut shadow_cells,
        );
        let raw = regions.into_iter().map(|r| (r.voxel_lo, r.voxel_hi)).collect();
        coalesce_voxel_boxes(raw, 32)
    }

    fn collect_shadow_dirty_regions(
        &self,
        occ_boxes: &[([i64; 3], [i64; 3])],
        shadow_pad_voxels: i64,
        max_block_shift: u8,
        out: &mut Vec<DirtyRegion>,
        shadow_cells: &mut BTreeSet<[i64; 3]>,
    ) -> usize {
        let mut by_cell = BTreeMap::new();
        for leaves in self.chunks.values() {
            collect_chunk_emitter_intensities(leaves, self.params.pitch, &mut by_cell);
        }
        for (cell, max_w) in by_cell {
            for &(olo, ohi) in occ_boxes {
                if let Some(region) = shadow_dirty_region(
                    cell,
                    max_w,
                    self.params.pitch,
                    self.params.origin,
                    olo,
                    ohi,
                    shadow_pad_voxels,
                    max_block_shift,
                ) {
                    shadow_cells.insert(cell);
                    out.push(region);
                }
            }
        }
        // Check unloaded level-0 emitter chunks (represented by coarse summaries).
        let mut unloaded_hits = 0usize;
        for (node, summary) in self.tree.level(0) {
            if self.chunks.contains_key(&node.key) {
                continue;
            }
            let Some((elo, ehi, max_w)) =
                summary_chunk_bounds_and_intensity(node.key, summary, self.params.pitch)
            else {
                continue;
            };
            let mut hit_unloaded = false;
            for &(olo, ohi) in occ_boxes {
                if let Some((vlo, vhi)) = box_shadow_dirty_voxel_box(
                    elo,
                    ehi,
                    max_w,
                    self.params.pitch,
                    olo,
                    ohi,
                    shadow_pad_voxels,
                    max_block_shift,
                ) {
                    hit_unloaded = true;
                    out.push(DirtyRegion::from_voxels(vlo, vhi, self.params.pitch, self.params.origin));
                }
            }
            if hit_unloaded {
                unloaded_hits += 1;
            }
        }
        unloaded_hits
    }

    /// Stages an incremental relight step from `edits` against `field`, computing exact dirty
    /// regions bounded by `cut_off_radius(E_MIN)` and respecting `control`.
    ///
    /// Pair with [`StagedRelight::update_tree`] and [`StagedRelight::finish`] so both
    /// [`EmitterTree`] and [`LightScene`] update consistently (including under
    /// [`RelightControl::IgnoreSixNeighboursControl`]).
    ///
    /// # Errors
    /// Propagates [`EmitterField`] or integer-range errors.
    pub fn prepare_relight(
        self,
        field: &dyn EmitterField,
        edits: &[RelightEdit],
        control: RelightControl,
        shadow_pad_voxels: i64,
        max_block_shift: u8,
    ) -> Result<(StagedRelight, RelightReport), String> {
        let mut touched_cells: BTreeSet<[i64; 3]> = BTreeSet::new();
        let mut per_chunk_cells: BTreeMap<ChunkKey, BTreeSet<[i64; 3]>> = BTreeMap::new();
        let mut occ_boxes: Vec<([i64; 3], [i64; 3])> = Vec::with_capacity(edits.len());
        for edit in edits {
            occ_boxes.push((edit.cell, edit.cell.map(|c| c.saturating_add(1))));
            if control == RelightControl::IgnoreSixNeighboursControl {
                touched_cells.insert(edit.cell);
                per_chunk_cells.entry(chunk_of(edit.cell)).or_default().insert(edit.cell);
            } else {
                for cell in touched(edit.cell) {
                    touched_cells.insert(cell);
                    per_chunk_cells.entry(chunk_of(cell)).or_default().insert(cell);
                }
            }
        }

        // Record pre-edit emitter intensities at every touched cell, plus emitters whose r_cut
        // reaches any edited cell (before emitters are removed/covered).
        let mut affected_intensities: BTreeMap<[i64; 3], f64> = BTreeMap::new();
        let mut raw_regions: Vec<DirtyRegion> = Vec::new();
        let mut shadow_cells: BTreeSet<[i64; 3]> = BTreeSet::new();
        let mut unloaded_hits = 0usize;
        if control != RelightControl::SkipDirtyControl {
            for (&chunk, cells) in &per_chunk_cells {
                if let Some(leaves) = self.chunks.get(&chunk) {
                    for &cell in cells {
                        let w = cell_max_flux_over_pi(leaves, cell, self.params.pitch);
                        if w > 0.0 {
                            let entry = affected_intensities.entry(cell).or_insert(0.0);
                            *entry = entry.max(w);
                        }
                    }
                }
            }
            unloaded_hits = self.collect_shadow_dirty_regions(
                &occ_boxes,
                shadow_pad_voxels,
                max_block_shift,
                &mut raw_regions,
                &mut shadow_cells,
            );
        }

        let mut chunks = self.chunks;
        let mut counts = self.counts;
        let mut unloaded = self.unloaded;
        let dirty_chunks: Vec<ChunkKey> = per_chunk_cells.keys().copied().collect();
        let mut dirty_chunk_summaries = Vec::with_capacity(dirty_chunks.len());

        for (&key, cells) in &per_chunk_cells {
            let (leaves, n) = match control {
                RelightControl::IgnoreSixNeighboursControl => {
                    update_chunk_leaves_cells_only(field, key, chunks.get(&key), cells)?
                }
                RelightControl::None | RelightControl::SkipDirtyControl => build_chunk_leaves(field, key)?,
            };
            let is_empty = n.iter().all(|row| row.iter().all(|&count| count == 0));
            if is_empty {
                chunks.remove(&key);
                counts.remove(&NodeKey::chunk(key));
            } else {
                counts.insert(NodeKey::chunk(key), n);
                chunks.insert(key, leaves);
            }
            unloaded.remove(&NodeKey::chunk(key));

            if control == RelightControl::IgnoreSixNeighboursControl {
                let mut sum = EmitterSummary::empty();
                if let Some(updated_leaves) = chunks.get(&key) {
                    let corner = EmitterTree::corner(NodeKey::chunk(key));
                    for (c, ch_leaves) in updated_leaves.iter().enumerate() {
                        for (lobe_idx, run) in ch_leaves.iter().enumerate() {
                            let lobe = super::Lobe::ALL[lobe_idx];
                            for leaf in run {
                                let at = super::face_centre(leaf.cell, lobe);
                                let rel = [0, 1, 2].map(|a| at[a] - corner[a]);
                                let mut flux = [0u64; 3];
                                flux[c] = leaf.flux;
                                sum = sum
                                    .checked_add(
                                        &EmitterSummary::of_face(lobe, rel, flux)
                                            .map_err(|e| e.to_string())?,
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                        }
                    }
                }
                dirty_chunk_summaries.push((key, sum));
            } else {
                dirty_chunk_summaries.push((key, EmitterSummary::empty()));
            }
        }

        if control != RelightControl::SkipDirtyControl {
            for (&chunk, cells) in &per_chunk_cells {
                if let Some(leaves) = chunks.get(&chunk) {
                    for &cell in cells {
                        let w = cell_max_flux_over_pi(leaves, cell, self.params.pitch);
                        if w > 0.0 {
                            let entry = affected_intensities.entry(cell).or_insert(0.0);
                            *entry = entry.max(w);
                        }
                    }
                }
            }
            for (&cell, &max_w) in &affected_intensities {
                if let Some(r) = emitter_cut_off_region(cell, max_w, self.params.pitch, self.params.origin) {
                    raw_regions.push(r);
                }
            }
        }

        let affected_emitters = if control == RelightControl::SkipDirtyControl {
            0
        } else {
            let mut distinct: BTreeSet<[i64; 3]> = affected_intensities.keys().copied().collect();
            distinct.extend(shadow_cells);
            distinct.len() + unloaded_hits
        };
        let dirty_regions = if control == RelightControl::SkipDirtyControl {
            Vec::new()
        } else {
            let coalesced =
                coalesce_voxel_boxes(raw_regions.into_iter().map(|r| (r.voxel_lo, r.voxel_hi)).collect(), 32);
            coalesced
                .into_iter()
                .map(|(lo, hi)| DirtyRegion::from_voxels(lo, hi, self.params.pitch, self.params.origin))
                .collect()
        };

        let changed_cells: Vec<[i64; 3]> = edits.iter().map(|e| e.cell).collect();
        let staged = StagedRelight {
            params: self.params,
            chunks,
            counts,
            unloaded,
            top: self.top,
            changed_cells,
            dirty_chunk_summaries,
        };
        let report = RelightReport { dirty_chunks, dirty_regions, affected_emitters };
        Ok((staged, report))
    }

    /// Incrementally applies `edits` using an already-updated `next_tree` and `next_occupancy`.
    ///
    /// # Errors
    /// Propagates [`EmitterField`] or grid-mismatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_edits<'b>(
        self,
        field: &dyn EmitterField,
        next_tree: &'b EmitterTree,
        next_occupancy: Option<&'b Occupancy>,
        edits: &[RelightEdit],
        control: RelightControl,
        shadow_pad_voxels: i64,
        max_block_shift: u8,
    ) -> Result<(LightScene<'b>, RelightReport), String> {
        let (staged, report) =
            self.prepare_relight(field, edits, control, shadow_pad_voxels, max_block_shift)?;
        let scene = staged.finish(next_tree, next_occupancy)?;
        Ok((scene, report))
    }

    /// Incrementally streams `newly_loaded` level-0 chunks from `field` into `self`, converting
    /// them from coarse unloaded summaries to loaded `L0` leaves and returning dirty boxes bounded
    /// by the arrived chunks' emitters and any emitter whose `r_cut` reaches `dirty_occluder_boxes`.
    ///
    /// # Errors
    /// Propagates [`EmitterField`] or grid-mismatch errors.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_loaded_chunks<'b>(
        mut self,
        field: &dyn EmitterField,
        next_tree: &'b EmitterTree,
        next_occupancy: Option<&'b Occupancy>,
        newly_loaded: &[ChunkKey],
        dirty_occluder_boxes: &[([i64; 3], [i64; 3])],
        shadow_pad_voxels: i64,
        max_block_shift: u8,
    ) -> Result<(LightScene<'b>, RelightReport), String> {
        if let Some(o) = next_occupancy {
            let g = o.grid();
            if g.pitch != self.params.pitch || g.origin.to_array() != self.params.origin {
                return Err("the occupancy is on another grid than the light's".to_owned());
            }
        }
        let mut raw_regions = Vec::new();
        let mut shadow_cells = BTreeSet::new();
        let unloaded_hits = self.collect_shadow_dirty_regions(
            dirty_occluder_boxes,
            shadow_pad_voxels,
            max_block_shift,
            &mut raw_regions,
            &mut shadow_cells,
        );

        let mut dirty_chunks = newly_loaded.to_vec();
        dirty_chunks.sort_unstable();
        dirty_chunks.dedup();
        let mut stream_cells = BTreeSet::new();

        for &key in &dirty_chunks {
            let node = NodeKey::chunk(key);
            self.unloaded.remove(&node);
            if next_tree.get(node).is_some() {
                let (leaves, n) = build_chunk_leaves(field, key)?;
                let mut by_cell = BTreeMap::new();
                collect_chunk_emitter_intensities(&leaves, self.params.pitch, &mut by_cell);
                for (cell, max_w) in by_cell {
                    stream_cells.insert(cell);
                    if let Some(r) =
                        emitter_cut_off_region(cell, max_w, self.params.pitch, self.params.origin)
                    {
                        raw_regions.push(r);
                    }
                }
                let is_empty = n.iter().all(|row| row.iter().all(|&count| count == 0));
                if is_empty {
                    self.chunks.remove(&key);
                    self.counts.remove(&node);
                } else {
                    self.counts.insert(node, n);
                    self.chunks.insert(key, leaves);
                }
            } else {
                self.chunks.remove(&key);
                self.counts.remove(&node);
            }
        }
        stream_cells.extend(shadow_cells);
        let affected_emitters = stream_cells.len() + unloaded_hits;

        let next_top = u8::try_from(next_tree.levels().saturating_sub(1)).unwrap_or(self.top);
        self.top = self.top.max(next_top);
        recompute_dirty_ancestors(next_tree, &dirty_chunks, self.top, &mut self.counts, &mut self.unloaded);

        let coalesced =
            coalesce_voxel_boxes(raw_regions.into_iter().map(|r| (r.voxel_lo, r.voxel_hi)).collect(), 32);
        let dirty_regions = coalesced
            .into_iter()
            .map(|(lo, hi)| DirtyRegion::from_voxels(lo, hi, self.params.pitch, self.params.origin))
            .collect();
        let next = LightScene {
            params: self.params,
            tree: next_tree,
            occupancy: next_occupancy,
            chunks: self.chunks,
            counts: self.counts,
            unloaded: self.unloaded,
            top: self.top,
        };
        Ok((next, RelightReport { dirty_chunks, dirty_regions, affected_emitters }))
    }
}
