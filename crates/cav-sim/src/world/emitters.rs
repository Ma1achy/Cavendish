//! The emitter tree: the world octree's sidecar of light (`docs/research/emissive-light.md` §4.1,
//! §5, TASK-S21-08). Every node of the octree that holds an emitting face has, beside its mass
//! [`Summary`](cav_core::voxel::summary::Summary), an
//! [`EmitterSummary`](cav_core::voxel::emitter::EmitterSummary): seven RGB fluxes (six face
//! normals and an isotropic channel) as `u128` fixed point, the integer first and second moments
//! of flux and the reach, all about the node's corner.
//!
//! **Keys.** A node is the octree's [`NodeKey`]: level 0 a chunk of 32³ finest cells, level `l` a
//! cube of `2^l` chunks a side, its parent `(l + 1, key.parent())`. A node's corner, in finest
//! cells, is `32 · 2^l · key`; its summary's positions are half-voxels from there. Only nodes with
//! light are held (a sparse map a level), so a world with no emitter costs the empty vectors.
//!
//! **What is an emitter.** What the world's matter emits is not known here: a caller gives an
//! [`EmitterField`], which says which cells of a chunk glow and whether a cell is solid. A face
//! emits when its cell glows (`Surface` mode) and **the cell in front of it is not solid**; so
//! covering a lamp's face with a block removes that face, and an edit dirties the summaries of
//! the **six neighbours** of every changed cell as well as its own ([`EmitterTree::update`]). A
//! `Volume` cell emits into the isotropic channel whatever is around it, with six times a face's
//! flux (a cell that glows from within is as powerful as one whose six faces all show).
//!
//! **Building** ([`EmitterTree::build`]). Each chunk's summary is made from its field alone, in
//! parallel on [`crate::pool`] threads; the levels above are the sums of their children's summaries
//! shifted by the integer offset of the child's corner in the parent. All of it is integer
//! addition, so the tree is the same bytes in any order of chunks and on any thread count
//! (`the_tree_is_the_same_bytes_in_any_order_and_on_any_thread_count`), and a node's summary is
//! exactly the sum of its leaves (`every_node_is_the_sum_of_the_faces_in_its_box`). A total beyond
//! the integer range is refused with a named [`EmitterError`], never wrapped.
//!
//! **After an edit** ([`EmitterTree::update`]): the chunks of the changed cells and of their six
//! neighbours are summarised again, then only their ancestors are summed again; the result is the
//! same bytes as a fresh build (`the_tree_after_100_edits_is_a_fresh_build`).
//!
//! Frames and units: the world's cell grid (x east, y north, z up), finest cells and half-voxels;
//! fluxes in fixed-point units ([`cav_core::voxel::emitter::FLUX_ONE`]); the pitch and the
//! `π` of `Φ = π L A` are the evaluator's (TASK-S21-09).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use cav_core::voxel::emitter::{
    Bounds, Emission, EmitterError, EmitterSummary, LOBES, Lobe, U256, cell_centre, coarse_face_radiance,
    coarse_volume_radiance, face_centre,
};
use cav_core::voxel::morton::decode;
use cav_core::voxel::world::{CHUNK_CELLS, CHUNK_SIDE, Chunk, ChunkCells, ChunkKey};

use super::World;
use super::octree::{MAX_LEVEL, NodeKey, Octree};

/// Finest cells along a chunk's side, as an `i64`.
const SIDE: i64 = CHUNK_SIDE as i64;
/// The most chunks one build or update summarises (`MAX_READ_CHUNKS_WHOLE`'s bound for the octree).
pub const MAX_CHUNKS: usize = super::octree::MAX_READ_CHUNKS_WHOLE;

/// One cell that glows: where (finest-cell coordinates) and what it emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmittingCell {
    /// Its finest-cell coordinates, the world's grid.
    pub cell: [i64; 3],
    /// What it emits.
    pub emission: Emission,
}

/// What the world's matter emits, as the tree needs it. An implementation must be a pure function
/// of the world (the tree is only as deterministic as its field).
pub trait EmitterField: Sync {
    /// The cells of chunk `key` that glow, in any order (the tree does not depend on it).
    ///
    /// # Errors
    /// Words, when the chunk cannot be made.
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String>;

    /// Whether finest cell `cell` is solid: holds matter that stops light, so that a glowing face
    /// against it is covered. A glowing cell is itself solid.
    ///
    /// # Errors
    /// Words, when the chunk that holds it cannot be made.
    fn solid(&self, cell: [i64; 3]) -> Result<bool, String>;

    /// Optional whole-chunk occupancy (`32^3` bytes, `0` = air, nonzero = solid) in
    /// `x | (y << 5) | (z << 10)` order. Returning `Ok(Some(None))` means an empty chunk;
    /// `Ok(None)` falls back to [`Self::solid`].
    ///
    /// # Errors
    /// Words, when the chunk cannot be made.
    fn chunk_solid(&self, _key: ChunkKey) -> Result<Option<Option<Arc<Vec<u8>>>>, String> {
        Ok(None)
    }
}

/// Cached whole-chunk occupancy (`Some(Some(buf))` = solid bytes, `Some(None)` = empty chunk,
/// `None` = fallback to per-cell queries).
type ChunkSolidEntry = Option<Option<Arc<Vec<u8>>>>;

/// Fast per-chunk solid lookup caching the chunk itself and its 6 face-neighbour chunks'
/// [`EmitterField::chunk_solid`] buffers when the field supports them.
pub(crate) struct ChunkSolidCache<'a> {
    field: &'a dyn EmitterField,
    base: [i64; 3],
    center: ChunkSolidEntry,
    neighbours: [Option<ChunkSolidEntry>; 6],
}

impl<'a> ChunkSolidCache<'a> {
    pub(crate) fn new(field: &'a dyn EmitterField, key: ChunkKey) -> Result<Self, String> {
        let center = field.chunk_solid(key)?;
        Ok(Self { field, base: key.to_array().map(|k| k * SIDE), center, neighbours: [const { None }; 6] })
    }

    pub(crate) fn solid(&mut self, lobe_idx: usize, cell: [i64; 3]) -> Result<bool, String> {
        let lx = cell[0] - self.base[0];
        let ly = cell[1] - self.base[1];
        let lz = cell[2] - self.base[2];
        if (0..SIDE).contains(&lx) && (0..SIDE).contains(&ly) && (0..SIDE).contains(&lz) {
            if let Some(occ_opt) = &self.center {
                return Ok(occ_opt.as_ref().is_some_and(|occ| {
                    occ[lx as usize | ((ly as usize) << 5) | ((lz as usize) << 10)] != 0
                }));
            }
            return self.field.solid(cell);
        }
        if self.center.is_none() {
            return self.field.solid(cell);
        }
        let slot = &mut self.neighbours[lobe_idx];
        let nb_occ = match slot {
            Some(cached) => cached,
            None => {
                let fetched = self.field.chunk_solid(chunk_of(cell))?;
                *slot = Some(fetched);
                slot.as_ref().expect("just cached")
            }
        };
        match nb_occ {
            Some(occ_opt) => Ok(occ_opt.as_ref().is_some_and(|occ| {
                let rx = cell[0].rem_euclid(SIDE) as usize;
                let ry = cell[1].rem_euclid(SIDE) as usize;
                let rz = cell[2].rem_euclid(SIDE) as usize;
                occ[rx | (ry << 5) | (rz << 10)] != 0
            })),
            None => self.field.solid(cell),
        }
    }
}

/// Why a build or an update failed: a field that could not be read, or a summary out of range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmitterTreeError {
    /// The field's own words.
    Field(String),
    /// A flux or a moment past its integer range, with the node it was found at.
    Range {
        /// Where.
        at: NodeKey,
        /// Which range.
        error: EmitterError,
    },
    /// More chunks than [`MAX_CHUNKS`].
    TooManyChunks(usize),
}

impl std::fmt::Display for EmitterTreeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Field(words) => write!(f, "the emitter field failed: {words}"),
            Self::Range { at, error } => {
                write!(f, "{error} (at node level {} key {:?})", at.level, at.key.to_array())
            }
            Self::TooManyChunks(n) => {
                write!(f, "{n} chunks to summarise is more than the cap of {MAX_CHUNKS}")
            }
        }
    }
}

impl std::error::Error for EmitterTreeError {}

/// What an update made again: the chunks summarised again and the ancestors summed again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Remade {
    /// Chunks whose summary was made again from the field.
    pub chunks: usize,
    /// Nodes above the chunks that were summed again.
    pub ancestors: usize,
}

/// The emitter tree: one sparse map a level, level 0 the chunks. See the module's documentation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EmitterTree {
    levels: Vec<BTreeMap<ChunkKey, EmitterSummary>>,
}

/// The corner of node `(level, key)` in half-voxels: `2 · 32 · 2^level · key`.
fn corner_half(level: u8, key: ChunkKey) -> [i64; 3] {
    let side = 2 * SIDE * (1i64 << level);
    key.to_array().map(|k| k * side)
}

/// The chunk that holds finest cell `cell`.
#[must_use]
pub fn chunk_of(cell: [i64; 3]) -> ChunkKey {
    let [x, y, z] = cell.map(|c| c.div_euclid(SIDE));
    ChunkKey::new(x, y, z)
}

/// The cell and the six cells that touch it by a face: whose emitting faces an edit of `cell`
/// changes.
#[must_use]
pub fn touched(cell: [i64; 3]) -> [[i64; 3]; 7] {
    let mut out = [cell; 7];
    for (i, lobe) in Lobe::FACES.iter().enumerate() {
        let n = lobe.normal();
        out[i + 1] = [cell[0] + n[0], cell[1] + n[1], cell[2] + n[2]];
    }
    out
}

/// Chunk `key`'s summary, about its corner, from the field alone.
///
/// # Errors
/// As [`EmitterTree::build`].
pub fn chunk_summary(field: &dyn EmitterField, key: ChunkKey) -> Result<EmitterSummary, EmitterTreeError> {
    let at = NodeKey::chunk(key);
    let range = |error| EmitterTreeError::Range { at, error };
    let corner = corner_half(0, key);
    let mut sum = EmitterSummary::empty();
    let mut solid_cache = ChunkSolidCache::new(field, key).map_err(EmitterTreeError::Field)?;
    for emitting in field.emitters_in(key).map_err(EmitterTreeError::Field)? {
        if emitting.emission.is_dark() {
            continue;
        }
        let rel = |p: [i64; 3]| [0, 1, 2].map(|a| p[a] - corner[a]);
        if emitting.emission.volume {
            let six = emitting.emission.face_flux.map(|f| 6 * f);
            let part = EmitterSummary::of_face(Lobe::Isotropic, rel(cell_centre(emitting.cell)), six)
                .map_err(range)?;
            sum = sum.checked_add(&part).map_err(range)?;
            continue;
        }
        for (lobe_idx, lobe) in Lobe::FACES.into_iter().enumerate() {
            let n = lobe.normal();
            let front = [emitting.cell[0] + n[0], emitting.cell[1] + n[1], emitting.cell[2] + n[2]];
            if solid_cache.solid(lobe_idx, front).map_err(EmitterTreeError::Field)? {
                continue;
            }
            let part = EmitterSummary::of_face(
                lobe,
                rel(face_centre(emitting.cell, lobe)),
                emitting.emission.face_flux,
            )
            .map_err(range)?;
            sum = sum.checked_add(&part).map_err(range)?;
        }
    }
    Ok(sum)
}

impl EmitterTree {
    /// The tree over `chunks` (each chunk a candidate: those without light are dropped), up to
    /// level `top` (so that it has the levels of the octree it is a sidecar of), on `threads`
    /// threads (at least one; the result does not depend on it or on the order of `chunks`).
    ///
    /// # Errors
    /// [`EmitterTreeError::Field`] when the field fails (the first failure in key order),
    /// [`EmitterTreeError::Range`] when a total passes its integer range, and
    /// [`EmitterTreeError::TooManyChunks`].
    pub fn build(
        field: &dyn EmitterField,
        chunks: &[ChunkKey],
        top: u8,
        threads: usize,
    ) -> Result<Self, EmitterTreeError> {
        cav_prof::span!(L1, "emitters.build");
        if chunks.len() > MAX_CHUNKS {
            return Err(EmitterTreeError::TooManyChunks(chunks.len()));
        }
        let mut keys: Vec<ChunkKey> = chunks.to_vec();
        keys.sort_unstable();
        keys.dedup();
        let made = summaries(field, &keys, threads);
        let mut leaves = Vec::with_capacity(keys.len());
        for (key, result) in keys.iter().zip(made) {
            let summary = result?;
            if !summary.is_empty() {
                leaves.push((*key, summary));
            }
        }
        cav_prof::count!(work, "emitters.chunks_made", keys.len() as u64);
        Self::from_chunks(leaves, top)
    }

    /// The tree over the sidecar of `octree`: its chunks are the candidates and its top level the
    /// tree's.
    ///
    /// # Errors
    /// As [`Self::build`].
    pub fn for_octree(
        field: &dyn EmitterField,
        octree: &Octree,
        threads: usize,
    ) -> Result<Self, EmitterTreeError> {
        let chunks: Vec<ChunkKey> = octree.level(0).filter_map(|id| octree.chunk(id)).collect();
        let top = u8::try_from(octree.levels().saturating_sub(1)).unwrap_or(MAX_LEVEL);
        Self::build(field, &chunks, top, threads)
    }

    /// The tree whose chunks are `leaves` (each `(key, summary about the chunk's corner)`, any
    /// order, each key once; empty summaries dropped), summed upward to level `top`: how a test, or
    /// a saved sidecar read back, makes one.
    ///
    /// # Errors
    /// [`EmitterTreeError::Range`] when a sum passes its range; the words of a key given twice
    /// as [`EmitterTreeError::Field`].
    pub fn from_chunks(
        mut leaves: Vec<(ChunkKey, EmitterSummary)>,
        top: u8,
    ) -> Result<Self, EmitterTreeError> {
        leaves.retain(|(_, s)| !s.is_empty());
        leaves.sort_unstable_by_key(|(k, _)| *k);
        if let Some(twice) = leaves.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(EmitterTreeError::Field(format!("chunk {:?} is given twice", twice[0].0.to_array())));
        }
        let mut tree = Self { levels: vec![leaves.into_iter().collect()] };
        for level in 1..=top {
            let parents: Vec<ChunkKey> =
                tree.levels[usize::from(level) - 1].keys().map(|k| k.parent()).collect();
            let mut map = BTreeMap::new();
            for parent in parents {
                if map.contains_key(&parent) {
                    continue;
                }
                if let Some(sum) = tree.sum_children(NodeKey { level, key: parent })? {
                    map.insert(parent, sum);
                }
            }
            tree.levels.push(map);
        }
        Ok(tree)
    }

    /// The sum of the children of `node` (in the level below), each shifted to `node`'s corner;
    /// `None` when none has light.
    fn sum_children(&self, node: NodeKey) -> Result<Option<EmitterSummary>, EmitterTreeError> {
        let below = &self.levels[usize::from(node.level) - 1];
        let range = |error| EmitterTreeError::Range { at: node, error };
        let mut sum: Option<EmitterSummary> = None;
        for octant in 0..8u8 {
            let child = node.child(octant);
            let Some(part) = below.get(&child.key) else { continue };
            let t = [0, 1, 2].map(|a| (i64::from(octant >> a) & 1) * SIDE * (1i64 << (node.level - 1)) * 2);
            let moved = part.shifted(t).map_err(range)?;
            sum = Some(match sum {
                Some(acc) => acc.checked_add(&moved).map_err(range)?,
                None => moved,
            });
        }
        Ok(sum)
    }

    /// The tree after the cells `changed` of the field were edited (placed, removed, recoloured,
    /// covered or uncovered), `self` being the tree before, `field` the world after: the chunks of
    /// every changed cell **and of its six neighbours** are summarised again (covering a face
    /// changes its neighbour's summary, not only its own), then their ancestors summed again. The
    /// same bytes as [`Self::build`] on the edited world.
    ///
    /// # Errors
    /// As [`Self::build`].
    pub fn update(
        &self,
        field: &dyn EmitterField,
        changed: &[[i64; 3]],
        threads: usize,
    ) -> Result<(Self, Remade), EmitterTreeError> {
        let mut dirty: Vec<ChunkKey> = changed.iter().flat_map(|&c| touched(c)).map(chunk_of).collect();
        dirty.sort_unstable();
        dirty.dedup();
        self.update_chunks(field, &dirty, threads)
    }

    /// [`Self::update`] given the dirty chunks themselves: the chunks to summarise again, and
    /// nothing else (so that a caller that has not included a changed cell's neighbours gets a
    /// stale tree: the control of the relight tests).
    ///
    /// # Errors
    /// As [`Self::build`].
    pub fn update_chunks(
        &self,
        field: &dyn EmitterField,
        dirty: &[ChunkKey],
        threads: usize,
    ) -> Result<(Self, Remade), EmitterTreeError> {
        cav_prof::span!(L1, "emitters.update");
        let mut keys = dirty.to_vec();
        keys.sort_unstable();
        keys.dedup();
        if self.levels.is_empty() {
            return Err(EmitterTreeError::Field("an update of a tree with no levels".into()));
        }
        let made = summaries(field, &keys, threads);
        let mut pairs = Vec::with_capacity(keys.len());
        for (key, result) in keys.into_iter().zip(made) {
            pairs.push((key, result?));
        }
        let (tree, remade) = self.replace_chunks(&pairs)?;
        cav_prof::count!(work, "emitters.chunks_made", remade.chunks as u64);
        cav_prof::count!(work, "emitters.ancestors_summed", remade.ancestors as u64);
        Ok((tree, remade))
    }

    /// Replaces level-0 chunk summaries with `replacements` and sums only their ancestors upward.
    ///
    /// # Errors
    /// [`EmitterTreeError::Range`] when an ancestor sum overflows, or [`EmitterTreeError::Field`]
    /// if the tree has no levels.
    pub fn replace_chunks(
        &self,
        replacements: &[(ChunkKey, EmitterSummary)],
    ) -> Result<(Self, Remade), EmitterTreeError> {
        if self.levels.is_empty() {
            return Err(EmitterTreeError::Field("an update of a tree with no levels".into()));
        }
        let mut tree = self.clone();
        let mut changed = Vec::with_capacity(replacements.len());
        for &(key, summary) in replacements {
            if summary.is_empty() {
                tree.levels[0].remove(&key);
            } else {
                tree.levels[0].insert(key, summary);
            }
            changed.push(key);
        }
        changed.sort_unstable();
        changed.dedup();
        let chunks = changed.len();
        let mut ancestors = 0;
        for level in 1..tree.levels.len() {
            let mut parents: Vec<ChunkKey> = changed.iter().map(|k| k.parent()).collect();
            parents.sort_unstable();
            parents.dedup();
            for &parent in &parents {
                let node = NodeKey { level: level as u8, key: parent };
                match tree.sum_children(node)? {
                    Some(sum) => {
                        tree.levels[level].insert(parent, sum);
                    }
                    None => {
                        tree.levels[level].remove(&parent);
                    }
                }
                ancestors += 1;
            }
            changed = parents;
        }
        Ok((tree, Remade { chunks, ancestors }))
    }

    /// How many levels it has (0 for a tree never built).
    #[must_use]
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// How many nodes with light it has, of all levels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.levels.iter().map(BTreeMap::len).sum()
    }

    /// Whether no node has light.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The summary of node `node`, about its corner, if it has light.
    #[must_use]
    pub fn get(&self, node: NodeKey) -> Option<&EmitterSummary> {
        self.levels.get(usize::from(node.level))?.get(&node.key)
    }

    /// The nodes of `level` with light, in key order.
    pub fn level(&self, level: usize) -> impl Iterator<Item = (NodeKey, &EmitterSummary)> {
        let l = u8::try_from(level).unwrap_or(u8::MAX);
        self.levels
            .get(level)
            .into_iter()
            .flat_map(move |m| m.iter().map(move |(&key, s)| (NodeKey { level: l, key }, s)))
    }

    /// The corner of `node` in half-voxels of the world's cell grid: what its summary's positions
    /// are measured from.
    #[must_use]
    pub fn corner(node: NodeKey) -> [i64; 3] {
        corner_half(node.level, node.key)
    }

    /// The total flux of each lobe and colour over all of `level`'s nodes, as the sum of their
    /// summaries: what is conserved from one level to the next.
    ///
    /// # Errors
    /// [`EmitterError::FluxOverflow`], as it is a sum; moments are not carried (they are about
    /// different corners).
    pub fn level_flux(&self, level: usize) -> Result<[[u128; 3]; 7], EmitterError> {
        let mut total = [[0u128; 3]; 7];
        for (_, s) in self.level(level) {
            for l in 0..7 {
                for c in 0..3 {
                    total[l][c] = total[l][c].checked_add(s.flux[l][c]).ok_or(EmitterError::FluxOverflow)?;
                }
            }
        }
        Ok(total)
    }

    /// The radiance, per colour (linear RGB, relative to the reference white), of the face a drawn
    /// coarse cell shows for `node`: the area-weighted mean radiance `Σ L_i A_i / A` of the faces
    /// of `lobe` under it, so that a node's drawn face has exactly its flux
    /// ([`coarse_face_radiance`]; a node of level `l` is `2^(l + 5)` finest cells across). Zero when
    /// the node has no light. For [`Lobe::Isotropic`] the mean radiance of the volume
    /// ([`coarse_volume_radiance`]).
    #[must_use]
    pub fn coarse_glow(&self, node: NodeKey, lobe: Lobe) -> [f64; 3] {
        let Some(s) = self.get(node) else { return [0.0; 3] };
        let k = u32::from(node.level) + u32::from(cav_core::voxel::world::CHUNK_DEPTH);
        if lobe == Lobe::Isotropic {
            coarse_volume_radiance(s.flux[lobe.index()], k)
        } else {
            coarse_face_radiance(s.flux[lobe.index()], k)
        }
    }

    /// Control arm for `T7` (`docs/research/emissive-light.md` §4.4): the `any-cover` radiance of
    /// a coarse node (`level >= 1`), taking the brightest child's [`Self::coarse_glow`] instead of
    /// the area-weighted mean. At `level == 0` returns [`Self::coarse_glow`].
    #[must_use]
    pub fn coarse_glow_any_cover(&self, node: NodeKey, lobe: Lobe) -> [f64; 3] {
        if node.level == 0 {
            return self.coarse_glow(node, lobe);
        }
        let mut brightest = [0.0f64; 3];
        for octant in 0..8 {
            let child = self.coarse_glow(node.child(octant), lobe);
            for (b, c) in brightest.iter_mut().zip(child) {
                *b = b.max(c);
            }
        }
        brightest
    }

    /// The bytes it holds, roughly: the summaries and the map's keys.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.len() * (EmitterSummary::BYTES + size_of::<ChunkKey>()) + size_of::<Self>()
    }

    /// Encodes this [`EmitterTree`] into a lossless little-endian byte stream for cross-worker
    /// transfer.
    #[must_use]
    pub fn to_wire_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + self.len() * (24 + EmitterSummary::BYTES));
        let put_bounds = |out: &mut Vec<u8>, bounds: Option<Bounds>| match bounds {
            None => out.push(0),
            Some(b) => {
                out.push(1);
                for v in b.lo.into_iter().chain(b.hi) {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
        };
        out.extend_from_slice(&(self.levels.len() as u32).to_le_bytes());
        for level in &self.levels {
            out.extend_from_slice(&(level.len() as u32).to_le_bytes());
            for (key, s) in level {
                for v in key.to_array() {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for row in &s.flux {
                    for &v in row {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                for row in &s.first {
                    for &v in row {
                        out.extend_from_slice(&v.to_le_bytes());
                    }
                }
                for lobe in &s.lobe_first {
                    for row in lobe {
                        for &v in row {
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                for u in &s.second {
                    out.extend_from_slice(&u.hi.to_le_bytes());
                    out.extend_from_slice(&u.lo.to_le_bytes());
                }
                put_bounds(&mut out, s.bounds);
                for &cb in &s.channel_bounds {
                    put_bounds(&mut out, cb);
                }
            }
        }
        out
    }

    /// Decodes an [`EmitterTree`] previously encoded with [`Self::to_wire_bytes`].
    ///
    /// # Errors
    /// Returns an error if `bytes` is truncated, malformed, or has trailing bytes.
    pub fn from_wire_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut at = 0usize;
        let take = |at: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = at.checked_add(n).ok_or_else(|| "emitter tree wire overflow".to_owned())?;
            let slice = bytes.get(*at..end).ok_or_else(|| "emitter tree wire truncated".to_owned())?;
            *at = end;
            Ok(slice)
        };
        let get_u8 = |at: &mut usize| -> Result<u8, String> { Ok(take(at, 1)?[0]) };
        let get_u32 = |at: &mut usize| -> Result<u32, String> {
            Ok(u32::from_le_bytes(take(at, 4)?.try_into().expect("4 bytes")))
        };
        let get_i64 = |at: &mut usize| -> Result<i64, String> {
            Ok(i64::from_le_bytes(take(at, 8)?.try_into().expect("8 bytes")))
        };
        let get_u128 = |at: &mut usize| -> Result<u128, String> {
            Ok(u128::from_le_bytes(take(at, 16)?.try_into().expect("16 bytes")))
        };
        let get_i128 = |at: &mut usize| -> Result<i128, String> {
            Ok(i128::from_le_bytes(take(at, 16)?.try_into().expect("16 bytes")))
        };
        let get_bounds = |at: &mut usize| -> Result<Option<Bounds>, String> {
            match get_u8(at)? {
                0 => Ok(None),
                1 => Ok(Some(Bounds {
                    lo: [get_i64(at)?, get_i64(at)?, get_i64(at)?],
                    hi: [get_i64(at)?, get_i64(at)?, get_i64(at)?],
                })),
                other => Err(format!("invalid emitter bounds flag {other}")),
            }
        };
        let level_count = get_u32(&mut at)? as usize;
        if level_count > 64 {
            return Err(format!("emitter tree level count {level_count} out of range"));
        }
        let mut levels = Vec::with_capacity(level_count);
        for _ in 0..level_count {
            let entry_count = get_u32(&mut at)? as usize;
            let min_entry_bytes = 24 + 21 * 16 + 9 * 16 + 63 * 16 + 3 * 32 + 4;
            let need = entry_count
                .checked_mul(min_entry_bytes)
                .ok_or_else(|| "emitter count overflow".to_owned())?;
            if bytes.len().saturating_sub(at) < need {
                return Err("emitter tree entry count exceeds buffer".to_owned());
            }
            let mut map = BTreeMap::new();
            for _ in 0..entry_count {
                let key = ChunkKey::new(get_i64(&mut at)?, get_i64(&mut at)?, get_i64(&mut at)?);
                let mut flux = [[0u128; 3]; LOBES];
                for row in &mut flux {
                    for cell in row {
                        *cell = get_u128(&mut at)?;
                    }
                }
                let mut first = [[0i128; 3]; 3];
                for row in &mut first {
                    for cell in row {
                        *cell = get_i128(&mut at)?;
                    }
                }
                let mut lobe_first = [[[0i128; 3]; 3]; LOBES];
                for lobe in &mut lobe_first {
                    for row in lobe {
                        for cell in row {
                            *cell = get_i128(&mut at)?;
                        }
                    }
                }
                let mut second = [U256::ZERO; 3];
                for u in &mut second {
                    u.hi = get_u128(&mut at)?;
                    u.lo = get_u128(&mut at)?;
                }
                let bounds = get_bounds(&mut at)?;
                let channel_bounds = [get_bounds(&mut at)?, get_bounds(&mut at)?, get_bounds(&mut at)?];
                map.insert(key, EmitterSummary { flux, first, lobe_first, second, bounds, channel_bounds });
            }
            levels.push(map);
        }
        if at != bytes.len() {
            return Err("emitter tree wire trailing bytes".to_owned());
        }
        Ok(Self { levels })
    }
}

/// Every key's summary, made on `threads` threads, in the order of `keys`.
fn summaries(
    field: &dyn EmitterField,
    keys: &[ChunkKey],
    threads: usize,
) -> Vec<Result<EmitterSummary, EmitterTreeError>> {
    let next = AtomicUsize::new(0);
    let found: Mutex<Vec<(usize, Result<EmitterSummary, EmitterTreeError>)>> =
        Mutex::new(Vec::with_capacity(keys.len()));
    let work = |_: usize| {
        let mut mine = Vec::new();
        loop {
            let at = next.fetch_add(1, Ordering::Relaxed);
            if at >= keys.len() {
                break;
            }
            mine.push((at, chunk_summary(field, keys[at])));
        }
        found.lock().unwrap_or_else(PoisonError::into_inner).extend(mine);
    };
    let workers = threads.clamp(1, keys.len().max(1));
    crate::pool::run(workers, workers, &work);
    let mut found = found.into_inner().unwrap_or_else(PoisonError::into_inner);
    found.sort_unstable_by_key(|(at, _)| *at);
    found.into_iter().map(|(_, r)| r).collect()
}

#[derive(Default)]
struct EmitterCache {
    map: HashMap<ChunkKey, Option<Arc<Vec<u8>>>>,
    order: VecDeque<ChunkKey>,
}

impl EmitterCache {
    fn get(&self, key: &ChunkKey) -> Option<&Option<Arc<Vec<u8>>>> {
        self.map.get(key)
    }

    fn insert(&mut self, key: ChunkKey, val: Option<Arc<Vec<u8>>>) {
        if let std::collections::hash_map::Entry::Vacant(e) = self.map.entry(key) {
            e.insert(val);
            self.order.push_back(key);
            while self.map.len() > CACHED_CHUNKS {
                if let Some(old) = self.order.pop_front() {
                    self.map.remove(&old);
                } else {
                    self.map.clear();
                    break;
                }
            }
        }
    }
}

/// The world's chunks as an [`EmitterField`]: a cell glows when its world material has an entry in
/// `by_material`, and is solid when its chunk holds any matter in it. The materials' glow
/// (`MaterialSpec.glow`, TASK-S21-07) is turned into [`Emission`]s by the caller, by world material
/// index, so that this crate's tree does not depend on how the glow is written.
pub struct WorldEmitters<'a> {
    world: &'a World,
    by_material: Vec<Option<Emission>>,
    /// Already-voxelised resident level-0 chunks (`WorldFrame::chunks`), queried before calling
    /// `world.chunk(key)` so auto-light startup reuses streamed chunks without re-voxelising them.
    resident: Option<&'a BTreeMap<ChunkKey, Arc<ChunkCells>>>,
    /// Occupancy of recently read chunks (a byte a cell, 0 empty): a cache only; the answers do not
    /// depend on it.
    cache: Mutex<EmitterCache>,
}

/// How many chunks' occupancy [`WorldEmitters`] keeps (32 KiB each).
const CACHED_CHUNKS: usize = 1024;

/// Converts [`World::glow`](super::World::glow) rows (`[r, g, b, kind]`, where `kind` is `0` for
/// none, `1` for surface and `2` for volume) into an [`Emission`] table indexed by world material.
#[must_use]
pub fn emission_palette(glow: &[[f32; 4]]) -> Vec<Option<Emission>> {
    glow.iter()
        .map(|g| {
            if g[3] < 0.5 || (g[0] <= 0.0 && g[1] <= 0.0 && g[2] <= 0.0) {
                return None;
            }
            let volume = g[3] >= 1.5;
            let rgb = [f64::from(g[0].max(0.0)), f64::from(g[1].max(0.0)), f64::from(g[2].max(0.0))];
            Emission::from_linear_rgb(rgb, volume).ok().filter(|e| !e.is_dark())
        })
        .collect()
}

fn expand_palette_occupancy(leaves: &[cav_core::voxel::tree::Leaf], palette: &[u8]) -> Vec<u8> {
    let side_i = CHUNK_SIDE as usize;
    let mut out = vec![0u8; CHUNK_CELLS];
    for leaf in leaves {
        if leaf.count == 0 {
            continue;
        }
        let val = palette[usize::from(leaf.material)].saturating_add(1);
        let [cx, cy, cz] = decode(leaf.key).map(|v| v as usize);
        let side = 1usize << leaf.level;
        for z in cz..cz + side {
            let z_base = side_i * side_i * z;
            for y in cy..cy + side {
                let row = z_base + side_i * y + cx;
                out[row..row + side].fill(val);
            }
        }
    }
    out
}

fn expand_chunk_occupancy(chunk: &Chunk) -> Vec<u8> {
    expand_palette_occupancy(&chunk.tree.leaves, &chunk.palette)
}

fn expand_cells_occupancy(cells: &ChunkCells) -> Vec<u8> {
    expand_palette_occupancy(&cells.leaves, &cells.palette)
}

impl<'a> WorldEmitters<'a> {
    /// The emitters of `world`, `by_material[i]` the emission of world material `i` (`None`: does
    /// not glow; a material past the end does not glow).
    #[must_use]
    pub fn new(world: &'a World, by_material: Vec<Option<Emission>>) -> Self {
        Self { world, by_material, resident: None, cache: Mutex::new(EmitterCache::default()) }
    }

    /// Builds an [`EmitterField`] directly from `world.glow` (`MaterialSpec::glow`).
    #[must_use]
    pub fn from_world(world: &'a World) -> Self {
        Self::new(world, emission_palette(&world.glow))
    }

    /// Builds an [`EmitterField`] from `world.glow`, reusing already-resident level-0 chunks from
    /// `resident` when present.
    #[must_use]
    pub fn from_world_with_resident(
        world: &'a World,
        resident: &'a BTreeMap<ChunkKey, Arc<ChunkCells>>,
    ) -> Self {
        Self {
            world,
            by_material: emission_palette(&world.glow),
            resident: Some(resident),
            cache: Mutex::new(EmitterCache::default()),
        }
    }

    /// Chunk `key`'s occupancy: `None` empty, else the world material plus one per cell.
    fn occupancy(&self, key: ChunkKey) -> Result<Option<Arc<Vec<u8>>>, String> {
        if let Some(hit) = self.cache.lock().unwrap_or_else(PoisonError::into_inner).get(&key) {
            return Ok(hit.clone());
        }
        let made = if let Some(cells) = self.resident.and_then(|r| r.get(&key)) {
            if cells.leaves.is_empty() { None } else { Some(Arc::new(expand_cells_occupancy(cells))) }
        } else {
            self.world.chunk(key)?.map(|chunk| Arc::new(expand_chunk_occupancy(&chunk)))
        };
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        cache.insert(key, made.clone());
        Ok(made)
    }
}

impl EmitterField for WorldEmitters<'_> {
    fn chunk_solid(&self, key: ChunkKey) -> Result<Option<Option<Arc<Vec<u8>>>>, String> {
        self.occupancy(key).map(Some)
    }
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let Some(occupancy) = self.occupancy(key)? else {
            return Ok(Vec::new());
        };
        let base = key.to_array().map(|k| k * SIDE);
        let mut out = Vec::new();
        for (i, &m) in occupancy.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let Some(Some(emission)) = self.by_material.get(usize::from(m) - 1) else { continue };
            let local = [(i & 31) as i64, ((i >> 5) & 31) as i64, (i >> 10) as i64];
            out.push(EmittingCell { cell: [0, 1, 2].map(|a| base[a] + local[a]), emission: *emission });
        }
        Ok(out)
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        let key = chunk_of(cell);
        let Some(occupancy) = self.occupancy(key)? else {
            return Ok(false);
        };
        let local = [0, 1, 2].map(|a| cell[a].rem_euclid(SIDE) as usize);
        Ok(occupancy[local[0] | local[1] << 5 | local[2] << 10] != 0)
    }
}

#[cfg(test)]
mod tests;
