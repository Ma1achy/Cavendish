//! The world's far field as coarse matter (S25, `TASK-S25-56`; `docs/research/lod-transitions.md`).
//!
//! `World::coarse_brick` makes a far brick from the finest chunks' occupancy fractions, so a
//! coarse cell holds the mean of its children and its mass is the mass the gravity read uses for
//! the same octree node ([`cav_core::voxel::coarse`]). The old rule, a cell occupied when any
//! piece reaches it, is [`CoarseMode::AnyCover`]: still what the march is given by default, and
//! the control arm; [`CoarseMode::Fraction`] gives the march the cells at fraction ≥ 0.5.
//! One cut description: the read's `Octree` node `(level, key)` and the brick `(level, key)` are
//! the same cube of matter, and `Σ mass` of the brick equals the node's `Summary.mass` to
//! rounding for every exact brick.
//!
//! Where the exact build would make more than [`COARSE_CHUNK_BUDGET`] chunks the brick is
//! estimated by sampling the pieces ([`cav_core::voxel::coarse::sample_pieces`]) and marked
//! `exact: false`; the draw is the same, the mass is not tied to the octree. A sampled brick sees
//! the pieces and the edits (patched in chunk by chunk), **not a base** (a known limit, as the old
//! any-cover brick had it too).

use std::collections::BTreeMap;
use std::sync::Arc;

use cav_core::voxel::Aabb;
use cav_core::voxel::coarse::mesh::{Mesher, Neighbourhood, SurfaceMesh};
use cav_core::voxel::coarse::{
    CoarseBrick, CoarseCache, CoarseSource, Probe, build, probe_pieces, sample_pieces,
};
use cav_core::voxel::world::{ChunkKey, WorldGrid};

use super::World;

/// Bounded shared memo of `level >= 1` [`CoarseBrick`]s and unlinked parent [`SurfaceMesh`]es used
/// across worker builds of one world (`TASK-S25-59`), trimmed finest-first after each batch so peak
/// memory stays bounded.
#[derive(Default)]
pub struct CoarseSurfaceMemo {
    /// Cached `level >= 1` coarse bricks (`None` when probed/built empty).
    pub bricks: CoarseCache,
    /// Cached unlinked parent surface meshes (`level >= 2`).
    pub parent_surfaces: BTreeMap<(u8, ChunkKey), Option<Arc<SurfaceMesh>>>,
}

impl CoarseSurfaceMemo {
    /// Copies cached `level >= min_level` brick `Arc`s into a worker's thread-local `CoarseCache`.
    pub fn seed_local(&self, min_level: u8, local_bricks: &mut CoarseCache) {
        for (&k, v) in self.bricks.range((min_level, ChunkKey::new(i64::MIN, i64::MIN, i64::MIN))..) {
            local_bricks.entry(k).or_insert_with(|| v.clone());
        }
    }

    /// Clones cached parent `SurfaceMesh` entries for `keys` into `out`.
    pub fn seed_parents(
        &self,
        level: u8,
        keys: &[ChunkKey],
        out: &mut BTreeMap<(u8, ChunkKey), Option<Arc<SurfaceMesh>>>,
    ) {
        for &pk in keys {
            if let Some(v) = self.parent_surfaces.get(&(level, pk)) {
                out.insert((level, pk), v.clone());
            }
        }
    }

    /// Merges newly built `level >= 1` coarse bricks and parent surface meshes back into the shared
    /// memo, evicting finest-first down to `max_bricks` and `max_parents`.
    pub fn absorb(
        &mut self,
        local_bricks: &CoarseCache,
        local_parents: BTreeMap<(u8, ChunkKey), Option<Arc<SurfaceMesh>>>,
        max_bricks: usize,
        max_parents: usize,
    ) {
        if max_bricks == 0 {
            self.bricks.clear();
        } else {
            for (&k, v) in local_bricks.range((1u8, ChunkKey::new(i64::MIN, i64::MIN, i64::MIN))..) {
                self.bricks.entry(k).or_insert_with(|| v.clone());
            }
            while self.bricks.len() > max_bricks {
                self.bricks.pop_first();
            }
        }
        if max_parents == 0 {
            self.parent_surfaces.clear();
        } else {
            for (k, v) in local_parents {
                self.parent_surfaces.entry(k).or_insert(v);
            }
            while self.parent_surfaces.len() > max_parents {
                self.parent_surfaces.pop_first();
            }
        }
    }

    /// Approximate heap bytes held by this memo (`PR-M4` ledger accounting).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_prof::memory::btreemap_heap_bytes;
        let brick_payload: usize =
            self.bricks.values().map(|o| if o.is_some() { 400 << 10 } else { 0 }).sum();
        let parent_payload: usize = self
            .parent_surfaces
            .values()
            .flatten()
            .map(|m| 16 + size_of::<SurfaceMesh>() + m.heap_bytes())
            .sum();
        btreemap_heap_bytes::<(u8, ChunkKey), Option<Arc<CoarseBrick>>>(self.bricks.len())
            + brick_payload
            + btreemap_heap_bytes::<(u8, ChunkKey), Option<Arc<SurfaceMesh>>>(self.parent_surfaces.len())
            + parent_payload
    }
}

/// How many chunks one brick's exact build may make before the rest is estimated by sampling.
/// A level-3 brick over rolling terrain needs about 64, a level-4 one about 256 (the surface's
/// chunks; empty and wholly-inside blocks are skipped without making one).
pub const COARSE_CHUNK_BUDGET: u64 = 320;

/// How the far field's bricks are drawn ([`World::brick`]).
///
/// The coarse matter itself ([`World::coarse_brick`]) is always made; this chooses what the
/// existing march is given. The default stays the old rule until the selection cut keeps thin
/// matter fine by its error `E` (`TASK-S25-58`): drawn at fraction ≥ 0.5 alone, a 14 m slab under a
/// 32 m cell (fraction 0.08) vanishes from the far field, which `world_brick_and_cast_respect…`
/// and the engine's streaming rely on not happening today.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoarseMode {
    /// A cell is occupied when any piece reaches it (the old rule; swells every surface by up to a
    /// cell; the control arm of `LT-3` and `LT-5`).
    #[default]
    AnyCover,
    /// A cell is drawn where at least half of it is matter: the first picture of the coarse
    /// matter (`TASK-S25-56`), a surface within a quarter of a cell and the volume of a box kept.
    Fraction,
}

/// A [`World`] as a [`CoarseSource`].
pub struct CoarseWorld<'a> {
    world: &'a World,
}

impl<'a> CoarseWorld<'a> {
    /// The coarse source of `world`.
    #[must_use]
    pub const fn new(world: &'a World) -> Self {
        Self { world }
    }
}

impl CoarseSource for CoarseWorld<'_> {
    fn grid(&self) -> &WorldGrid {
        &self.world.grid
    }

    fn densities(&self) -> &[f64] {
        &self.world.densities
    }

    fn colours(&self) -> &[[u8; 3]] {
        &self.world.colours
    }

    fn probe(&self, level: u8, key: ChunkKey) -> Probe {
        let boxed = self.world.grid.brick_box(level, key);
        if !self.world.reaches(&boxed) {
            return Probe::Empty;
        }
        // A base changes what any block holds. An edit changes only the blocks that hold an edited
        // chunk: elsewhere the pieces alone say (so a far block keeps its shortcut and spends no
        // chunk of the budget).
        if self.world.base.is_some() || self.overlaps_override(level, key) {
            return Probe::Mixed;
        }
        probe_pieces(&self.world.all_pieces(), &boxed)
    }

    fn chunk(&self, key: ChunkKey) -> Result<Option<CoarseBrick>, String> {
        let world = self.world;
        if world.base.is_none() {
            return Ok(world.chunk(key)?.map(|c| CoarseBrick::of_chunk(&c, &world.grid, &world.densities)));
        }
        // With a base the read's cubes differ from the chunk's own leaves: take the mass from them.
        let Some(read) = world.read_leaves(key)? else { return Ok(None) };
        let Some(chunk) = world.chunk(key)? else { return Ok(None) };
        let masses: Vec<(u32, u8, f64)> = read
            .leaves
            .iter()
            .zip(&read.cubes)
            .map(|(&(k, level), &(_, mass, _))| (k, level, mass))
            .collect();
        Ok(Some(CoarseBrick::of_chunk_with_masses(&chunk, &world.grid, &masses)))
    }

    fn sample(&self, level: u8, key: ChunkKey) -> Option<CoarseBrick> {
        let world = self.world;
        let sampled = sample_pieces(&world.all_pieces(), &world.grid, &world.densities, level, key);
        let edits = self.override_chunks(level, key);
        if edits.is_empty() {
            return sampled;
        }
        // The sample sees the pieces alone: put each edited chunk's change in (what it holds now
        // against what its recipe generates), so a carving shows in a far brick as in a near one.
        // A chunk that cannot be made counts as air.
        let mut brick = sampled.unwrap_or_else(|| {
            let mut b = CoarseBrick::empty(level, key);
            b.exact = false;
            b
        });
        for chunk_key in edits {
            let to_brick = |c: Option<cav_core::voxel::world::Chunk>| {
                c.map(|c| CoarseBrick::of_chunk(&c, &world.grid, &world.densities))
            };
            let new = to_brick(world.chunk(chunk_key).ok().flatten());
            let old = to_brick(world.generated_chunk(chunk_key).ok().flatten());
            brick.apply_fine_delta(chunk_key, new.as_ref(), old.as_ref());
        }
        (brick.mass.iter().any(|&m| m != 0.0) || brick.fraction.iter().any(|&f| f > 0.0)).then_some(brick)
    }
}

impl CoarseWorld<'_> {
    /// The keys of the edited chunks that lie inside brick `key` of `level`.
    fn override_chunks(&self, level: u8, key: ChunkKey) -> Vec<ChunkKey> {
        let overrides = self.world.overrides();
        if overrides.is_empty() {
            return Vec::new();
        }
        let n = 1i128 << level;
        let lo = [key.x, key.y, key.z].map(|k| i128::from(k) * n);
        overrides
            .keys()
            .copied()
            .filter(|c| [c.x, c.y, c.z].iter().zip(lo).all(|(&v, l)| (l..l + n).contains(&i128::from(v))))
            .collect()
    }

    fn overlaps_override(&self, level: u8, key: ChunkKey) -> bool {
        !self.override_chunks(level, key).is_empty()
    }
}

impl World {
    /// How this world's far bricks are made ([`CoarseMode`]).
    #[must_use]
    pub const fn coarse_mode(&self) -> CoarseMode {
        self.coarse
    }

    /// This world with its far bricks made as `mode`.
    #[must_use]
    pub const fn with_coarse_mode(mut self, mode: CoarseMode) -> Self {
        self.coarse = mode;
        self
    }

    /// The coarse brick of `level` and `key` ([`CoarseBrick`]: fractions, masses, materials,
    /// normals, quadrics and error), using and filling `cache` so a pyramid is built once, or
    /// `None` when it holds nothing. At most [`COARSE_CHUNK_BUDGET`] chunks are made for it.
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_brick(
        &self,
        level: u8,
        key: ChunkKey,
        cache: &mut CoarseCache,
    ) -> Result<Option<Arc<CoarseBrick>>, String> {
        let mut budget = COARSE_CHUNK_BUDGET;
        build(&CoarseWorld::new(self), level, key, cache, &mut budget)
    }

    /// The smooth surface of the coarse brick of `level` and `key` ([`SurfaceMesh`], `TASK-S25-57`): its
    /// matter and its 26 neighbours' made through `cache`, meshed by `mesher` (a worker keeps one), `None`
    /// when the brick holds nothing. The vertices carry no parent link yet: see
    /// [`Self::coarse_surface_linked`].
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_surface(
        &self,
        level: u8,
        key: ChunkKey,
        cache: &mut CoarseCache,
        mesher: &mut Mesher,
    ) -> Result<Option<SurfaceMesh>, String> {
        Ok(self.coarse_surface_with_brick(level, key, cache, mesher)?.map(|(_, m)| m))
    }

    /// As [`Self::coarse_surface`], also returning the centre [`CoarseBrick`].
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_surface_with_brick(
        &self,
        level: u8,
        key: ChunkKey,
        cache: &mut CoarseCache,
        mesher: &mut Mesher,
    ) -> Result<Option<(Arc<CoarseBrick>, SurfaceMesh)>, String> {
        cav_prof::span!(L2, "world.coarse_surface", u32::from(level));
        let Some(centre) = self.coarse_brick(level, key, cache)? else { return Ok(None) };
        let mut around: Vec<([i32; 3], Arc<CoarseBrick>)> = Vec::with_capacity(26);
        let mut empty_neg = [false; 3];
        for dz in -1..=1i32 {
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    if (dx, dy, dz) == (0, 0, 0) {
                        continue;
                    }
                    let k =
                        ChunkKey::new(key.x + i64::from(dx), key.y + i64::from(dy), key.z + i64::from(dz));
                    match self.coarse_brick(level, k, cache)? {
                        Some(b) => around.push(([dx, dy, dz], b)),
                        None => {
                            if (dx, dy, dz) == (-1, 0, 0) {
                                empty_neg[0] = true;
                            } else if (dx, dy, dz) == (0, -1, 0) {
                                empty_neg[1] = true;
                            } else if (dx, dy, dz) == (0, 0, -1) {
                                empty_neg[2] = true;
                            }
                        }
                    }
                }
            }
        }
        let mut hood = Neighbourhood::alone(&centre).with_empty_neg(empty_neg);
        for (d, b) in &around {
            hood = hood.with(*d, b);
        }
        let mesh = mesher.mesh(&hood, &self.colours);
        Ok(Some((centre, mesh)))
    }

    /// The `<= 8` parent brick keys at `level + 1` covering the 26-neighbourhood of `home` and all
    /// 3 outer octant faces of `(level, key)`.
    #[must_use]
    pub fn adjacent_parent_keys(key: ChunkKey) -> [ChunkKey; 8] {
        let c = [key.x, key.y, key.z];
        let p_own = c.map(|v| v.div_euclid(2));
        let p_adj = [0, 1, 2].map(|a| if c[a].rem_euclid(2) == 0 { p_own[a] - 1 } else { p_own[a] + 1 });
        let mut out = [ChunkKey::new(0, 0, 0); 8];
        let mut i = 0;
        for &pz in &[p_own[2], p_adj[2]] {
            for &py in &[p_own[1], p_adj[1]] {
                for &px in &[p_own[0], p_adj[0]] {
                    out[i] = ChunkKey::new(px, py, pz);
                    i += 1;
                }
            }
        }
        out
    }

    /// As [`Self::coarse_surface`] with every vertex linked to its parent's across the `2³` parent
    /// neighbourhood (`TASK-S25-57`, `TASK-S25-59`), conditional `2:1` transition stitches built on
    /// outer octant faces, and `L1 -> L0` matter-clamped inward face skirts built when `level == 1`.
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_surface_linked(
        &self,
        level: u8,
        key: ChunkKey,
        cache: &mut CoarseCache,
        mesher: &mut Mesher,
    ) -> Result<Option<SurfaceMesh>, String> {
        let mut parents = BTreeMap::new();
        Ok(self.coarse_surface_linked_cached(level, key, cache, &mut parents, mesher)?.map(|(_, m)| m))
    }

    /// Cached worker entry point for [`Self::coarse_surface_linked`], reusing unlinked parent
    /// [`SurfaceMesh`]es across sibling builds and returning both the centre [`CoarseBrick`] and the
    /// linked [`SurfaceMesh`].
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_surface_linked_cached(
        &self,
        level: u8,
        key: ChunkKey,
        cache: &mut CoarseCache,
        parent_surfaces: &mut BTreeMap<(u8, ChunkKey), Option<Arc<SurfaceMesh>>>,
        mesher: &mut Mesher,
    ) -> Result<Option<(Arc<CoarseBrick>, SurfaceMesh)>, String> {
        let Some((centre, mut mesh)) = self.coarse_surface_with_brick(level, key, cache, mesher)? else {
            return Ok(None);
        };
        let top_level = super::cut::WorldCut::new(self).map_or(0, |w| super::cut::CutSource::top_level(&w));
        if level < top_level {
            let c = [key.x, key.y, key.z];
            let p_own = c.map(|v| v.div_euclid(2));
            let rem = c.map(|v| v.rem_euclid(2));
            let reach_shift: [bool; 3] = std::array::from_fn(|a| {
                mesh.vertices
                    .iter()
                    .chain(&mesh.extra_vertices)
                    .any(|v| if rem[a] == 0 { v.cell[a] <= 1 } else { v.cell[a] >= 28 })
            });
            let step = rem.map(|r| if r == 0 { -1 } else { 1 });
            let mut sorted_pkeys = Vec::with_capacity(8);
            for dz in 0..=i64::from(reach_shift[2]) {
                for dy in 0..=i64::from(reach_shift[1]) {
                    for dx in 0..=i64::from(reach_shift[0]) {
                        sorted_pkeys.push(ChunkKey::new(
                            p_own[0] + dx * step[0],
                            p_own[1] + dy * step[1],
                            p_own[2] + dz * step[2],
                        ));
                    }
                }
            }
            let p_level = level + 1;
            for &pk in &sorted_pkeys {
                if let std::collections::btree_map::Entry::Vacant(e) = parent_surfaces.entry((p_level, pk)) {
                    let built = if self.reaches_brick(p_level, pk) {
                        self.coarse_surface(p_level, pk, cache, mesher)?.map(Arc::new)
                    } else {
                        None
                    };
                    e.insert(built);
                }
            }
            sorted_pkeys.sort();
            let parent_arcs: Vec<Arc<SurfaceMesh>> = sorted_pkeys
                .iter()
                .filter_map(|pk| parent_surfaces.get(&(p_level, *pk)).and_then(Clone::clone))
                .collect();
            if !parent_arcs.is_empty() {
                let parent_refs: Vec<&SurfaceMesh> = parent_arcs.iter().map(Arc::as_ref).collect();
                mesh.link_parents(&parent_refs);
            }
            for axis in 0..3 {
                if !reach_shift[axis] {
                    continue;
                }
                let side_bit = rem[axis] as usize;
                let face = 2 * axis + side_bit;
                let mut pk = p_own;
                pk[axis] += step[axis];
                let nbr_key = ChunkKey::new(pk[0], pk[1], pk[2]);
                let coarse_nbr = parent_surfaces.get(&(p_level, nbr_key)).and_then(|o| o.as_deref());
                mesh.build_coarse_stitches(face, coarse_nbr);
            }
        }
        if level == 1 {
            mesh.build_finer_skirts(&centre);
        }
        Ok(Some((centre, mesh)))
    }

    /// Whether any piece, layer or edit may have matter in `boxed` (as [`Self::reaches`]) — the
    /// box of a brick as the coarse build asks it.
    #[must_use]
    pub fn reaches_brick(&self, level: u8, key: ChunkKey) -> bool {
        let boxed: Aabb = self.grid.brick_box(level, key);
        self.reaches(&boxed)
    }
}

#[cfg(test)]
impl World {
    /// A copy of this world's pieces' spec-free state with another mode: for tests that compare
    /// both rules on the same matter.
    pub(crate) fn clone_mode(&self, mode: CoarseMode) -> CoarseModeView<'_> {
        CoarseModeView { world: self, mode }
    }
}

/// A world seen through another [`CoarseMode`] (tests only).
#[cfg(test)]
pub(crate) struct CoarseModeView<'a> {
    world: &'a World,
    mode: CoarseMode,
}

#[cfg(test)]
impl CoarseModeView<'_> {
    pub(crate) fn brick(&self, level: u8, key: ChunkKey) -> Option<cav_core::voxel::world::Brick> {
        assert_eq!(self.mode, CoarseMode::AnyCover);
        let pieces = self.world.all_pieces();
        cav_core::voxel::world::brick_of_pieces(&pieces, &self.world.grid, level, key)
    }
}

#[cfg(test)]
mod tests;
