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

use std::sync::Arc;

use cav_core::voxel::Aabb;
use cav_core::voxel::coarse::mesh::{Mesher, Neighbourhood, SurfaceMesh};
use cav_core::voxel::coarse::{
    CoarseBrick, CoarseCache, CoarseSource, Probe, build, probe_pieces, sample_pieces,
};
use cav_core::voxel::world::{ChunkKey, WorldGrid};

use super::World;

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

    fn chunks_batch(&self, keys: &[ChunkKey]) -> Result<Vec<Option<CoarseBrick>>, String> {
        if keys.len() <= 1 {
            return keys.iter().map(|&k| self.chunk(k)).collect();
        }
        let threads = crate::read::threads().min(keys.len());
        if threads <= 1 {
            return keys.iter().map(|&k| self.chunk(k)).collect();
        }
        crate::pool::map(threads, keys.len(), &|i| self.chunk(keys[i])).into_iter().collect()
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
        cav_prof::span!(L2, "world.coarse_surface", u32::from(level));
        let Some(centre) = self.coarse_brick(level, key, cache)? else { return Ok(None) };
        let mut around: Vec<([i32; 3], Arc<CoarseBrick>)> = Vec::with_capacity(26);
        for dz in -1..=1i32 {
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    if (dx, dy, dz) == (0, 0, 0) {
                        continue;
                    }
                    let k =
                        ChunkKey::new(key.x + i64::from(dx), key.y + i64::from(dy), key.z + i64::from(dz));
                    if let Some(b) = self.coarse_brick(level, k, cache)? {
                        around.push(([dx, dy, dz], b));
                    }
                }
            }
        }
        let mut hood = Neighbourhood::alone(&centre);
        for (d, b) in &around {
            hood = hood.with(*d, b);
        }
        Ok(Some(mesher.mesh(&hood, &self.colours)))
    }

    /// As [`Self::coarse_surface`] with every vertex linked to its parent's: the brick one level up that
    /// holds this one is meshed too ([`SurfaceMesh::link_parent`]). A vertex whose parent cell holds no
    /// surface is flagged [`cav_core::voxel::coarse::mesh::FLAG_NO_PARENT`].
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
        let Some(mut mesh) = self.coarse_surface(level, key, cache, mesher)? else { return Ok(None) };
        let parent_key = ChunkKey::new(key.x.div_euclid(2), key.y.div_euclid(2), key.z.div_euclid(2));
        if let Some(parent) = self.coarse_surface(level + 1, parent_key, cache, mesher)? {
            mesh.link_parent(&parent);
        }
        Ok(Some(mesh))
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
