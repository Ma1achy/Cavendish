//! The world's far field as coarse matter (S25, `TASK-S25-56`; `docs/research/lod-transitions.md`).
//!
//! [`World::coarse_brick`] makes a far brick from the finest chunks' occupancy fractions, so a
//! coarse cell holds the mean of its children and its mass is the mass the gravity read uses for
//! the same octree node ([`cav_core::voxel::coarse`]); [`CoarseMode::AnyCover`] is the old rule
//! (a cell is occupied when any piece reaches it) is [`CoarseMode::AnyCover`], still what the march is given by default, and the control arm; [`CoarseMode::Fraction`] gives the march the cells at fraction ≥ 0.5.
//! One cut description: the read's `Octree` node `(level, key)` and the brick `(level, key)` are
//! the same cube of matter, and `Σ mass` of the brick equals the node's `Summary.mass` to
//! rounding for every exact brick.
//!
//! Where the exact build would make more than [`COARSE_CHUNK_BUDGET`] chunks the brick is
//! estimated by sampling the pieces ([`cav_core::voxel::coarse::sample_pieces`]) and marked
//! `exact: false`; the draw is the same, the mass is not tied to the octree.

use std::sync::Arc;

use cav_core::voxel::Aabb;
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
        // Edits and a base change what a block holds; only the pieces alone are shortcut.
        if !self.world.overrides().is_empty() || self.world.base.is_some() {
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
        sample_pieces(&self.world.all_pieces(), &self.world.grid, &self.world.densities, level, key)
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
