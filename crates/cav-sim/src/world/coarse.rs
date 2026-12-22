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
use cav_core::voxel::Cover;
use cav_core::voxel::coarse::mesh::{Mesher, Neighbourhood, SurfaceMesh};
use cav_core::voxel::coarse::{
    BuildOutcome, CoarseBrick, CoarseCache, CoarseSource, Probe, build_status, build_with_seed_status,
    sample_pieces,
};
use cav_core::voxel::world::{ChunkKey, Piece, Solid, WorldGrid};

use super::World;

/// Set of ancestor nodes `(to, ancestor)` above every drawn node in `drawn_set`, used by
/// [`surface_neighbour_masks`] to detect refined finer neighbours in `O(1)`.
#[must_use]
pub fn build_has_finer_set(
    drawn_set: &std::collections::HashSet<(u8, ChunkKey)>,
) -> std::collections::HashSet<(u8, ChunkKey)> {
    let mut has_finer: std::collections::HashSet<(u8, ChunkKey)> = std::collections::HashSet::default();
    for &(level, key) in drawn_set {
        for to in level + 1..super::clipmap::MAX_LEVELS {
            if !has_finer.insert((to, super::clipmap::ancestor(level, key, to))) {
                break;
            }
        }
    }
    has_finer
}

/// Computes `(coarser_27_mask, finer_27_mask, coarse_face_mask, finer_face_mask)` for a drawn smooth
/// coarse surface brick `(level, key)` against `drawn_set` (`TASK-S25-59`, `LT-6`, `B1`),
/// assuming `surface_min_level == 1` (`L1 <-> L0` skirt boundary).
/// Shared by `WorldGpu` in `cav-render` and the CPU partition topology tests.
#[must_use]
pub fn surface_neighbour_masks<S: std::hash::BuildHasher>(
    drawn_set: &std::collections::HashSet<(u8, ChunkKey), S>,
    has_finer_set: &std::collections::HashSet<(u8, ChunkKey), S>,
    level: u8,
    key: ChunkKey,
) -> (u32, u32, u8, u8) {
    surface_neighbour_masks_at(drawn_set, has_finer_set, level, key, 1)
}

/// As [`surface_neighbour_masks`], activating `finer_face_mask` skirts on `level == surface_min_level`
/// where a smooth `SurfaceArena` brick borders a finer blocky `QuadArena` brick/chunk (`LT-6`).
#[must_use]
pub fn surface_neighbour_masks_at<S: std::hash::BuildHasher>(
    drawn_set: &std::collections::HashSet<(u8, ChunkKey), S>,
    has_finer_set: &std::collections::HashSet<(u8, ChunkKey), S>,
    level: u8,
    key: ChunkKey,
    surface_min_level: u8,
) -> (u32, u32, u8, u8) {
    use cav_core::voxel::coarse::mesh::neighbour_27_bit;
    const AROUND: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];
    let holder_rel = |nk: ChunkKey| -> i8 {
        for to in level + 1..super::clipmap::MAX_LEVELS {
            if drawn_set.contains(&(to, super::clipmap::ancestor(level, nk, to))) {
                return 1;
            }
        }
        if drawn_set.contains(&(level, nk)) {
            return 0;
        }
        if has_finer_set.contains(&(level, nk)) {
            return -1;
        }
        0
    };
    let mut coarser_27 = 0u32;
    let mut finer_27 = 0u32;
    for dz in -1..=1i32 {
        for dy in -1..=1i32 {
            for dx in -1..=1i32 {
                if (dx, dy, dz) == (0, 0, 0) {
                    continue;
                }
                let nk = ChunkKey::new(key.x + i64::from(dx), key.y + i64::from(dy), key.z + i64::from(dz));
                match holder_rel(nk) {
                    1 => coarser_27 |= neighbour_27_bit([dx, dy, dz]),
                    -1 => finer_27 |= neighbour_27_bit([dx, dy, dz]),
                    _ => {}
                }
            }
        }
    }
    let mut coarse_face = 0u8;
    let mut finer_face = 0u8;
    for (f, d) in AROUND.iter().enumerate() {
        let nk = ChunkKey::new(key.x + i64::from(d[0]), key.y + i64::from(d[1]), key.z + i64::from(d[2]));
        match holder_rel(nk) {
            1 => coarse_face |= 1u8 << f,
            -1 if level == surface_min_level => finer_face |= 1u8 << f,
            _ => {}
        }
    }
    (coarser_27, finer_27, coarse_face, finer_face)
}

/// Computes the 27-neighbour `L0` finer mask for a drawn `level == 1` smooth surface brick so
/// [`SurfaceMesh::active_indices_with_pins`] emits `L1 -> L0` inward skirts across edge-diagonal
/// `L0` boundaries as well as direct face boundaries (`0` when `level != 1`).
#[must_use]
pub fn l1_finer_27_mask<S: std::hash::BuildHasher>(
    drawn_set: &std::collections::HashSet<(u8, ChunkKey), S>,
    has_finer_set: &std::collections::HashSet<(u8, ChunkKey), S>,
    level: u8,
    key: ChunkKey,
) -> u32 {
    if level != 1 {
        return 0;
    }
    use cav_core::voxel::coarse::mesh::neighbour_27_bit;
    let mut mask = 0u32;
    for dz in -1..=1i32 {
        for dy in -1..=1i32 {
            for dx in -1..=1i32 {
                if (dx, dy, dz) == (0, 0, 0) {
                    continue;
                }
                let nk = ChunkKey::new(key.x + i64::from(dx), key.y + i64::from(dy), key.z + i64::from(dz));
                if !drawn_set.contains(&(1, nk)) && has_finer_set.contains(&(1, nk)) {
                    mask |= neighbour_27_bit([dx, dy, dz]);
                }
            }
        }
    }
    mask
}

/// Cached `(parent_error_cells, unlinked SurfaceMesh)` map keyed by `(level, key)`.
pub type ParentSurfaceCache = BTreeMap<(u8, ChunkKey), Option<(f32, Arc<SurfaceMesh>)>>;

/// Bounded shared memo of `level >= 1` [`CoarseBrick`]s and unlinked parent [`SurfaceMesh`]es used
/// across worker builds of one world (`TASK-S25-59`), trimmed finest-first after each batch so peak
/// memory stays bounded.
#[derive(Default)]
pub struct CoarseSurfaceMemo {
    /// Cached `level >= 1` coarse bricks (`None` when probed/built empty).
    pub bricks: CoarseCache,
    /// Cached `(parent_error_cells, unlinked SurfaceMesh)` entries for parent bricks (`level >= 2`).
    pub parent_surfaces: ParentSurfaceCache,
}

impl CoarseSurfaceMemo {
    /// Copies cached `level >= min_level` brick `Arc`s into a worker's thread-local `CoarseCache`.
    pub fn seed_local(&self, min_level: u8, local_bricks: &mut CoarseCache) {
        for (&k, v) in self.bricks.range((min_level, ChunkKey::new(i64::MIN, i64::MIN, i64::MIN))..) {
            local_bricks.entry(k).or_insert_with(|| v.clone());
        }
    }

    /// Clones cached parent `(error_cells, SurfaceMesh)` entries for `keys` into `out`.
    pub fn seed_parents(&self, level: u8, keys: &[ChunkKey], out: &mut ParentSurfaceCache) {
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
        local_parents: ParentSurfaceCache,
        max_bricks: usize,
        max_parents: usize,
    ) {
        if max_bricks == 0 {
            self.bricks.clear();
        } else {
            for (&k, v) in local_bricks.range((1u8, ChunkKey::new(i64::MIN, i64::MIN, i64::MIN))..) {
                if v.as_ref().is_none_or(|b| b.exact) {
                    self.bricks.entry(k).or_insert_with(|| v.clone());
                }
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

    /// Exact heap bytes held by this memo (`PR-M2b` / `PR-M4` ledger accounting).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_prof::memory::btreemap_heap_bytes;
        let brick_payload: usize =
            self.bricks.values().flatten().map(|b| 16 + size_of::<CoarseBrick>() + b.resident_bytes()).sum();
        let parent_payload: usize = self
            .parent_surfaces
            .values()
            .flatten()
            .map(|(_, m)| 16 + size_of::<SurfaceMesh>() + m.heap_bytes())
            .sum();
        btreemap_heap_bytes::<(u8, ChunkKey), Option<Arc<CoarseBrick>>>(self.bricks.len())
            + brick_payload
            + btreemap_heap_bytes::<(u8, ChunkKey), Option<(f32, Arc<SurfaceMesh>)>>(
                self.parent_surfaces.len(),
            )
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
        // Every voxel sample point inside `boxed` lies at least `0.5 * subcell` inside each face,
        // so shrinking the probe box by `0.45 * subcell` safely proves air without missing any
        // real occupied sample (`LT-5`/`cut_tree` phantom-box invariance).
        let margin = 0.45 * self.world.grid.pitch / f64::from(self.world.grid.supersample.max(1));
        let inset = cav_core::Vec3::new(margin, margin, margin);
        let sample_box = Aabb::new(boxed.lo + inset, boxed.hi - inset);
        self.world.record_reach();
        // A base changes what any block holds. An edit changes only the blocks that hold an edited
        // chunk: elsewhere the pieces alone say (so a far block keeps its shortcut and spends no
        // chunk of the budget).
        let (has_override, has_occupied_override) = self.override_flags(level, key);
        if has_occupied_override {
            return Probe::Mixed;
        }
        let no_shortcut = self.world.base.is_some() || has_override;
        for (solid, material) in &self.world.solids {
            if !solid.bounds().overlaps(&sample_box) {
                continue;
            }
            match solid.cover(&sample_box) {
                Cover::Outside => {}
                Cover::Inside if !no_shortcut => return Probe::Full(*material),
                _ => return Probe::Mixed,
            }
        }
        if let Some(prefab_index) = &self.world.prefab_index
            && prefab_index.any_overlapping(&sample_box, None)
        {
            return Probe::Mixed;
        }
        if let Some(generator) = &self.world.generator {
            for solid in generator.solids() {
                if !solid.bounds().overlaps(&sample_box) {
                    continue;
                }
                match solid.probe_cover(&sample_box) {
                    Cover::Outside => {}
                    Cover::Inside if !no_shortcut => return Probe::Full(solid.material()),
                    _ => return Probe::Mixed,
                }
            }
        }
        Probe::Empty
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
        let query = world.grid.brick_box(level, key);
        let local_prefabs =
            world.prefab_index.as_ref().map(|idx| idx.local_slices(&query)).unwrap_or_default();
        let mut pieces: Vec<Piece<'_>> = Vec::with_capacity(
            world.solids.len()
                + local_prefabs.len()
                + world.generator.as_ref().map_or(0, |g| g.solids().len()),
        );
        pieces.extend(world.solids.iter().map(|(s, m)| Piece { solid: s.as_ref(), material: *m }));
        pieces.extend(local_prefabs.iter().map(|(s, m)| Piece { solid: s, material: *m }));
        if let Some(generator) = &world.generator {
            generator.push_overlapping_pieces(&query, &mut pieces);
        }
        let sampled = sample_pieces(&pieces, &world.grid, &world.densities, level, key);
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

    fn override_flags(&self, level: u8, key: ChunkKey) -> (bool, bool) {
        let overrides = self.world.overrides();
        if overrides.is_empty() {
            return (false, false);
        }
        let n = 1i128 << level;
        let lo = [key.x, key.y, key.z].map(|k| i128::from(k) * n);
        let hi_x = lo[0] + n;
        let mut any = false;
        for (c, v) in overrides.range(ChunkKey::new(lo[0] as i64, i64::MIN, i64::MIN)..) {
            let cx = i128::from(c.x);
            if cx >= hi_x {
                break;
            }
            if (lo[1]..lo[1] + n).contains(&i128::from(c.y)) && (lo[2]..lo[2] + n).contains(&i128::from(c.z))
            {
                if v.is_some() {
                    return (true, true);
                }
                any = true;
            }
        }
        (any, false)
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

    /// Chunk budget for [`Self::coarse_brick`] at `level`: `L1`..`L3` use [`COARSE_CHUNK_BUDGET`]
    /// (preserving 100% of `LT-5`/`LT-6`/`LT-12` exactness), while `L4+` uses a small exact
    /// budget (`16` chunks) when `base.is_none()` so sparse/thin features build accurately in `< 2 ms`
    /// while dense rolling terrain or forests fast-path immediately to [`sample_pieces`].
    #[must_use]
    fn coarse_chunk_budget(&self, level: u8) -> u64 {
        if self.base.is_none() && level >= 4 {
            return 16;
        }
        COARSE_CHUNK_BUDGET
    }

    /// As [`Self::coarse_brick`], returning [`BuildOutcome`] so cut evaluators distinguish a
    /// proven-empty `None` from an over-budget `sample_pieces` miss on a non-empty subtree.
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_brick_status(
        &self,
        level: u8,
        key: ChunkKey,
        cache: &mut CoarseCache,
    ) -> Result<BuildOutcome, String> {
        let mut budget = self.coarse_chunk_budget(level);
        build_status(&CoarseWorld::new(self), level, key, cache, &mut budget)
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
        Ok(self.coarse_brick_status(level, key, cache)?.brick)
    }

    /// As [`Self::coarse_brick_with_seed`], returning [`BuildOutcome`].
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_brick_with_seed_status(
        &self,
        level: u8,
        key: ChunkKey,
        seed: &CoarseCache,
        delta: &mut CoarseCache,
    ) -> Result<BuildOutcome, String> {
        let mut budget = self.coarse_chunk_budget(level);
        build_with_seed_status(&CoarseWorld::new(self), level, key, seed, delta, &mut budget)
    }

    /// Variant of [`Self::coarse_brick`] that consults a read-only `seed` cache without cloning it
    /// and writes newly built entries only into `delta`.
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_brick_with_seed(
        &self,
        level: u8,
        key: ChunkKey,
        seed: &CoarseCache,
        delta: &mut CoarseCache,
    ) -> Result<Option<Arc<CoarseBrick>>, String> {
        Ok(self.coarse_brick_with_seed_status(level, key, seed, delta)?.brick)
    }

    /// As [`Self::coarse_brick_status`], reading through a caller-supplied [`CoarseSource`].
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_brick_with_source_status(
        &self,
        source: &dyn CoarseSource,
        level: u8,
        key: ChunkKey,
        cache: &mut CoarseCache,
    ) -> Result<BuildOutcome, String> {
        let mut budget = self.coarse_chunk_budget(level);
        build_status(source, level, key, cache, &mut budget)
    }

    /// As [`Self::coarse_brick`], reading through a caller-supplied [`CoarseSource`].
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_brick_with_source(
        &self,
        source: &dyn CoarseSource,
        level: u8,
        key: ChunkKey,
        cache: &mut CoarseCache,
    ) -> Result<Option<Arc<CoarseBrick>>, String> {
        Ok(self.coarse_brick_with_source_status(source, level, key, cache)?.brick)
    }

    /// As [`Self::coarse_brick_with_seed_status`], reading through a caller-supplied [`CoarseSource`].
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_brick_with_seed_and_source_status(
        &self,
        source: &dyn CoarseSource,
        level: u8,
        key: ChunkKey,
        seed: &CoarseCache,
        delta: &mut CoarseCache,
    ) -> Result<BuildOutcome, String> {
        let mut budget = self.coarse_chunk_budget(level);
        build_with_seed_status(source, level, key, seed, delta, &mut budget)
    }

    /// As [`Self::coarse_brick_with_seed`], reading through a caller-supplied [`CoarseSource`].
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_brick_with_seed_and_source(
        &self,
        source: &dyn CoarseSource,
        level: u8,
        key: ChunkKey,
        seed: &CoarseCache,
        delta: &mut CoarseCache,
    ) -> Result<Option<Arc<CoarseBrick>>, String> {
        Ok(self.coarse_brick_with_seed_and_source_status(source, level, key, seed, delta)?.brick)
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

    /// Parent brick's quantized cut error `E_cut(P)` expressed in units of `cell_k` (`child_level`'s cell
    /// pitch): exact power-of-two ratio `to_error_units(grid, E(P)) / (Q * 2^child_level)` (`I1`).
    #[must_use]
    pub fn parent_error_cells(&self, child_level: u8, parent_brick: &CoarseBrick) -> f32 {
        let err_units = super::cut::to_error_units(&self.grid, f64::from(parent_brick.error.total()));
        let denom = (super::cut::Q as f64) * f64::from(1u32 << child_level);
        (err_units as f64 / denom) as f32
    }

    /// Builds the unlinked smooth [`SurfaceMesh`] and centre [`CoarseBrick`] of `(level, key)` using
    /// `fetch_brick` to retrieve the 27-brick neighbourhood (`TASK-S25-59`, `M4`).
    ///
    /// # Errors
    /// Propagates any chunk/brick build error from `fetch_brick`.
    pub fn build_unlinked_surface_with<F>(
        &self,
        level: u8,
        key: ChunkKey,
        mesher: &mut Mesher,
        fetch_brick: &mut F,
    ) -> Result<Option<(Arc<CoarseBrick>, SurfaceMesh)>, String>
    where
        F: FnMut(u8, ChunkKey) -> Result<Option<Arc<CoarseBrick>>, String>,
    {
        cav_prof::span!(L2, "world.coarse_surface", u32::from(level));
        let Some(centre) = fetch_brick(level, key)? else { return Ok(None) };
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
                    match fetch_brick(level, k)? {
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

    /// Single shared implementation of parent-linked smooth coarse surface construction (`M4`), used by
    /// both [`Self::coarse_surface_linked_cached`] and `cav-engine`'s `SharedCoarseMemo`:
    /// links vertices across overlapping parent bricks with exact `E_cut(P) / cell_k` morph ranges (`I1`),
    /// always fetches all 3 outer face-adjacent parent bricks so coarse open edges are stitched even when
    /// `self` has no vertices near that face (`M6`), records staircase-corner pairs (`B1`), and builds
    /// `L1 -> L0` matter-clamped skirts when `level == 1` (`LT-11`).
    ///
    /// # Errors
    /// Propagates any chunk/brick build error from `fetch_brick` or `fetch_parent`.
    pub fn build_linked_surface_with<FB, FP>(
        &self,
        level: u8,
        key: ChunkKey,
        top_level: u8,
        mesher: &mut Mesher,
        fetch_brick: &mut FB,
        fetch_parent: &mut FP,
    ) -> Result<Option<(Arc<CoarseBrick>, SurfaceMesh)>, String>
    where
        FB: FnMut(u8, ChunkKey) -> Result<Option<Arc<CoarseBrick>>, String>,
        FP: FnMut(u8, ChunkKey, &mut Mesher, &mut FB) -> Result<Option<(f32, Arc<SurfaceMesh>)>, String>,
    {
        self.build_linked_surface_with_skirts(
            level,
            key,
            top_level,
            level == 1,
            mesher,
            fetch_brick,
            fetch_parent,
        )
    }

    /// As [`Self::build_linked_surface_with`], explicitly controlling whether `finer_skirts` are
    /// built on this `SurfaceMesh` (`true` at `level == surface_min_level` to seal the
    /// smooth-to-blocky boundary).
    ///
    /// # Errors
    /// Propagates any chunk/brick build error from `fetch_brick` or `fetch_parent`.
    #[allow(clippy::too_many_arguments)]
    pub fn build_linked_surface_with_skirts<FB, FP>(
        &self,
        level: u8,
        key: ChunkKey,
        top_level: u8,
        build_skirts: bool,
        mesher: &mut Mesher,
        fetch_brick: &mut FB,
        fetch_parent: &mut FP,
    ) -> Result<Option<(Arc<CoarseBrick>, SurfaceMesh)>, String>
    where
        FB: FnMut(u8, ChunkKey) -> Result<Option<Arc<CoarseBrick>>, String>,
        FP: FnMut(u8, ChunkKey, &mut Mesher, &mut FB) -> Result<Option<(f32, Arc<SurfaceMesh>)>, String>,
    {
        let (centre, mut mesh) = if level >= 2 {
            let Some((_, unlinked)) = fetch_parent(level, key, mesher, fetch_brick)? else {
                return Ok(None);
            };
            let Some(centre) = fetch_brick(level, key)? else {
                return Ok(None);
            };
            (centre, (*unlinked).clone())
        } else {
            let Some(pair) = self.build_unlinked_surface_with(level, key, mesher, fetch_brick)? else {
                return Ok(None);
            };
            pair
        };
        if level < top_level {
            let c = [key.x, key.y, key.z];
            let p_own = c.map(|v| v.div_euclid(2));
            let rem = c.map(|v| v.rem_euclid(2));
            let reach_shift: [bool; 3] = std::array::from_fn(|a| {
                mesh.vertices
                    .iter()
                    .chain(&mesh.extra_vertices)
                    .any(|v| if rem[a] == 0 { v.cell[a] <= 2 } else { v.cell[a] >= 29 })
            });
            let step = rem.map(|r| if r == 0 { -1 } else { 1 });
            let mut pkeys: Vec<ChunkKey> = Vec::with_capacity(12);
            pkeys.push(ChunkKey::new(p_own[0], p_own[1], p_own[2]));
            // Always include the 3 outer face-adjacent parent keys so `build_coarse_stitches` closes
            // coarse open edges even when `self` has no fine vertices near that face (`M6`).
            for axis in 0..3 {
                let mut pk = p_own;
                pk[axis] += step[axis];
                pkeys.push(ChunkKey::new(pk[0], pk[1], pk[2]));
            }
            for dz in 0..=i64::from(reach_shift[2]) {
                for dy in 0..=i64::from(reach_shift[1]) {
                    for dx in 0..=i64::from(reach_shift[0]) {
                        pkeys.push(ChunkKey::new(
                            p_own[0] + dx * step[0],
                            p_own[1] + dy * step[1],
                            p_own[2] + dz * step[2],
                        ));
                    }
                }
            }
            pkeys.sort_unstable();
            pkeys.dedup();
            let p_level = level + 1;
            let mut local_parents: Vec<(ChunkKey, f32, Arc<SurfaceMesh>)> =
                Vec::with_capacity(pkeys.len() + 3);
            for pk in pkeys {
                if self.reaches_brick(p_level, pk)
                    && let Some((err_cells, pm)) = fetch_parent(p_level, pk, mesher, fetch_brick)?
                {
                    local_parents.push((pk, err_cells, pm));
                }
            }
            for axis in 0..3 {
                let side_bit = rem[axis] as usize;
                let face_opp = 2 * axis + (1 - side_bit);
                let (b, c_ax) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut pk = p_own;
                pk[axis] += step[axis];
                let nbr_key = ChunkKey::new(pk[0], pk[1], pk[2]);
                let (mut near_b, mut near_c) = (reach_shift[b], reach_shift[c_ax]);
                if let Some((_, _, pm)) = local_parents.iter().find(|(k, _, _)| *k == nbr_key) {
                    for (j0, j1) in pm.open_face_edges(face_opp) {
                        for j in [j0, j1] {
                            let cv = pm.vertex_at(j);
                            if if rem[b] == 0 { cv.cell[b] <= 1 } else { cv.cell[b] >= 30 } {
                                near_b = true;
                            }
                            if if rem[c_ax] == 0 { cv.cell[c_ax] <= 1 } else { cv.cell[c_ax] >= 30 } {
                                near_c = true;
                            }
                        }
                    }
                }
                for db in 0..=i64::from(near_b) {
                    for dc in 0..=i64::from(near_c) {
                        if (db, dc) == (0, 0) {
                            continue;
                        }
                        let mut epk = pk;
                        epk[b] += db * step[b];
                        epk[c_ax] += dc * step[c_ax];
                        let ek = ChunkKey::new(epk[0], epk[1], epk[2]);
                        if !local_parents.iter().any(|(k, _, _)| *k == ek)
                            && self.reaches_brick(p_level, ek)
                            && let Some((err_cells, pm)) = fetch_parent(p_level, ek, mesher, fetch_brick)?
                        {
                            local_parents.push((ek, err_cells, pm));
                        }
                    }
                }
            }
            local_parents.sort_unstable_by_key(|(k, _, _)| *k);
            if !local_parents.is_empty() {
                let parent_refs: Vec<(ChunkKey, f32, Option<&SurfaceMesh>)> = local_parents
                    .iter()
                    .map(|(pk, err_cells, pm)| (*pk, *err_cells, Some(pm.as_ref())))
                    .collect();
                mesh.link_parents_with_errors(&parent_refs);
            }
            for axis in 0..3 {
                let side_bit = rem[axis] as usize;
                let face = 2 * axis + side_bit;
                let (b, c_ax) = ((axis + 1) % 3, (axis + 2) % 3);
                let mut pk = p_own;
                pk[axis] += step[axis];
                let nbr_key = ChunkKey::new(pk[0], pk[1], pk[2]);
                let coarse_nbr =
                    local_parents.iter().find(|(k, _, _)| *k == nbr_key).map(|(_, _, pm)| pm.as_ref());
                let mut extra_coarse: Vec<&SurfaceMesh> = Vec::with_capacity(3);
                for db in 0..=1i64 {
                    for dc in 0..=1i64 {
                        if (db, dc) == (0, 0) {
                            continue;
                        }
                        let mut epk = pk;
                        epk[b] += db * step[b];
                        epk[c_ax] += dc * step[c_ax];
                        let ek = ChunkKey::new(epk[0], epk[1], epk[2]);
                        if let Some((_, _, pm)) = local_parents.iter().find(|(k, _, _)| *k == ek) {
                            extra_coarse.push(pm.as_ref());
                        }
                    }
                }
                mesh.build_coarse_stitches_with_neighbours(face, coarse_nbr, &extra_coarse);
            }
        }
        if build_skirts {
            mesh.build_finer_skirts(&centre);
        }
        Ok(Some((centre, mesh)))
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
        self.build_unlinked_surface_with(level, key, mesher, &mut |lvl, k| self.coarse_brick(lvl, k, cache))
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

    /// Cached worker entry point for [`Self::coarse_surface_linked`], delegating to
    /// [`Self::build_linked_surface_with`] (`M4`).
    ///
    /// # Errors
    /// When a chunk cannot be made (its caps).
    pub fn coarse_surface_linked_cached(
        &self,
        level: u8,
        key: ChunkKey,
        cache: &mut CoarseCache,
        parent_surfaces: &mut ParentSurfaceCache,
        mesher: &mut Mesher,
    ) -> Result<Option<(Arc<CoarseBrick>, SurfaceMesh)>, String> {
        let top_level = super::cut::WorldCut::new(self).map_or(0, |w| super::cut::CutSource::top_level(&w));
        let mut fetch_brick = |lvl: u8, k: ChunkKey| -> Result<Option<Arc<CoarseBrick>>, String> {
            if let Some(hit) = cache.get(&(lvl, k)) {
                return Ok(hit.clone());
            }
            let mut local_cache = CoarseCache::new();
            if lvl == 2 {
                for octant in 0..8i64 {
                    let ck = ChunkKey::new(
                        2 * k.x + (octant & 1),
                        2 * k.y + ((octant >> 1) & 1),
                        2 * k.z + ((octant >> 2) & 1),
                    );
                    if let Some(child) = cache.get(&(1, ck)) {
                        local_cache.insert((1, ck), child.clone());
                    }
                }
            }
            let built = self.coarse_brick(lvl, k, &mut local_cache)?;
            for (&ck, cv) in local_cache.range((1u8, ChunkKey::new(i64::MIN, i64::MIN, i64::MIN))..) {
                if ck != (lvl, k) && cv.as_ref().is_none_or(|b| b.exact) {
                    cache.entry(ck).or_insert_with(|| cv.clone());
                }
            }
            cache.insert((lvl, k), built.clone());
            Ok(built)
        };
        let mut fetch_parent =
            |p_level: u8,
             pk: ChunkKey,
             m: &mut Mesher,
             fb: &mut dyn FnMut(u8, ChunkKey) -> Result<Option<Arc<CoarseBrick>>, String>|
             -> Result<Option<(f32, Arc<SurfaceMesh>)>, String> {
                if let Some(hit) = parent_surfaces.get(&(p_level, pk)) {
                    return Ok(hit.clone());
                }
                let built = self
                    .build_unlinked_surface_with(p_level, pk, m, &mut |l, k| fb(l, k))?
                    .map(|(pb, sm)| (self.parent_error_cells(p_level - 1, &pb), Arc::new(sm)));
                parent_surfaces.insert((p_level, pk), built.clone());
                Ok(built)
            };
        self.build_linked_surface_with(
            level,
            key,
            top_level,
            mesher,
            &mut fetch_brick,
            &mut |p_level, pk, m, fb| fetch_parent(p_level, pk, m, fb),
        )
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
