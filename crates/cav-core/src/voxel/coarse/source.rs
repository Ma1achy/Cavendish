//! Making coarse bricks from a world's matter: the recursion, its memo and its work budget.
//!
//! A [`CoarseSource`] says what a block is without making it ([`Probe`]), makes a finest chunk's
//! brick, and estimates a brick by sampling when the exact build would cost too much. [`build`]
//! recurses over the octree of bricks: a block that is empty is skipped, one wholly inside a piece
//! is a [`CoarseBrick::uniform`], a mixed one is the mean of its eight children's bricks, down to
//! the chunks. So the work goes as the surface, not the volume, and every number is the bottom-up
//! sum the octree's `Summary` is. [`PieceSource`] is the source for pieces alone (the tests'
//! and the plain world's); `cav-sim`'s `World` has its own, which adds recipe layers, base and
//! edits.

use std::collections::BTreeMap;
use std::sync::Arc;

use super::{CELLS, CoarseBrick, CoarseError, cell_of};
use crate::Vec3;
use crate::voxel::Aabb;
use crate::voxel::shape::Cover;
use crate::voxel::world::{ChunkKey, Piece, WorldGrid, voxelise_chunk};

/// What a block of the world is, found without making its chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    /// No matter in it.
    Empty,
    /// Wholly one material (index into the world's).
    Full(u8),
    /// Anything else: it must be made from its children.
    Mixed,
}

/// Where coarse bricks come from. Frames and units are the world's.
pub trait CoarseSource {
    /// The world's grid.
    fn grid(&self) -> &WorldGrid;
    /// Each material's density, kg/m³.
    fn densities(&self) -> &[f64];
    /// Each material's sRGB colour.
    fn colours(&self) -> &[[u8; 3]];
    /// What block `key` of `level` is (a conservative, cheap test).
    fn probe(&self, level: u8, key: ChunkKey) -> Probe;
    /// The level-0 brick of chunk `key`, `None` when it holds nothing.
    ///
    /// # Errors
    /// When making the chunk passes its caps.
    fn chunk(&self, key: ChunkKey) -> Result<Option<CoarseBrick>, String>;
    /// An estimate of brick `key` of `level` made without its chunks (the sampled fallback), `None`
    /// when it holds nothing. Its `exact` is false.
    fn sample(&self, level: u8, key: ChunkKey) -> Option<CoarseBrick>;
}

/// Bricks already made, by level and key, so a pyramid is built once.
pub type CoarseCache = BTreeMap<(u8, ChunkKey), Option<Arc<CoarseBrick>>>;

/// Brick `key` of `level` from `source`, using and filling `cache`. `budget` is how many chunks it
/// may still make: a block under it that would pass the budget is estimated by
/// [`CoarseSource::sample`] instead (its brick has `exact` false, and so has every brick above it).
///
/// # Errors
/// When a chunk cannot be made.
pub fn build(
    source: &dyn CoarseSource,
    level: u8,
    key: ChunkKey,
    cache: &mut CoarseCache,
    budget: &mut u64,
) -> Result<Option<Arc<CoarseBrick>>, String> {
    if let Some(hit) = cache.get(&(level, key)) {
        return Ok(hit.clone());
    }
    let made = build_uncached(source, level, key, cache, budget)?;
    cache.insert((level, key), made.clone());
    Ok(made)
}

fn build_uncached(
    source: &dyn CoarseSource,
    level: u8,
    key: ChunkKey,
    cache: &mut CoarseCache,
    budget: &mut u64,
) -> Result<Option<Arc<CoarseBrick>>, String> {
    let grid = source.grid();
    match source.probe(level, key) {
        Probe::Empty => return Ok(None),
        Probe::Full(m) => {
            let density = source.densities().get(usize::from(m)).copied().unwrap_or(0.0);
            return Ok(Some(Arc::new(CoarseBrick::uniform(level, key, grid, m, density))));
        }
        Probe::Mixed => {}
    }
    if level == 0 {
        if *budget == 0 {
            return Ok(source.sample(0, key).map(Arc::new));
        }
        *budget -= 1;
        return Ok(source.chunk(key)?.map(Arc::new));
    }
    // The chunks under a block are at most 8^level; the surface's share is far fewer, but only
    // making them says. A budget that runs out part-way leaves the rest to the sample.
    if *budget == 0 {
        return Ok(source.sample(level, key).map(Arc::new));
    }
    let mut children: Vec<Option<Arc<CoarseBrick>>> = Vec::with_capacity(8);
    for octant in 0..8i64 {
        let ck = ChunkKey::new(
            2 * key.x + (octant & 1),
            2 * key.y + (octant >> 1 & 1),
            2 * key.z + (octant >> 2 & 1),
        );
        children.push(build(source, level - 1, ck, cache, budget)?);
    }
    let refs: [Option<&CoarseBrick>; 8] = std::array::from_fn(|o| children[o].as_deref());
    Ok(CoarseBrick::of_children(level, key, &refs, grid, source.colours()).map(Arc::new))
}

/// The pieces of a plain world as a source: no recipe, base or edits.
pub struct PieceSource<'a> {
    /// The pieces, in precedence order.
    pub pieces: &'a [Piece<'a>],
    /// The grid.
    pub grid: WorldGrid,
    /// Densities, kg/m³, by material.
    pub densities: &'a [f64],
    /// Colours, sRGB, by material.
    pub colours: &'a [[u8; 3]],
}

/// Sample points along each side of a cell in [`sample_pieces`]: the midpoints of an axis-aligned
/// plane's layers are then right to `1 / (2 · 8)` of a cell in height (an oblique plane's
/// fraction has no bound proved here; the sampled mass was within 2 % of the exact on a hill).
pub const SAMPLES: usize = 8;

impl CoarseSource for PieceSource<'_> {
    fn grid(&self) -> &WorldGrid {
        &self.grid
    }

    fn densities(&self) -> &[f64] {
        self.densities
    }

    fn colours(&self) -> &[[u8; 3]] {
        self.colours
    }

    fn probe(&self, level: u8, key: ChunkKey) -> Probe {
        probe_pieces(self.pieces, &self.grid.brick_box(level, key))
    }

    fn chunk(&self, key: ChunkKey) -> Result<Option<CoarseBrick>, String> {
        let chunk = voxelise_chunk(self.pieces, &self.grid, key).map_err(|e| e.0)?;
        Ok(chunk.map(|c| CoarseBrick::of_chunk(&c, &self.grid, self.densities)))
    }

    fn sample(&self, level: u8, key: ChunkKey) -> Option<CoarseBrick> {
        sample_pieces(self.pieces, &self.grid, self.densities, level, key)
    }
}

/// What `boxed` is to `pieces`, as the voxeliser reads it: nothing reaches it, the first piece
/// that reaches it holds all of it, or something else.
#[must_use]
pub fn probe_pieces(pieces: &[Piece<'_>], boxed: &Aabb) -> Probe {
    let mut first = None;
    for piece in pieces {
        match piece.solid.cover(boxed) {
            Cover::Outside => {}
            Cover::Inside if first.is_none() => return Probe::Full(piece.material),
            _ => first = Some(piece.material),
        }
    }
    if first.is_some() { Probe::Mixed } else { Probe::Empty }
}

/// A brick estimated from the pieces alone: each cell is wholly in, wholly out, or its fraction is
/// found from [`SAMPLES`]³ midpoint tests. Mass is `f · volume · density` of the first piece
/// holding the most of its samples. **It sees only the pieces:** not edits (a caller patches them
/// in with [`CoarseBrick::apply_fine_delta`]) and not a base. Its `error.geometry` and
/// `appearance` are one cell: a claim, neither measured nor bounded.
#[must_use]
pub fn sample_pieces(
    pieces: &[Piece<'_>],
    grid: &WorldGrid,
    densities: &[f64],
    level: u8,
    key: ChunkKey,
) -> Option<CoarseBrick> {
    let boxed = grid.brick_box(level, key);
    let near: Vec<Piece<'_>> = pieces.iter().copied().filter(|p| p.solid.bounds().overlaps(&boxed)).collect();
    if near.is_empty() {
        return None;
    }
    let cell = grid.pitch * f64::from(1u32 << level);
    let mut brick = CoarseBrick::empty(level, key);
    brick.exact = false;
    let mut any = false;
    for i in 0..CELLS {
        let [x, y, z] = cell_of(i);
        let lo = boxed.lo + Vec3::new(x as f64, y as f64, z as f64) * cell;
        let cell_box = Aabb::new(lo, lo + Vec3::new(cell, cell, cell));
        let (f, m) = match probe_pieces(&near, &cell_box) {
            Probe::Empty => continue,
            Probe::Full(m) => (1.0, m),
            Probe::Mixed => {
                let mut inside = 0u32;
                let mut tally = [0u32; 256];
                let step = cell / SAMPLES as f64;
                for c in 0..SAMPLES {
                    for b in 0..SAMPLES {
                        for a in 0..SAMPLES {
                            let p = lo + Vec3::new(a as f64 + 0.5, b as f64 + 0.5, c as f64 + 0.5) * step;
                            if let Some(piece) = near.iter().find(|piece| piece.solid.contains(p)) {
                                inside += 1;
                                tally[usize::from(piece.material)] += 1;
                            }
                        }
                    }
                }
                if inside == 0 {
                    continue;
                }
                let m = (0..256).fold(0, |b, m| if tally[m] > tally[b] { m } else { b }) as u8;
                (f64::from(inside) / (SAMPLES * SAMPLES * SAMPLES) as f64, m)
            }
        };
        any = true;
        brick.fraction[i] = f as f32;
        brick.material[i] = m;
        let density = densities.get(usize::from(m)).copied().unwrap_or(0.0);
        brick.mass[i] = f * cell * cell * cell * density;
    }
    if !any {
        return None;
    }
    brick.compute_normals();
    brick.own_quadrics();
    brick.error =
        CoarseError { geometry: cell as f32, swap: cell as f32, appearance: cell as f32, children: 0.0 };
    Some(brick)
}
