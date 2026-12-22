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

use super::{CoarseBrick, CoarseError};
use crate::Vec3;
use crate::voxel::Aabb;
use crate::voxel::shape::Cover;
use crate::voxel::world::{ChunkKey, Piece, Solid, WorldGrid, voxelise_chunk};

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
    /// Builds a batch of level-0 chunks in the same order as `keys`.
    ///
    /// # Errors
    /// When any chunk passes its caps.
    fn chunks_batch(&self, keys: &[ChunkKey]) -> Result<Vec<Option<CoarseBrick>>, String> {
        keys.iter().map(|&k| self.chunk(k)).collect()
    }
    /// An estimate of brick `key` of `level` made without its chunks (the sampled fallback), `None`
    /// when it holds nothing. Its `exact` is false.
    fn sample(&self, level: u8, key: ChunkKey) -> Option<CoarseBrick>;
}

/// Bricks already made, by level and key, so a pyramid is built once.
pub type CoarseCache = BTreeMap<(u8, ChunkKey), Option<Arc<CoarseBrick>>>;

/// Result of [`build_status`] / [`build_with_seed_status`]: the coarse brick (if non-empty) and
/// whether the build remained exact (`false` if the chunk budget ran out and [`CoarseSource::sample`]
/// was used, including when the coarse sample found no occupied sample points under a mixed node).
#[derive(Clone, Debug)]
pub struct BuildOutcome {
    /// Built brick, or `None` when empty or missed by a coarse sample.
    pub brick: Option<Arc<CoarseBrick>>,
    /// `true` when proven exact down to chunks/probes; `false` when [`CoarseSource::sample`] ran.
    pub exact: bool,
}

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
    Ok(build_status(source, level, key, cache, budget)?.brick)
}

/// As [`build`], returning [`BuildOutcome`] so callers distinguish a proven-empty `None` from an
/// over-budget [`CoarseSource::sample`] miss on a `Probe::Mixed` subtree.
///
/// # Errors
/// When a chunk cannot be made.
pub fn build_status(
    source: &dyn CoarseSource,
    level: u8,
    key: ChunkKey,
    cache: &mut CoarseCache,
    budget: &mut u64,
) -> Result<BuildOutcome, String> {
    static EMPTY: CoarseCache = CoarseCache::new();
    build_with_seed_status(source, level, key, &EMPTY, cache, budget)
}

/// Variant of [`build`] that checks an immutable `seed` snapshot before inserting newly built bricks
/// into `delta`, avoiding per-worker clones of `seed` during parallel batches.
///
/// # Errors
/// When a chunk cannot be made.
pub fn build_with_seed(
    source: &dyn CoarseSource,
    level: u8,
    key: ChunkKey,
    seed: &CoarseCache,
    delta: &mut CoarseCache,
    budget: &mut u64,
) -> Result<Option<Arc<CoarseBrick>>, String> {
    Ok(build_with_seed_status(source, level, key, seed, delta, budget)?.brick)
}

/// As [`build_with_seed`], returning [`BuildOutcome`] and skipping caching `None` when a sampled
/// fallback missed under a `Probe::Mixed` subtree (`exact == false`).
///
/// # Errors
/// When a chunk cannot be made.
pub fn build_with_seed_status(
    source: &dyn CoarseSource,
    level: u8,
    key: ChunkKey,
    seed: &CoarseCache,
    delta: &mut CoarseCache,
    budget: &mut u64,
) -> Result<BuildOutcome, String> {
    if let Some(hit) = seed.get(&(level, key)).or_else(|| delta.get(&(level, key))) {
        let exact = hit.as_ref().is_none_or(|b| b.exact);
        return Ok(BuildOutcome { brick: hit.clone(), exact });
    }
    let made = build_uncached(source, level, key, seed, delta, budget)?;
    if made.brick.is_some() || made.exact {
        delta.insert((level, key), made.brick.clone());
    }
    Ok(made)
}

/// Returns `true` when building `(level, key)`'s already-known `Probe::Mixed` children would visit
/// more than `limit` uncached `Probe::Mixed` level-0 chunks, avoiding voxelising `limit` full
/// chunks before falling back to [`CoarseSource::sample`].
fn exceeds_chunk_budget_children(
    source: &dyn CoarseSource,
    level: u8,
    key: ChunkKey,
    seed: &CoarseCache,
    delta: &CoarseCache,
    limit: u64,
) -> bool {
    if limit == 0 {
        return true;
    }
    debug_assert!(level > 0);
    let mut count = 0u64;
    let mut stack = Vec::with_capacity(64);
    for octant in 0..8i64 {
        stack.push((
            level - 1,
            ChunkKey::new(
                2 * key.x + (octant & 1),
                2 * key.y + ((octant >> 1) & 1),
                2 * key.z + ((octant >> 2) & 1),
            ),
        ));
    }
    while let Some((lvl, k)) = stack.pop() {
        if seed.contains_key(&(lvl, k)) || delta.contains_key(&(lvl, k)) {
            continue;
        }
        if source.probe(lvl, k) != Probe::Mixed {
            continue;
        }
        if lvl == 0 {
            count += 1;
            if count > limit {
                return true;
            }
        } else {
            for octant in 0..8i64 {
                stack.push((
                    lvl - 1,
                    ChunkKey::new(
                        2 * k.x + (octant & 1),
                        2 * k.y + ((octant >> 1) & 1),
                        2 * k.z + ((octant >> 2) & 1),
                    ),
                ));
            }
        }
    }
    false
}

fn build_uncached(
    source: &dyn CoarseSource,
    level: u8,
    key: ChunkKey,
    seed: &CoarseCache,
    delta: &mut CoarseCache,
    budget: &mut u64,
) -> Result<BuildOutcome, String> {
    let grid = source.grid();
    match source.probe(level, key) {
        Probe::Empty => return Ok(BuildOutcome { brick: None, exact: true }),
        Probe::Full(m) => {
            let density = source.densities().get(usize::from(m)).copied().unwrap_or(0.0);
            return Ok(BuildOutcome {
                brick: Some(Arc::new(CoarseBrick::uniform(level, key, grid, m, density))),
                exact: true,
            });
        }
        Probe::Mixed => {}
    }
    if level == 0 {
        if *budget == 0 {
            return Ok(BuildOutcome { brick: source.sample(0, key).map(Arc::new), exact: false });
        }
        *budget -= 1;
        return Ok(BuildOutcome { brick: source.chunk(key)?.map(Arc::new), exact: true });
    }
    // The chunks under a block are at most 8^level; the surface's share is far fewer, but only
    // making them says. A budget that runs out part-way leaves the rest to the sample.
    let max_chunks = 1u64.checked_shl(3 * u32::from(level)).unwrap_or(u64::MAX);
    if *budget == 0
        || (level >= 3
            && *budget < max_chunks
            && exceeds_chunk_budget_children(source, level, key, seed, delta, *budget))
    {
        *budget = 0;
        return Ok(BuildOutcome { brick: source.sample(level, key).map(Arc::new), exact: false });
    }
    if level == 1 {
        let mut children: [Option<Arc<CoarseBrick>>; 8] = Default::default();
        let mut mixed_octants: Vec<(usize, ChunkKey)> = Vec::with_capacity(8);
        let mut all_exact = true;
        for (octant, child) in children.iter_mut().enumerate() {
            let ck = ChunkKey::new(
                2 * key.x + (octant as i64 & 1),
                2 * key.y + ((octant as i64 >> 1) & 1),
                2 * key.z + ((octant as i64 >> 2) & 1),
            );
            if let Some(hit) = seed.get(&(0, ck)).or_else(|| delta.get(&(0, ck))) {
                all_exact &= hit.as_ref().is_none_or(|b| b.exact);
                *child = hit.clone();
            } else {
                match source.probe(0, ck) {
                    Probe::Empty => {
                        delta.insert((0, ck), None);
                    }
                    Probe::Full(m) => {
                        let density = source.densities().get(usize::from(m)).copied().unwrap_or(0.0);
                        let b = Arc::new(CoarseBrick::uniform(0, ck, grid, m, density));
                        delta.insert((0, ck), Some(Arc::clone(&b)));
                        *child = Some(b);
                    }
                    Probe::Mixed => mixed_octants.push((octant, ck)),
                }
            }
        }
        if mixed_octants.len() > 1 && *budget >= mixed_octants.len() as u64 {
            let keys: Vec<ChunkKey> = mixed_octants.iter().map(|&(_, ck)| ck).collect();
            let bricks = source.chunks_batch(&keys)?;
            *budget -= mixed_octants.len() as u64;
            for ((octant, ck), made) in mixed_octants.into_iter().zip(bricks) {
                let arc = made.map(Arc::new);
                delta.insert((0, ck), arc.clone());
                children[octant] = arc;
            }
        } else {
            for (octant, ck) in mixed_octants {
                let (made, exact) = if *budget == 0 {
                    (source.sample(0, ck).map(Arc::new), false)
                } else {
                    *budget -= 1;
                    (source.chunk(ck)?.map(Arc::new), true)
                };
                all_exact &= exact;
                if made.is_some() || exact {
                    delta.insert((0, ck), made.clone());
                }
                children[octant] = made;
            }
        }
        let refs: [Option<&CoarseBrick>; 8] = std::array::from_fn(|o| children[o].as_deref());
        let brick = CoarseBrick::of_children(level, key, &refs, grid, source.colours()).map(|mut b| {
            b.exact &= all_exact;
            Arc::new(b)
        });
        return Ok(BuildOutcome { brick, exact: all_exact });
    }
    let mut children: Vec<Option<Arc<CoarseBrick>>> = Vec::with_capacity(8);
    let mut all_exact = true;
    for octant in 0..8i64 {
        let ck = ChunkKey::new(
            2 * key.x + (octant & 1),
            2 * key.y + (octant >> 1 & 1),
            2 * key.z + (octant >> 2 & 1),
        );
        let child_out = build_with_seed_status(source, level - 1, ck, seed, delta, budget)?;
        all_exact &= child_out.exact;
        children.push(child_out.brick);
    }
    let refs: [Option<&CoarseBrick>; 8] = std::array::from_fn(|o| children[o].as_deref());
    let brick = CoarseBrick::of_children(level, key, &refs, grid, source.colours()).map(|mut b| {
        b.exact &= all_exact;
        Arc::new(b)
    });
    Ok(BuildOutcome { brick, exact: all_exact })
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
    for piece in pieces {
        match piece.solid.cover(boxed) {
            Cover::Outside => {}
            Cover::Inside => return Probe::Full(piece.material),
            Cover::Mixed => return Probe::Mixed,
        }
    }
    Probe::Empty
}

#[derive(Clone, Copy)]
struct SampleMip {
    bot_min: f64,
    bot_max: f64,
    top_min: f64,
    top_max: f64,
    any_in: bool,
    all_in: bool,
}

impl SampleMip {
    const EMPTY: Self = Self {
        bot_min: f64::INFINITY,
        bot_max: f64::NEG_INFINITY,
        top_min: f64::INFINITY,
        top_max: f64::NEG_INFINITY,
        any_in: false,
        all_in: true,
    };

    fn merge(a: Self, b: Self) -> Self {
        Self {
            bot_min: a.bot_min.min(b.bot_min),
            bot_max: a.bot_max.max(b.bot_max),
            top_min: a.top_min.min(b.top_min),
            top_max: a.top_max.max(b.top_max),
            any_in: a.any_in || b.any_in,
            all_in: a.all_in && b.all_in,
        }
    }

    #[inline]
    fn cover(&self, z_lo: f64, z_hi: f64) -> Cover {
        if !self.any_in || z_lo > self.top_max || z_hi < self.bot_min {
            Cover::Outside
        } else if self.all_in && z_lo >= self.bot_max && z_hi <= self.top_min {
            Cover::Inside
        } else {
            Cover::Mixed
        }
    }
}

struct SampleBlock4 {
    cols: usize,
    cols_data: Vec<(f64, f64)>,
    m0: [SampleMip; 16],
    m1: [SampleMip; 4],
    m2: SampleMip,
}

impl SampleBlock4 {
    fn from_cols(k: usize, cols: usize, cols_data: Vec<(f64, f64)>) -> Self {
        let mut m0 = [SampleMip::EMPTY; 16];
        for ly in 0..4usize {
            for lx in 0..4usize {
                let mut m = SampleMip::EMPTY;
                for b in 0..k {
                    let row = (ly * k + b) * cols;
                    for a in 0..k {
                        let (bot, top) = cols_data[row + lx * k + a];
                        if bot <= top {
                            m.any_in = true;
                            m.bot_min = m.bot_min.min(bot);
                            m.bot_max = m.bot_max.max(bot);
                            m.top_min = m.top_min.min(top);
                            m.top_max = m.top_max.max(top);
                        } else {
                            m.all_in = false;
                        }
                    }
                }
                m0[ly * 4 + lx] = m;
            }
        }
        let mut m1 = [SampleMip::EMPTY; 4];
        for y in 0..2usize {
            for x in 0..2usize {
                let r0 = (2 * y) * 4 + 2 * x;
                let r1 = (2 * y + 1) * 4 + 2 * x;
                m1[y * 2 + x] = SampleMip::merge(
                    SampleMip::merge(m0[r0], m0[r0 + 1]),
                    SampleMip::merge(m0[r1], m0[r1 + 1]),
                );
            }
        }
        let m2 = SampleMip::merge(SampleMip::merge(m1[0], m1[1]), SampleMip::merge(m1[2], m1[3]));
        Self { cols, cols_data, m0, m1, m2 }
    }

    fn try_build(
        solid: &dyn Solid,
        brick_lo: Vec3,
        cell: f64,
        k: usize,
        bx: usize,
        by: usize,
    ) -> Option<Self> {
        let step = cell / k as f64;
        let x0 = bx * 4;
        let y0 = by * 4;
        let p0x = brick_lo.x + x0 as f64 * cell + 0.5 * step;
        let p0y = brick_lo.y + y0 as f64 * cell + 0.5 * step;
        let first = solid.height_at(p0x, p0y)?;
        let cols = 4 * k;
        let mut cols_data = Vec::with_capacity(cols * cols);
        for ly in 0..4usize {
            let cy_lo = brick_lo.y + (y0 + ly) as f64 * cell;
            for b in 0..k {
                let py = cy_lo + (b as f64 + 0.5) * step;
                for lx in 0..4usize {
                    let cx_lo = brick_lo.x + (x0 + lx) as f64 * cell;
                    for a in 0..k {
                        if ly == 0 && b == 0 && lx == 0 && a == 0 {
                            cols_data.push(first);
                        } else {
                            let px = cx_lo + (a as f64 + 0.5) * step;
                            cols_data.push(solid.height_at(px, py).expect("height_at consistent"));
                        }
                    }
                }
            }
        }
        Some(Self::from_cols(k, cols, cols_data))
    }

    #[inline]
    fn cover(&self, lvl: u8, corner: [usize; 3], z_lo: f64, z_hi: f64) -> Cover {
        match lvl {
            2 => self.m2.cover(z_lo, z_hi),
            1 => {
                let lx = (corner[0] & 3) >> 1;
                let ly = (corner[1] & 3) >> 1;
                self.m1[ly * 2 + lx].cover(z_lo, z_hi)
            }
            _ => {
                let lx = corner[0] & 3;
                let ly = corner[1] & 3;
                self.m0[ly * 4 + lx].cover(z_lo, z_hi)
            }
        }
    }
}

enum SampleColCache {
    Unknown,
    None,
    Blocks(Vec<Option<SampleBlock4>>),
}

struct SharedSampleCols {
    cols: usize,
    by_member: Vec<Option<Vec<(f64, f64)>>>,
}

struct SharedSampleGrid {
    group: u64,
    blocks: Vec<Option<SharedSampleCols>>,
}

struct SampleWalk<'a> {
    near: &'a [Piece<'a>],
    col_caches: Vec<SampleColCache>,
    shared_groups: Vec<SharedSampleGrid>,
    active_buf: Vec<usize>,
    brick: CoarseBrick,
    brick_lo: Vec3,
    cell: f64,
    cell_vol: f64,
    densities: &'a [f64],
    k: usize,
    any: bool,
}

fn build_sample_block4(
    solid: &dyn Solid,
    shared_groups: &mut Vec<SharedSampleGrid>,
    brick_lo: Vec3,
    cell: f64,
    k: usize,
    bx: usize,
    by: usize,
) -> Option<SampleBlock4> {
    let Some(gk) = solid.height_group() else {
        return SampleBlock4::try_build(solid, brick_lo, cell, k, bx, by);
    };
    let b_idx = by * 8 + bx;
    let g_idx = if let Some(pos) = shared_groups.iter().position(|g| g.group == gk.group) {
        pos
    } else {
        shared_groups.push(SharedSampleGrid { group: gk.group, blocks: (0..64).map(|_| None).collect() });
        shared_groups.len() - 1
    };
    let slot = &mut shared_groups[g_idx].blocks[b_idx];
    if slot.is_none() {
        let step = cell / k as f64;
        let x0 = bx * 4;
        let y0 = by * 4;
        let cols = 4 * k;
        let n_cols = cols * cols;
        let mut by_member: Vec<Vec<(f64, f64)>> = (0..gk.count).map(|_| Vec::with_capacity(n_cols)).collect();
        let mut row_out = Vec::with_capacity(gk.count);
        for ly in 0..4usize {
            let cy_lo = brick_lo.y + (y0 + ly) as f64 * cell;
            for b in 0..k {
                let py = cy_lo + (b as f64 + 0.5) * step;
                for lx in 0..4usize {
                    let cx_lo = brick_lo.x + (x0 + lx) as f64 * cell;
                    for a in 0..k {
                        let px = cx_lo + (a as f64 + 0.5) * step;
                        solid.eval_height_group(px, py, &mut row_out);
                        for (dst, &val) in by_member.iter_mut().zip(&row_out) {
                            dst.push(val);
                        }
                    }
                }
            }
        }
        *slot = Some(SharedSampleCols { cols, by_member: by_member.into_iter().map(Some).collect() });
    }
    let shared = slot.as_mut()?;
    if let Some(cols_data) = shared.by_member.get_mut(gk.member).and_then(Option::take) {
        Some(SampleBlock4::from_cols(k, shared.cols, cols_data))
    } else {
        SampleBlock4::try_build(solid, brick_lo, cell, k, bx, by)
    }
}

impl SampleWalk<'_> {
    fn visit(&mut self, active_start: usize, active_len: usize, corner: [usize; 3], lvl: u8) {
        let side = 1usize << lvl;
        let lo = self.brick_lo + Vec3::new(corner[0] as f64, corner[1] as f64, corner[2] as f64) * self.cell;
        let s = side as f64 * self.cell;
        let node_box = Aabb::new(lo, lo + Vec3::new(s, s, s));
        let step = self.cell / self.k as f64;
        let z_sample_lo = lo.z + 0.5 * step;
        let z_sample_hi =
            self.brick_lo.z + (corner[2] + side - 1) as f64 * self.cell + ((self.k - 1) as f64 + 0.5) * step;
        let z_pad = 4.0 * f64::EPSILON * (z_sample_lo.abs().max(z_sample_hi.abs()) + 1.0);
        let (sz_lo, sz_hi) = (z_sample_lo - z_pad, z_sample_hi + z_pad);
        let out_start = self.active_buf.len();
        for pos in active_start..active_start + active_len {
            let idx = self.active_buf[pos];
            let piece = &self.near[idx];
            let cover = if lvl <= 2 {
                let bx = corner[0] >> 2;
                let by = corner[1] >> 2;
                let b_idx = by * 8 + bx;
                match &mut self.col_caches[idx] {
                    SampleColCache::None => piece.solid.cover(&node_box),
                    SampleColCache::Blocks(blocks) => {
                        if let Some(block) = &blocks[b_idx] {
                            block.cover(lvl, corner, sz_lo, sz_hi)
                        } else {
                            let block = build_sample_block4(
                                piece.solid,
                                &mut self.shared_groups,
                                self.brick_lo,
                                self.cell,
                                self.k,
                                bx,
                                by,
                            )
                            .expect("height_at consistent");
                            let c = block.cover(lvl, corner, sz_lo, sz_hi);
                            blocks[b_idx] = Some(block);
                            c
                        }
                    }
                    cache @ SampleColCache::Unknown => {
                        if let Some(block) = build_sample_block4(
                            piece.solid,
                            &mut self.shared_groups,
                            self.brick_lo,
                            self.cell,
                            self.k,
                            bx,
                            by,
                        ) {
                            let c = block.cover(lvl, corner, sz_lo, sz_hi);
                            let mut blocks: Vec<Option<SampleBlock4>> = (0..64).map(|_| None).collect();
                            blocks[b_idx] = Some(block);
                            *cache = SampleColCache::Blocks(blocks);
                            c
                        } else {
                            *cache = SampleColCache::None;
                            piece.solid.cover(&node_box)
                        }
                    }
                }
            } else {
                piece.solid.cover(&node_box)
            };
            match cover {
                Cover::Outside => {}
                Cover::Inside => {
                    if self.active_buf.len() == out_start {
                        let density = self.densities.get(usize::from(piece.material)).copied().unwrap_or(0.0);
                        let mass = self.cell_vol * density;
                        self.any = true;
                        for z in corner[2]..corner[2] + side {
                            let z_base = super::SIDE * super::SIDE * z;
                            for y in corner[1]..corner[1] + side {
                                let row = z_base + super::SIDE * y + corner[0];
                                self.brick.fraction[row..row + side].fill(1.0);
                                self.brick.material[row..row + side].fill(piece.material);
                                self.brick.mass[row..row + side].fill(mass);
                            }
                        }
                        return;
                    }
                    self.active_buf.push(idx);
                    break;
                }
                Cover::Mixed => self.active_buf.push(idx),
            }
        }
        let out_len = self.active_buf.len() - out_start;
        if out_len == 0 {
            return;
        }
        if lvl > 0 {
            let half = side / 2;
            for octant in 0..8usize {
                let child = [
                    corner[0] + (octant & 1) * half,
                    corner[1] + ((octant >> 1) & 1) * half,
                    corner[2] + ((octant >> 2) & 1) * half,
                ];
                self.visit(out_start, out_len, child, lvl - 1);
            }
            self.active_buf.truncate(out_start);
            return;
        }

        let k = self.k;
        let b_idx = (corner[1] >> 2) * 8 + (corner[0] >> 2);
        let lx = corner[0] & 3;
        let ly = corner[1] & 3;
        let mut inside = 0u32;
        if out_len == 1 {
            let idx = self.active_buf[out_start];
            let piece = &self.near[idx];
            for b in 0..k {
                let py = lo.y + (b as f64 + 0.5) * step;
                let row_in_block = ly * k + b;
                for a in 0..k {
                    let px = lo.x + (a as f64 + 0.5) * step;
                    for c in 0..k {
                        let pz = lo.z + (c as f64 + 0.5) * step;
                        let hit = match &self.col_caches[idx] {
                            SampleColCache::None | SampleColCache::Unknown => {
                                piece.solid.contains(Vec3::new(px, py, pz))
                            }
                            SampleColCache::Blocks(blocks) => match &blocks[b_idx] {
                                Some(block) => {
                                    let (bot, top) = block.cols_data[row_in_block * block.cols + lx * k + a];
                                    pz >= bot && pz <= top
                                }
                                None => piece.solid.contains(Vec3::new(px, py, pz)),
                            },
                        };
                        if hit {
                            inside += 1;
                        }
                    }
                }
            }
            self.active_buf.truncate(out_start);
            if inside == 0 {
                return;
            }
            let m = piece.material;
            let f = f64::from(inside) / (k * k * k) as f64;
            let density = self.densities.get(usize::from(m)).copied().unwrap_or(0.0);
            let i = super::index(corner);
            self.any = true;
            self.brick.fraction[i] = f as f32;
            self.brick.material[i] = m;
            self.brick.mass[i] = f * self.cell_vol * density;
            return;
        }
        let mut tally = [0u32; 256];
        for b in 0..k {
            let py = lo.y + (b as f64 + 0.5) * step;
            let row_in_block = ly * k + b;
            for a in 0..k {
                let px = lo.x + (a as f64 + 0.5) * step;
                for c in 0..k {
                    let pz = lo.z + (c as f64 + 0.5) * step;
                    let p = Vec3::new(px, py, pz);
                    for pos in out_start..out_start + out_len {
                        let idx = self.active_buf[pos];
                        let piece = &self.near[idx];
                        let hit = match &self.col_caches[idx] {
                            SampleColCache::None | SampleColCache::Unknown => piece.solid.contains(p),
                            SampleColCache::Blocks(blocks) => match &blocks[b_idx] {
                                Some(block) => {
                                    let (bot, top) = block.cols_data[row_in_block * block.cols + lx * k + a];
                                    pz >= bot && pz <= top
                                }
                                None => piece.solid.contains(p),
                            },
                        };
                        if hit {
                            inside += 1;
                            tally[usize::from(piece.material)] += 1;
                            break;
                        }
                    }
                }
            }
        }
        self.active_buf.truncate(out_start);
        if inside == 0 {
            return;
        }
        let m = (0..256).fold(0, |best, m| if tally[m] > tally[best] { m } else { best }) as u8;
        let f = f64::from(inside) / (k * k * k) as f64;
        let density = self.densities.get(usize::from(m)).copied().unwrap_or(0.0);
        let i = super::index(corner);
        self.any = true;
        self.brick.fraction[i] = f as f32;
        self.brick.material[i] = m;
        self.brick.mass[i] = f * self.cell_vol * density;
    }
}

/// A brick estimated from the pieces alone: each cell is wholly in, wholly out, or its fraction is
/// found from midpoint tests (up to [`SAMPLES`]³). Mass is `f · volume · density` of the first piece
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
    let cap = if level >= 3 { 4 } else { SAMPLES };
    let exact_k = usize::from(grid.supersample.max(1)) * (1usize << level.min(4));
    let k = exact_k.min(cap);
    let mut brick = CoarseBrick::empty(level, key);
    brick.exact = false;
    let active_buf: Vec<usize> = (0..near.len()).collect();
    let col_caches = (0..near.len()).map(|_| SampleColCache::Unknown).collect();
    let mut walk = SampleWalk {
        near: &near,
        col_caches,
        shared_groups: Vec::new(),
        active_buf,
        brick,
        brick_lo: boxed.lo,
        cell,
        cell_vol: cell * cell * cell,
        densities,
        k,
        any: false,
    };
    let n_near = near.len();
    walk.visit(0, n_near, [0, 0, 0], 5);
    if !walk.any {
        return None;
    }
    let mut brick = walk.brick;
    brick.compute_normals_in_place();
    brick.own_quadrics();
    brick.error = CoarseError {
        geometry: cell as f32,
        swap: cell as f32,
        appearance: cell as f32,
        children: 0.0,
        children_app: 0.0,
    };
    Some(brick)
}
