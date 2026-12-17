//! The shared voxel ray query (TASK-S25-13, `docs/slices/S25.md` §2 "The shared ray query",
//! §7.28): what a ray, or a box moving along one, meets first in a world of voxels. For picking
//! (the world and bodies), the walk camera, and later the GPU's and contact's own queries.
//!
//! **What it holds** ([`Occupancy`]): the level-0 [`Brick`]s of the chunks that have matter (32³
//! occupancy bits and the 4³ mask of 8³-cell sub-blocks: the GPU brick's own words), and above
//! them, for each coarser level `l ≥ 1`, which bricks of `2^l` chunks a side hold any matter. A
//! cell is occupied when its bit is set; a coarser cell (a sub-block, a chunk, a brick above) is
//! marked when any cell in it is, or may be (a conservative mark costs time, never a hit).
//!
//! **The ray** ([`Occupancy::cast`]): Amanatides & Woo's DDA, hierarchical. It walks the
//! coarsest level's cells along the ray, and in each marked one walks that cell's children, down
//! to the cells. The stepping is exact: cell indices are integers, and every crossing time is
//! computed afresh from its plane, `t = (plane − origin)/direction`, `plane = grid.origin +
//! index·pitch` ([`plane`]), never accumulated; where a crossing ties on two or three axes the
//! DDA steps them together. So the first hit, its cell and its distance, is the same bits as a
//! test of every occupied cell's slab ([`first_contact`]): `picks_and_sweeps_are_brute_force`.
//!
//! **What counts as meeting a cell.** The ray `origin + t·direction`, `0 ≤ t ≤ max_t`, meets a
//! cell when the times it is inside the cell's slabs overlap for a positive length (a ray that
//! only grazes an edge or a corner meets nothing there); on an axis along which the ray does not
//! move it must be inside the half-open slab `[lo, hi)`. The distance is where it enters (0 if it
//! starts inside).
//!
//! **The swept box** ([`Occupancy::sweep`]): a box of half-sides `half` whose centre moves along
//! the ray meets a cell when the ray meets the cell grown by `half` on every side; the first
//! contact is the least such entry. Every occupied cell under the box's swept bounds is tested
//! (found through the levels, so empty chunks and sub-blocks cost one test), which is exact.
//!
//! Metres, the world's frame, throughout. A query takes at most [`MAX_RAY_STEPS`] steps (§3.1
//! X5); past it it says so ([`Hit`] is not returned and [`Cast::stopped`] is set).
//!
//! What it must not be used for: the gravity read. Gravity is a volume sum, not a ray query
//! (`docs/research/performance-plan.md` §4).

use std::collections::{HashMap, HashSet};
use std::ops::ControlFlow;

use crate::Vec3;

mod body;
pub use body::leaf_of;

use super::world::{BRICK_SIDE, Brick, ChunkCells, ChunkKey, MAX_KEY, Piece, SUB_SIDE, WorldGrid};
use super::{Aabb, Cover, Grid};

/// The most DDA steps (cells, sub-blocks, chunks and bricks above, at every level) one ray may
/// take before it stops and says so: `docs/slices/S25.md` §3.1 X5. A ray across 10 km of
/// 25 cm cells at every level is about 10⁶; a pick is a few hundred.
pub const MAX_RAY_STEPS: u64 = 1 << 22;

/// The most occupied cells one sweep may test: a box swept further than this covers is refused
/// (the walk camera sweeps a few tens of centimetres at a time).
pub const MAX_SWEEP_CELLS: u64 = 1 << 22;

/// The shift (in finest cells, as a power of two) of each level the ray walks, finest first:
/// cells (1), sub-blocks (8), chunks (32); the bricks above add one each.
const CELL_SHIFT: u32 = 0;
const SUB_SHIFT: u32 = SUB_SIDE.trailing_zeros();
const CHUNK_SHIFT: u32 = BRICK_SIDE.trailing_zeros();

/// The furthest finest-cell index any [`ChunkKey`] within ±[`MAX_KEY`] can hold (plus one chunk of
/// margin): clamping query bounds to ±`MAX_CELL` keeps every cell index exact in `f64` and safe
/// from `i64` overflow even for infinite or huge coordinates.
const MAX_CELL: f64 = ((MAX_KEY + 1) * (BRICK_SIDE as i64)) as f64;

fn finite_vec3(v: Vec3) -> bool {
    v.to_array().iter().all(|x| x.is_finite())
}

fn cell_index(v: f64, origin: f64, pitch: f64, margin: f64) -> i64 {
    (((v - origin) / pitch).floor() + margin).clamp(-MAX_CELL, MAX_CELL) as i64
}

/// The coordinate of plane `index` (an integer count of finest cells from the grid's origin)
/// along `axis`, metres: `origin + index·pitch`, the one formula every crossing time is made
/// from. Exact where `index·pitch` is (a dyadic pitch and an index under 2⁵³).
#[must_use]
pub fn plane(grid: &WorldGrid, axis: usize, index: i64) -> f64 {
    grid.origin.to_array()[axis] + index as f64 * grid.pitch
}

/// The first cell a ray or a swept box meets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// The cell, as finest-cell indices from the grid's origin (chunk `k` holds cells `32k` to
    /// `32k + 31` on each axis).
    pub cell: [i64; 3],
    /// Where along the ray it is met: `origin + t·direction` (metres when `direction` is a unit
    /// vector; in units of `direction`'s length otherwise). 0 when the ray starts inside it.
    pub t: f64,
}

impl Hit {
    /// The chunk the cell is in.
    #[must_use]
    pub fn chunk(&self) -> ChunkKey {
        let k = self.cell.map(|c| c.div_euclid(i64::from(BRICK_SIDE)));
        ChunkKey::new(k[0], k[1], k[2])
    }

    /// The cell within its chunk, each 0 to 31.
    #[must_use]
    pub fn in_chunk(&self) -> [u32; 3] {
        self.cell.map(|c| c.rem_euclid(i64::from(BRICK_SIDE)) as u32)
    }
}

/// What a query found: the first hit if any, the steps it took, and whether it stopped at its cap.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cast {
    /// The first hit within `max_t`, if the query was not stopped.
    pub hit: Option<Hit>,
    /// DDA steps taken (cells and coarser cells visited), or cells tested for a sweep.
    pub steps: u64,
    /// Whether it stopped at [`MAX_RAY_STEPS`] or [`MAX_SWEEP_CELLS`] (then `hit` is `None`
    /// and says nothing).
    pub stopped: bool,
}

/// `(near, far)`: the times a ray from `origin` along `direction` is inside the box of finest
/// cells `lo` to `hi` (inclusive, finest-cell indices) grown by `half` metres on every side,
/// within `[0, max_t]`. It meets the box when `near < far`. On an axis the ray does not move
/// along, inside means within `[lo plane − half, hi plane + half)`. The one formula the DDA and the
/// brute force share.
#[must_use]
pub fn first_contact(
    grid: &WorldGrid,
    origin: Vec3,
    direction: Vec3,
    lo: [i64; 3],
    hi: [i64; 3],
    half: [f64; 3],
    max_t: f64,
) -> (f64, f64) {
    let (o, d) = (origin.to_array(), direction.to_array());
    let (mut near, mut far) = (0.0f64, max_t);
    for a in 0..3 {
        let (a_lo, a_hi) = (plane(grid, a, lo[a]) - half[a], plane(grid, a, hi[a] + 1) + half[a]);
        if d[a] == 0.0 {
            if o[a] < a_lo || o[a] >= a_hi {
                return (f64::INFINITY, f64::NEG_INFINITY);
            }
            continue;
        }
        let (t0, t1) = ((a_lo - o[a]) / d[a], (a_hi - o[a]) / d[a]);
        let (enter, exit) = if d[a] > 0.0 { (t0, t1) } else { (t1, t0) };
        near = near.max(enter);
        far = far.min(exit);
    }
    // A ray starting on a cell's face enters it at `−0.0` (a zero over a negative direction):
    // made `+0.0`, so that every distance of zero is the same bits.
    (near + 0.0, far)
}

/// The world's occupancy as the ray query reads it ([module docs](self)).
#[derive(Clone, Debug)]
pub struct Occupancy {
    grid: WorldGrid,
    /// Level-0 bricks of the chunks that hold matter (and are not recorded in `full`).
    bricks: HashMap<ChunkKey, Brick>,
    /// `full[u]`: aligned blocks of `2^u` chunks a side whose every finest cell is occupied (so a
    /// coarse body leaf of level `5 + u` is one key rather than `8^u` 4 KiB bricks).
    full: Vec<HashSet<ChunkKey>>,
    /// `above[l − 1]`: the bricks of level `l` (`2^l` chunks a side) that hold matter from finer
    /// levels (`bricks` or `full[..l]`).
    above: Vec<HashSet<ChunkKey>>,
    /// The chunks' bounds, inclusive, when there are any.
    bounds: Option<(ChunkKey, ChunkKey)>,
}

impl Occupancy {
    /// The occupancy of `bricks` (level-0 bricks on `grid`; an empty one, or one of another
    /// level, is left out), with the levels above them made up to where at most two bricks of
    /// the top level a side hold them all.
    #[must_use]
    pub fn new(grid: WorldGrid, bricks: impl IntoIterator<Item = Brick>) -> Self {
        let bricks: HashMap<ChunkKey, Brick> = bricks
            .into_iter()
            .filter(|b| b.level == 0 && b.mask != 0)
            .map(|mut b| {
                b.cells = super::world::ChunkCells::empty(b.key);
                (b.key, b)
            })
            .collect();
        Self::from_parts(grid, bricks, Vec::new())
    }

    /// Builds the coarser levels and bounds over `bricks` and `full` (`full[u]` holding wholly
    /// occupied blocks of `2^u` chunks a side).
    pub(crate) fn from_parts(
        grid: WorldGrid,
        bricks: HashMap<ChunkKey, Brick>,
        full: Vec<HashSet<ChunkKey>>,
    ) -> Self {
        let mut bounds: Option<(ChunkKey, ChunkKey)> = None;
        let mut grow = |a: ChunkKey, b: ChunkKey| {
            let (lo, hi) = bounds.get_or_insert((a, b));
            *lo = ChunkKey::new(lo.x.min(a.x), lo.y.min(a.y), lo.z.min(a.z));
            *hi = ChunkKey::new(hi.x.max(b.x), hi.y.max(b.y), hi.z.max(b.z));
        };
        for &k in bricks.keys() {
            grow(k, k);
        }
        for (u, set) in full.iter().enumerate() {
            let span = 1i64 << u;
            for &k in set {
                let first = ChunkKey::new(k.x << u, k.y << u, k.z << u);
                let last = ChunkKey::new(first.x + span - 1, first.y + span - 1, first.z + span - 1);
                grow(first, last);
            }
        }
        let mut above = Vec::new();
        if let Some((lo, hi)) = bounds {
            let mut top = 0usize;
            // Up to where at most two bricks a side hold them all (keys of either sign never
            // share one ancestor: the top level is walked as a range of cells).
            while (0..3).any(|a| (hi.to_array()[a] >> top) - (lo.to_array()[a] >> top) > 1) {
                top += 1;
            }
            let mut keys: HashSet<ChunkKey> = bricks.keys().copied().collect();
            if let Some(f0) = full.first() {
                keys.extend(f0.iter().copied());
            }
            for l in 1..=top {
                keys = keys.iter().map(|k| ChunkKey::new(k.x >> 1, k.y >> 1, k.z >> 1)).collect();
                above.push(keys.clone());
                if let Some(fl) = full.get(l) {
                    keys.extend(fl.iter().copied());
                }
            }
        }
        Self { grid, bricks, full, above, bounds }
    }

    /// The grid it is on.
    #[must_use]
    pub fn grid(&self) -> &WorldGrid {
        &self.grid
    }

    /// The struct and heap bytes this occupancy holds (bricks, full-block sets and coarser levels).
    #[must_use]
    pub fn bytes(&self) -> usize {
        let brick_bytes = size_of::<(ChunkKey, Brick)>() + Brick::WORDS * size_of::<u32>();
        let set_bytes =
            |s: &HashSet<ChunkKey>| size_of::<HashSet<ChunkKey>>() + s.capacity() * size_of::<ChunkKey>();
        size_of::<Self>()
            + self.bricks.capacity() * brick_bytes
            + self.full.iter().map(set_bytes).sum::<usize>()
            + self.above.iter().map(set_bytes).sum::<usize>()
    }

    /// Resident heap bytes owned by this occupancy (matching `std::collections` SwissTable buckets
    /// and brick `Vec<u32>` capacities for `PR-M2b` accounting).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        const fn table_bytes<T>(cap: usize) -> usize {
            if cap == 0 {
                return 0;
            }
            let scaled = cap.saturating_mul(8);
            let min_b = scaled.div_ceil(7);
            let buckets = if min_b <= 4 { 4 } else { min_b.next_power_of_two() };
            buckets.saturating_mul(size_of::<T>()).saturating_add(buckets).saturating_add(16)
        }
        table_bytes::<(ChunkKey, Brick)>(self.bricks.capacity())
            + self.bricks.values().map(Brick::resident_bytes).sum::<usize>()
            + self.full.capacity() * size_of::<HashSet<ChunkKey>>()
            + self.full.iter().map(|s| table_bytes::<ChunkKey>(s.capacity())).sum::<usize>()
            + self.above.capacity() * size_of::<HashSet<ChunkKey>>()
            + self.above.iter().map(|s| table_bytes::<ChunkKey>(s.capacity())).sum::<usize>()
    }

    /// The level-0 brick of chunk `key`, if it holds matter as an explicit brick.
    #[must_use]
    pub fn brick(&self, key: ChunkKey) -> Option<&Brick> {
        self.bricks.get(&key)
    }

    /// The bricks, mutable: for tests that clear a bit (the mask and the levels above are left as
    /// they were; a chunk held in `full` is split down into an explicit brick first).
    #[cfg(test)]
    pub(crate) fn brick_mut(&mut self, key: ChunkKey) -> Option<&mut Brick> {
        if !self.bricks.contains_key(&key) {
            let found = (0..self.full.len())
                .rev()
                .find(|&u| self.full[u].remove(&ChunkKey::new(key.x >> u, key.y >> u, key.z >> u)));
            if let Some(top_u) = found {
                for u in (1..=top_u).rev() {
                    let parent = [key.x >> u, key.y >> u, key.z >> u];
                    let chosen = [key.x >> (u - 1), key.y >> (u - 1), key.z >> (u - 1)];
                    for octant in 0..8i64 {
                        let child = [
                            2 * parent[0] + (octant & 1),
                            2 * parent[1] + ((octant >> 1) & 1),
                            2 * parent[2] + ((octant >> 2) & 1),
                        ];
                        if child != chosen {
                            let ck = ChunkKey::new(child[0], child[1], child[2]);
                            self.full[u - 1].insert(ck);
                            for l in u..=self.above.len() {
                                let s = l - (u - 1);
                                self.above[l - 1].insert(ChunkKey::new(
                                    child[0] >> s,
                                    child[1] >> s,
                                    child[2] >> s,
                                ));
                            }
                        }
                    }
                }
                let mut brick = Brick::empty(0, key);
                brick.bits.fill(u32::MAX);
                brick.mask = u64::MAX;
                self.bricks.insert(key, brick);
                for (i, set) in self.above.iter_mut().enumerate() {
                    let l = i + 1;
                    set.insert(ChunkKey::new(key.x >> l, key.y >> l, key.z >> l));
                }
            }
        }
        self.bricks.get_mut(&key)
    }

    /// Every occupied cell, as finest-cell indices: for brute-force references and tools.
    #[must_use]
    pub fn cells(&self) -> Vec<[i64; 3]> {
        let mut out = Vec::new();
        for (key, brick) in &self.bricks {
            let base = key.to_array().map(|k| k * i64::from(BRICK_SIDE));
            for z in 0..BRICK_SIDE {
                for y in 0..BRICK_SIDE {
                    for x in 0..BRICK_SIDE {
                        if brick.get([x, y, z]) {
                            out.push([
                                base[0] + i64::from(x),
                                base[1] + i64::from(y),
                                base[2] + i64::from(z),
                            ]);
                        }
                    }
                }
            }
        }
        for (u, set) in self.full.iter().enumerate() {
            let side = i64::from(BRICK_SIDE) << u;
            for key in set {
                let base = key.to_array().map(|k| k * side);
                for z in 0..side {
                    for y in 0..side {
                        for x in 0..side {
                            out.push([base[0] + x, base[1] + y, base[2] + z]);
                        }
                    }
                }
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The levels' shifts, finest first: cells, sub-blocks, chunks, then one a level above.
    fn shifts(&self) -> Vec<u32> {
        let mut s = vec![CELL_SHIFT, SUB_SHIFT, CHUNK_SHIFT];
        s.extend((1..=self.above.len() as u32).map(|l| CHUNK_SHIFT + l));
        s
    }

    /// Whether the block `c` of `2^level` chunks a side lies inside (or is) a wholly full block.
    fn in_full(&self, level: usize, c: [i64; 3]) -> bool {
        self.full.iter().enumerate().skip(level).any(|(u, set)| {
            !set.is_empty() && {
                let s = u - level;
                set.contains(&ChunkKey::new(c[0] >> s, c[1] >> s, c[2] >> s))
            }
        })
    }

    /// Whether the cell `c` of shift `shift` (indices in cells of `2^shift` finest cells) is
    /// marked.
    fn marked(&self, shift: u32, c: [i64; 3]) -> bool {
        match shift {
            CELL_SHIFT => {
                let k = [c[0] >> CHUNK_SHIFT, c[1] >> CHUNK_SHIFT, c[2] >> CHUNK_SHIFT];
                self.in_full(0, k) || {
                    let key = ChunkKey::new(k[0], k[1], k[2]);
                    let side = i64::from(BRICK_SIDE);
                    self.bricks.get(&key).is_some_and(|b| b.get(c.map(|v| v.rem_euclid(side) as u32)))
                }
            }
            SUB_SHIFT => {
                let per = i64::from(BRICK_SIDE / SUB_SIDE);
                let k = [c[0].div_euclid(per), c[1].div_euclid(per), c[2].div_euclid(per)];
                self.in_full(0, k) || {
                    let key = ChunkKey::new(k[0], k[1], k[2]);
                    let s = c.map(|v| v.rem_euclid(per));
                    self.bricks.get(&key).is_some_and(|b| b.mask >> (s[0] + 4 * s[1] + 16 * s[2]) & 1 == 1)
                }
            }
            CHUNK_SHIFT => self.in_full(0, c) || self.bricks.contains_key(&ChunkKey::new(c[0], c[1], c[2])),
            s => {
                let l = (s - CHUNK_SHIFT) as usize;
                self.in_full(l, c) || self.above[l - 1].contains(&ChunkKey::new(c[0], c[1], c[2]))
            }
        }
    }

    /// Whether finest cell `cell` (indices from the grid's origin) is occupied.
    #[must_use]
    pub fn is_occupied(&self, cell: [i64; 3]) -> bool {
        self.marked(CELL_SHIFT, cell)
    }

    /// Sorted list of level-0 chunk keys that hold at least one occupied cell (from explicit
    /// bricks or `full` blocks), for deterministic coarse-normal construction.
    #[must_use]
    pub fn chunk_keys(&self) -> Vec<ChunkKey> {
        let mut keys: Vec<ChunkKey> = self.bricks.keys().copied().collect();
        for (u, set) in self.full.iter().enumerate() {
            let span = 1i64 << u;
            for &k in set {
                let bx = k.x << u;
                let by = k.y << u;
                let bz = k.z << u;
                for dz in 0..span {
                    for dy in 0..span {
                        for dx in 0..span {
                            keys.push(ChunkKey::new(bx + dx, by + dy, bz + dz));
                        }
                    }
                }
            }
        }
        keys.sort();
        keys.dedup();
        keys
    }

    /// Returns a copy of this occupancy with finest-cell `edits` (`(cell, occupied)`) applied and
    /// all coarser hierarchy masks rebuilt, identical to a fresh [`Occupancy::new`].
    #[must_use]
    pub fn with_cell_edits(&self, edits: &[([i64; 3], bool)]) -> Self {
        let mut out = self.clone();
        if edits.is_empty() {
            return out;
        }
        let side = i64::from(BRICK_SIDE);
        let mut touched_chunks = HashSet::new();
        for &(cell, occupied) in edits {
            let k = cell.map(|c| c.div_euclid(side));
            let key = ChunkKey::new(k[0], k[1], k[2]);
            let local = cell.map(|c| c.rem_euclid(side) as u32);
            if occupied {
                if out.in_full(0, k) {
                    continue;
                }
                let brick = out.bricks.entry(key).or_insert_with(|| Brick::empty(0, key));
                brick.set(local);
                touched_chunks.insert(key);
            } else {
                // Split any `full` block holding `key` down to an explicit level-0 brick.
                if !out.bricks.contains_key(&key) {
                    let found = (0..out.full.len())
                        .rev()
                        .find(|&u| out.full[u].remove(&ChunkKey::new(key.x >> u, key.y >> u, key.z >> u)));
                    if let Some(top_u) = found {
                        for u in (1..=top_u).rev() {
                            let parent = [key.x >> u, key.y >> u, key.z >> u];
                            let chosen = [key.x >> (u - 1), key.y >> (u - 1), key.z >> (u - 1)];
                            for octant in 0..8i64 {
                                let child = [
                                    2 * parent[0] + (octant & 1),
                                    2 * parent[1] + ((octant >> 1) & 1),
                                    2 * parent[2] + ((octant >> 2) & 1),
                                ];
                                if child != chosen {
                                    out.full[u - 1].insert(ChunkKey::new(child[0], child[1], child[2]));
                                }
                            }
                        }
                        let mut brick = Brick::empty(0, key);
                        brick.bits.fill(u32::MAX);
                        brick.mask = u64::MAX;
                        out.bricks.insert(key, brick);
                    }
                }
                if let Some(brick) = out.bricks.get_mut(&key) {
                    let word_idx = (local[1] + BRICK_SIDE * local[2]) as usize;
                    brick.bits[word_idx] &= !(1u32 << local[0]);
                    touched_chunks.insert(key);
                }
            }
        }
        // Recompute sub-block masks on touched bricks and drop empty bricks.
        for key in touched_chunks {
            let empty = if let Some(brick) = out.bricks.get_mut(&key) {
                let mut mask = 0u64;
                for sz in 0..4u32 {
                    for sy in 0..4u32 {
                        for sx in 0..4u32 {
                            let shift_x = sx * SUB_SIDE;
                            let sub_mask = 0xffu32 << shift_x;
                            let mut any = false;
                            for z in (sz * SUB_SIDE)..((sz + 1) * SUB_SIDE) {
                                for y in (sy * SUB_SIDE)..((sy + 1) * SUB_SIDE) {
                                    if brick.bits[(y + BRICK_SIDE * z) as usize] & sub_mask != 0 {
                                        any = true;
                                        break;
                                    }
                                }
                                if any {
                                    break;
                                }
                            }
                            if any {
                                mask |= 1u64 << (sx + 4 * sy + 16 * sz);
                            }
                        }
                    }
                }
                brick.mask = mask;
                mask == 0
            } else {
                false
            };
            if empty {
                out.bricks.remove(&key);
            }
        }
        Self::from_parts(out.grid, out.bricks, out.full)
    }

    /// The first occupied cell the ray `origin + t·direction`, `0 ≤ t ≤ max_t`, meets
    /// ([module docs](self)). `direction` need not be a unit vector (`t` is in its units); a zero
    /// direction meets the cell it starts in, if occupied.
    #[must_use]
    pub fn cast(&self, origin: Vec3, direction: Vec3, max_t: f64) -> Cast {
        if !finite_vec3(origin) || !finite_vec3(direction) || max_t.is_nan() || max_t < 0.0 {
            return Cast { hit: None, steps: 0, stopped: false };
        }
        let mut source = OccupancySource(self);
        let mut walk = Walk { source: &mut source, origin, direction, steps: 0, stopped: false };
        let hit = self.bounds.and_then(|(lo, hi)| {
            let shifts = self.shifts();
            let top = shifts.len() - 1;
            let s = shifts[top] - CHUNK_SHIFT;
            let (lo, hi) = (lo.to_array().map(|v| v >> s), hi.to_array().map(|v| v >> s));
            let (ta, tb) = walk.span(shifts[top], lo, hi, 0.0, max_t);
            if ta < tb || (ta == tb && ta == 0.0 && direction == Vec3::ZERO) {
                walk.range(&shifts, top, lo, hi, ta, tb)
            } else {
                None
            }
        });
        Cast { hit: if walk.stopped { None } else { hit }, steps: walk.steps, stopped: walk.stopped }
    }

    /// The first occupied cell a box of half-sides `half` (metres, each ≥ 0) meets as its centre
    /// moves along `origin + t·direction`, `0 ≤ t ≤ max_t`: the least entry over the cells grown by
    /// `half` that the ray meets; ties to the least cell. Every occupied cell under the swept
    /// bounds is tested ([module docs](self)).
    #[must_use]
    pub fn sweep(&self, origin: Vec3, direction: Vec3, half: [f64; 3], max_t: f64) -> Cast {
        if !finite_vec3(origin)
            || !finite_vec3(direction)
            || max_t.is_nan()
            || max_t < 0.0
            || half.iter().any(|&h| !h.is_finite() || h < 0.0)
        {
            return Cast { hit: None, steps: 0, stopped: false };
        }
        let (o, d) = (origin.to_array(), direction.to_array());
        let mut lo = [0i64; 3];
        let mut hi = [0i64; 3];
        for a in 0..3 {
            let end = if d[a] == 0.0 { o[a] } else { o[a] + max_t * d[a] };
            let (from, to) = (o[a].min(end) - half[a], o[a].max(end) + half[a]);
            let g = self.grid.origin.to_array()[a];
            // A cell one past either way, so that rounding the index never leaves one out.
            lo[a] = cell_index(from, g, self.grid.pitch, -1.0);
            hi[a] = cell_index(to, g, self.grid.pitch, 1.0);
        }
        let mut best: Option<Hit> = None;
        let mut steps = 0u64;
        let mut stopped = false;
        self.visit_under(lo, hi, &mut |cell: [i64; 3]| {
            steps += 1;
            if steps > MAX_SWEEP_CELLS {
                stopped = true;
                return ControlFlow::Break(());
            }
            let (near, far) = first_contact(&self.grid, origin, direction, cell, cell, half, max_t);
            if near < far && best.is_none_or(|b| (near, cell) < (b.t, b.cell)) {
                best = Some(Hit { cell, t: near });
            }
            ControlFlow::Continue(())
        });
        Cast { hit: if stopped { None } else { best }, steps, stopped }
    }

    /// Every occupied cell whose open interior meets the open box `min..max` (metres, the world's
    /// frame): a cell that only touches it is not one. For what a box is inside; the cells come
    /// high `z` first, at most [`MAX_SWEEP_CELLS`] of them.
    #[must_use]
    pub fn overlapping(&self, min: Vec3, max: Vec3) -> Vec<[i64; 3]> {
        let (min, max) = (min.to_array(), max.to_array());
        if !(0..3).all(|a| min[a] < max[a]) {
            return Vec::new();
        }
        let g = self.grid.origin.to_array();
        // A cell one past either way, so that rounding the index never leaves one out.
        let lo: [i64; 3] = std::array::from_fn(|a| cell_index(min[a], g[a], self.grid.pitch, -1.0));
        let hi: [i64; 3] = std::array::from_fn(|a| cell_index(max[a], g[a], self.grid.pitch, 1.0));
        let mut out = Vec::new();
        self.visit_under(lo, hi, &mut |cell: [i64; 3]| {
            let meets = (0..3).all(|a| {
                plane(&self.grid, a, cell[a]) < max[a] && plane(&self.grid, a, cell[a] + 1) > min[a]
            });
            if meets {
                out.push(cell);
                if (out.len() as u64) >= MAX_SWEEP_CELLS {
                    return ControlFlow::Break(());
                }
            }
            ControlFlow::Continue(())
        });
        out
    }

    /// The greatest `z` index (`cell[2]`) among occupied cells whose open interior meets the open
    /// box `min..max` (metres, the world's frame), or `None` when none does. Walks `z` from the
    /// top down and prunes anything at or below a hit already found, so it allocates nothing and
    /// is never truncated by [`MAX_SWEEP_CELLS`].
    #[must_use]
    pub fn highest_overlapping(&self, min: Vec3, max: Vec3) -> Option<i64> {
        let (min, max) = (min.to_array(), max.to_array());
        if !(0..3).all(|a| min[a] < max[a]) {
            return None;
        }
        let (blo, bhi) = self.bounds?;
        let g = self.grid.origin.to_array();
        let lo: [i64; 3] = std::array::from_fn(|a| cell_index(min[a], g[a], self.grid.pitch, -1.0));
        let hi: [i64; 3] = std::array::from_fn(|a| cell_index(max[a], g[a], self.grid.pitch, 1.0));
        let shifts = self.shifts();
        let top = shifts.len() - 1;
        let s = shifts[top];
        let up = s - CHUNK_SHIFT;
        let clo: [i64; 3] = std::array::from_fn(|a| (lo[a] >> s).max(blo.to_array()[a] >> up));
        let chi: [i64; 3] = std::array::from_fn(|a| (hi[a] >> s).min(bhi.to_array()[a] >> up));
        if (0..3).any(|a| clo[a] > chi[a]) {
            return None;
        }
        let mut best = None;
        self.highest_under(&shifts, top, clo, chi, lo, hi, min, max, &mut best);
        best
    }

    /// Every occupied finest cell within `lo..=hi` (finest indices), to `visit`, found through
    /// the levels (an empty chunk or sub-block costs one test), stopping as soon as `visit`
    /// returns [`ControlFlow::Break`].
    fn visit_under(&self, lo: [i64; 3], hi: [i64; 3], visit: &mut dyn FnMut([i64; 3]) -> ControlFlow<()>) {
        let shifts = self.shifts();
        if let Some((blo, bhi)) = self.bounds {
            // The top level's cells under the bounds, within the world's.
            let top = shifts.len() - 1;
            let s = shifts[top];
            let up = s - CHUNK_SHIFT;
            let clo: [i64; 3] = std::array::from_fn(|a| (lo[a] >> s).max(blo.to_array()[a] >> up));
            let chi: [i64; 3] = std::array::from_fn(|a| (hi[a] >> s).min(bhi.to_array()[a] >> up));
            if (0..3).all(|a| clo[a] <= chi[a]) {
                let _ = self.cells_under(&shifts, top, clo, chi, lo, hi, visit);
            }
        }
    }

    /// Every occupied finest cell within `lo..=hi` (finest indices) under the marked cells of
    /// level `level` in `clo..=chi` (that level's indices), high `z` first, to `visit`.
    #[allow(clippy::too_many_arguments)]
    fn cells_under(
        &self,
        shifts: &[u32],
        level: usize,
        clo: [i64; 3],
        chi: [i64; 3],
        lo: [i64; 3],
        hi: [i64; 3],
        visit: &mut dyn FnMut([i64; 3]) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        let s = shifts[level];
        for z in (clo[2]..=chi[2]).rev() {
            for y in clo[1]..=chi[1] {
                for x in clo[0]..=chi[0] {
                    let c = [x, y, z];
                    if !self.marked(s, c) {
                        continue;
                    }
                    if level == 0 {
                        visit(c)?;
                        continue;
                    }
                    let r = s - shifts[level - 1];
                    let first = c.map(|v| v << r);
                    let child_lo: [i64; 3] =
                        std::array::from_fn(|a| first[a].max(lo[a] >> shifts[level - 1]));
                    let child_hi: [i64; 3] =
                        std::array::from_fn(|a| (first[a] + (1 << r) - 1).min(hi[a] >> shifts[level - 1]));
                    if (0..3).any(|a| child_lo[a] > child_hi[a]) {
                        continue;
                    }
                    if level == 1 {
                        // The children are cells, all in one brick: it is looked up once, not
                        // once a cell.
                        let per = i64::from(BRICK_SIDE / SUB_SIDE);
                        let k = [c[0].div_euclid(per), c[1].div_euclid(per), c[2].div_euclid(per)];
                        let full_chunk = self.in_full(0, k);
                        let brick = if full_chunk {
                            None
                        } else {
                            let Some(b) = self.bricks.get(&ChunkKey::new(k[0], k[1], k[2])) else { continue };
                            Some(b)
                        };
                        let side = i64::from(BRICK_SIDE);
                        for cz in (child_lo[2]..=child_hi[2]).rev() {
                            for cy in child_lo[1]..=child_hi[1] {
                                for cx in child_lo[0]..=child_hi[0] {
                                    let occupied = full_chunk
                                        || brick.is_some_and(|b| {
                                            b.get([cx, cy, cz].map(|v| v.rem_euclid(side) as u32))
                                        });
                                    if occupied {
                                        visit([cx, cy, cz])?;
                                    }
                                }
                            }
                        }
                    } else {
                        self.cells_under(shifts, level - 1, child_lo, child_hi, lo, hi, visit)?;
                    }
                }
            }
        }
        ControlFlow::Continue(())
    }

    /// Top-down search for [`Self::highest_overlapping`], pruning any cell or block whose top
    /// finest `z` cannot exceed `*best`.
    #[allow(clippy::too_many_arguments)]
    fn highest_under(
        &self,
        shifts: &[u32],
        level: usize,
        clo: [i64; 3],
        chi: [i64; 3],
        lo: [i64; 3],
        hi: [i64; 3],
        min: [f64; 3],
        max: [f64; 3],
        best: &mut Option<i64>,
    ) {
        let s = shifts[level];
        for z in (clo[2]..=chi[2]).rev() {
            let top_z = (((z + 1) << s) - 1).min(hi[2]);
            if best.is_some_and(|bz| top_z <= bz) {
                return;
            }
            for y in clo[1]..=chi[1] {
                for x in clo[0]..=chi[0] {
                    if best.is_some_and(|bz| top_z <= bz) {
                        return;
                    }
                    let c = [x, y, z];
                    if !self.marked(s, c) {
                        continue;
                    }
                    if level == 0 {
                        let meets = (0..3).all(|a| {
                            plane(&self.grid, a, c[a]) < max[a] && plane(&self.grid, a, c[a] + 1) > min[a]
                        });
                        if meets {
                            *best = Some(best.map_or(c[2], |bz| bz.max(c[2])));
                            return;
                        }
                        continue;
                    }
                    let r = s - shifts[level - 1];
                    let first = c.map(|v| v << r);
                    let child_lo: [i64; 3] =
                        std::array::from_fn(|a| first[a].max(lo[a] >> shifts[level - 1]));
                    let child_hi: [i64; 3] =
                        std::array::from_fn(|a| (first[a] + (1 << r) - 1).min(hi[a] >> shifts[level - 1]));
                    if (0..3).any(|a| child_lo[a] > child_hi[a]) {
                        continue;
                    }
                    if level == 1 {
                        let per = i64::from(BRICK_SIDE / SUB_SIDE);
                        let k = [c[0].div_euclid(per), c[1].div_euclid(per), c[2].div_euclid(per)];
                        let full_chunk = self.in_full(0, k);
                        let brick = if full_chunk {
                            None
                        } else {
                            let Some(b) = self.bricks.get(&ChunkKey::new(k[0], k[1], k[2])) else { continue };
                            Some(b)
                        };
                        let side = i64::from(BRICK_SIDE);
                        'z_slice: for cz in (child_lo[2]..=child_hi[2]).rev() {
                            if best.is_some_and(|bz| cz <= bz) {
                                break;
                            }
                            if plane(&self.grid, 2, cz) >= max[2] || plane(&self.grid, 2, cz + 1) <= min[2] {
                                continue;
                            }
                            for cy in child_lo[1]..=child_hi[1] {
                                if plane(&self.grid, 1, cy) >= max[1]
                                    || plane(&self.grid, 1, cy + 1) <= min[1]
                                {
                                    continue;
                                }
                                for cx in child_lo[0]..=child_hi[0] {
                                    let occupied = full_chunk
                                        || brick.is_some_and(|b| {
                                            b.get([cx, cy, cz].map(|v| v.rem_euclid(side) as u32))
                                        });
                                    if occupied
                                        && plane(&self.grid, 0, cx) < max[0]
                                        && plane(&self.grid, 0, cx + 1) > min[0]
                                    {
                                        *best = Some(best.map_or(cz, |bz| bz.max(cz)));
                                        break 'z_slice;
                                    }
                                }
                            }
                        }
                    } else {
                        self.highest_under(shifts, level - 1, child_lo, child_hi, lo, hi, min, max, best);
                    }
                }
            }
        }
    }
}

/// What streaming knows of a level-0 chunk when a ray walks the world ([`cast_world`],
/// TASK-S25-33).
#[derive(Clone, Copy, Debug)]
pub enum ChunkLookup<'a> {
    /// The chunk is resident and holds these voxelised cells.
    Occupied(&'a ChunkCells),
    /// The chunk was voxelised and holds no matter.
    Empty,
    /// The chunk is not resident: test the pieces' conservative `cover` instead.
    Missing,
}

/// Casts `origin + t·direction`, `0 ≤ t ≤ max_t`, through a world on `grid` made of `pieces`:
/// where `chunk_lookup` reports a chunk resident ([`ChunkLookup::Occupied`] or
/// [`ChunkLookup::Empty`]), its voxelised cells decide; where a chunk is [`ChunkLookup::Missing`],
/// the pieces' conservative `cover` on the grid's sample boxes decides, so matter past the
/// resident chunks is picked without waiting (TASK-S25-33). `extra_bounds`, if given, widens the
/// chunk range beyond `pieces` (for resident chunks outside the pieces' boxes).
#[must_use]
pub fn cast_world<'a>(
    grid: &WorldGrid,
    pieces: &[Piece<'_>],
    extra_bounds: Option<(ChunkKey, ChunkKey)>,
    chunk_lookup: impl FnMut(ChunkKey) -> ChunkLookup<'a>,
    origin: Vec3,
    direction: Vec3,
    max_t: f64,
) -> Cast {
    if !finite_vec3(origin) || !finite_vec3(direction) || max_t.is_nan() || max_t < 0.0 {
        return Cast { hit: None, steps: 0, stopped: false };
    }
    let piece_bounds = pieces
        .iter()
        .map(|p| p.solid.bounds())
        .reduce(|a, b| a.union(&b))
        .map(|extent| grid.bricks_of(0, &extent));
    let bounds = match (piece_bounds, extra_bounds) {
        (Some((alo, ahi)), Some((blo, bhi))) => Some((
            ChunkKey::new(alo.x.min(blo.x), alo.y.min(blo.y), alo.z.min(blo.z)),
            ChunkKey::new(ahi.x.max(bhi.x), ahi.y.max(bhi.y), ahi.z.max(bhi.z)),
        )),
        (a, b) => a.or(b),
    };
    let Some((lo, hi)) = bounds else {
        return Cast { hit: None, steps: 0, stopped: false };
    };
    let mut top = 0u32;
    while (0..3).any(|a| (hi.to_array()[a] >> top) - (lo.to_array()[a] >> top) > 1) {
        top += 1;
    }
    let mut shifts = vec![CELL_SHIFT, SUB_SHIFT, CHUNK_SHIFT];
    shifts.extend((1..=top).map(|l| CHUNK_SHIFT + l));
    let mut source = WorldCover { grid, pieces, extra_bounds, lookup: chunk_lookup, current: None };
    let mut walk = Walk { source: &mut source, origin, direction, steps: 0, stopped: false };
    let top_idx = shifts.len() - 1;
    let s = shifts[top_idx] - CHUNK_SHIFT;
    let (clo, chi) = (lo.to_array().map(|v| v >> s), hi.to_array().map(|v| v >> s));
    let (ta, tb) = walk.span(shifts[top_idx], clo, chi, 0.0, max_t);
    let hit = if ta < tb || (ta == tb && ta == 0.0 && direction == Vec3::ZERO) {
        walk.range(&shifts, top_idx, clo, chi, ta, tb)
    } else {
        None
    };
    Cast { hit: if walk.stopped { None } else { hit }, steps: walk.steps, stopped: walk.stopped }
}

trait RaySource {
    fn grid(&self) -> &WorldGrid;
    fn marked(&mut self, shift: u32, c: [i64; 3]) -> bool;
}

struct OccupancySource<'a>(&'a Occupancy);

impl RaySource for OccupancySource<'_> {
    fn grid(&self) -> &WorldGrid {
        &self.0.grid
    }

    fn marked(&mut self, shift: u32, c: [i64; 3]) -> bool {
        self.0.marked(shift, c)
    }
}

enum ChunkCover {
    Empty,
    Full,
    Resident(Brick),
    Pieces { grid: Grid, active: Vec<usize> },
}

struct WorldCover<'g, 'p, F> {
    grid: &'g WorldGrid,
    pieces: &'p [Piece<'p>],
    extra_bounds: Option<(ChunkKey, ChunkKey)>,
    lookup: F,
    /// The single chunk the DDA is inside right now: `Walk::range` visits each chunk once and
    /// tests all its sub-blocks and cells before stepping to the next chunk.
    current: Option<(ChunkKey, ChunkCover)>,
}

impl<'a, F: FnMut(ChunkKey) -> ChunkLookup<'a>> WorldCover<'_, '_, F> {
    fn chunk_cover(&mut self, key: ChunkKey) -> &ChunkCover {
        let needs_load = self.current.as_ref().is_none_or(|(k, _)| *k != key);
        if needs_load {
            let state = match (self.lookup)(key) {
                ChunkLookup::Occupied(cells) => ChunkCover::Resident(Brick::of_cells(cells)),
                ChunkLookup::Empty => ChunkCover::Empty,
                ChunkLookup::Missing => {
                    let tree_grid = self.grid.chunk_grid(key);
                    let boxed = tree_grid.sample_box([0, 0, 0], BRICK_SIDE);
                    let mut active = Vec::new();
                    let mut full = false;
                    for (idx, piece) in self.pieces.iter().enumerate() {
                        if !piece.solid.bounds().overlaps(&boxed) {
                            continue;
                        }
                        match piece.solid.cover(&boxed) {
                            Cover::Outside => {}
                            Cover::Inside if active.is_empty() => {
                                full = true;
                                break;
                            }
                            _ => active.push(idx),
                        }
                    }
                    if full {
                        ChunkCover::Full
                    } else if active.is_empty() {
                        ChunkCover::Empty
                    } else {
                        ChunkCover::Pieces { grid: tree_grid, active }
                    }
                }
            };
            self.current = Some((key, state));
        }
        &self.current.as_ref().expect("populated above").1
    }
}

impl<'a, F: FnMut(ChunkKey) -> ChunkLookup<'a>> RaySource for WorldCover<'_, '_, F> {
    fn grid(&self) -> &WorldGrid {
        self.grid
    }

    fn marked(&mut self, shift: u32, c: [i64; 3]) -> bool {
        if shift > CHUNK_SHIFT {
            let l = shift - CHUNK_SHIFT;
            if let Some((elo, ehi)) = self.extra_bounds {
                let in_extra =
                    (0..3).all(|a| c[a] >= (elo.to_array()[a] >> l) && c[a] <= (ehi.to_array()[a] >> l));
                if in_extra {
                    return true;
                }
            }
            let lo = Vec3::from_array(std::array::from_fn(|a| plane(self.grid, a, c[a] << shift)));
            let hi = Vec3::from_array(std::array::from_fn(|a| plane(self.grid, a, (c[a] + 1) << shift)));
            let boxed = Aabb::new(lo, hi);
            return self
                .pieces
                .iter()
                .any(|p| p.solid.bounds().overlaps(&boxed) && p.solid.cover(&boxed) != Cover::Outside);
        }
        let per = i64::from(BRICK_SIDE / SUB_SIDE);
        let side = i64::from(BRICK_SIDE);
        let key = match shift {
            CHUNK_SHIFT => ChunkKey::new(c[0], c[1], c[2]),
            SUB_SHIFT => ChunkKey::new(c[0].div_euclid(per), c[1].div_euclid(per), c[2].div_euclid(per)),
            _ => ChunkKey::new(c[0] >> CHUNK_SHIFT, c[1] >> CHUNK_SHIFT, c[2] >> CHUNK_SHIFT),
        };
        let pieces = self.pieces;
        match self.chunk_cover(key) {
            ChunkCover::Empty => false,
            ChunkCover::Full => true,
            ChunkCover::Resident(brick) => match shift {
                CHUNK_SHIFT => brick.mask != 0,
                SUB_SHIFT => {
                    let s = c.map(|v| v.rem_euclid(per));
                    (brick.mask >> (s[0] + 4 * s[1] + 16 * s[2])) & 1 == 1
                }
                _ => brick.get(c.map(|v| v.rem_euclid(side) as u32)),
            },
            ChunkCover::Pieces { grid: tree_grid, active } => match shift {
                CHUNK_SHIFT => true,
                SUB_SHIFT => {
                    let corner = c.map(|v| (v.rem_euclid(per) as u32) * SUB_SIDE);
                    let boxed = tree_grid.sample_box(corner, SUB_SIDE);
                    active.iter().any(|&i| pieces[i].solid.cover(&boxed) != Cover::Outside)
                }
                _ => {
                    let in_chunk = c.map(|v| v.rem_euclid(side) as u32);
                    let boxed = tree_grid.sample_box(in_chunk, 1);
                    active.iter().any(|&i| pieces[i].solid.cover(&boxed) != Cover::Outside)
                }
            },
        }
    }
}

#[cfg(test)]
thread_local! {
    /// A test's fault: the finest crossings accumulated rather than made from their planes.
    pub(crate) static ACCUMULATED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// One ray's walk through the levels.
struct Walk<'a, S: RaySource> {
    source: &'a mut S,
    origin: Vec3,
    direction: Vec3,
    steps: u64,
    stopped: bool,
}

impl<S: RaySource> Walk<'_, S> {
    /// The time the ray crosses plane `index · 2^shift` (finest planes) along `axis`.
    fn t(&self, axis: usize, shift: u32, index: i64) -> f64 {
        let grid = self.source.grid();
        #[cfg(test)]
        if ACCUMULATED.with(std::cell::Cell::get) && shift == CELL_SHIFT {
            // The control's fault: the crossing stepped from the chunk's first plane by adding
            // one cell's time at a time, as a DDA that accumulates `tMax += tDelta` does.
            let side = i64::from(BRICK_SIDE);
            let first = index.div_euclid(side) * side;
            let d = self.direction.to_array()[axis];
            let mut t = (plane(grid, axis, first) - self.origin.to_array()[axis]) / d;
            for _ in first..index {
                t += grid.pitch / d;
            }
            return t;
        }
        let p = plane(grid, axis, index << shift);
        (p - self.origin.to_array()[axis]) / self.direction.to_array()[axis]
    }

    /// `(near, far)` of the box of level cells `lo..=hi` of shift `shift`, within `[ta, tb]`.
    fn span(&self, shift: u32, lo: [i64; 3], hi: [i64; 3], ta: f64, tb: f64) -> (f64, f64) {
        let fine = |v: [i64; 3], end: i64| v.map(|c| (c + end) << shift);
        let (near, far) = first_contact(
            self.source.grid(),
            self.origin,
            self.direction,
            fine(lo, 0),
            fine(hi, 1).map(|c| c - 1),
            [0.0; 3],
            tb,
        );
        (near.max(ta), far)
    }

    /// The cell of shift `shift` within `lo..=hi` along `axis` that the ray is in at time `ta`
    /// (entering it, where `ta` is a crossing): the same order of times the DDA steps by.
    fn start(&self, axis: usize, shift: u32, lo: i64, hi: i64, ta: f64) -> i64 {
        let d = self.direction.to_array()[axis];
        if d == 0.0 {
            // Inside `[plane(c), plane(c + 1))`: found by the planes themselves.
            let o = self.origin.to_array()[axis];
            let grid = self.source.grid();
            let (mut a, mut b) = (lo, hi);
            while a < b {
                let m = a + (b - a + 1) / 2;
                if plane(grid, axis, m << shift) <= o { a = m } else { b = m - 1 }
            }
            return a;
        }
        let (mut a, mut b) = (lo, hi);
        if d > 0.0 {
            // The last cell whose lower plane is crossed by `ta`.
            while a < b {
                let m = a + (b - a + 1) / 2;
                if self.t(axis, shift, m) <= ta { a = m } else { b = m - 1 }
            }
        } else {
            // The first cell whose upper plane is crossed by `ta`.
            while a < b {
                let m = a + (b - a) / 2;
                if self.t(axis, shift, m + 1) <= ta { b = m } else { a = m + 1 }
            }
        }
        a
    }

    /// The DDA over the cells `lo..=hi` of level `level` (shift `shifts[level]`) from `ta` to
    /// `tb`, descending into each marked cell met for a positive length: the first hit.
    fn range(
        &mut self,
        shifts: &[u32],
        level: usize,
        lo: [i64; 3],
        hi: [i64; 3],
        ta: f64,
        tb: f64,
    ) -> Option<Hit> {
        let shift = shifts[level];
        let d = self.direction.to_array();
        let mut c: [i64; 3] = std::array::from_fn(|a| self.start(a, shift, lo[a], hi[a], ta));
        let mut enter = ta;
        loop {
            self.steps += 1;
            if self.steps > MAX_RAY_STEPS {
                self.stopped = true;
                return None;
            }
            // When the ray leaves this cell on each axis, and so the cell.
            let exits: [f64; 3] = std::array::from_fn(|a| match d[a] {
                v if v > 0.0 => self.t(a, shift, c[a] + 1),
                v if v < 0.0 => self.t(a, shift, c[a]),
                _ => f64::INFINITY,
            });
            let leave = exits[0].min(exits[1]).min(exits[2]);
            let exit = leave.min(tb);
            let inside = enter < exit || (enter == 0.0 && exit == 0.0 && self.direction == Vec3::ZERO);
            if inside && self.source.marked(shift, c) {
                if level == 0 {
                    return Some(Hit { cell: c, t: enter });
                }
                let r = shift - shifts[level - 1];
                let first = c.map(|v| v << r);
                let last = first.map(|v| v + (1 << r) - 1);
                if let Some(hit) = self.range(shifts, level - 1, first, last, enter, exit) {
                    return Some(hit);
                }
                if self.stopped {
                    return None;
                }
            }
            if leave >= tb || !leave.is_finite() {
                return None;
            }
            for a in 0..3 {
                if exits[a] == leave {
                    c[a] += if d[a] > 0.0 { 1 } else { -1 };
                }
            }
            if (0..3).any(|a| c[a] < lo[a] || c[a] > hi[a]) {
                return None;
            }
            enter = leave;
        }
    }
}

#[cfg(test)]
mod tests;
