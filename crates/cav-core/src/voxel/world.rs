//! The world volume: static matter (terrain, buildings, slabs) in chunks of 32³ finest cells, each
//! chunk a voxel tree with its own palette of materials, and the coarse bricks the far field draws.
//!
//! This is `plan/REBUILD.md` §5 and §5.2 ("static matter lives directly in the world volume, in
//! chunks") as the research note sizes it (`docs/research/s3-sparse-voxel-structures.md` §8): a
//! chunk is the **same tree type** as a body ([`VoxTree`]) on a grid of its own, and the world is a
//! sparse set of them keyed by [`ChunkKey`]. Nothing here holds the set: a chunk is made from the
//! world's pieces when it is asked for ([`voxelise_chunk`]), kept by whoever asked (the engine's
//! streaming, the read), and written to region files ([`super::region`]).
//!
//! Frames and units: the world's frame (x east, y north, z up), metres. A chunk's corner is
//! `origin + 32·pitch·key`; its cells are `pitch` metres. Masses are kilograms, densities kg/m³.
//!
//! **Several materials.** A chunk's leaves carry an index into the chunk's palette, which lists
//! the world materials it holds (at most [`MAX_MATERIALS`]). Pieces may overlap: a sample point
//! belongs to the first piece, in the order given, that holds it. A finest cell whose samples
//! belong to two materials takes the material with more of them, and all its samples: the volume
//! is kept, and the minority's density is the majority's (an error of at most one cell layer at an
//! interface). So a chunk's mass is not `unit × samples` as a body's is: [`Chunk::cubes`] and
//! [`Chunk::moments`] weigh each leaf by its own material, and the tree's own `unit` and
//! `moments` (which weigh every sample alike) must not be used for a world chunk's mass.

use crate::Vec3;

use super::morton::{self, decode, span};
use super::shape::{Cover, Shape};
use super::tree::{Leaf, Moments, VoxTree};
use super::{Aabb, Budget, Grid, VoxelError};

/// A chunk's tree is `2^5 = 32` cells across.
pub const CHUNK_DEPTH: u8 = 5;
/// Finest cells along each side of a chunk.
pub const CHUNK_SIDE: u32 = 1 << CHUNK_DEPTH;
/// Finest cells in a chunk, and so the most leaves its tree can have.
pub const CHUNK_CELLS: usize = (CHUNK_SIDE * CHUNK_SIDE * CHUNK_SIDE) as usize;
/// The most materials a world may have: a leaf's palette index is a byte.
pub const MAX_MATERIALS: usize = 255;
/// The version of how a world's chunks are made from its pieces: the voxeliser (`cover`, the
/// sample points, a cell's material by majority), the solids' tests (terrain's height field and
/// its classification) and the precedence of overlapping pieces. A chunk cached on disk is keyed
/// by it as well as by the world's spec and the file format, so **bump it with any change that
/// makes a chunk come out differently**: a warm cache would otherwise serve the old chunks with
/// no warning (S4's review, I8).
pub const VOXELISER_VERSION: u32 = 2;
/// The most box tests and sample tests the voxelising of one chunk may make. A chunk's leaves are
/// bounded by its cells; this bounds its time (32³ cells × 64 samples × 4 pieces is about 8.4e6,
/// so a chunk cut by a few pieces at the finest sampling fits; one cut by hundreds is refused).
pub const MAX_CHUNK_WORK: u64 = 16_000_000;
/// Cells along each side of a brick: a brick is a chunk's size at its level.
pub const BRICK_SIDE: u32 = 32;
/// Cells along each side of a brick's sub-block: a brick is 4³ of them.
pub const SUB_SIDE: u32 = 8;

/// The largest magnitude a [`ChunkKey`]'s coordinate may have: `2^47` chunks. Within it a
/// chunk's finest cell, `32·key + 31`, stays below `2^53`, so a key, a cell index and a corner in
/// cells are all exact in an `f64` and no key arithmetic of this crate's callers (a child's
/// `2·key + 1`, a cell's `32·key + c`, a neighbour's `key ± 1`) can overflow an `i64`. At a 1 cm
/// pitch it is 4.5×10¹³ m from the origin, seven orders past a planet's radius
/// (`docs/research/worlds.md` §7).
pub const MAX_KEY: i64 = 1 << 47;

/// Where a chunk is: its place in the world's grid of chunks, `[x, y, z]`, from the world's
/// origin. A brick of level `k` is keyed the same way in units of `2^k` chunks.
///
/// Three `i64`, each within ±[`MAX_KEY`] (S25, TASK-S24-02; S5's was three `i32`, which a world
/// of 1 cm cells passes at 6.9×10⁸ m and whose cell index `32·key` passes at 2.1×10⁷ m). The
/// order is lexicographic in `(x, y, z)`, as it was, so every sum made in key order is made in the
/// same order. A packed Morton key is a function of this one, made where an order needs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkKey {
    /// East, chunks.
    pub x: i64,
    /// North, chunks.
    pub y: i64,
    /// Up, chunks.
    pub z: i64,
}

impl ChunkKey {
    /// The key `[x, y, z]`. A key from a position goes through [`WorldGrid::bricks_of`] (or
    /// [`Self::checked`]), which keeps it within ±[`MAX_KEY`]; what callers derive from such a key
    /// (a neighbour `k ± 1`, a child `2k + 1`, a cell `32k + 31`, a coarser ancestor) stays below
    /// 2⁵³ and cannot overflow an `i64`, so key arithmetic needs no checks.
    #[must_use]
    pub const fn new(x: i64, y: i64, z: i64) -> Self {
        Self { x, y, z }
    }

    /// The key `[x, y, z]` if each is within ±[`MAX_KEY`], else `None`.
    #[must_use]
    pub const fn checked(x: i64, y: i64, z: i64) -> Option<Self> {
        if Self::in_range(x) && Self::in_range(y) && Self::in_range(z) {
            Some(Self { x, y, z })
        } else {
            None
        }
    }

    const fn in_range(v: i64) -> bool {
        v.unsigned_abs() <= MAX_KEY as u64
    }

    /// The key of the brick of the next coarser level that holds this one: each coordinate
    /// halved, rounding down.
    #[must_use]
    pub const fn parent(self) -> Self {
        Self { x: self.x.div_euclid(2), y: self.y.div_euclid(2), z: self.z.div_euclid(2) }
    }

    /// The key as an array.
    #[must_use]
    pub const fn to_array(self) -> [i64; 3] {
        [self.x, self.y, self.z]
    }

    /// The key as `f64`, chunks: exact, as every coordinate is within ±[`MAX_KEY`] < 2⁵³.
    #[must_use]
    pub const fn to_f64(self) -> [f64; 3] {
        [self.x as f64, self.y as f64, self.z as f64]
    }
}

/// Identifier for a shared height-field evaluation group across layers of one recipe.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeightGroupKey {
    /// Unique group identifier.
    pub group: u64,
    /// This solid's index inside the group (`0..count`).
    pub member: usize,
    /// Number of height-field members in the group.
    pub count: usize,
}

/// What can be put in the world: anything with a box, a test of a point and a conservative
/// `cover` (the [`Shape`] contract without the closed-form moments, which terrain has not).
pub trait Solid: Sync + Send {
    /// A box holding the whole solid, metres, the world's frame.
    fn bounds(&self) -> Aabb;
    /// Whether `point` is inside, its surface counting as inside.
    fn contains(&self, point: Vec3) -> bool;
    /// What the solid says about every point of `boxed`: conservative, as [`Shape::cover`].
    fn cover(&self, boxed: &Aabb) -> Cover;
    /// If this solid is a 2-D height field over an XY rectangle (`z` in `[bottom, top]`),
    /// returns `Some((bottom, top))` at `(x, y)` (or `Some((f64::INFINITY, f64::NEG_INFINITY))`
    /// when `(x, y)` is outside the XY rectangle); `None` when not a height field.
    fn height_at(&self, _x: f64, _y: f64) -> Option<(f64, f64)> {
        None
    }

    /// Returns this solid's shared height-field evaluation group, when it shares a compiled DAG with siblings.
    #[doc(hidden)]
    fn height_group(&self) -> Option<HeightGroupKey> {
        None
    }

    /// Evaluates all members of this solid's shared height-field group at `(x, y)`, pushing `(bottom, top)` per member into `out`.
    #[doc(hidden)]
    fn eval_height_group(&self, _x: f64, _y: f64, _out: &mut Vec<(f64, f64)>) -> bool {
        false
    }

    /// Optional forest role `(forest_id, is_wood)` so coarse `AnyCover` cells overlapping both thin
    /// canopy wood and foliage of the same forest pick the foliage material.
    #[doc(hidden)]
    fn coarse_forest_role(&self) -> Option<(u64, bool)> {
        None
    }

    /// Raw height interval `(raw_lo, raw_hi)` over `[b_lo_x..=b_hi_x] × [b_lo_y..=b_hi_y]` for a
    /// height-field solid, independent of `z`.
    #[doc(hidden)]
    fn height_box_raw(&self, _b_lo_x: f64, _b_hi_x: f64, _b_lo_y: f64, _b_hi_y: f64) -> Option<(f64, f64)> {
        None
    }

    /// Completes `cover(b)` for a height-field solid given its precomputed `(raw_lo, raw_hi)`.
    #[doc(hidden)]
    fn cover_with_height_box(&self, b: &Aabb, _raw_lo: f64, _raw_hi: f64) -> Cover {
        self.cover(b)
    }

    /// Evaluates raw height intervals for all members of this solid's shared height group at once.
    #[doc(hidden)]
    fn eval_height_group_box(
        &self,
        _b_lo_x: f64,
        _b_hi_x: f64,
        _b_lo_y: f64,
        _b_hi_y: f64,
        _out: &mut Vec<Option<(f64, f64)>>,
    ) -> bool {
        false
    }
}

impl<S: Shape + ?Sized> Solid for S {
    fn bounds(&self) -> Aabb {
        Shape::bounds(self)
    }
    fn contains(&self, point: Vec3) -> bool {
        Shape::contains(self, point)
    }
    fn cover(&self, boxed: &Aabb) -> Cover {
        Shape::cover(self, boxed)
    }
}

/// One piece of the world: a solid of one world material (an index into the world's materials).
#[derive(Clone, Copy)]
pub struct Piece<'a> {
    /// The solid, in the world's frame.
    pub solid: &'a dyn Solid,
    /// Its material: an index into the world's materials, below [`MAX_MATERIALS`].
    pub material: u8,
}

/// The world's grid: where chunk `[0, 0, 0]` starts, the side of a finest cell and how finely a
/// cell is sampled. Every chunk of a world is on it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldGrid {
    /// The corner of chunk `[0, 0, 0]`, metres, the world's frame.
    pub origin: Vec3,
    /// The side of a finest cell, metres.
    pub pitch: f64,
    /// Sample points along each side of a finest cell, 1 to [`super::MAX_SUPERSAMPLE`].
    pub supersample: u8,
}

impl WorldGrid {
    /// The side of a brick of level `level` (a chunk at level 0), metres.
    #[must_use]
    pub fn brick_side(&self, level: u8) -> f64 {
        self.pitch * f64::from(BRICK_SIDE) * f64::from(1u32 << level)
    }

    /// The side of a chunk, metres.
    #[must_use]
    pub fn chunk_side(&self) -> f64 {
        self.brick_side(0)
    }

    /// The box of brick `key` of level `level` (a chunk at level 0), metres, the world's frame.
    #[must_use]
    pub fn brick_box(&self, level: u8, key: ChunkKey) -> Aabb {
        let side = self.brick_side(level);
        let [x, y, z] = key.to_f64();
        let lo = self.origin + Vec3::new(x, y, z) * side;
        Aabb::new(lo, lo + Vec3::new(side, side, side))
    }

    /// The corner of brick `key` of level `level` as an offset from `from` (a point of the world's
    /// frame, metres): `(origin − from) + key · side`, formed in `f64`, which is what a GPU number
    /// is made of (S25, TASK-S24-03: the draw's origins, the bricks', the seams' centres). Nothing
    /// absolute reaches an `f32`: the offset is within a view of `from`, so its rounding to `f32`
    /// is relative to the view, not to the distance from the world's origin.
    ///
    /// Exact when the pitch is a dyadic rational (`m · 2⁻ᵏ`, the key, origin and `from` within 2⁵³
    /// of it), as every sum of the three has then at most 53 bits: a world moved by a whole
    /// number of metres draws from the same offsets, bit for bit. With another pitch (`0.1`) the
    /// product `key · side` is carried with its rounding error, so the offset of a brick near
    /// `from` is within about an ulp of *its own size* (measured 7×10⁻¹⁵ m at 10⁷ m: `brick_offsets_are_nearly_exact_on_any_pitch`),
    /// where `brick_box(..).lo − from` (the draw's formula before S25's TASK-S24-03) is rounded at
    /// `|origin + key · side|`: up to 0.95 nm at 10⁷ m (measured worst 0.75 nm; 10⁻⁸ of a 10 cm cell).
    #[must_use]
    pub fn brick_lo_from(&self, level: u8, key: ChunkKey, from: Vec3) -> Vec3 {
        let side = self.brick_side(level);
        let [x, y, z] = key.to_f64();
        // `key · side` as a product and its rounding error (Dekker's two-product: no fused
        // multiply-add, which generators may not call and which differs by target), added last: the offset is then within an ulp of its own size, not of the
        // distance from the origin that `origin + key · side` is rounded at.
        let ((px, ex), (py, ey), (pz, ez)) = (
            crate::trig::two_product(x, side),
            crate::trig::two_product(y, side),
            crate::trig::two_product(z, side),
        );
        let (product, error) = (Vec3::new(px, py, pz), Vec3::new(ex, ey, ez));
        ((self.origin - from) + product) + error
    }

    /// The box of chunk `key`.
    #[must_use]
    pub fn chunk_box(&self, key: ChunkKey) -> Aabb {
        self.brick_box(0, key)
    }

    /// The tree grid of chunk `key`: depth 5, every cell used.
    #[must_use]
    pub fn chunk_grid(&self, key: ChunkKey) -> Grid {
        Grid {
            origin: self.chunk_box(key).lo,
            pitch: self.pitch,
            depth: CHUNK_DEPTH,
            cells: [CHUNK_SIDE; 3],
            supersample: self.supersample,
        }
    }

    /// The keys of the bricks of level `level` that `boxed` touches, as an inclusive range `(lo,
    /// hi)`. A coordinate beyond ±[`MAX_KEY`] is clamped to it (a NaN is 0).
    #[must_use]
    pub fn bricks_of(&self, level: u8, boxed: &Aabb) -> (ChunkKey, ChunkKey) {
        let side = self.brick_side(level);
        let limit = MAX_KEY as f64;
        let at = |v: f64, o: f64| ((v - o) / side).floor().clamp(-limit, limit) as i64;
        let (o, lo, hi) = (self.origin, boxed.lo, boxed.hi);
        (
            ChunkKey::new(at(lo.x, o.x), at(lo.y, o.y), at(lo.z, o.z)),
            ChunkKey::new(at(hi.x, o.x), at(hi.y, o.y), at(hi.z, o.z)),
        )
    }

    /// The volume a sample point stands for, cubic metres: `pitch³ / k³`.
    #[must_use]
    pub fn sample_volume(&self) -> f64 {
        self.pitch * self.pitch * self.pitch / f64::from(u32::from(self.supersample).pow(3))
    }
}

/// One chunk of the world: its tree on its own grid, and the world materials its leaves name.
#[derive(Clone, Debug, PartialEq)]
pub struct Chunk {
    /// Where it is.
    pub key: ChunkKey,
    /// Its matter: leaves of counts, each leaf's `material` an index into `palette`. The tree's
    /// `unit` and `moments` weigh every sample alike; for masses use [`Self::cubes`].
    pub tree: VoxTree,
    /// The world materials it holds, ascending: leaf material `i` is world material `palette[i]`.
    pub palette: Vec<u8>,
}

impl Chunk {
    /// The world material of `leaf`.
    #[must_use]
    pub fn material(&self, leaf: &Leaf) -> u8 {
        self.palette[usize::from(leaf.material)]
    }

    /// The leaves as uniform cubes: `(centre, metres, the world's frame; mass, kg; side, m)`, in
    /// Morton order. `densities` are the world materials', kg/m³, by world index.
    ///
    /// # Panics
    /// When a palette entry has no density in `densities`.
    #[must_use]
    pub fn cubes(&self, grid: &WorldGrid, densities: &[f64]) -> Vec<(Vec3, f64, f64)> {
        let sample = grid.sample_volume();
        self.tree
            .leaves
            .iter()
            .map(|leaf| {
                let density = densities[usize::from(self.material(leaf))];
                let mass = leaf.samples() as f64 * sample * density;
                (self.tree.block_centre(leaf.key, leaf.level), mass, self.tree.side(leaf.level))
            })
            .collect()
    }

    /// The chunk's mass moments, each leaf a uniform cube of its own material's density, summed in
    /// Morton order ([`Moments::combine`]). Zero mass when every material it holds weighs nothing.
    #[must_use]
    pub fn moments(&self, grid: &WorldGrid, densities: &[f64]) -> Moments {
        let parts: Vec<Moments> = self
            .cubes(grid, densities)
            .into_iter()
            .filter(|(_, mass, _)| *mass > 0.0)
            .map(|(centre, mass, side)| Moments::cube(mass, side, centre))
            .collect();
        if parts.is_empty() {
            return Moments {
                mass: 0.0,
                centre: grid.chunk_box(self.key).centre(),
                second: [0.0; 6],
                third: [0.0; 10],
            };
        }
        Moments::combine(&parts)
    }

    /// The bytes it holds, roughly: the tree's and the palette's.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.tree.bytes() + self.palette.len() + size_of::<Self>()
    }

    /// Resident heap bytes allocated inside this chunk (`tree` capacities + `palette` capacity).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.tree.resident_bytes() + self.palette.capacity()
    }

    /// Whether finest cell `[x, y, z]` (each below 32) holds matter.
    #[must_use]
    pub fn occupied(&self, cell: [u32; 3]) -> bool {
        let key = morton::encode(cell);
        let at = self.tree.leaves.partition_point(|leaf| leaf.end() <= u64::from(key));
        self.tree.leaves.get(at).is_some_and(|leaf| leaf.key <= key)
    }

    /// Every finest cell's count and world material (0 where empty), x fastest: the chunk
    /// expanded, as the raster oracle ([`raster_chunk`]) gives it.
    #[must_use]
    pub fn expand(&self) -> (Vec<u8>, Vec<u8>) {
        let mut counts = vec![0u8; CHUNK_CELLS];
        let mut materials = vec![0u8; CHUNK_CELLS];
        for leaf in &self.tree.leaves {
            let [cx, cy, cz] = decode(leaf.key);
            let side = 1u32 << leaf.level;
            for z in cz..cz + side {
                for y in cy..cy + side {
                    for x in cx..cx + side {
                        let i = cell_index([x, y, z]);
                        counts[i] = leaf.count;
                        materials[i] = self.material(leaf);
                    }
                }
            }
        }
        (counts, materials)
    }
}

/// What the picture needs of a chunk: its leaves and palette, without the tree's nodes and
/// moments (which weigh twenty times as much and only the read needs). What streaming keeps
/// resident and the region files hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkCells {
    /// Where it is.
    pub key: ChunkKey,
    /// Its leaves, in Morton order, materials indexing `palette`.
    pub leaves: Vec<Leaf>,
    /// The world materials it holds, ascending.
    pub palette: Vec<u8>,
}

impl ChunkCells {
    /// An empty chunk's cells (`0` heap capacity).
    #[must_use]
    pub const fn empty(key: ChunkKey) -> Self {
        Self { key, leaves: Vec::new(), palette: Vec::new() }
    }

    /// A chunk's leaves and palette.
    #[must_use]
    pub fn of(chunk: &Chunk) -> Self {
        let mut leaves = chunk.tree.leaves.clone();
        leaves.shrink_to_fit();
        let mut palette = chunk.palette.clone();
        palette.shrink_to_fit();
        Self { key: chunk.key, leaves, palette }
    }

    /// Every finest cell's world material plus one (0 where empty), x fastest ([`cell_index`]).
    #[must_use]
    pub fn materials(&self) -> Vec<u8> {
        let mut out = vec![0u8; CHUNK_CELLS];
        for leaf in &self.leaves {
            let [cx, cy, cz] = decode(leaf.key);
            let side = 1u32 << leaf.level;
            let m = self.palette[usize::from(leaf.material)].saturating_add(1);
            for z in cz..cz + side {
                for y in cy..cy + side {
                    for x in cx..cx + side {
                        out[cell_index([x, y, z])] = m;
                    }
                }
            }
        }
        out
    }

    /// [`Self::materials`] in one layer only: the cells whose coordinate along `axis` (0 x, 1 y,
    /// 2 z) is `index` (0 to 31), every other cell 0. What a neighbour's mesher reads of this
    /// chunk, a thirty-second of the work of all of it (TASK-S4-27). Not for anything that reads
    /// outside that layer.
    #[must_use]
    pub fn materials_layer(&self, axis: usize, index: u32) -> Vec<u8> {
        let mut out = vec![0u8; CHUNK_CELLS];
        for leaf in &self.leaves {
            let lo = decode(leaf.key);
            let side = 1u32 << leaf.level;
            if index < lo[axis] || index >= lo[axis] + side {
                continue;
            }
            let m = self.palette[usize::from(leaf.material)].saturating_add(1);
            let mut from = lo;
            let mut to = lo.map(|v| v + side);
            from[axis] = index;
            to[axis] = index + 1;
            for z in from[2]..to[2] {
                for y in from[1]..to[1] {
                    for x in from[0]..to[0] {
                        out[cell_index([x, y, z])] = m;
                    }
                }
            }
        }
        out
    }

    /// The bytes it holds.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.leaves.capacity() * size_of::<Leaf>() + self.palette.capacity() + size_of::<Self>()
    }

    /// Resident heap bytes allocated inside these chunk cells (`leaves` and `palette` capacities).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.leaves.capacity() * size_of::<Leaf>() + self.palette.capacity()
    }

    /// Rebuilds the full [`Chunk`] (including its [`VoxTree`] internal nodes and moments) on
    /// `grid` from these leaves and palette, checking every invariant of [`super::packed::decode_chunk`].
    ///
    /// # Errors
    /// When the palette or leaves are invalid on `grid`.
    pub fn to_chunk(&self, grid: &WorldGrid) -> Result<Chunk, VoxelError> {
        let bad = |what: &str| VoxelError(format!("chunk {:?}: {what}", self.key.to_array()));
        if !(1..=super::MAX_SUPERSAMPLE).contains(&grid.supersample) {
            return Err(bad(&format!(
                "supersample {} is not from 1 to {}",
                grid.supersample,
                super::MAX_SUPERSAMPLE
            )));
        }
        if self.leaves.is_empty() {
            return Err(bad("an empty chunk has no leaves"));
        }
        if self.palette.is_empty()
            || self.palette.len() > MAX_MATERIALS
            || self.palette.windows(2).any(|w| w[0] >= w[1])
            || self.palette.iter().any(|&m| usize::from(m) >= MAX_MATERIALS)
        {
            return Err(bad("the palette is not ascending world materials"));
        }
        let full = u32::from(grid.supersample).pow(3);
        let chunk_span = morton::span(CHUNK_DEPTH);
        let mut cursor = 0u32;
        for leaf in &self.leaves {
            if leaf.level > CHUNK_DEPTH {
                return Err(bad("a leaf level exceeds chunk depth"));
            }
            if usize::from(leaf.material) >= self.palette.len() {
                return Err(bad("a leaf names a palette entry past the palette"));
            }
            let span = morton::span(leaf.level);
            if leaf.key & (span - 1) != 0 {
                return Err(bad("a leaf key is not aligned to its level"));
            }
            if leaf.key < cursor {
                return Err(bad("leaves are not in strictly ascending non-overlapping Morton order"));
            }
            cursor = leaf.key.saturating_add(span);
            if cursor > chunk_span {
                return Err(bad("a leaf lies outside the chunk"));
            }
            if leaf.count == 0 || u32::from(leaf.count) > full {
                return Err(bad("a leaf sample count is outside 1..=full"));
            }
        }
        super::region::build_chunk(grid, self.key, self.palette.clone(), self.leaves.clone())
    }
}

/// The index of chunk cell `[x, y, z]` in an expanded chunk: x fastest, then y, then z.
#[must_use]
pub const fn cell_index(cell: [u32; 3]) -> usize {
    (cell[0] + CHUNK_SIDE * (cell[1] + CHUNK_SIDE * cell[2])) as usize
}

/// How one finest cell's samples fall: the count inside any piece and the material it takes
/// (the one with most samples; on a tie, the lower world index), or `None` when empty.
fn classify(pieces: &[Piece<'_>], grid: &Grid, cell: [u32; 3], work: &mut u64) -> Option<(u8, u8)> {
    if grid.supersample == 1 {
        let point = grid.sample(cell, [0, 0, 0]);
        for piece in pieces {
            *work += 1;
            if piece.solid.contains(point) {
                return Some((1, piece.material));
            }
        }
        return None;
    }
    let k = u32::from(grid.supersample);
    let mut per = [0u16; MAX_MATERIALS + 1];
    let mut inside = 0u8;
    for c in 0..k {
        for b in 0..k {
            for a in 0..k {
                let point = grid.sample(cell, [a, b, c]);
                for piece in pieces {
                    *work += 1;
                    if piece.solid.contains(point) {
                        per[usize::from(piece.material)] += 1;
                        inside += 1;
                        break;
                    }
                }
            }
        }
    }
    if inside == 0 {
        return None;
    }
    let mut best = 0usize;
    for m in 1..per.len() {
        if per[m] > per[best] {
            best = m;
        }
    }
    Some((inside, best as u8))
}

/// The raster oracle for a chunk: every finest cell classified sample by sample, no `cover` at
/// all. Returns `(counts, world materials)` as [`Chunk::expand`] lays them out. For tests.
#[must_use]
pub fn raster_chunk(pieces: &[Piece<'_>], grid: &WorldGrid, key: ChunkKey) -> (Vec<u8>, Vec<u8>) {
    let tree_grid = grid.chunk_grid(key);
    let mut counts = vec![0u8; CHUNK_CELLS];
    let mut materials = vec![0u8; CHUNK_CELLS];
    let mut work = 0;
    for z in 0..CHUNK_SIDE {
        for y in 0..CHUNK_SIDE {
            for x in 0..CHUNK_SIDE {
                if let Some((count, material)) = classify(pieces, &tree_grid, [x, y, z], &mut work) {
                    let i = cell_index([x, y, z]);
                    counts[i] = count;
                    materials[i] = material;
                }
            }
        }
    }
    (counts, materials)
}

/// Chunk `key` of the world made of `pieces` (in order of precedence) on `grid`, top-down: a
/// block no piece reaches is skipped, a block the first piece that reaches it covers wholly is one
/// full leaf, a mixed block is split, and at the finest level the samples are counted
/// ([`raster_chunk`]'s rule). Eight equal leaves are merged, as a body's are. `None` when the
/// chunk holds nothing.
///
/// # Errors
/// When the work passes [`MAX_CHUNK_WORK`], a material is not below [`MAX_MATERIALS`], or the
/// supersampling is outside 1 to [`super::MAX_SUPERSAMPLE`].
pub fn voxelise_chunk(
    pieces: &[Piece<'_>],
    grid: &WorldGrid,
    key: ChunkKey,
) -> Result<Option<Chunk>, VoxelError> {
    voxelise_chunk_within(pieces, grid, key, MAX_CHUNK_WORK)
}

/// [`voxelise_chunk`] within `max_work` box and sample tests: for tests of the refusal.
///
/// # Errors
/// As [`voxelise_chunk`], with `max_work`.
pub fn voxelise_chunk_within(
    pieces: &[Piece<'_>],
    grid: &WorldGrid,
    key: ChunkKey,
    max_work: u64,
) -> Result<Option<Chunk>, VoxelError> {
    if !(1..=super::MAX_SUPERSAMPLE).contains(&grid.supersample) {
        return Err(VoxelError(format!(
            "supersample: {} must be from 1 to {}",
            grid.supersample,
            super::MAX_SUPERSAMPLE
        )));
    }
    if let Some(piece) = pieces.iter().find(|p| usize::from(p.material) >= MAX_MATERIALS) {
        return Err(VoxelError(format!(
            "material {} is past the {MAX_MATERIALS} a world holds",
            piece.material
        )));
    }
    let tree_grid = grid.chunk_grid(key);
    let boxed = grid.chunk_box(key);
    // Only the pieces whose boxes reach the chunk, in their order.
    let near: Vec<Piece<'_>> = pieces.iter().copied().filter(|p| p.solid.bounds().overlaps(&boxed)).collect();
    if near.is_empty() {
        return Ok(None);
    }
    let root_len = near.len();
    let mut walk = ChunkWalk { grid: &tree_grid, active_buf: near, leaves: Vec::new(), work: 0, max_work };
    walk.visit(0, root_len, 0, CHUNK_DEPTH)?;
    if walk.leaves.is_empty() {
        return Ok(None);
    }
    // The palette: the world materials the leaves name, ascending; leaves renamed to it.
    let mut present = [false; MAX_MATERIALS];
    for l in &walk.leaves {
        present[usize::from(l.material)] = true;
    }
    let mut palette = Vec::with_capacity(8);
    let mut remap = [0u8; MAX_MATERIALS];
    for (m, &has) in present.iter().enumerate() {
        if has {
            remap[m] = palette.len() as u8;
            palette.push(m as u8);
        }
    }
    for leaf in &mut walk.leaves {
        leaf.material = remap[usize::from(leaf.material)];
    }
    let samples: u64 = walk.leaves.iter().map(Leaf::samples).sum();
    // The tree's own unit is one sample's worth; masses come from `Chunk::cubes`.
    let tree = VoxTree::build_within(tree_grid, walk.leaves, samples as f64, Budget::DEFAULT)?;
    Ok(Some(Chunk { key, tree, palette }))
}

struct ChunkWalk<'a> {
    grid: &'a Grid,
    active_buf: Vec<Piece<'a>>,
    leaves: Vec<Leaf>,
    work: u64,
    max_work: u64,
}

impl ChunkWalk<'_> {
    fn spend(&mut self) -> Result<(), VoxelError> {
        if self.work > self.max_work {
            return Err(VoxelError(format!(
                "voxelising a chunk would take more than {} box and sample tests: use fewer overlapping \
                 pieces, a coarser pitch or less supersampling",
                self.max_work
            )));
        }
        Ok(())
    }

    fn visit(
        &mut self,
        active_start: usize,
        active_len: usize,
        key: u32,
        level: u8,
    ) -> Result<(), VoxelError> {
        let corner = decode(key);
        let side = 1u32 << level;
        let boxed = self.grid.sample_box(corner, side);
        // The pieces that may reach this block, in order; the first that covers it wholly owns it.
        let out_start = self.active_buf.len();
        let full = self.grid.samples_per_cell() as u8;
        for pos in active_start..active_start + active_len {
            let piece = self.active_buf[pos];
            self.work += 1;
            match piece.solid.cover(&boxed) {
                Cover::Outside => {}
                Cover::Inside if self.active_buf.len() == out_start => {
                    self.spend()?;
                    self.leaves.push(Leaf { key, level, count: full, material: piece.material });
                    return Ok(());
                }
                _ => self.active_buf.push(piece),
            }
        }
        if let Err(e) = self.spend() {
            self.active_buf.truncate(out_start);
            return Err(e);
        }
        let out_len = self.active_buf.len() - out_start;
        if out_len == 0 {
            return Ok(());
        }
        if level == 0 {
            let found =
                classify(&self.active_buf[out_start..out_start + out_len], self.grid, corner, &mut self.work);
            self.active_buf.truncate(out_start);
            self.spend()?;
            if let Some((count, material)) = found {
                self.leaves.push(Leaf { key, level, count, material });
            }
            return Ok(());
        }
        let before = self.leaves.len();
        for octant in 0..8 {
            if let Err(e) = self.visit(out_start, out_len, morton::child(key, level, octant), level - 1) {
                self.active_buf.truncate(out_start);
                return Err(e);
            }
        }
        self.active_buf.truncate(out_start);
        let new = &self.leaves[before..];
        if new.len() == 8
            && new
                .iter()
                .all(|l| l.level == level - 1 && l.count == new[0].count && l.material == new[0].material)
        {
            let merged = Leaf { key, level, count: new[0].count, material: new[0].material };
            self.leaves.truncate(before);
            self.leaves.push(merged);
        }
        debug_assert!(self.leaves.len() <= before + span(level) as usize);
        Ok(())
    }
}

/// A brick of the far field: 32³ cells of `2^level · pitch` metres, carrying both its exact
/// octree-merged per-cell world materials ([`Self::cells`], greedy-meshed into 8-byte quads by
/// `cav-render` so coarse LOD levels have zero sub-block material smearing; `TASK-S25-48`, `WL-M3`)
/// and its occupancy bitgrid + 4³ `8³`-cell summary mask (`bits`, `mask`, `materials`) for ray
/// queries and parity tests. Never read by the instrument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Brick {
    /// Its level: cells of `2^level` finest cells.
    pub level: u8,
    /// Where it is, in units of bricks of its level.
    pub key: ChunkKey,
    /// Cell `[x, y, z]` is bit `i % 32` of word `i / 32`, `i = x + 32 y + 1024 z`.
    pub bits: Vec<u32>,
    /// Sub-block `[a, b, c]` (each 0 to 3) is bit `a + 4 b + 16 c`: set when any of its cells is.
    pub mask: u64,
    /// The commonest world material of each 8³ sub-block (in the mask's order, 0 where empty),
    /// kept for the standalone `march` parity kernel and `WL-M3`'s sub-block smearing control.
    pub materials: [u8; 64],
    /// Exact octree-merged per-cell materials of this `32³` brick (`TASK-S25-48`, `WL-M3`), in the
    /// same [`ChunkCells`] representation as a level-0 chunk so every LOD level `0..11` runs
    /// through the bitwise greedy mesher with zero material smearing.
    pub cells: ChunkCells,
}

impl Brick {
    /// Words of occupancy bits a brick holds.
    pub const WORDS: usize = (BRICK_SIDE * BRICK_SIDE * BRICK_SIDE / 32) as usize;

    /// An empty brick.
    #[must_use]
    pub fn empty(level: u8, key: ChunkKey) -> Self {
        Self {
            level,
            key,
            bits: vec![0; Self::WORDS],
            mask: 0,
            materials: [0; 64],
            cells: ChunkCells::empty(key),
        }
    }

    /// Approximate struct and heap bytes held by this brick.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bits.capacity() * size_of::<u32>()
            + self.cells.leaves.capacity() * size_of::<Leaf>()
            + self.cells.palette.capacity()
            + size_of::<Self>()
    }

    /// Per-cell [`ChunkCells`] for greedy meshing: borrows [`Self::cells`] directly whenever
    /// populated (`brick_of_pieces`, [`Self::of_chunk`], [`Self::of_cells`]), and synthesises
    /// leaves from `bits` and `materials` only if a test built the brick manually via [`Self::set`].
    #[must_use]
    pub fn effective_cells(&self) -> std::borrow::Cow<'_, ChunkCells> {
        if !self.cells.leaves.is_empty() || self.mask == 0 {
            return std::borrow::Cow::Borrowed(&self.cells);
        }
        std::borrow::Cow::Owned(self.smeared_subblock_cells())
    }

    /// Synthesises a [`ChunkCells`] from [`Self::bits`] and the `4×4×4` (`8³`-cell) sub-block
    /// [`Self::materials`] table (`WL-M3` smearing control).
    #[must_use]
    pub fn smeared_subblock_cells(&self) -> ChunkCells {
        let mut leaves = Vec::new();
        for z in 0..BRICK_SIDE {
            for y in 0..BRICK_SIDE {
                for x in 0..BRICK_SIDE {
                    if self.get([x, y, z]) {
                        leaves.push(Leaf {
                            key: morton::encode([x, y, z]),
                            level: 0,
                            count: 1,
                            material: self.materials[sub_index([x, y, z])],
                        });
                    }
                }
            }
        }
        leaves.sort_unstable_by_key(|l| l.key);
        let mut palette: Vec<u8> = leaves.iter().map(|l| l.material).collect();
        palette.sort_unstable();
        palette.dedup();
        for leaf in &mut leaves {
            leaf.material = palette.binary_search(&leaf.material).unwrap_or(0) as u8;
        }
        ChunkCells { key: self.key, leaves, palette }
    }

    /// Whether cell `[x, y, z]` (each below 32) is occupied.
    #[must_use]
    pub fn get(&self, cell: [u32; 3]) -> bool {
        let i = cell[0] + BRICK_SIDE * (cell[1] + BRICK_SIDE * cell[2]);
        self.bits[(i / 32) as usize] >> (i % 32) & 1 == 1
    }

    /// Marks cell `[x, y, z]` occupied, and its sub-block.
    pub fn set(&mut self, cell: [u32; 3]) {
        let i = cell[0] + BRICK_SIDE * (cell[1] + BRICK_SIDE * cell[2]);
        self.bits[(i / 32) as usize] |= 1 << (i % 32);
        self.mask |= 1 << sub_index(cell);
    }

    /// How many cells are occupied.
    #[must_use]
    pub fn count(&self) -> u32 {
        self.bits.iter().map(|w| w.count_ones()).sum()
    }

    /// Resident heap bytes allocated inside this brick (`bits` capacity plus the exact per-cell
    /// [`Self::cells`]' leaves and palette, `TASK-S25-48`).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.bits.capacity() * size_of::<u32>() + self.cells.resident_bytes()
    }

    /// The level-0 brick of a chunk: a cell is occupied when its count is not zero; [`Self::cells`]
    /// holds exact per-cell materials and [`Self::materials`] each sub-block's commonest material.
    #[must_use]
    pub fn of_chunk(chunk: &Chunk) -> Self {
        let mut brick = Self::empty(0, chunk.key);
        let mut tally = vec![[0u32; MAX_MATERIALS + 1]; 64];
        for leaf in &chunk.tree.leaves {
            let [cx, cy, cz] = decode(leaf.key);
            let side = 1u32 << leaf.level;
            for z in cz..cz + side {
                for y in cy..cy + side {
                    for x in cx..cx + side {
                        brick.set([x, y, z]);
                        tally[sub_index([x, y, z])][usize::from(chunk.material(leaf))] += 1;
                    }
                }
            }
        }
        brick.take_materials(&tally);
        brick.cells = ChunkCells::of(chunk);
        brick
    }

    /// The level-0 brick of a resident chunk's cells ([`ChunkCells`], what streaming keeps): as
    /// [`Self::of_chunk`], the same bits and materials.
    #[must_use]
    pub fn of_cells(cells: &ChunkCells) -> Self {
        let mut brick = Self::empty(0, cells.key);
        let mut tally = vec![[0u32; MAX_MATERIALS + 1]; 64];
        for leaf in &cells.leaves {
            let [cx, cy, cz] = decode(leaf.key);
            let side = 1u32 << leaf.level;
            let material = cells.palette[usize::from(leaf.material)];
            for z in cz..cz + side {
                for y in cy..cy + side {
                    for x in cx..cx + side {
                        brick.set([x, y, z]);
                        tally[sub_index([x, y, z])][usize::from(material)] += 1;
                    }
                }
            }
        }
        brick.take_materials(&tally);
        let mut leaves = cells.leaves.clone();
        leaves.shrink_to_fit();
        let mut palette = cells.palette.clone();
        palette.shrink_to_fit();
        brick.cells = ChunkCells { key: cells.key, leaves, palette };
        brick
    }

    fn take_materials(&mut self, tally: &[[u32; MAX_MATERIALS + 1]]) {
        for (s, counts) in tally.iter().enumerate() {
            if self.mask >> s & 1 == 1 {
                let best = (0..counts.len()).fold(0, |b, m| if counts[m] > counts[b] { m } else { b });
                self.materials[s] = best as u8;
            }
        }
    }
}

/// The index of the sub-block holding cell `[x, y, z]` of a brick.
#[must_use]
pub const fn sub_index(cell: [u32; 3]) -> usize {
    ((cell[0] / SUB_SIDE) + 4 * (cell[1] / SUB_SIDE) + 16 * (cell[2] / SUB_SIDE)) as usize
}

/// Brick `key` of level `level` straight from the pieces, top-down as a chunk is made: a block
/// no piece reaches is skipped, a block the first piece that reaches it covers wholly is filled
/// with its material, a mixed block is split; a cell is occupied when some piece's `cover` of it
/// (and of every block above it) is not `Outside`, its material the first such piece's.
///
/// Carries exact octree-merged per-cell materials in [`Brick::cells`] (`TASK-S25-48`, `WL-M3`:
/// zero `8³` sub-block material smearing across levels `1..11`). Conservative (it holds every
/// finer brick's cells, and may add some at a surface), and its work goes as the surface, not the
/// volume. For level 1 and up; level 0 is [`Brick::of_chunk`]. `None` when empty.
#[must_use]
pub fn brick_of_pieces(pieces: &[Piece<'_>], grid: &WorldGrid, level: u8, key: ChunkKey) -> Option<Brick> {
    let boxed = grid.brick_box(level, key);
    let near: Vec<Piece<'_>> = pieces.iter().copied().filter(|p| p.solid.bounds().overlaps(&boxed)).collect();
    if near.is_empty() {
        return None;
    }
    let cell = boxed.size().x / f64::from(BRICK_SIDE);
    let mut brick = Brick::empty(level, key);
    let mut tally = vec![[0u32; MAX_MATERIALS + 1]; 64];
    let mut leaves = Vec::new();
    let col_boxes = (0..near.len()).map(|_| BrickColState::Unknown).collect();
    let mut walk = BrickWalk {
        near: &near,
        col_boxes,
        group_buf: Vec::new(),
        active_buf: (0..near.len()).collect(),
        lo: boxed.lo,
        cell,
        brick: &mut brick,
        tally: &mut tally,
        leaves: &mut leaves,
    };
    walk.fill(0, near.len(), 0, CHUNK_DEPTH);
    if brick.mask == 0 {
        return None;
    }
    brick.take_materials(&tally);
    let mut palette: Vec<u8> = leaves.iter().map(|l| l.material).collect();
    palette.sort_unstable();
    palette.dedup();
    for leaf in &mut leaves {
        leaf.material = palette.binary_search(&leaf.material).unwrap_or(0) as u8;
    }
    leaves.shrink_to_fit();
    palette.shrink_to_fit();
    brick.cells = ChunkCells { key, leaves, palette };
    Some(brick)
}

const BRICK_COL_SLOTS: usize = 16 + 64 + 256 + 1024;

#[inline]
fn brick_col_slot(depth: u8, cx: u32, cy: u32) -> usize {
    match depth {
        3 => ((cy >> 3) * 4 + (cx >> 3)) as usize,
        2 => 16 + ((cy >> 2) * 8 + (cx >> 2)) as usize,
        1 => 80 + ((cy >> 1) * 16 + (cx >> 1)) as usize,
        _ => 336 + (cy * 32 + cx) as usize,
    }
}

enum BrickColState {
    Unknown,
    None,
    Slots(Vec<Option<(f64, f64)>>),
}

struct BrickWalk<'a> {
    near: &'a [Piece<'a>],
    col_boxes: Vec<BrickColState>,
    group_buf: Vec<Option<(f64, f64)>>,
    active_buf: Vec<usize>,
    lo: Vec3,
    cell: f64,
    brick: &'a mut Brick,
    tally: &'a mut [[u32; MAX_MATERIALS + 1]],
    leaves: &'a mut Vec<Leaf>,
}

impl BrickWalk<'_> {
    fn cover_piece(&mut self, idx: usize, block: &Aabb, depth: u8, corner: [u32; 3]) -> Cover {
        let piece = &self.near[idx];
        if depth > 3 {
            return piece.solid.cover(block);
        }
        let slot = brick_col_slot(depth, corner[0], corner[1]);
        match &self.col_boxes[idx] {
            BrickColState::None => return piece.solid.cover(block),
            BrickColState::Slots(slots) => {
                if let Some((raw_lo, raw_hi)) = slots[slot] {
                    return piece.solid.cover_with_height_box(block, raw_lo, raw_hi);
                }
            }
            BrickColState::Unknown => {
                if piece.solid.height_box_raw(block.lo.x, block.hi.x, block.lo.y, block.hi.y).is_some() {
                    self.col_boxes[idx] = BrickColState::Slots(vec![None; BRICK_COL_SLOTS]);
                } else {
                    self.col_boxes[idx] = BrickColState::None;
                    return piece.solid.cover(block);
                }
            }
        }
        if let Some(gk) = piece.solid.height_group()
            && piece.solid.eval_height_group_box(
                block.lo.x,
                block.hi.x,
                block.lo.y,
                block.hi.y,
                &mut self.group_buf,
            )
        {
            for (other_idx, other) in self.near.iter().enumerate() {
                if let Some(ogk) = other.solid.height_group()
                    && ogk.group == gk.group
                    && let Some(Some(raw)) = self.group_buf.get(ogk.member).copied()
                {
                    if matches!(self.col_boxes[other_idx], BrickColState::Unknown) {
                        self.col_boxes[other_idx] = BrickColState::Slots(vec![None; BRICK_COL_SLOTS]);
                    }
                    if let BrickColState::Slots(slots) = &mut self.col_boxes[other_idx] {
                        slots[slot] = Some(raw);
                    }
                }
            }
            if let BrickColState::Slots(slots) = &self.col_boxes[idx]
                && let Some((raw_lo, raw_hi)) = slots[slot]
            {
                return piece.solid.cover_with_height_box(block, raw_lo, raw_hi);
            }
        }
        let raw = piece
            .solid
            .height_box_raw(block.lo.x, block.hi.x, block.lo.y, block.hi.y)
            .expect("height_box_raw consistent");
        if let BrickColState::Slots(slots) = &mut self.col_boxes[idx] {
            slots[slot] = Some(raw);
        }
        piece.solid.cover_with_height_box(block, raw.0, raw.1)
    }

    fn fill(&mut self, active_start: usize, active_len: usize, morton_key: u32, depth: u8) {
        let corner = decode(morton_key);
        let side = 1u32 << depth;
        let at =
            self.lo + Vec3::new(f64::from(corner[0]), f64::from(corner[1]), f64::from(corner[2])) * self.cell;
        let s = f64::from(side) * self.cell;
        let block = Aabb::new(at, at + Vec3::new(s, s, s));
        let out_start = self.active_buf.len();
        let mut whole = None;
        for pos in active_start..active_start + active_len {
            let idx = self.active_buf[pos];
            let cover = self.cover_piece(idx, &block, depth, corner);
            match cover {
                Cover::Outside => {}
                Cover::Inside if self.active_buf.len() == out_start => {
                    whole = Some(self.near[idx].material);
                    break;
                }
                _ => self.active_buf.push(idx),
            }
        }
        let out_len = self.active_buf.len() - out_start;
        let first_idx = (out_len > 0).then(|| self.active_buf[out_start]);
        let material = match (whole, first_idx) {
            (Some(m), _) => m,
            (None, Some(first_idx)) if depth == 0 => {
                let first = self.near[first_idx];
                let mut m = first.material;
                if let Some((fid, true)) = first.solid.coarse_forest_role()
                    && let Some(fol_idx) = self.active_buf[out_start + 1..out_start + out_len]
                        .iter()
                        .copied()
                        .find(|&j| self.near[j].solid.coarse_forest_role() == Some((fid, false)))
                {
                    m = self.near[fol_idx].material;
                }
                m
            }
            (None, Some(_)) => {
                let before = self.leaves.len();
                for octant in 0..8u32 {
                    self.fill(out_start, out_len, morton::child(morton_key, depth, octant), depth - 1);
                }
                self.active_buf.truncate(out_start);
                let new = &self.leaves[before..];
                if new.len() == 8 && new.iter().all(|l| l.level == depth - 1 && l.material == new[0].material)
                {
                    let merged = Leaf { key: morton_key, level: depth, count: 1, material: new[0].material };
                    self.leaves.truncate(before);
                    self.leaves.push(merged);
                }
                return;
            }
            (None, None) => {
                self.active_buf.truncate(out_start);
                return;
            }
        };
        self.active_buf.truncate(out_start);
        self.leaves.push(Leaf { key: morton_key, level: depth, count: 1, material });
        for z in corner[2]..corner[2] + side {
            for y in corner[1]..corner[1] + side {
                for x in corner[0]..corner[0] + side {
                    self.brick.set([x, y, z]);
                    self.tally[sub_index([x, y, z])][usize::from(material)] += 1;
                }
            }
        }
    }
}

/// Rolling terrain over a rectangle: matter from `bottom` up to a surface `level + relief·f(x, y)`
/// with `|f| ≤ 1`, a sum of three octaves of crossed sines of wavelengths `wavelength`, half
/// and a quarter of it, their phases drawn from `seed`. Deterministic, smooth, bounded in slope,
/// so its `cover` is exact enough to voxelise a kilometre at centimetres. The sine is the portable
/// one ([`crate::trig`]), so the same chunk comes out on every platform and in the page (S25,
/// TASK-S24-05): it is the recipe's first layer ([`crate::recipe`], `Expr::Sines`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Terrain {
    /// The rectangle's south-west corner, `[x, y]`, metres.
    pub lo: [f64; 2],
    /// Its north-east corner, `[x, y]`, metres.
    pub hi: [f64; 2],
    /// The underside, metres, up.
    pub bottom: f64,
    /// The mean surface, metres, up.
    pub level: f64,
    /// How far the surface rises and falls about `level`, metres (0 for flat).
    pub relief: f64,
    /// The longest wavelength of the hills, metres.
    pub wavelength: f64,
    /// The phases' seed.
    pub seed: u64,
    /// Where the hills' phases are counted from, `[x, y]` metres, the world's frame: the hills
    /// are those of `(x − frame.x, y − frame.y)`. A world carries it as its grid's origin, so that
    /// the same world moved far away (its origin, its pieces and its towers together) has the same
    /// hills: the sine's argument is formed from an offset taken in `f64` (S25, TASK-S24-03), not
    /// from a position a million metres out. Zero reads the hills of the world's own axes.
    pub frame: [f64; 2],
}

impl Terrain {
    /// The surface's height at `(x, y)`, metres (inside the rectangle or not).
    #[must_use]
    pub fn height(&self, x: f64, y: f64) -> f64 {
        if self.relief == 0.0 {
            return self.level;
        }
        self.level
            + self.relief
                * crate::recipe::sines(x - self.frame[0], y - self.frame[1], self.wavelength, self.seed)
    }

    /// The most the surface can rise per metre in any direction: `√2 · relief · Σ wᵢ·2π·2ⁱ/λ`.
    #[must_use]
    pub fn slope(&self) -> f64 {
        self.relief.abs() * crate::recipe::sines_slope(self.wavelength)
    }
}

impl Solid for Terrain {
    fn bounds(&self) -> Aabb {
        Aabb::new(
            Vec3::new(self.lo[0], self.lo[1], self.bottom),
            Vec3::new(self.hi[0], self.hi[1], self.level + self.relief.abs()),
        )
    }

    fn contains(&self, p: Vec3) -> bool {
        p.x >= self.lo[0]
            && p.x <= self.hi[0]
            && p.y >= self.lo[1]
            && p.y <= self.hi[1]
            && p.z >= self.bottom
            && p.z <= self.height(p.x, p.y)
    }

    fn cover(&self, b: &Aabb) -> Cover {
        height_field_cover(
            b,
            &HeightField {
                lo: self.lo,
                hi: self.hi,
                bottom: self.bottom,
                top: self.level + self.relief.abs(),
                slope: self.slope(),
                amplitude: self.relief.abs(),
                frame: self.frame,
            },
            |x, y| self.height(x, y),
        )
    }

    fn height_at(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        if x >= self.lo[0] && x <= self.hi[0] && y >= self.lo[1] && y <= self.hi[1] {
            Some((self.bottom, self.height(x, y)))
        } else {
            Some((f64::INFINITY, f64::NEG_INFINITY))
        }
    }
}

/// What [`height_field_cover`] needs to know of a height-field solid: matter over the rectangle
/// `lo` to `hi` (`[x, y]`, metres) from `bottom` up to a surface no higher than `top` and no
/// steeper than `slope` (rise per metre in any horizontal direction), which varies by at most
/// `amplitude` metres about its mean (a scale for the rounding slack).
#[derive(Clone, Copy, Debug)]
pub struct HeightField {
    /// The rectangle's south-west corner, `[x, y]`, metres.
    pub lo: [f64; 2],
    /// Its north-east corner, `[x, y]`, metres.
    pub hi: [f64; 2],
    /// The underside, metres, up.
    pub bottom: f64,
    /// The highest the surface can be, metres, up.
    pub top: f64,
    /// The steepest the surface is, metres per metre.
    pub slope: f64,
    /// A scale of the surface's variation, metres.
    pub amplitude: f64,
    /// Where the surface's function counts its positions from, `[x, y]` metres ([`Terrain::frame`];
    /// zero for a function of the world's axes). The rounding slack is scaled by the size of the
    /// *offsets* from it, not of the positions from the world's origin, so that the same world
    /// moved far away has the same cover (S25, TASK-S24-03).
    pub frame: [f64; 2],
}

/// What a height field says about the box `b`: [`Cover::Outside`] above its surface's highest
/// point over the footprint, [`Cover::Inside`] below its lowest and inside the rectangle, else
/// [`Cover::Mixed`]. The surface over the footprint is within `slope × half-diagonal` of its
/// value at the middle (`height_at`), plus rounding slack. Conservative; shared by [`Terrain`]
/// and the recipe's height-field layers so both say the same.
pub fn height_field_cover(b: &Aabb, f: &HeightField, height_at: impl Fn(f64, f64) -> f64) -> Cover {
    let whole = Aabb::new(Vec3::new(f.lo[0], f.lo[1], f.bottom), Vec3::new(f.hi[0], f.hi[1], f.top));
    // Every position as an offset from the frame (exact for neighbouring dyadic numbers), so that
    // the verdict is the same far from the origin as at it.
    let from = |v: Vec3| Vec3::new(v.x - f.frame[0], v.y - f.frame[1], v.z);
    let (whole, b_lo, b_hi) = (Aabb::new(from(whole.lo), from(whole.hi)), from(b.lo), from(b.hi));
    let scale = whole.lo.length().max(whole.hi.length()).max(b_lo.length()).max(b_hi.length());
    let slack = 1e-12 * scale;
    if !Aabb::new(b_lo, b_hi).grown(slack).overlaps(&whole) {
        return Cover::Outside;
    }
    let (cx, cy) = (0.5 * (b.lo.x + b.hi.x), 0.5 * (b.lo.y + b.hi.y));
    let (dx, dy) = (b.hi.x - b.lo.x, b.hi.y - b.lo.y);
    let reach = 0.5 * (dx * dx + dy * dy).sqrt();
    let h = height_at(cx, cy);
    let spread = f.slope * (reach + 1e-14 * scale) + 1e-9 * (f.amplitude + slack) + slack;
    if !h.is_finite() || !spread.is_finite() {
        return Cover::Mixed;
    }
    if b.lo.z > h + spread {
        return Cover::Outside;
    }
    let within = b_lo.x > whole.lo.x + slack
        && b_hi.x < whole.hi.x - slack
        && b_lo.y > whole.lo.y + slack
        && b_hi.y < whole.hi.y - slack
        && b_lo.z > f.bottom + slack;
    if within && b.hi.z < h - spread { Cover::Inside } else { Cover::Mixed }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::unit_from;
    use crate::voxel::shape::Cuboid;

    fn grid(pitch: f64, supersample: u8) -> WorldGrid {
        WorldGrid { origin: Vec3::new(-1.0, -2.0, -0.5), pitch, supersample }
    }

    fn cuboid(lo: [f64; 3], hi: [f64; 3]) -> Cuboid {
        let (lo, hi) = (Vec3::from_array(lo), Vec3::from_array(hi));
        Cuboid { centre: (lo + hi) * 0.5, half: (hi - lo) * 0.5 }
    }

    fn hills() -> Terrain {
        Terrain {
            lo: [-3.0, -4.0],
            hi: [9.0, 7.0],
            bottom: -0.4,
            level: 0.9,
            relief: 0.6,
            wavelength: 3.0,
            seed: 7,
            frame: [0.0; 2],
        }
    }

    #[test]
    fn keys_round_trip_at_the_planet_s_edge() {
        // S25 K1 (TASK-S24-02): keys at ±2^40 chunks, at ±MAX_KEY and at a planet's radius
        // (6.4e6 m) on a 1 cm grid, origin -> key -> origin exactly, and region files keyed by them.
        use super::super::region::{self, Header, REGION_SIDE};
        let cm = WorldGrid { origin: Vec3::ZERO, pitch: 0.01, supersample: 4 };
        // 2^-7 m: the nearest dyadic pitch to 1 cm, on which a corner is exact in any frame.
        let dyadic = WorldGrid { pitch: 1.0 / 128.0, ..cm };
        let edge = 1i64 << 40;
        let planet = 6.4e6;
        let at_planet = (planet / cm.chunk_side()).floor() as i64;
        assert_eq!(at_planet, 20_000_000);
        let coords = [edge, -edge, MAX_KEY, -MAX_KEY, at_planet, -at_planet - 1, 0, -1, edge - 1];
        let keys: Vec<ChunkKey> = coords
            .iter()
            .flat_map(|&c| [ChunkKey::new(c, -c, c), ChunkKey::new(c, 0, -1), ChunkKey::new(-1, c, 7)])
            .collect();
        let key_at = |grid: &WorldGrid, p: Vec3| grid.bricks_of(0, &Aabb::new(p, p)).0;
        for g in [&cm, &dyadic] {
            for &key in &keys {
                let boxed = g.chunk_box(key);
                // Origin -> key -> origin: the corner and the centre find the key, and the key
                // gives the same corner, bit for bit.
                assert_eq!(key_at(g, boxed.lo), key, "corner of {key:?} at pitch {}", g.pitch);
                assert_eq!(key_at(g, boxed.centre()), key, "centre of {key:?}");
                assert_eq!(
                    g.chunk_box(key_at(g, boxed.lo)).lo.to_array().map(f64::to_bits),
                    boxed.lo.to_array().map(f64::to_bits)
                );
                // The corner is the key times the side, exactly (no rounding at 2^40 chunks).
                assert_eq!(boxed.lo.x, key.to_f64()[0] * g.chunk_side());
                // Parent and child round-trip; the finest cell index is exact.
                let child = ChunkKey::new(2 * key.x + 1, 2 * key.y, 2 * key.z + 1);
                assert_eq!(child.parent(), key);
                let cell = key.x * i64::from(CHUNK_SIDE) + i64::from(CHUNK_SIDE) - 1;
                assert_eq!(cell as f64 as i64, cell);
            }
        }
        // A point at the planet's radius on each axis, either side, lies in the chunk its key names.
        for p in [Vec3::new(planet, -planet, planet), Vec3::new(-planet, planet, -planet)] {
            let key = key_at(&cm, p);
            let b = cm.chunk_box(key);
            assert!(
                (0..3).all(|a| b.lo.to_array()[a] <= p.to_array()[a] && p.to_array()[a] < b.hi.to_array()[a])
            );
        }
        // A position past the bound is clamped to it, never wrapped.
        let far = Vec3::new(1e300, -1e300, 0.0);
        assert_eq!(key_at(&cm, far), ChunkKey::new(MAX_KEY, -MAX_KEY, 0));
        assert_eq!(ChunkKey::checked(MAX_KEY + 1, 0, 0), None);
        assert_eq!(ChunkKey::checked(-MAX_KEY, 0, 0), Some(ChunkKey::new(-MAX_KEY, 0, 0)));
        // Region files keyed by them: the region and slot recompose the key; a header and an empty
        // chunk's record round-trip; a record read as another key is refused.
        for &key in &keys {
            let (r, slot) = region::region_of(key);
            let slot = slot as i64;
            let side = REGION_SIDE;
            let back = ChunkKey::new(
                r.x * side + slot % side,
                r.y * side + slot / side % side,
                r.z * side + slot / (side * side),
            );
            assert_eq!(back, key);
            let header = Header::new(0xC0FFEE, r);
            let bytes = header.encode();
            let len = bytes.len() as u64;
            assert_eq!(Header::decode(&bytes, 0xC0FFEE, r, len).unwrap(), header);
            let record = region::encode_chunk(key, cm.supersample, None);
            assert_eq!(region::decode_chunk(&record, &cm, key).unwrap(), None);
            let next = ChunkKey::new(key.x, key.y, key.z ^ 1);
            assert!(region::decode_chunk(&record, &cm, next).is_err());
        }
        // A real chunk at the planet's radius: voxelised, stored in its region, read back the same.
        let p = Vec3::new(planet, -planet, planet);
        let house = cuboid(
            [planet - 0.1, -planet - 0.1, planet - 0.05],
            [planet + 0.2, -planet + 0.15, planet + 0.1],
        );
        let pieces = [Piece { solid: &house, material: 2 }];
        let key = key_at(&cm, p);
        let chunk = voxelise_chunk(&pieces, &cm, key).unwrap().unwrap();
        let (r, slot) = region::region_of(key);
        let mut file = region::Region::new(1, r);
        file.put(slot, &region::encode_chunk(key, cm.supersample, Some(&chunk))).unwrap();
        let read = region::Region::decode(file.bytes.clone(), 1, r).unwrap();
        assert_eq!(region::decode_chunk(read.get(slot).unwrap(), &cm, key).unwrap(), Some(chunk));

        // Control: S5's key, three i32, overflows there. ±2^40 chunks does not fit at all, and
        // S5's clamp sent its corner to i32::MAX; at 6.4e6 m and 1 cm the chunk key itself fits
        // (2.0e7 < 2^31) but its sample coordinate (32 cells × 4 samples a chunk) does not.
        assert!(i32::try_from(edge).is_err());
        let s5 =
            |v: f64| (v / cm.chunk_side()).floor().clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32;
        let lo = cm.chunk_box(ChunkKey::new(edge, 0, 0)).lo;
        assert_ne!(i64::from(s5(lo.x)), edge);
        let per_chunk = i32::try_from(CHUNK_SIDE).unwrap() * i32::from(cm.supersample);
        assert_eq!(i32::try_from(at_planet).unwrap().checked_mul(per_chunk), None);
        assert_eq!(at_planet.checked_mul(i64::from(per_chunk)), Some(2_560_000_000));
    }

    #[test]
    fn a_chunk_is_the_raster_of_its_pieces() {
        // Terrain, a building on it of another material, a slab through both (later, so lower in
        // precedence): every case of the walk, at a pitch that cuts all of them.
        let terrain = hills();
        let house = cuboid([0.3, 0.1, 0.2], [2.05, 1.6, 2.4]);
        let slab = cuboid([-2.0, -3.0, 0.0], [5.0, 5.0, 0.33]);
        let pieces = [
            Piece { solid: &house, material: 2 },
            Piece { solid: &terrain, material: 0 },
            Piece { solid: &slab, material: 5 },
        ];
        let g = grid(0.1, 2);
        let mut seen = 0;
        for key in
            [ChunkKey::new(0, 0, 0), ChunkKey::new(1, 0, 0), ChunkKey::new(0, 1, 0), ChunkKey::new(1, 1, 0)]
        {
            let raster = raster_chunk(&pieces, &g, key);
            match voxelise_chunk(&pieces, &g, key).unwrap() {
                Some(chunk) => {
                    assert_eq!(chunk.expand(), raster, "chunk {key:?}");
                    assert!(chunk.palette.windows(2).all(|w| w[0] < w[1]));
                    seen += chunk.palette.len();
                }
                None => assert!(raster.0.iter().all(|&c| c == 0), "chunk {key:?}"),
            }
        }
        assert!(seen >= 4, "the chunks hold several materials between them: {seen}");
        // Control: a raster of other pieces (precedence swapped) differs where they overlap.
        let swapped = [
            Piece { solid: &slab, material: 5 },
            Piece { solid: &terrain, material: 0 },
            Piece { solid: &house, material: 2 },
        ];
        let chunk = voxelise_chunk(&pieces, &g, ChunkKey::new(0, 0, 0)).unwrap().unwrap();
        assert_ne!(chunk.expand(), raster_chunk(&swapped, &g, ChunkKey::new(0, 0, 0)));
    }

    #[test]
    fn a_layer_of_a_chunk_is_that_layer_of_its_cells() {
        // Terrain and a house: leaves of every size, cut by layers at both faces and inside.
        let terrain = hills();
        let house = cuboid([0.3, 0.1, 0.2], [2.05, 1.6, 2.4]);
        let pieces = [Piece { solid: &house, material: 2 }, Piece { solid: &terrain, material: 0 }];
        let g = grid(0.1, 2);
        let cells = ChunkCells::of(&voxelise_chunk(&pieces, &g, ChunkKey::new(0, 0, 0)).unwrap().unwrap());
        let all = cells.materials();
        let mut filled = 0;
        for axis in 0..3 {
            for index in [0, 7, 31] {
                let layer = cells.materials_layer(axis, index);
                for i in 0..CHUNK_CELLS {
                    let c = [i % 32, (i / 32) % 32, i / 1024].map(|v| v as u32);
                    let want = if c[axis] == index { all[i] } else { 0 };
                    assert_eq!(layer[i], want, "axis {axis}, layer {index}, cell {c:?}");
                    filled += usize::from(want != 0);
                }
            }
        }
        // Control: the layers hold matter, so the test could see a wrong one.
        assert!(filled > 1000, "{filled}");
    }

    #[test]
    fn chunks_tile_a_body_exactly() {
        // A box over several chunks, voxelised as one body on the same lattice (the body's grid
        // is centred on its box; its origin is put on the world's lattice by choosing the box).
        let g = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 3 };
        let boxed = cuboid([1.1, 2.0, 0.9], [13.3, 9.6, 4.45]);
        let pieces = [Piece { solid: &boxed, material: 0 }];
        let (lo, hi) = g.bricks_of(0, &Solid::bounds(&boxed));
        let mut samples = 0u64;
        let mut chunks = 0;
        for x in lo.x..=hi.x {
            for y in lo.y..=hi.y {
                for z in lo.z..=hi.z {
                    if let Some(chunk) = voxelise_chunk(&pieces, &g, ChunkKey::new(x, y, z)).unwrap() {
                        samples += chunk.tree.samples;
                        chunks += 1;
                    }
                }
            }
        }
        assert!(chunks >= 4, "{chunks}");
        // The same samples, counted cell by cell on the world's lattice.
        let k = 3u64;
        let along = |a: f64, b: f64| -> u64 {
            // Sample coordinates i·pitch/k + pitch/(2k) inside [a, b].
            let step = g.pitch / k as f64;
            (0..((b / step).ceil() as i64 + 2))
                .filter(|i| {
                    let s = (*i as f64 + 0.5) * step;
                    s >= a && s <= b
                })
                .count() as u64
        };
        let want = along(1.1, 13.3) * along(2.0, 9.6) * along(0.9, 4.45);
        assert_eq!(samples, want);
        // Control: the sum with one chunk left out is short.
        let one = voxelise_chunk(&pieces, &g, lo).unwrap().map_or(0, |c| c.tree.samples);
        assert!(one > 0 && samples - one < want);
    }

    #[test]
    fn a_chunk_past_its_work_is_refused() {
        let terrain = hills();
        let pieces = [Piece { solid: &terrain, material: 0 }];
        let g = grid(0.1, 4);
        assert!(voxelise_chunk(&pieces, &g, ChunkKey::new(0, 0, 0)).unwrap().is_some());
        let why = voxelise_chunk_within(&pieces, &g, ChunkKey::new(0, 0, 0), 1000).unwrap_err();
        assert!(why.0.contains("more than 1000"), "{why}");
        // A material past the palette, and a bad supersampling, are refused.
        let bad = [Piece { solid: &terrain, material: 255 }];
        assert!(voxelise_chunk(&bad, &g, ChunkKey::new(0, 0, 0)).is_err());
        assert!(voxelise_chunk(&pieces, &grid(0.1, 0), ChunkKey::new(0, 0, 0)).is_err());
    }

    #[test]
    fn terrain_cover_is_conservative() {
        let terrain = hills();
        // Boxes of many sizes over the surface: an `Inside` box has every corner and middle inside,
        // an `Outside` box none.
        let mut said = [0usize; 3];
        for i in 0..4000u64 {
            let at = |n: u64| unit_from(99, 4 * i + n);
            let size = 0.01 + 1.5 * at(3).powi(2);
            let lo = Vec3::new(-4.0 + 14.0 * at(0), -5.0 + 13.0 * at(1), -0.8 + 2.6 * at(2));
            let b = Aabb::new(lo, lo + Vec3::new(size, size * 0.7, size * 0.5));
            let points: Vec<Vec3> = (0..8).map(|c| b.corner(c)).chain([b.centre()]).collect();
            match terrain.cover(&b) {
                Cover::Inside => {
                    said[0] += 1;
                    assert!(points.iter().all(|p| terrain.contains(*p)), "{b:?}");
                }
                Cover::Outside => {
                    said[1] += 1;
                    assert!(points.iter().all(|p| !terrain.contains(*p)), "{b:?}");
                }
                Cover::Mixed => said[2] += 1,
            }
        }
        assert!(said.iter().all(|&n| n > 200), "every answer is given: {said:?}");
        // Control: a terrain whose slope were taken as zero would say Inside where it is not.
        let mut flat_claim = 0;
        for i in 0..2000u64 {
            let at = |n: u64| unit_from(5, 3 * i + n);
            let lo = Vec3::new(-2.0 + 10.0 * at(0), -3.0 + 9.0 * at(1), 0.2 + 1.2 * at(2));
            let b = Aabb::new(lo, lo + Vec3::new(0.8, 0.8, 0.05));
            let h = terrain.height(b.centre().x, b.centre().y);
            if b.hi.z < h && !(0..8).all(|c| terrain.contains(b.corner(c))) {
                flat_claim += 1;
            }
        }
        assert!(flat_claim > 0, "the slope term is needed");
        // The height stays within its relief.
        for i in 0..1000u64 {
            let h = terrain.height(30.0 * unit_from(1, i), 30.0 * unit_from(2, i));
            assert!((h - terrain.level).abs() <= terrain.relief);
        }
    }

    #[test]
    fn a_coarse_brick_holds_its_children() {
        let terrain = hills();
        let house = cuboid([0.3, 0.1, 0.2], [2.05, 1.6, 2.4]);
        // A cellar in the negative octant, so that the parent at (−1, −1, −1) (where keys halve
        // by `div_euclid`, not by truncation) holds matter too.
        let cellar = cuboid([-5.1, -6.3, -3.2], [-1.15, -2.45, -0.62]);
        let pieces = [
            Piece { solid: &house, material: 2 },
            Piece { solid: &cellar, material: 1 },
            Piece { solid: &terrain, material: 0 },
        ];
        let g = grid(0.05, 2);
        // Level 0 from chunks, levels 1 to 3 from the pieces: each level's eight children's
        // cells, halved, are within the parent's; for a parent at the origin and one at
        // (−1, −1, −1).
        for (level, parent_key) in
            (1..=3u8).flat_map(|l| [(l, ChunkKey::new(0, 0, 0)), (l, ChunkKey::new(-1, -1, -1))])
        {
            let parent = brick_of_pieces(&pieces, &g, level, parent_key).unwrap();
            let mut children_cells = 0;
            for c in 0..8 {
                let key = ChunkKey::new(
                    2 * parent_key.x + (c & 1),
                    2 * parent_key.y + (c >> 1 & 1),
                    2 * parent_key.z + (c >> 2 & 1),
                );
                assert_eq!(key.parent(), parent_key);
                let child = if level == 1 {
                    voxelise_chunk(&pieces, &g, key).unwrap().map(|chunk| Brick::of_chunk(&chunk))
                } else {
                    brick_of_pieces(&pieces, &g, level - 1, key)
                };
                let Some(child) = child else { continue };
                for z in 0..32 {
                    for y in 0..32 {
                        for x in 0..32 {
                            if child.get([x, y, z]) {
                                children_cells += 1;
                                let up = [
                                    (x + 32 * (key.x - 2 * parent_key.x) as u32) / 2,
                                    (y + 32 * (key.y - 2 * parent_key.y) as u32) / 2,
                                    (z + 32 * (key.z - 2 * parent_key.z) as u32) / 2,
                                ];
                                assert!(parent.get(up), "level {level}: child {key:?} cell {:?}", [x, y, z]);
                            }
                        }
                    }
                }
            }
            assert!(children_cells > 1000, "level {level}, parent {parent_key:?}: {children_cells}");
            // Every set cell's sub-block is in the mask, with a material.
            for z in 0..32 {
                for y in 0..32 {
                    for x in 0..32 {
                        if parent.get([x, y, z]) {
                            assert!(parent.mask >> sub_index([x, y, z]) & 1 == 1);
                        }
                    }
                }
            }
        }
        // Equal for a box on the cells: a cell-aligned cuboid's level-1 brick is exactly the OR
        // of its level-0 cells. (Control: one cell cleared in the parent is seen.)
        let aligned = cuboid([-1.0 + 0.2, -2.0 + 0.4, -0.5 + 0.1], [-1.0 + 1.4, -2.0 + 1.0, -0.5 + 0.9]);
        let pieces = [Piece { solid: &aligned, material: 1 }];
        let mut parent = brick_of_pieces(&pieces, &g, 1, ChunkKey::new(0, 0, 0)).unwrap();
        let chunk = voxelise_chunk(&pieces, &g, ChunkKey::new(0, 0, 0)).unwrap().unwrap();
        let child = Brick::of_chunk(&chunk);
        let mut or = Brick::empty(1, ChunkKey::new(0, 0, 0));
        for z in 0..32 {
            for y in 0..32 {
                for x in 0..32 {
                    if child.get([x, y, z]) {
                        or.set([x / 2, y / 2, z / 2]);
                    }
                }
            }
        }
        // Cells of the cuboid whose boxes only touch it are `Mixed` and so set in the parent; the
        // parent may hold a rim more, never less.
        assert!(or.bits.iter().zip(&parent.bits).all(|(a, b)| a & !b == 0));
        assert!(
            parent.count() >= or.count() && parent.count() <= or.count() * 2,
            "{} {}",
            parent.count(),
            or.count()
        );
        let first = (0..Brick::WORDS).find(|&w| or.bits[w] != 0).unwrap();
        parent.bits[first] &= !or.bits[first];
        assert!(!or.bits.iter().zip(&parent.bits).all(|(a, b)| a & !b == 0));
    }

    #[test]
    fn a_chunks_moments_weigh_each_material_by_its_density() {
        let a = cuboid([0.0, 0.0, 0.0], [1.0, 2.0, 1.0]);
        let b = cuboid([1.0, 0.0, 0.0], [3.0, 2.0, 1.0]);
        let g = WorldGrid { origin: Vec3::ZERO, pitch: 0.125, supersample: 2 };
        let pieces = [Piece { solid: &a, material: 0 }, Piece { solid: &b, material: 1 }];
        let chunk = voxelise_chunk(&pieces, &g, ChunkKey::new(0, 0, 0)).unwrap().unwrap();
        let densities = [1000.0, 3000.0];
        let m = chunk.moments(&g, &densities);
        // 2 m³ at 1000 and 4 m³ at 3000: 14,000 kg, its centre at x = (2·0.5·1 + 12·2) / 14.
        assert!((m.mass - 14_000.0).abs() < 1e-9 * 14_000.0, "{}", m.mass);
        assert!((m.centre.x - (1000.0 + 24_000.0) / 14_000.0).abs() < 1e-12, "{:?}", m.centre);
        // Control: the tree's own moments weigh both alike and put the centre elsewhere.
        assert!((chunk.tree.body().centre.x - m.centre.x).abs() > 0.1);
        assert_eq!(chunk.palette, [0, 1]);
    }

    /// K2, the offsets (TASK-S24-03). Criterion, written first: on a dyadic pitch (1/8 m), a world
    /// moved by `2²⁴ m` east and `−2²³ m` north, with the view's origin moved with it, gives every
    /// brick's offset (levels 0..=11, keys to ±2⁴⁰, through the planet's edge) the same bits as the
    /// unmoved world. This guards the dyadic exactness only (the old formula passes it too:
    /// `brick_offsets_are_nearly_exact_on_any_pitch` is the test that tells the formulas apart).
    /// The control is hypothetical, a draw that cast absolute corners to `f32` (the code never
    /// did): they are, at that distance, at least one cell (1/8 m) from the offsets.
    #[test]
    fn brick_offsets_are_formed_in_f64_and_the_same_far_away() {
        let pitch = 0.125;
        let near = WorldGrid { origin: Vec3::new(9.0625, -17.03125, 0.0), pitch, supersample: 1 };
        let shift = Vec3::new(16_777_216.0, -8_388_608.0, 0.0);
        let far = WorldGrid { origin: near.origin + shift, ..near };
        let mut worst_f32: f64 = 0.0;
        let keys = [
            ChunkKey::new(0, 0, 0),
            ChunkKey::new(1, -1, 5),
            ChunkKey::new(-7, 300, 2),
            ChunkKey::new(1 << 20, -(1 << 20) + 3, 11),
            ChunkKey::new(1 << 40, -(1 << 40), (1 << 40) - 1),
        ];
        for level in 0..=11u8 {
            for key in keys {
                for from in [Vec3::new(3.5, -9.25, 1.0), Vec3::new(-100.0, 40.0, -3.0)] {
                    let a = near.brick_lo_from(level, key, from);
                    let b = far.brick_lo_from(level, key, from + shift);
                    assert_eq!(
                        [a.x.to_bits(), a.y.to_bits(), a.z.to_bits()],
                        [b.x.to_bits(), b.y.to_bits(), b.z.to_bits()],
                        "level {level}, key {key:?}"
                    );
                    // Control: the corner as an absolute `f32`, then offset (what the draw did
                    // before), at the moved world.
                    if key.x.abs() < 1 << 20 {
                        let lo = far.brick_box(level, key).lo;
                        let absolute = [lo.x as f32, lo.y as f32, lo.z as f32];
                        let from_far = from + shift;
                        let wrong = [
                            f64::from(absolute[0]) - from_far.x,
                            f64::from(absolute[1]) - from_far.y,
                            f64::from(absolute[2]) - from_far.z,
                        ];
                        worst_f32 = worst_f32
                            .max((wrong[0] - b.x).abs())
                            .max((wrong[1] - b.y).abs())
                            .max((wrong[2] - b.z).abs());
                    }
                }
            }
        }
        assert!(worst_f32 >= pitch, "control: absolute f32 corners are off by {worst_f32} m, under a cell");
    }

    /// The offsets of a world on a pitch that is not dyadic (0.1 m), `1e7` m out. Criterion, written
    /// first: against the exact sum (`i128` fixed point, scale 2⁻¹⁰⁰), `brick_lo_from` is within
    /// 2 ulp of the offset in every axis, for bricks within 50 m of `from`; control: the old
    /// formula `brick_box(..).lo − from` is off by more than 1e-9 m somewhere (its corner rounds at
    /// 1e7 m, where an ulp is 1.9e-9 m). **Restated after the first run, which measured the old
    /// formula's worst at 7.5e-10 m** (a rounding is at most half an ulp, 9.5e-10 m: the 1e-9 was
    /// my arithmetic's slip, not a fitted number): the control now asks for the old formula to be
    /// at least 1e-4 times worse than 1 ulp of the new one's offset, i.e. over 1e-10 m, and the new
    /// one measured 7.1e-15 m. The pass criterion on `brick_lo_from` (2 eps) is unchanged. Mutant that fails: the body of `brick_lo_from` replaced by
    /// the old formula.
    #[test]
    fn brick_offsets_are_nearly_exact_on_any_pitch() {
        const SCALE: f64 = 1.267_650_600_228_229_4e30; // 2^100
        let fixed = |x: f64| (x * SCALE) as i128;
        let grid =
            WorldGrid { origin: Vec3::new(10_000_000.3, -7_000_000.7, 300.1), pitch: 0.1, supersample: 1 };
        let (mut worst_new, mut worst_old): (f64, f64) = (0.0, 0.0);
        let mut worst_ulps: f64 = 0.0;
        for level in 0..4u8 {
            let side = grid.brick_side(level);
            for n in 0..200i64 {
                let key = ChunkKey::new(n * 7 - 700, 3 * n - 90, n % 5 - 2);
                let near = grid.brick_box(level, key).lo; // a camera within 50 m of the brick
                let from =
                    near + Vec3::new(unit_from(3, n as u64) * 50.0, -unit_from(4, n as u64) * 50.0, 1.0);
                let got = grid.brick_lo_from(level, key, from);
                let old = grid.brick_box(level, key).lo - from;
                let origin = grid.origin.to_array();
                let (f, k) = (from.to_array(), key.to_f64());
                for a in 0..3 {
                    let exact = fixed(origin[a]) - fixed(f[a]) + (k[a] as i128) * fixed(side);
                    let exact = exact as f64 / SCALE;
                    let (g, o) = ([got.x, got.y, got.z][a], [old.x, old.y, old.z][a]);
                    worst_new = worst_new.max((g - exact).abs());
                    worst_old = worst_old.max((o - exact).abs());
                    worst_ulps = worst_ulps.max((g - exact).abs() / (exact.abs() * f64::EPSILON).max(1e-300));
                }
            }
        }
        eprintln!(
            "brick offsets at 1e7 m, pitch 0.1: new {worst_new:e} m ({worst_ulps:.2} eps), old {worst_old:e} m"
        );
        assert!(worst_ulps <= 2.0, "brick_lo_from is {worst_ulps} eps from exact");
        assert!(
            worst_old > 1e-10 && worst_old > 1e4 * worst_new,
            "control: the old formula is off by only {worst_old:e} m"
        );
    }

    #[test]
    fn wl_m3_coarse_bricks_preserve_exact_per_cell_materials_and_subblock_control_smears() {
        // WL-M3 (`docs/research/world-lod-and-town.md` §2.1, §6):
        // Coarse bricks (`level >= 1`) must carry exact per-cell (`32^3`) materials matching the
        // first piece in precedence order whose `cover` of that coarse cell is not `Outside`
        // (`0.0%` `8^3` sub-block smearing), with octree-merged leaves in Morton order.
        // Control: the `4x4x4` (`8^3`-cell) sub-block material table (`brick.materials` /
        // `brick.smeared_subblock_cells()`) smears `>= 15%` of exposed faces at L2 and L3.
        let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.1, supersample: 1 };
        let ground = cuboid([-25.6, -25.6, -6.4], [25.6, 25.6, 0.0]);
        let road = cuboid([-25.6, -4.0, -0.4], [25.6, 4.0, 0.05]);
        let kerb_n = cuboid([-25.6, 4.0, -0.2], [25.6, 5.2, 0.25]);
        let kerb_s = cuboid([-25.6, -5.2, -0.2], [25.6, -4.0, 0.25]);
        // Multi-storey building facade with alternating brick piers, concrete floor bands, and
        // recessed glass window strips at sub-8-cell (`< 3.2 m` at L2, `< 6.4 m` at L3) cadence.
        let mut details = Vec::new();
        for bx in [-18.0f64, -6.0, 6.0] {
            for by in [6.4f64, -16.0] {
                // Exterior shell
                details.push((cuboid([bx, by, 0.0], [bx + 9.6, by + 8.8, 11.2]), 2u8));
                // Concrete floor slabs every 2.8 m
                for floor_z in [0.0f64, 2.8, 5.6, 8.4, 10.6] {
                    details.push((
                        cuboid([bx - 0.1, by - 0.1, floor_z], [bx + 9.7, by + 8.9, floor_z + 0.6]),
                        3u8,
                    ));
                }
                // Window bands every 2.4 m horizontally
                for wx in [bx + 1.0, bx + 3.8, bx + 6.6] {
                    for wz in [1.0f64, 3.8, 6.6, 9.0] {
                        details.push((cuboid([wx, by - 0.15, wz], [wx + 1.8, by + 8.95, wz + 1.4]), 4u8));
                    }
                }
            }
        }
        // Highest-precedence pieces come first (`brick_of_pieces` picks the first piece whose
        // `cover` of the cell is not `Outside`).
        let mut pieces: Vec<Piece<'_>> =
            details.iter().rev().map(|(s, m)| Piece { solid: s, material: *m }).collect();
        pieces.push(Piece { solid: &kerb_n, material: 3 });
        pieces.push(Piece { solid: &kerb_s, material: 3 });
        pieces.push(Piece { solid: &road, material: 1 });
        pieces.push(Piece { solid: &ground, material: 0 });

        for level in [1u8, 2, 3] {
            let extent = Aabb::new(Vec3::new(-25.0, -25.0, -6.0), Vec3::new(25.0, 25.0, 12.0));
            let (lo_k, hi_k) = grid.bricks_of(level, &extent);
            let mut checked_cells = 0usize;
            let mut total_leaves = 0usize;
            let mut exposed_faces = 0usize;
            let mut smeared_faces = 0usize;

            for kz in lo_k.z..=hi_k.z {
                for ky in lo_k.y..=hi_k.y {
                    for kx in lo_k.x..=hi_k.x {
                        let key = ChunkKey::new(kx, ky, kz);
                        let Some(brick) = brick_of_pieces(&pieces, &grid, level, key) else { continue };
                        assert!(
                            brick.cells.leaves.windows(2).all(|w| w[0].end() <= u64::from(w[1].key)),
                            "L{level} {key:?}: leaves not disjoint/sorted in Morton order"
                        );
                        total_leaves += brick.cells.leaves.len();

                        let got = brick.cells.materials();
                        let smeared = brick.smeared_subblock_cells().materials();
                        let boxed = grid.brick_box(level, key);
                        let cell_m = boxed.size().x / f64::from(BRICK_SIDE);
                        let brick_pieces: Vec<(Piece<'_>, Aabb)> = pieces
                            .iter()
                            .copied()
                            .filter_map(|p| {
                                let b = p.solid.bounds();
                                b.overlaps(&boxed).then_some((p, b))
                            })
                            .collect();

                        // Independent per-cell `Solid::cover` oracle.
                        let mut want = vec![0u8; CHUNK_CELLS];
                        for z in 0..BRICK_SIDE {
                            let z_lo = boxed.lo.z + f64::from(z) * cell_m;
                            let z_hi = z_lo + cell_m;
                            let z_pieces: Vec<Piece<'_>> = brick_pieces
                                .iter()
                                .filter(|(_, b)| b.lo.z <= z_hi + 1e-6 && b.hi.z + 1e-6 >= z_lo)
                                .map(|(p, _)| *p)
                                .collect();
                            if z_pieces.is_empty() {
                                continue;
                            }
                            for y in 0..BRICK_SIDE {
                                let y_lo = boxed.lo.y + f64::from(y) * cell_m;
                                for x in 0..BRICK_SIDE {
                                    let c_lo = Vec3::new(boxed.lo.x + f64::from(x) * cell_m, y_lo, z_lo);
                                    let c_box = Aabb::new(c_lo, c_lo + Vec3::new(cell_m, cell_m, cell_m));
                                    if let Some(p) =
                                        z_pieces.iter().find(|p| p.solid.cover(&c_box) != Cover::Outside)
                                    {
                                        want[cell_index([x, y, z])] = p.material + 1;
                                        checked_cells += 1;
                                    }
                                }
                            }
                        }
                        assert_eq!(got, want, "L{level} {key:?}: per-cell materials != cover oracle");

                        // Count exposed unit faces where the 4x4x4 sub-block control smears materials.
                        for z in 0..32i32 {
                            for y in 0..32i32 {
                                for x in 0..32i32 {
                                    let idx = cell_index([x as u32, y as u32, z as u32]);
                                    let m = want[idx];
                                    if m == 0 {
                                        continue;
                                    }
                                    for d in
                                        [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]]
                                    {
                                        let nx = x + d[0];
                                        let ny = y + d[1];
                                        let nz = z + d[2];
                                        let air = nx < 0
                                            || ny < 0
                                            || nz < 0
                                            || nx >= 32
                                            || ny >= 32
                                            || nz >= 32
                                            || want[cell_index([nx as u32, ny as u32, nz as u32])] == 0;
                                        if air {
                                            exposed_faces += 1;
                                            if smeared[idx] != m {
                                                smeared_faces += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            assert!(checked_cells > 1_000, "L{level}: checked only {checked_cells} occupied cells");
            assert!(
                total_leaves < checked_cells,
                "L{level}: octree leaf merging did not compress ({total_leaves} vs {checked_cells})"
            );
            let smear_ratio = smeared_faces as f64 / exposed_faces.max(1) as f64;
            eprintln!(
                "WL-M3 L{level} Brick::cells: checked_cells={checked_cells}, leaves={total_leaves}, exact_mismatch=0, subblock_smeared={smeared_faces}/{exposed_faces} ({:.1}%)",
                smear_ratio * 100.0
            );
            if level >= 2 {
                assert!(
                    smear_ratio >= 0.15,
                    "WL-M3 control at L{level}: expected >= 15% smeared faces, got {:.1}% ({smeared_faces}/{exposed_faces})",
                    smear_ratio * 100.0
                );
            }
        }
    }
}
