//! Chunk addressing that can wrap a cube-sphere: a 64-bit surface **tile key** beside the
//! Cartesian [`ChunkKey`], the map from a tile to the chunks under it and back, and a tile's four
//! neighbours across the edges of the cube's faces (S25, TASK-S24-04; `docs/research/worlds.md` §7).
//!
//! **Why two keys.** The planet's mass lives in a planet-centred, axis-aligned Cartesian octree
//! (S5's split), so a chunk is always a [`ChunkKey`]. What the surface needs is an *index*: a unit
//! for generating a crust, a page for a cache or a region file, a thing to stream. That is a tile
//! of the surface, `(face, level, i, j)`: six faces of a cube, a quadtree on each.
//!
//! **Pure integers, nothing rounded.** A tile's sides are planes through the planet's centre, so
//! "which tile holds this point" is a comparison of integers, never a float:
//! - a face is the cube's face a point is nearest to (the axis of its largest coordinate, a tie
//!   going to the lower axis, so every point has exactly one face);
//! - on the face the point has coordinates `u = P·U / P·n` and `v = P·V / P·n` in `[-1, 1]`;
//! - the tile boundaries are S2's **quadratic** projection of `s = i / 2^level`: for `s ≥ ½`,
//!   `u = (4s² − 1)/3`, else `u = (1 − 4(1 − s)²)/3`. With `s = i/2^L` that is the rational
//!   `N(i) / (3·4^L)` with `N` an integer ([`boundary`]). Its area ratio is about 2.1 (the
//!   research note's choice), it needs no `tan`, and the boundaries nest exactly: level `L`'s
//!   `N(i)` is level `L+1`'s `N(2i)` over four, so a tile's children tile it and a parent is a
//!   shift;
//! - a chunk belongs to the tile that holds **its centre** (`2·key + 1` in half chunks, which is
//!   odd, so never on the planet's centre), at any level: every chunk is under exactly one tile
//!   of each level, and the tile's chunks are found by the same comparisons run the other way.
//!
//! The comparisons are made in `i128` (a coordinate is at most `2^48 + 1` half chunks, a
//! boundary at most `3·2^56`), so nothing overflows within [`MAX_KEY`].
//!
//! **The plane is the one-face case.** [`Surface::Plane`] is the face `+z` ([`PLANE_FACE`]) with
//! `u = x`, `v = y`, no cube and no projection: a tile `(PLANE_FACE, level, i, j)` holds the
//! columns of chunks `x` in `[(i << s) − 2^27, ((i + 1) << s) − 2^27)` (`s = 28 − level`), and
//! likewise `y`. At [`MAX_LEVEL`] a tile is one column, with `(i, j) = (x + 2^27, y + 2^27)`: the
//! Cartesian key shifted by a constant, so the plane's keys are the Cartesian chunks'. The tile
//! key reaches ±2²⁷ chunks (4.3×10⁷ m at 1 cm); a chunk further out has only its [`ChunkKey`]
//! (the infinite plane of S24-10 keeps using it).
//!
//! **Layers.** Under a tile the chunks run along the face's axis: layer `ℓ ≥ 0` is the cube shell
//! `ℓ` chunks from the centre (its chunk coordinate along the axis is `ℓ` on a positive face,
//! `−1 − ℓ` on a negative one). On the plane the "layer" is the signed `z`.
//!
//! Frames and units: the planet's (or the world's) frame, x east, y north, z up; keys are chunks,
//! half chunks where noted; a tile corner's point is an integer vector in units of
//! `1/(3·4^level)` of the cube's half side. This file holds the addressing only (keys, the
//! maps between tiles and chunks, neighbours): what a tile contains is made by whoever generates
//! it.

use std::ops::RangeInclusive;

use super::world::{ChunkKey, MAX_KEY};

/// The finest level of a tile key: `i` and `j` are 28 bits each, so level 28 is `2^28` tiles
/// along a face's side (about 3 cm on the Earth, as S2's).
pub const MAX_LEVEL: u8 = 28;
/// The plane's face: `+z`, so that "up" is the layer.
pub const PLANE_FACE: u8 = 4;
/// Half the tiles along the plane's side at [`MAX_LEVEL`]: the shift from a chunk's `x` or `y` to
/// the tile's `i` or `j`.
pub const PLANE_BIAS: i64 = 1 << 27;
/// The most chunks (and the most layers) one [`Surface::chunks_under`] call will list, so a tile
/// of the planet's whole face cannot be asked for by accident.
pub const MAX_TILE_CHUNKS: usize = 1 << 24;

const FACE_SHIFT: u32 = 61;
const LEVEL_SHIFT: u32 = 56;
const I_SHIFT: u32 = 28;
const COORD_MASK: u64 = (1 << 28) - 1;

/// A tile of the surface: a face of the cube (0 to 5), a level (0 to [`MAX_LEVEL`]) and `(i, j)`
/// in `[0, 2^level)` along the face's `u` and `v`, in one `u64`: face in bits 63–61, level in
/// 60–56, `i` in 55–28, `j` in 27–0. The `u64`'s order is `(face, level, i, j)`.
///
/// Whoever holds one holds a valid tile: [`Self::new`] and [`Self::from_u64`] refuse the rest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey(u64);

impl TileKey {
    /// The tile `(face, level, i, j)`, if the face is below 6, the level at most [`MAX_LEVEL`]
    /// and `i`, `j` below `2^level`.
    #[must_use]
    pub const fn new(face: u8, level: u8, i: u32, j: u32) -> Option<Self> {
        if face >= 6 || level > MAX_LEVEL {
            return None;
        }
        if (i as u64) >= (1u64 << level) || (j as u64) >= (1u64 << level) {
            return None;
        }
        Some(Self(
            ((face as u64) << FACE_SHIFT)
                | ((level as u64) << LEVEL_SHIFT)
                | ((i as u64) << I_SHIFT)
                | j as u64,
        ))
    }

    /// The tile of a packed key, if it is one: the face, the level and the indices as
    /// [`Self::new`] requires, and nothing else set.
    #[must_use]
    pub const fn from_u64(bits: u64) -> Option<Self> {
        let face = (bits >> FACE_SHIFT) as u8;
        let level = ((bits >> LEVEL_SHIFT) & 31) as u8;
        let i = ((bits >> I_SHIFT) & COORD_MASK) as u32;
        let j = (bits & COORD_MASK) as u32;
        match Self::new(face, level, i, j) {
            Some(t) if t.0 == bits => Some(t),
            _ => None,
        }
    }

    /// The packed key.
    #[must_use]
    pub const fn to_u64(self) -> u64 {
        self.0
    }

    /// The face, 0 to 5: `+x`, `−x`, `+y`, `−y`, `+z`, `−z` ([`FACES`]).
    #[must_use]
    pub const fn face(self) -> u8 {
        (self.0 >> FACE_SHIFT) as u8
    }

    /// The level: `2^level` tiles along a face's side.
    #[must_use]
    pub const fn level(self) -> u8 {
        ((self.0 >> LEVEL_SHIFT) & 31) as u8
    }

    /// The index along the face's `u`.
    #[must_use]
    pub const fn i(self) -> u32 {
        ((self.0 >> I_SHIFT) & COORD_MASK) as u32
    }

    /// The index along the face's `v`.
    #[must_use]
    pub const fn j(self) -> u32 {
        (self.0 & COORD_MASK) as u32
    }

    /// The tile of the next coarser level that holds this one, `None` at level 0.
    #[must_use]
    pub const fn parent(self) -> Option<Self> {
        if self.level() == 0 {
            return None;
        }
        Self::new(self.face(), self.level() - 1, self.i() >> 1, self.j() >> 1)
    }

    /// The four tiles of the next finer level that make this one, in `(i, j)` order
    /// `(0,0) (0,1) (1,0) (1,1)`; `None` at [`MAX_LEVEL`].
    #[must_use]
    pub fn children(self) -> Option<[Self; 4]> {
        if self.level() >= MAX_LEVEL {
            return None;
        }
        let (f, l, i, j) = (self.face(), self.level() + 1, self.i() << 1, self.j() << 1);
        let child = |di: u32, dj: u32| Self::new(f, l, i + di, j + dj);
        Some([child(0, 0)?, child(0, 1)?, child(1, 0)?, child(1, 1)?])
    }

    /// A file stem for a cache page or region keyed by the tile: sixteen lower-case hex digits,
    /// which sort as the keys do.
    #[must_use]
    pub fn file_stem(self) -> String {
        format!("{:016x}", self.0)
    }

    /// The cube-surface point at one of the tile's four corners, `(di, dj)` each 0 or 1: an
    /// integer vector in units of `1/(3·4^level)` of the cube's half side, so the face's own
    /// coordinate is `±3·4^level` and the other two lie between. Two tiles that share a corner
    /// give the same vector (the shared edge's points equal bit for bit), whichever face they are
    /// on. Below 2⁵⁸ in each coordinate.
    ///
    /// # Panics
    /// If `di` or `dj` is above 1.
    #[must_use]
    pub fn corner(self, di: u32, dj: u32) -> [i64; 3] {
        assert!(di <= 1 && dj <= 1, "a tile has four corners, (0|1, 0|1)");
        let f = &FACES[usize::from(self.face())];
        let level = self.level();
        let d = 3i64 << (2 * level);
        let nu = boundary(level, i64::from(self.i() + di));
        let nv = boundary(level, i64::from(self.j() + dj));
        let mut p = [0i64; 3];
        for (a, slot) in p.iter_mut().enumerate() {
            *slot = i64::from(f.normal[a]) * d + i64::from(f.u[a]) * nu + i64::from(f.v[a]) * nv;
        }
        p
    }

    /// The unit vector from the planet's centre through a tile's corner: the corner's integer
    /// point ([`Self::corner`]) over its length, `+ − × ÷ √` only, so the same bits on every
    /// platform, and bit-equal for the two tiles that share the corner. The point's coordinates
    /// above 2⁵³ are rounded once on the way to `f64`, the same way for both.
    #[must_use]
    pub fn corner_direction(self, di: u32, dj: u32) -> [f64; 3] {
        direction(self.corner(di, dj))
    }
}

/// The unit vector of an integer vector: `p / |p|` in `f64`, `+ − × ÷ √` only. `p` must not be
/// zero.
#[must_use]
pub fn direction(p: [i64; 3]) -> [f64; 3] {
    let q = [p[0] as f64, p[1] as f64, p[2] as f64];
    let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt();
    [q[0] / n, q[1] / n, q[2] / n]
}

/// One face of the cube: its outward normal and the axes of its tile indices, each a signed unit
/// vector. `u × v = normal` on every face, so the faces are seen alike from outside.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Face {
    /// The outward normal.
    pub normal: [i8; 3],
    /// The direction along which `i` grows.
    pub u: [i8; 3],
    /// The direction along which `j` grows.
    pub v: [i8; 3],
}

/// The six faces, by [`TileKey::face`]: `+x`, `−x`, `+y`, `−y`, `+z`, `−z`.
pub const FACES: [Face; 6] = [
    Face { normal: [1, 0, 0], u: [0, 1, 0], v: [0, 0, 1] },
    Face { normal: [-1, 0, 0], u: [0, 0, 1], v: [0, 1, 0] },
    Face { normal: [0, 1, 0], u: [0, 0, 1], v: [1, 0, 0] },
    Face { normal: [0, -1, 0], u: [1, 0, 0], v: [0, 0, 1] },
    Face { normal: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0] },
    Face { normal: [0, 0, -1], u: [0, 1, 0], v: [1, 0, 0] },
];

fn dot8(a: [i8; 3], b: [i8; 3]) -> i8 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dot(a: [i8; 3], p: [i64; 3]) -> i128 {
    (0..3).map(|k| i128::from(a[k]) * i128::from(p[k])).sum()
}

/// The numerator of the `i`th tile boundary of a level: the face coordinate `u` there is
/// `boundary(level, i) / (3·4^level)`, S2's quadratic projection of `i / 2^level` made exact.
/// `i` in `0..=2^level`; `-3·4^level` at 0, 0 at the middle, `+3·4^level` at the end.
///
/// # Panics
/// If `level` is above [`MAX_LEVEL`] or `i` is above `2^level`.
#[must_use]
pub fn boundary(level: u8, i: i64) -> i64 {
    assert!(level <= MAX_LEVEL && (0..=1i64 << level).contains(&i), "boundary index outside the level");
    let side = 1i64 << level;
    if 2 * i >= side { 4 * i * i - side * side } else { side * side - 4 * (side - i) * (side - i) }
}

/// The face a nonzero integer point is on: the axis of its largest coordinate (a tie going to
/// the lowest axis) and that coordinate's sign. Every nonzero point has exactly one.
///
/// # Panics
/// If `p` is zero.
#[must_use]
pub fn face_of_point(p: [i64; 3]) -> u8 {
    let m = p.iter().map(|c| c.unsigned_abs()).max().unwrap_or(0);
    assert!(m > 0, "the planet's centre is on no face");
    let axis = p.iter().position(|c| c.unsigned_abs() == m).unwrap_or(0);
    2 * axis as u8 + u8::from(p[axis] < 0)
}

/// The index along a level of the tile whose half-open range of `u` holds `pu / pa` (the last
/// tile closed): the largest `i` with `boundary(i) · pa ≤ pu · 3·4^level`. `|pu| ≤ pa`.
fn index_of(pu: i128, pa: i128, level: u8) -> u32 {
    let d = 3i128 << (2 * level);
    let (mut lo, mut hi) = (0i64, (1i64 << level) - 1);
    while lo < hi {
        let mid = lo + (hi - lo + 1) / 2;
        if i128::from(boundary(level, mid)) * pa <= pu * d {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo as u32
}

/// The tile of a level that holds a nonzero integer point of the cube's frame (the same frame as
/// a chunk's centre in half chunks): the face by [`face_of_point`], then `i` and `j` from the
/// point's `u` and `v` on it. `None` if `level` is above [`MAX_LEVEL`].
///
/// # Panics
/// If `p` is zero.
#[must_use]
pub fn tile_of_point(p: [i64; 3], level: u8) -> Option<TileKey> {
    if level > MAX_LEVEL {
        return None;
    }
    let face = face_of_point(p);
    let f = &FACES[usize::from(face)];
    let pa = dot(f.normal, p);
    let i = index_of(dot(f.u, p), pa, level);
    let j = index_of(dot(f.v, p), pa, level);
    TileKey::new(face, level, i, j)
}

/// The centre of a chunk in half chunks: `2·key + 1` each, odd, so never zero.
fn centre(key: ChunkKey) -> [i64; 3] {
    [2 * key.x + 1, 2 * key.y + 1, 2 * key.z + 1]
}

/// The layer of a chunk on the cube: the chunks of the shell it is in, `max` over the axes of
/// `k` if `k ≥ 0` else `−1 − k`. Zero is the shell around the planet's centre.
fn cube_layer(key: ChunkKey) -> i64 {
    [key.x, key.y, key.z].iter().map(|&k| if k >= 0 { k } else { -1 - k }).max().unwrap_or(0)
}

/// Which side of a tile: along `−u`, `+u`, `−v` or `+v`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// Towards smaller `i`.
    MinusU,
    /// Towards larger `i`.
    PlusU,
    /// Towards smaller `j`.
    MinusV,
    /// Towards larger `j`.
    PlusV,
}

impl Side {
    /// The four sides.
    pub const ALL: [Self; 4] = [Self::MinusU, Self::PlusU, Self::MinusV, Self::PlusV];
}

/// How an edge of a face joins the next face: where a tile's index along the edge and its step
/// across it land. The geometry is the table of [`FACES`]; the tests also hold it to the corners'
/// points ([`TileKey::corner`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crossing {
    /// The face across the edge.
    pub face: u8,
    /// Whether the index along the edge becomes the new face's `i` (else its `j`).
    pub along_is_u: bool,
    /// Whether the index along the edge runs the other way on the new face.
    pub reversed: bool,
    /// Whether the new face's index across the edge starts at its last tile (else at its first).
    pub across_high: bool,
}

/// How `side` of `face` joins the next face, derived from the six faces' axes alone.
#[must_use]
pub fn crossing(face: u8, side: Side) -> Crossing {
    let f = &FACES[usize::from(face)];
    let neg = |a: [i8; 3]| [-a[0], -a[1], -a[2]];
    let (dir, along) = match side {
        Side::MinusU => (neg(f.u), f.v),
        Side::PlusU => (f.u, f.v),
        Side::MinusV => (neg(f.v), f.u),
        Side::PlusV => (f.v, f.u),
    };
    let nf = FACES
        .iter()
        .position(|g| g.normal == dir)
        .expect("the six faces' normals include every axis direction");
    let g = &FACES[nf];
    let (wu, wv) = (dot8(along, g.u), dot8(along, g.v));
    let along_is_u = wu != 0;
    let w = if along_is_u { wu } else { wv };
    let across = if along_is_u { dot8(f.normal, g.v) } else { dot8(f.normal, g.u) };
    Crossing { face: nf as u8, along_is_u, reversed: w < 0, across_high: across > 0 }
}

/// A tile's neighbour on `side`, the edge's joins taken from `cross` (production passes
/// [`crossing`]; a test passes a wrong one to see the checks fail).
#[must_use]
pub fn neighbour_with(tile: TileKey, side: Side, cross: impl Fn(u8, Side) -> Crossing) -> TileKey {
    let (face, level, i, j) = (tile.face(), tile.level(), tile.i(), tile.j());
    let last = ((1u64 << level) - 1) as u32;
    let stay = match side {
        Side::MinusU if i > 0 => Some((i - 1, j)),
        Side::PlusU if i < last => Some((i + 1, j)),
        Side::MinusV if j > 0 => Some((i, j - 1)),
        Side::PlusV if j < last => Some((i, j + 1)),
        _ => None,
    };
    let (face, i, j) = if let Some((i, j)) = stay {
        (face, i, j)
    } else {
        let c = cross(face, side);
        let along = if matches!(side, Side::MinusU | Side::PlusU) { j } else { i };
        let along = if c.reversed { last - along } else { along };
        let across = if c.across_high { last } else { 0 };
        if c.along_is_u { (c.face, along, across) } else { (c.face, across, along) }
    };
    TileKey::new(face, level, i, j).expect("a crossing lands on a tile of the same level")
}

/// A tile's neighbour on `side` across the cube: within the face if it can, else on the face
/// beyond the edge. Four distinct neighbours at every level (the corner tiles' edges included),
/// and each is the neighbour of the next one back: `neighbour(neighbour(t, s), s')` is `t` for
/// the side `s'` that edge is on from the other face.
#[must_use]
pub fn neighbour(tile: TileKey, side: Side) -> TileKey {
    neighbour_with(tile, side, crossing)
}

/// The points along one side of a tile at `depth` finer levels: the corners of the descendants
/// that lie on the side, `2^depth + 1` of them, as [`TileKey::corner`] at level `level + depth`
/// (so in units of `1/(3·4^(level+depth))`), in the direction of increasing `i` or `j`. A
/// neighbour's edge, taken from its side, is the same set (reversed if the faces run opposite
/// ways).
///
/// # Panics
/// If `level + depth` is above [`MAX_LEVEL`].
#[must_use]
pub fn edge_points(tile: TileKey, side: Side, depth: u8) -> Vec<[i64; 3]> {
    assert!(tile.level() + depth <= MAX_LEVEL, "edge points finer than the finest level");
    let n = 1u32 << depth;
    let (f, l) = (tile.face(), tile.level() + depth);
    let (i0, j0) = (tile.i() << depth, tile.j() << depth);
    let key = |i: u32, j: u32| TileKey::new(f, l, i, j).expect("a descendant is a tile");
    let mut points: Vec<[i64; 3]> = (0..n)
        .map(|m| match side {
            Side::MinusU => key(i0, j0 + m).corner(0, 0),
            Side::PlusU => key(i0 + n - 1, j0 + m).corner(1, 0),
            Side::MinusV => key(i0 + m, j0).corner(0, 0),
            Side::PlusV => key(i0 + m, j0 + n - 1).corner(0, 1),
        })
        .collect();
    points.push(match side {
        Side::MinusU => key(i0, j0 + n - 1).corner(0, 1),
        Side::PlusU => key(i0 + n - 1, j0 + n - 1).corner(1, 1),
        Side::MinusV => key(i0 + n - 1, j0).corner(1, 0),
        Side::PlusV => key(i0 + n - 1, j0 + n - 1).corner(1, 1),
    });
    points
}

/// Why a list of a tile's chunks was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunksUnderError {
    /// The tile's chunks, or (on the cube) the layers to look through, pass the cap.
    TooMany {
        /// The cap that was passed (at most [`MAX_TILE_CHUNKS`]).
        limit: usize,
    },
    /// A layer is outside ±[`MAX_KEY`] chunks: no [`ChunkKey`] is there.
    LayersOutOfRange,
}

/// A surface the tiles index: the cube-sphere, or the plane as its one face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Surface {
    /// An unbounded plane: the face [`PLANE_FACE`] with `u = x`, `v = y`, no cube. Tile keys
    /// reach ±2²⁷ chunks.
    Plane,
    /// The cube's six faces, tiled with S2's quadratic projection, for a planet.
    CubeSphere,
}

impl Surface {
    /// The tile of `level` that holds `chunk`: on the cube the tile holding its centre, on the
    /// plane the one holding its column `(x, y)`. `None` if the level is above [`MAX_LEVEL`], the
    /// key is outside ±[`MAX_KEY`] or (the plane) outside ±2²⁷ chunks.
    #[must_use]
    pub fn tile_of_chunk(self, chunk: ChunkKey, level: u8) -> Option<TileKey> {
        if level > MAX_LEVEL || ChunkKey::checked(chunk.x, chunk.y, chunk.z).is_none() {
            return None;
        }
        match self {
            Self::CubeSphere => tile_of_point(centre(chunk), level),
            Self::Plane => {
                let (i, j) = (chunk.x + PLANE_BIAS, chunk.y + PLANE_BIAS);
                let range = 0..(1i64 << MAX_LEVEL);
                if !range.contains(&i) || !range.contains(&j) {
                    return None;
                }
                let s = MAX_LEVEL - level;
                TileKey::new(PLANE_FACE, level, (i >> s) as u32, (j >> s) as u32)
            }
        }
    }

    /// The layer of `chunk` under its tile: on the cube the shell it is in (≥ 0), on the plane
    /// its `z`.
    #[must_use]
    pub fn layer_of_chunk(self, chunk: ChunkKey) -> i64 {
        match self {
            Self::CubeSphere => cube_layer(chunk),
            Self::Plane => chunk.z,
        }
    }

    /// The tile's neighbour on `side`, `None` where the plane's tiles end (the cube has none).
    #[must_use]
    pub fn neighbour(self, tile: TileKey, side: Side) -> Option<TileKey> {
        match self {
            Self::CubeSphere => Some(neighbour(tile, side)),
            Self::Plane => {
                if tile.face() != PLANE_FACE {
                    return None;
                }
                let last = ((1u64 << tile.level()) - 1) as u32;
                let (i, j) = (tile.i(), tile.j());
                let (i, j) = match side {
                    Side::MinusU => (i.checked_sub(1)?, j),
                    Side::PlusU if i < last => (i + 1, j),
                    Side::MinusV => (i, j.checked_sub(1)?),
                    Side::PlusV if j < last => (i, j + 1),
                    _ => return None,
                };
                TileKey::new(PLANE_FACE, tile.level(), i, j)
            }
        }
    }

    /// Every chunk under `tile` in the layers `layers` (on the cube, layers below 0 are left
    /// out), in layer order and, within a layer, in `(u, v)` order: exactly the chunks `c` with
    /// `tile_of_chunk(c, tile.level()) == tile` and `layer_of_chunk(c)` in the range. A tile of
    /// the cube's face the surface does not have (any but [`PLANE_FACE`] on the plane) holds none.
    ///
    /// Refused if the tile's chunks, or the layers to look through, pass `limit` (at most
    /// [`MAX_TILE_CHUNKS`]), before anything is reserved.
    ///
    /// # Errors
    /// [`ChunksUnderError::TooMany`] as above; [`ChunksUnderError::LayersOutOfRange`] if a layer
    /// of a non-empty range is outside ±[`MAX_KEY`] (so no key this returns breaks `ChunkKey`'s
    /// bound).
    pub fn chunks_under(
        self,
        tile: TileKey,
        layers: RangeInclusive<i64>,
        limit: usize,
    ) -> Result<Vec<ChunkKey>, ChunksUnderError> {
        let limit = limit.min(MAX_TILE_CHUNKS);
        let err = ChunksUnderError::TooMany { limit };
        match self {
            Self::CubeSphere => cube_chunks_under(tile, layers, limit, true),
            Self::Plane => {
                if tile.face() != PLANE_FACE {
                    return Ok(Vec::new());
                }
                if layers.start() <= layers.end()
                    && (layers.start().unsigned_abs() > MAX_KEY as u64
                        || layers.end().unsigned_abs() > MAX_KEY as u64)
                {
                    return Err(ChunksUnderError::LayersOutOfRange);
                }
                let s = u32::from(MAX_LEVEL - tile.level());
                let side = 1i64 << s;
                let layer_count =
                    layers.end().saturating_sub(*layers.start()).saturating_add(1).max(0) as u128;
                if layer_count.saturating_mul(1u128 << (2 * s)) > limit as u128 {
                    return Err(err);
                }
                let x0 = (i64::from(tile.i()) << s) - PLANE_BIAS;
                let y0 = (i64::from(tile.j()) << s) - PLANE_BIAS;
                let mut out = Vec::with_capacity((layer_count << (2 * s)) as usize);
                for z in layers {
                    for x in x0..x0 + side {
                        for y in y0..y0 + side {
                            out.push(ChunkKey::new(x, y, z));
                        }
                    }
                }
                Ok(out)
            }
        }
    }
}

/// The cube's chunks under a tile; `filter` off is the test's control (the face's tie rule left
/// out, so a chunk on a face edge is listed under both faces).
fn cube_chunks_under(
    tile: TileKey,
    layers: RangeInclusive<i64>,
    limit: usize,
    filter: bool,
) -> Result<Vec<ChunkKey>, ChunksUnderError> {
    let err = ChunksUnderError::TooMany { limit };
    let first = (*layers.start()).max(0);
    let last_layer = *layers.end();
    if last_layer < first {
        return Ok(Vec::new());
    }
    if last_layer > MAX_KEY {
        return Err(ChunksUnderError::LayersOutOfRange);
    }
    if (last_layer - first) as u128 >= limit as u128 {
        return Err(err);
    }
    let f = &FACES[usize::from(tile.face())];
    let level = tile.level();
    let d = 3i128 << (2 * level);
    let top = (1u32 << level) - 1;
    let ceil_div = |a: i128, b: i128| -(-a).div_euclid(b);
    // The odd values in [lo, hi] as (first, count).
    let odd = |lo: i128, hi: i128| -> (i128, i128) {
        let a = if lo.rem_euclid(2) == 0 { lo + 1 } else { lo };
        let b = if hi.rem_euclid(2) == 0 { hi - 1 } else { hi };
        if b < a { (a, 0) } else { (a, (b - a) / 2 + 1) }
    };
    let n = |idx: u32| i128::from(boundary(level, i64::from(idx)));
    let (u0, u1, v0, v1) = (n(tile.i()), n(tile.i() + 1), n(tile.j()), n(tile.j() + 1));
    let range = |lo_n: i128, hi_n: i128, closed: bool, pa: i128| {
        let hi = if closed { pa } else { ceil_div(hi_n * pa, d) - 1 };
        odd(ceil_div(lo_n * pa, d), hi)
    };
    // Count first, then list.
    let mut total: u128 = 0;
    for layer in first..=last_layer {
        let pa = 2 * i128::from(layer) + 1;
        let ((_, cu), (_, cv)) = (range(u0, u1, tile.i() == top, pa), range(v0, v1, tile.j() == top, pa));
        total += (cu * cv) as u128;
        if total > limit as u128 {
            return Err(err);
        }
    }
    let mut out = Vec::with_capacity(total as usize);
    for layer in first..=last_layer {
        let pa = 2 * i128::from(layer) + 1;
        let ((pu0, cu), (pv0, cv)) = (range(u0, u1, tile.i() == top, pa), range(v0, v1, tile.j() == top, pa));
        for a in 0..cu {
            for b in 0..cv {
                let (pu, pv) = (pu0 + 2 * a, pv0 + 2 * b);
                let mut p = [0i64; 3];
                for (k, slot) in p.iter_mut().enumerate() {
                    let c = i128::from(f.normal[k]) * pa + i128::from(f.u[k]) * pu + i128::from(f.v[k]) * pv;
                    *slot = c as i64;
                }
                if filter && face_of_point(p) != tile.face() {
                    continue;
                }
                out.push(ChunkKey::new(
                    (p[0] - 1).div_euclid(2),
                    (p[1] - 1).div_euclid(2),
                    (p[2] - 1).div_euclid(2),
                ));
            }
        }
    }
    Ok(out)
}

/// The layers of the cube that can hold a chunk of `tile` whose centre is at a distance from the
/// planet's centre between `r_min` and `r_max` chunks: the cone's axis distance of a point at
/// radius `r` is between `r / √(1 + u² + v²)` at the tile's farthest corner and at its nearest
/// point. The bounds are made in `f64` and widened by one layer each way, so no chunk of the
/// shell is left out (the tests hold it to every chunk of a brute-force shell); it may list one
/// or two layers too many: **the widening is slack, not a proof** (the test measures how much of
/// it is used). Negative, reversed, `NaN` or infinite radii give an empty range; a huge finite
/// radius is clamped to ±[`MAX_KEY`] layers.
#[must_use]
pub fn shell_layers(tile: TileKey, r_min: f64, r_max: f64) -> RangeInclusive<i64> {
    let level = tile.level();
    let d = (3u64 << (2 * level)) as f64;
    let n = |idx: u32| boundary(level, i64::from(idx)) as f64 / d;
    let (u0, u1, v0, v1) = (n(tile.i()), n(tile.i() + 1), n(tile.j()), n(tile.j() + 1));
    let near = |lo: f64, hi: f64| if lo <= 0.0 && hi >= 0.0 { 0.0 } else { lo.abs().min(hi.abs()) };
    let far = |lo: f64, hi: f64| lo.abs().max(hi.abs());
    let s_min = (1.0 + near(u0, u1).powi(2) + near(v0, v1).powi(2)).sqrt();
    let s_max = (1.0 + far(u0, u1).powi(2) + far(v0, v1).powi(2)).sqrt();
    if !(r_min.is_finite() && r_max.is_finite()) || r_max < r_min || r_max < 0.0 {
        return RangeInclusive::new(0, -1);
    }
    let cap = MAX_KEY as f64;
    let lo = ((r_min.max(0.0) / s_max - 0.5).floor() - 1.0).clamp(0.0, cap) as i64;
    let hi = ((r_max / s_min - 0.5).ceil() + 1.0).clamp(0.0, cap) as i64;
    lo..=hi
}

#[cfg(test)]
mod tests;
