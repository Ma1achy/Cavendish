//! A world as a recipe, made into chunks that are the same bits everywhere (S25, TASK-S24-05;
//! `docs/research/worlds.md` §1, §2 and §4; `docs/extending/a-world-recipe.md`).
//!
//! A **recipe** is data: a seed and an ordered list of [`Layer`]s, each a box ([`Layer::Slab`]) or
//! a height field whose surface is an expression ([`Layer::HeightField`], [`Expr`]). The first
//! layer that holds a point owns it, as the world's pieces always did. A recipe is bounded
//! ([`MAX_RECIPE_LAYERS`], [`MAX_EXPRESSION_DEPTH`], [`MAX_EXPRESSION_NODES`],
//! [`MAX_EXPRESSION_MAGNITUDE`], row X7 of `docs/slices/S25.md`), versioned ([`RECIPE_VERSION`])
//! and hashed ([`Recipe::hash`]).
//!
//! **A chunk is a pure function of `(recipe, grid, key)`.** [`Generator::chunk`] makes the chunk
//! `key` from the layers alone: no state, no clock, no order. So the same chunk comes out on any
//! number of threads, in any order, and the same *bits* come out on every platform and in the
//! wasm page, because of three rules (the list in `docs/research/worlds.md` §2):
//!
//! 1. **Integer hashes for randomness.** Lattice values come from [`crate::density::hash3`]
//!    (splitmix64's finaliser on integers), and the phases of [`Expr::Sines`] from [`unit_from`].
//! 2. **Only exactly-rounded operations.** `+ − × ÷`, `sqrt`, `floor`, `abs`, `min` and `max`
//!    of `f64`, which IEEE 754 fixes to the last bit, and the portable sine
//!    ([`crate::trig::sin_turns`], itself only `+ − ×`). **No platform transcendental or fused
//!    multiply-add** (`sin`, `cos`, `exp`, `ln`, `powf`, `powi`, `hypot`, `mul_add`, …): Rust
//!    documents transcendentals' last bits as able to differ between platforms and versions, and
//!    `mul_add` uses software `fma` on wasm32 without FMA. The source check [`banned_calls`]
//!    refuses them across this module and the voxeliser helpers it reaches
//!    (`generators_call_no_transcendentals`).
//! 3. **Positions from global integer cell indices.** Every sample point in [`Generator::chunk`]
//!    is [`sample_coordinate`] (`origin + pitch × ((32·key + local) + (sub + ½)/k)` with the
//!    global cell index in `i64`), and every vertex of the chunk lattice is [`vertex_coordinate`]
//!    (`origin + pitch × (32·key + i)`). Because `32·key + 32 == 32·(key + 1) + 0` as integers
//!    and every index within ±[`MAX_KEY`] converts to `f64` without rounding, two chunks sharing a
//!    boundary compute the same coordinate bit for bit on any grid. Building positions from a
//!    chunk's own corner (`corner + pitch × local`, [`chunk_local_coordinate`] /
//!    [`chunk_local_sample_coordinate`]) rounds differently on non-dyadic pitches and is kept only
//!    as the control arm in tests.
//!
//! Frames and units: the world's frame (x east, y north, z up), metres; a height field's
//! expression is a height in metres of a point `(x, y)`; materials are the world's indices.
//!
//! Not here: the saved delta container (`cav-sim::world::saved`, `cav-engine::world`, TASK-S24-07),
//! the mass-consistent levels of detail (TASK-S24-08), the Minecraft-style stages (TASK-S24-09).
//! Those stages are further layers and expressions on this format.

mod structures;
pub use structures::{ALL_STRUCTURES, Structure, TreePart};

use crate::Vec3;
use crate::density::{fade, hash3};
use crate::trig::sin_turns;
use crate::voxel::morton::{self, decode, span};
use crate::voxel::shape::Cover;
use crate::voxel::world::{
    CHUNK_CELLS, CHUNK_DEPTH, CHUNK_SIDE, Chunk, ChunkKey, HeightField, MAX_CHUNK_WORK, MAX_KEY,
    MAX_MATERIALS, Piece, Solid, WorldGrid, cell_index, height_field_cover,
};
use crate::voxel::{Aabb, Budget, Leaf, MAX_SUPERSAMPLE, VoxTree, VoxelError};

/// The most layers a recipe may have (row X7).
pub const MAX_RECIPE_LAYERS: usize = 64;
/// The deepest an expression may nest, its root at depth 1 (row X7).
pub const MAX_EXPRESSION_DEPTH: usize = 16;
/// The most nodes one expression may have (a bound on its evaluation time, row X7).
pub const MAX_EXPRESSION_NODES: usize = 256;
/// The version of the recipe format and of how it is made into chunks. Part of [`Recipe::hash`]:
/// **bump it with any change that makes a recipe produce different chunks**, so a cache keyed by
/// the hash never serves the old ones.
pub const RECIPE_VERSION: u32 = 1;
/// The finest lattice spacing of [`Expr::Value`]: `2^MIN_SPACING_LOG2` metres.
pub const MIN_SPACING_LOG2: i32 = -16;
/// The coarsest lattice spacing of [`Expr::Value`]: `2^MAX_SPACING_LOG2` metres.
pub const MAX_SPACING_LOG2: i32 = 40;
/// The largest magnitude a constant, an amplitude or any sub-expression's range may take, metres
/// (or dimensionless): reaches past a planet's radius while keeping interval products finite and
/// rounding far below a millimetre.
pub const MAX_EXPRESSION_MAGNITUDE: f64 = 1.0e8;
/// The shortest wavelength of [`Expr::Sines`], metres (1 µm).
pub const MIN_WAVELENGTH: f64 = 1.0e-6;
/// The longest wavelength of [`Expr::Sines`], metres.
pub const MAX_WAVELENGTH: f64 = 1.0e12;
/// The most floating-point rounding an expression may accumulate from its real-valued formula,
/// metres: refuses cancellation-then-amplification chains whose step jumps could rival a cell.
pub const MAX_EXPRESSION_ROUNDING: f64 = 1.0e-3;
/// Vertices along each side of a chunk's lattice: `32 + 1`, the last shared with the neighbour.
pub const FACE_VERTICES: usize = CHUNK_SIDE as usize + 1;

/// `2⁴⁴`: the ceiling on `|coord| / spacing` and `4 |coord| / wavelength` over a height field's
/// rectangle, eight bits below `2⁵²` where `f64` loses fractional lattice coordinates and turns.
const MAX_PHASE_COORD: f64 = 17_592_186_044_416.0;

/// A height as a function of horizontal position, as data. Every node has a range and a slope
/// bound ([`Self::range`], [`Self::slope`]) so a layer's `cover` can say Inside, Outside or Mixed
/// without sampling every cell (`docs/research/worlds.md` §1).
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A constant, metres (or a dimensionless factor), within ±[`MAX_EXPRESSION_MAGNITUDE`].
    Const(f64),
    /// Value noise on a lattice of spacing `2^spacing_log2` metres through the origin, in
    /// `[−amplitude, amplitude]` (integer-hashed lattice values blended by Perlin's quintic
    /// fade; [`value_noise_2d`]). `salt` separates two noises of one recipe.
    Value {
        /// Base-2 logarithm of the lattice spacing, metres: [`MIN_SPACING_LOG2`] to [`MAX_SPACING_LOG2`].
        spacing_log2: i32,
        /// The noise's largest magnitude, metres (`0` to [`MAX_EXPRESSION_MAGNITUDE`]).
        amplitude: f64,
        /// Keys the lattice values, with the recipe's seed. 0 uses the seed itself.
        salt: u32,
    },
    /// Three octaves of crossed sines of wavelengths `wavelength`, half and a quarter of it, in
    /// `[−1, 1]`: the rolling hills of the first terrain (`Terrain`, which this is bit for bit),
    /// with the portable sine. Phases from the keyed seed.
    Sines {
        /// The longest wavelength, metres, [`MIN_WAVELENGTH`] to [`MAX_WAVELENGTH`].
        wavelength: f64,
        /// Keys the phases, with the recipe's seed. 0 uses the seed itself.
        salt: u32,
    },
    /// The sum of two expressions.
    Add(Box<Expr>, Box<Expr>),
    /// The product of two expressions.
    Mul(Box<Expr>, Box<Expr>),
    /// The smaller of two expressions.
    Min(Box<Expr>, Box<Expr>),
    /// The larger of two expressions.
    Max(Box<Expr>, Box<Expr>),
    /// The magnitude of an expression (ridged noise is `1 − |n|`).
    Abs(Box<Expr>),
}

/// One layer of a recipe: matter of one material. Earlier layers take precedence where they
/// overlap.
#[derive(Clone, Debug, PartialEq)]
pub enum Layer {
    /// A box with its faces along the axes: a slab, a building, a road (the `base` and
    /// `structures` of `docs/research/worlds.md` §1).
    Slab {
        /// The world material, below [`MAX_MATERIALS`].
        material: u8,
        /// The south-west-bottom corner, metres.
        lo: [f64; 3],
        /// The north-east-top corner, metres.
        hi: [f64; 3],
    },
    /// Matter over the rectangle `lo` to `hi` from `bottom` up to the surface `height(x, y)` (the
    /// `shape`, `strata` and `detail` layers: a stratum is a height field whose `bottom` is
    /// another's surface by precedence).
    HeightField {
        /// The world material, below [`MAX_MATERIALS`].
        material: u8,
        /// The rectangle's south-west corner, `[x, y]`, metres.
        lo: [f64; 2],
        /// Its north-east corner, `[x, y]`, metres.
        hi: [f64; 2],
        /// The underside, metres, up; below the lowest the surface can be.
        bottom: f64,
        /// The surface's height, metres, up.
        height: Expr,
    },
    /// A thin or overhanging structure ([`Structure`]: a bridge, a tree, an arch, an overhang, a
    /// wall, a pole, a wire) with its south-west-bottom corner at `at`: a piece of full 3D that
    /// no height field can hold (`TASK-S25-62`).
    Structure {
        /// The world material, below [`MAX_MATERIALS`].
        material: u8,
        /// Which structure.
        kind: Structure,
        /// The corner of its bounding box, `[x, y, z]` metres.
        at: [f64; 3],
    },
}

/// A world's recipe: a seed and layers. Check it with [`Self::validate`] before use (the
/// [`Generator`] does).
#[derive(Clone, Debug, PartialEq)]
pub struct Recipe {
    /// Keys every noise and phase of the recipe.
    pub seed: u64,
    /// The layers, first has precedence; at most [`MAX_RECIPE_LAYERS`].
    pub layers: Vec<Layer>,
}

// ---------------------------------------------------------------------------------------------
// Portable arithmetic: integer hashes, exact powers of two, the quintic fade.

/// `2^k` exactly, for `k` from −1022 to 1023, built from the exponent bits (no `powi`).
fn exp2i(k: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&k));
    f64::from_bits(((1023 + i64::from(k)) as u64) << 52)
}

/// The finaliser of splitmix64: a bijective integer mix.
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A number from `seed` and `n`, uniform in `[0, 1)`: one round of SplitMix64. Integers, then one
/// exact conversion and one exact scaling.
#[must_use]
pub fn unit_from(seed: u64, n: u64) -> f64 {
    let z = mix(seed.wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15)));
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// The seed a noise uses: the recipe's `seed` itself for salt 0, else a mix of the two (adding
/// the salt would shift the lattice instead of making another noise).
#[must_use]
pub const fn keyed(seed: u64, salt: u32) -> u64 {
    if salt == 0 { seed } else { mix(seed ^ (salt as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)) }
}

/// The weights of the octaves of [`sines`] (1, ½, ¼), summing to 1.75, and so normalised.
const OCTAVES: [f64; 3] = [1.0 / 1.75, 0.5 / 1.75, 0.25 / 1.75];

/// The hills: `Σ wᵢ sin(2π(x 2ⁱ/λ + pₓ)) sin(2π(y 2ⁱ/λ + p_y))` over three octaves, in `[−1, 1]`,
/// the phases `p` (turns) from `seed`. The portable sine of an angle in turns, symmetric in `x`
/// and `y` (`x · 2ⁱ / λ` and `y · 2ⁱ / λ` each scale by an exact power of two before dividing).
#[must_use]
pub fn sines(x: f64, y: f64, wavelength: f64, seed: u64) -> f64 {
    let mut sum = 0.0;
    for (o, weight) in OCTAVES.iter().enumerate() {
        let scale = f64::from(1u32 << o);
        let (px, py) = (unit_from(seed, 2 * o as u64), unit_from(seed, 2 * o as u64 + 1));
        sum += weight * sin_turns(x * scale / wavelength + px) * sin_turns(y * scale / wavelength + py);
    }
    sum
}

/// The steepest [`sines`] is, per metre, in any horizontal direction: `√2 · Σ wᵢ·2π·2ⁱ/λ`.
#[must_use]
pub fn sines_slope(wavelength: f64) -> f64 {
    let per: f64 = OCTAVES.iter().enumerate().map(|(o, w)| w * f64::from(1u32 << o)).sum();
    std::f64::consts::SQRT_2 * std::f64::consts::TAU * per / wavelength
}

/// The lattice index of `x`: its floor, saturating at the `i64`'s ends.
fn lattice(x: f64) -> i64 {
    let f = x.floor();
    if f.abs() < 4_503_599_627_370_496.0 {
        f as i64
    } else if f > 0.0 {
        i64::MAX
    } else {
        i64::MIN
    }
}

/// A lattice point's value in `[−1, 1)`: the top 53 bits of its hash as a fraction.
fn lattice_value(i: i64, j: i64, seed: u64) -> f64 {
    (hash3(i, j, 0, seed) >> 11) as f64 * (2.0 / 9_007_199_254_740_992.0) - 1.0
}

/// Value noise at `(u, v)` in lattice units, in `[−1, 1)` up to rounding: the four corners'
/// values blended by the quintic fade, in a fixed order. Integers and `+ − × floor` only.
#[must_use]
pub fn value_noise_2d(u: f64, v: f64, seed: u64) -> f64 {
    let (i, j) = (lattice(u), lattice(v));
    let (fu, fv) = (fade(u - u.floor()), fade(v - v.floor()));
    let (i1, j1) = (i.wrapping_add(1), j.wrapping_add(1));
    let bottom = lattice_value(i, j, seed) * (1.0 - fu) + lattice_value(i1, j, seed) * fu;
    let top = lattice_value(i, j1, seed) * (1.0 - fu) + lattice_value(i1, j1, seed) * fu;
    bottom * (1.0 - fv) + top * fv
}

/// The most the gradient of value noise in lattice units can be along one axis: the fade's
/// steepest slope `15/8` times the largest difference of two lattice values, 2.
const VALUE_SLOPE: f64 = 3.75;

#[derive(Clone, Copy)]
struct CheckedExpr {
    lo: f64,
    hi: f64,
    slope: f64,
    max_mag: f64,
    rounding: f64,
}

impl Expr {
    /// The expression at `(x, y)`, metres, with the recipe's `seed`.
    #[must_use]
    pub fn eval(&self, x: f64, y: f64, seed: u64) -> f64 {
        match self {
            Self::Const(v) => *v,
            Self::Value { spacing_log2, amplitude, salt } => {
                let inverse = exp2i(-spacing_log2);
                amplitude * value_noise_2d(x * inverse, y * inverse, keyed(seed, *salt))
            }
            Self::Sines { wavelength, salt } => sines(x, y, *wavelength, keyed(seed, *salt)),
            Self::Add(a, b) => a.eval(x, y, seed) + b.eval(x, y, seed),
            Self::Mul(a, b) => a.eval(x, y, seed) * b.eval(x, y, seed),
            Self::Min(a, b) => a.eval(x, y, seed).min(b.eval(x, y, seed)),
            Self::Max(a, b) => a.eval(x, y, seed).max(b.eval(x, y, seed)),
            Self::Abs(a) => a.eval(x, y, seed).abs(),
        }
    }

    /// `(least, greatest)` the expression can be, for any `(x, y)` and seed: interval arithmetic.
    /// Any `NaN` in a sub-expression propagates as `(NaN, NaN)` (never an inverted interval).
    #[must_use]
    pub fn range(&self) -> (f64, f64) {
        match self {
            Self::Const(v) => (*v, *v),
            Self::Value { amplitude, .. } => {
                if amplitude.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (-amplitude.abs(), amplitude.abs())
                }
            }
            Self::Sines { .. } => (-1.0, 1.0),
            Self::Add(a, b) => {
                let ((al, ah), (bl, bh)) = (a.range(), b.range());
                (al + bl, ah + bh)
            }
            Self::Mul(a, b) => {
                let ((al, ah), (bl, bh)) = (a.range(), b.range());
                let p = [al * bl, al * bh, ah * bl, ah * bh];
                if p.iter().any(|v| v.is_nan()) {
                    (f64::NAN, f64::NAN)
                } else {
                    (
                        p.iter().copied().fold(f64::INFINITY, f64::min),
                        p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    )
                }
            }
            Self::Min(a, b) => {
                let ((al, ah), (bl, bh)) = (a.range(), b.range());
                if al.is_nan() || ah.is_nan() || bl.is_nan() || bh.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (al.min(bl), ah.min(bh))
                }
            }
            Self::Max(a, b) => {
                let ((al, ah), (bl, bh)) = (a.range(), b.range());
                if al.is_nan() || ah.is_nan() || bl.is_nan() || bh.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (al.max(bl), ah.max(bh))
                }
            }
            Self::Abs(a) => {
                let (l, h) = a.range();
                if l.is_nan() || h.is_nan() {
                    (f64::NAN, f64::NAN)
                } else if l >= 0.0 {
                    (l, h)
                } else if h <= 0.0 {
                    (-h, -l)
                } else {
                    (0.0, (-l).max(h))
                }
            }
        }
    }

    /// The most the expression can change per metre, in any horizontal direction (a bound on its
    /// gradient's length). Value noise: `√2 · 3.75 · amplitude / spacing`.
    #[must_use]
    pub fn slope(&self) -> f64 {
        match self {
            Self::Const(_) => 0.0,
            Self::Value { spacing_log2, amplitude, .. } => {
                std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * amplitude.abs()
                    * exp2i((-spacing_log2).clamp(-1022, 1023))
            }
            Self::Sines { wavelength, .. } => sines_slope(*wavelength),
            Self::Add(a, b) => a.slope() + b.slope(),
            Self::Mul(a, b) => {
                let ((al, ah), (bl, bh)) = (a.range(), b.range());
                al.abs().max(ah.abs()) * b.slope() + bl.abs().max(bh.abs()) * a.slope()
            }
            Self::Min(a, b) | Self::Max(a, b) => a.slope().max(b.slope()),
            Self::Abs(a) => a.slope(),
        }
    }

    /// Summary of range, slope, peak intermediate magnitude and forward rounding error across the
    /// tree, for [`LayerSolid`].
    fn summary(&self) -> CheckedExpr {
        match self {
            Self::Const(v) => CheckedExpr { lo: *v, hi: *v, slope: 0.0, max_mag: v.abs(), rounding: 0.0 },
            Self::Value { spacing_log2, amplitude, .. } => {
                let mag = amplitude.abs();
                let slope =
                    std::f64::consts::SQRT_2 * VALUE_SLOPE * mag * exp2i((-spacing_log2).clamp(-1022, 1023));
                CheckedExpr { lo: -mag, hi: mag, slope, max_mag: mag, rounding: 16.0 * f64::EPSILON * mag }
            }
            Self::Sines { wavelength, .. } => CheckedExpr {
                lo: -1.0,
                hi: 1.0,
                slope: sines_slope(*wavelength),
                max_mag: 1.0,
                rounding: 16.0 * f64::EPSILON,
            },
            Self::Add(a, b) => {
                let (ca, cb) = (a.summary(), b.summary());
                let (lo, hi) = (ca.lo + cb.lo, ca.hi + cb.hi);
                let (mag_a, mag_b) = (ca.lo.abs().max(ca.hi.abs()), cb.lo.abs().max(cb.hi.abs()));
                let own_mag = lo.abs().max(hi.abs());
                let rounding =
                    ca.rounding + cb.rounding + f64::EPSILON * (mag_a + mag_b + ca.rounding + cb.rounding);
                CheckedExpr {
                    lo,
                    hi,
                    slope: ca.slope + cb.slope,
                    max_mag: ca.max_mag.max(cb.max_mag).max(own_mag),
                    rounding,
                }
            }
            Self::Mul(a, b) => {
                let (ca, cb) = (a.summary(), b.summary());
                let p = [ca.lo * cb.lo, ca.lo * cb.hi, ca.hi * cb.lo, ca.hi * cb.hi];
                let (lo, hi) = if p.iter().any(|v| v.is_nan()) {
                    (f64::NAN, f64::NAN)
                } else {
                    (
                        p.iter().copied().fold(f64::INFINITY, f64::min),
                        p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    )
                };
                let (mag_a, mag_b) = (ca.lo.abs().max(ca.hi.abs()), cb.lo.abs().max(cb.hi.abs()));
                let own_mag = lo.abs().max(hi.abs());
                let rounding = (mag_a + ca.rounding) * cb.rounding
                    + mag_b * ca.rounding
                    + f64::EPSILON * (mag_a + ca.rounding) * (mag_b + cb.rounding);
                CheckedExpr {
                    lo,
                    hi,
                    slope: mag_a * cb.slope + mag_b * ca.slope,
                    max_mag: ca.max_mag.max(cb.max_mag).max(own_mag),
                    rounding,
                }
            }
            Self::Min(a, b) | Self::Max(a, b) => {
                let (ca, cb) = (a.summary(), b.summary());
                let (lo, hi) = if ca.lo.is_nan() || ca.hi.is_nan() || cb.lo.is_nan() || cb.hi.is_nan() {
                    (f64::NAN, f64::NAN)
                } else if matches!(self, Self::Min(..)) {
                    (ca.lo.min(cb.lo), ca.hi.min(cb.hi))
                } else {
                    (ca.lo.max(cb.lo), ca.hi.max(cb.hi))
                };
                let own_mag = lo.abs().max(hi.abs());
                CheckedExpr {
                    lo,
                    hi,
                    slope: ca.slope.max(cb.slope),
                    max_mag: ca.max_mag.max(cb.max_mag).max(own_mag),
                    rounding: ca.rounding.max(cb.rounding),
                }
            }
            Self::Abs(a) => {
                let ca = a.summary();
                let (lo, hi) = if ca.lo.is_nan() || ca.hi.is_nan() {
                    (f64::NAN, f64::NAN)
                } else if ca.lo >= 0.0 {
                    (ca.lo, ca.hi)
                } else if ca.hi <= 0.0 {
                    (-ca.hi, -ca.lo)
                } else {
                    (0.0, (-ca.lo).max(ca.hi))
                };
                let own_mag = lo.abs().max(hi.abs());
                CheckedExpr {
                    lo,
                    hi,
                    slope: ca.slope,
                    max_mag: ca.max_mag.max(own_mag),
                    rounding: ca.rounding,
                }
            }
        }
    }

    /// The nodes of the expression, and its depth (a leaf is depth 1).
    #[cfg(test)]
    fn size(&self) -> (usize, usize) {
        match self {
            Self::Const(_) | Self::Value { .. } | Self::Sines { .. } => (1, 1),
            Self::Abs(a) => {
                let (n, d) = a.size();
                (n + 1, d + 1)
            }
            Self::Add(a, b) | Self::Mul(a, b) | Self::Min(a, b) | Self::Max(a, b) => {
                let ((an, ad), (bn, bd)) = (a.size(), b.size());
                (an + bn + 1, ad.max(bd) + 1)
            }
        }
    }

    /// Checks the expression's bounds and numbers; `at` names where it is, for the message.
    ///
    /// Both depth and node count are checked before recursing further, so a tree built too deep or
    /// too wide is refused in `O(MAX_EXPRESSION_NODES)` steps, and every intermediate node's
    /// `range()`, `slope()` and forward rounding bound are verified finite and in range.
    ///
    /// # Errors
    /// When it nests deeper than [`MAX_EXPRESSION_DEPTH`], has more than [`MAX_EXPRESSION_NODES`]
    /// nodes, or any leaf or intermediate range, slope or rounding bound is out of range.
    pub fn validate(&self, at: &str) -> Result<(), VoxelError> {
        let mut nodes = 0usize;
        self.check_tree(at, 1, &mut nodes)?;
        Ok(())
    }

    fn check_tree(&self, at: &str, depth: usize, nodes: &mut usize) -> Result<CheckedExpr, VoxelError> {
        if depth > MAX_EXPRESSION_DEPTH {
            return Err(VoxelError(format!("{at}: nests deeper than {MAX_EXPRESSION_DEPTH}")));
        }
        *nodes += 1;
        if *nodes > MAX_EXPRESSION_NODES {
            return Err(VoxelError(format!("{at}: more than {MAX_EXPRESSION_NODES} nodes")));
        }
        let mut checked = match self {
            Self::Const(v) => {
                if !(v.is_finite() && v.abs() <= MAX_EXPRESSION_MAGNITUDE) {
                    return Err(VoxelError(format!(
                        "{at}: constant {v} must be finite and within ±{MAX_EXPRESSION_MAGNITUDE}"
                    )));
                }
                CheckedExpr { lo: *v, hi: *v, slope: 0.0, max_mag: v.abs(), rounding: 0.0 }
            }
            Self::Value { spacing_log2, amplitude, .. } => {
                if !(MIN_SPACING_LOG2..=MAX_SPACING_LOG2).contains(spacing_log2) {
                    return Err(VoxelError(format!(
                        "{at}: spacing_log2 {spacing_log2} must be from {MIN_SPACING_LOG2} to {MAX_SPACING_LOG2}"
                    )));
                }
                if !(amplitude.is_finite() && *amplitude >= 0.0 && *amplitude <= MAX_EXPRESSION_MAGNITUDE) {
                    return Err(VoxelError(format!(
                        "{at}: amplitude {amplitude} m must be finite and in 0..={MAX_EXPRESSION_MAGNITUDE}"
                    )));
                }
                let slope = std::f64::consts::SQRT_2 * VALUE_SLOPE * *amplitude * exp2i(-spacing_log2);
                CheckedExpr {
                    lo: -*amplitude,
                    hi: *amplitude,
                    slope,
                    max_mag: *amplitude,
                    rounding: 16.0 * f64::EPSILON * *amplitude,
                }
            }
            Self::Sines { wavelength, .. } => {
                if !(wavelength.is_finite() && (MIN_WAVELENGTH..=MAX_WAVELENGTH).contains(wavelength)) {
                    return Err(VoxelError(format!(
                        "{at}: wavelength {wavelength} m must be in {MIN_WAVELENGTH}..={MAX_WAVELENGTH}"
                    )));
                }
                CheckedExpr {
                    lo: -1.0,
                    hi: 1.0,
                    slope: sines_slope(*wavelength),
                    max_mag: 1.0,
                    rounding: 16.0 * f64::EPSILON,
                }
            }
            Self::Add(a, b) => {
                let ca = a.check_tree(at, depth + 1, nodes)?;
                let cb = b.check_tree(at, depth + 1, nodes)?;
                let (lo, hi) = (ca.lo + cb.lo, ca.hi + cb.hi);
                let (mag_a, mag_b) = (ca.lo.abs().max(ca.hi.abs()), cb.lo.abs().max(cb.hi.abs()));
                let rounding =
                    ca.rounding + cb.rounding + f64::EPSILON * (mag_a + mag_b + ca.rounding + cb.rounding);
                CheckedExpr {
                    lo,
                    hi,
                    slope: ca.slope + cb.slope,
                    max_mag: ca.max_mag.max(cb.max_mag),
                    rounding,
                }
            }
            Self::Mul(a, b) => {
                let ca = a.check_tree(at, depth + 1, nodes)?;
                let cb = b.check_tree(at, depth + 1, nodes)?;
                let p = [ca.lo * cb.lo, ca.lo * cb.hi, ca.hi * cb.lo, ca.hi * cb.hi];
                if p.iter().any(|v| !v.is_finite()) {
                    return Err(VoxelError(format!("{at}: product overflows")));
                }
                let lo = p.iter().copied().fold(f64::INFINITY, f64::min);
                let hi = p.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let (mag_a, mag_b) = (ca.lo.abs().max(ca.hi.abs()), cb.lo.abs().max(cb.hi.abs()));
                let rounding = (mag_a + ca.rounding) * cb.rounding
                    + mag_b * ca.rounding
                    + f64::EPSILON * (mag_a + ca.rounding) * (mag_b + cb.rounding);
                CheckedExpr {
                    lo,
                    hi,
                    slope: mag_a * cb.slope + mag_b * ca.slope,
                    max_mag: ca.max_mag.max(cb.max_mag),
                    rounding,
                }
            }
            Self::Min(a, b) | Self::Max(a, b) => {
                let ca = a.check_tree(at, depth + 1, nodes)?;
                let cb = b.check_tree(at, depth + 1, nodes)?;
                let (lo, hi) = if matches!(self, Self::Min(..)) {
                    (ca.lo.min(cb.lo), ca.hi.min(cb.hi))
                } else {
                    (ca.lo.max(cb.lo), ca.hi.max(cb.hi))
                };
                CheckedExpr {
                    lo,
                    hi,
                    slope: ca.slope.max(cb.slope),
                    max_mag: ca.max_mag.max(cb.max_mag),
                    rounding: ca.rounding.max(cb.rounding),
                }
            }
            Self::Abs(a) => {
                let ca = a.check_tree(at, depth + 1, nodes)?;
                let (lo, hi) = if ca.lo >= 0.0 {
                    (ca.lo, ca.hi)
                } else if ca.hi <= 0.0 {
                    (-ca.hi, -ca.lo)
                } else {
                    (0.0, (-ca.lo).max(ca.hi))
                };
                CheckedExpr { lo, hi, slope: ca.slope, max_mag: ca.max_mag, rounding: ca.rounding }
            }
        };
        let own_mag = checked.lo.abs().max(checked.hi.abs());
        checked.max_mag = checked.max_mag.max(own_mag);
        if !(checked.lo.is_finite()
            && checked.hi.is_finite()
            && checked.lo <= checked.hi
            && own_mag <= MAX_EXPRESSION_MAGNITUDE)
        {
            return Err(VoxelError(format!(
                "{at}: sub-expression range [{}, {}] must be finite and within ±{MAX_EXPRESSION_MAGNITUDE}",
                checked.lo, checked.hi
            )));
        }
        if !(checked.slope.is_finite() && checked.slope >= 0.0) {
            return Err(VoxelError(format!("{at}: slope {} is not finite", checked.slope)));
        }
        if !(checked.rounding.is_finite() && checked.rounding <= MAX_EXPRESSION_ROUNDING) {
            return Err(VoxelError(format!(
                "{at}: rounding error {:.3e} m exceeds {MAX_EXPRESSION_ROUNDING} m",
                checked.rounding
            )));
        }
        Ok(checked)
    }

    fn check_coordinates(&self, at: &str, reach_coord: f64) -> Result<(), VoxelError> {
        match self {
            Self::Const(_) => Ok(()),
            Self::Value { spacing_log2, .. } => {
                let lattice_coord = reach_coord * exp2i(-spacing_log2);
                if !(lattice_coord.is_finite() && lattice_coord < MAX_PHASE_COORD) {
                    return Err(VoxelError(format!(
                        "{at}: coordinate {reach_coord:e} m at spacing 2^{spacing_log2} m exceeds lattice precision"
                    )));
                }
                Ok(())
            }
            Self::Sines { wavelength, .. } => {
                let turns = 4.0 * reach_coord / *wavelength;
                if !(turns.is_finite() && turns < MAX_PHASE_COORD) {
                    return Err(VoxelError(format!(
                        "{at}: coordinate {reach_coord:e} m at wavelength {wavelength:e} m exceeds phase precision"
                    )));
                }
                Ok(())
            }
            Self::Add(a, b) | Self::Mul(a, b) | Self::Min(a, b) | Self::Max(a, b) => {
                a.check_coordinates(at, reach_coord)?;
                b.check_coordinates(at, reach_coord)
            }
            Self::Abs(a) => a.check_coordinates(at, reach_coord),
        }
    }

    /// The expression as canonical bytes: a tag per node, numbers as their bits, little endian.
    fn write(&self, out: &mut Vec<u8>) {
        match self {
            Self::Const(v) => {
                out.push(0);
                out.extend(v.to_bits().to_le_bytes());
            }
            Self::Value { spacing_log2, amplitude, salt } => {
                out.push(1);
                out.extend(spacing_log2.to_le_bytes());
                out.extend(amplitude.to_bits().to_le_bytes());
                out.extend(salt.to_le_bytes());
            }
            Self::Sines { wavelength, salt } => {
                out.push(2);
                out.extend(wavelength.to_bits().to_le_bytes());
                out.extend(salt.to_le_bytes());
            }
            Self::Add(a, b) | Self::Mul(a, b) | Self::Min(a, b) | Self::Max(a, b) => {
                out.push(match self {
                    Self::Add(..) => 3,
                    Self::Mul(..) => 4,
                    Self::Min(..) => 5,
                    _ => 6,
                });
                a.write(out);
                b.write(out);
            }
            Self::Abs(a) => {
                out.push(7);
                a.write(out);
            }
        }
    }

    /// Reads one expression node from `cur`, checking [`MAX_EXPRESSION_DEPTH`] and
    /// [`MAX_EXPRESSION_NODES`] before recursing or reserving heap nodes.
    fn read(cur: &mut RecipeCursor<'_>, depth: usize, nodes: &mut usize) -> Result<Self, String> {
        if depth > MAX_EXPRESSION_DEPTH {
            return Err(format!("expression nests deeper than {MAX_EXPRESSION_DEPTH}"));
        }
        *nodes += 1;
        if *nodes > MAX_EXPRESSION_NODES {
            return Err(format!("expression has more than {MAX_EXPRESSION_NODES} nodes"));
        }
        match cur.byte()? {
            0 => Ok(Self::Const(cur.f64()?)),
            1 => Ok(Self::Value { spacing_log2: cur.i32()?, amplitude: cur.f64()?, salt: cur.u32()? }),
            2 => Ok(Self::Sines { wavelength: cur.f64()?, salt: cur.u32()? }),
            tag @ 3..=6 => {
                let a = Box::new(Self::read(cur, depth + 1, nodes)?);
                let b = Box::new(Self::read(cur, depth + 1, nodes)?);
                Ok(match tag {
                    3 => Self::Add(a, b),
                    4 => Self::Mul(a, b),
                    5 => Self::Min(a, b),
                    _ => Self::Max(a, b),
                })
            }
            7 => Ok(Self::Abs(Box::new(Self::read(cur, depth + 1, nodes)?))),
            tag => Err(format!("expression node tag {tag} is not 0..=7")),
        }
    }
}

impl Recipe {
    /// Checks every bound and number.
    ///
    /// # Errors
    /// When there are more than [`MAX_RECIPE_LAYERS`] layers, a material is not below
    /// [`MAX_MATERIALS`], a box or rectangle is empty or not finite, a height field's underside
    /// is not below the lowest its surface can be, or an expression or its lattice spacing over
    /// the rectangle is out of bounds.
    pub fn validate(&self) -> Result<(), VoxelError> {
        if self.layers.len() > MAX_RECIPE_LAYERS {
            return Err(VoxelError(format!(
                "recipe: {} layers; at most {MAX_RECIPE_LAYERS}",
                self.layers.len()
            )));
        }
        for (n, layer) in self.layers.iter().enumerate() {
            let at = format!("recipe.layers[{n}]");
            match layer {
                Layer::Slab { material, lo, hi } => {
                    check_material(&at, *material)?;
                    check_box(&at, lo.iter().chain(hi.iter()))?;
                    if !(0..3).all(|a| lo[a] < hi[a]) {
                        return Err(VoxelError(format!("{at}: lo {lo:?} must be below hi {hi:?}")));
                    }
                }
                Layer::Structure { material, at: corner, .. } => {
                    check_material(&at, *material)?;
                    check_box(&at, corner.iter())?;
                }
                Layer::HeightField { material, lo, hi, bottom, height } => {
                    check_material(&at, *material)?;
                    check_box(&at, lo.iter().chain(hi.iter()).chain([bottom]))?;
                    if !(lo[0] < hi[0] && lo[1] < hi[1]) {
                        return Err(VoxelError(format!("{at}: lo {lo:?} must be south-west of hi {hi:?}")));
                    }
                    let height_at = format!("{at}.height");
                    let mut nodes = 0usize;
                    let checked = height.check_tree(&height_at, 1, &mut nodes)?;
                    let reach_coord = lo[0].abs().max(hi[0].abs()).max(lo[1].abs()).max(hi[1].abs()) + 1024.0;
                    height.check_coordinates(&height_at, reach_coord)?;
                    let lowest = checked.lo;
                    if bottom.partial_cmp(&lowest) != Some(std::cmp::Ordering::Less) {
                        return Err(VoxelError(format!(
                            "{at}.bottom: {bottom} m must be below the lowest surface, {lowest} m"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// The recipe as canonical bytes: its version, seed and layers, every number as its bits,
    /// little endian. The same recipe is the same bytes on every platform.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(RECIPE_VERSION.to_le_bytes());
        out.extend(self.seed.to_le_bytes());
        out.extend((self.layers.len() as u32).to_le_bytes());
        for layer in &self.layers {
            match layer {
                Layer::Slab { material, lo, hi } => {
                    out.push(0);
                    out.push(*material);
                    for v in lo.iter().chain(hi) {
                        out.extend(v.to_bits().to_le_bytes());
                    }
                }
                Layer::HeightField { material, lo, hi, bottom, height } => {
                    out.push(1);
                    out.push(*material);
                    for v in lo.iter().chain(hi).chain([bottom]) {
                        out.extend(v.to_bits().to_le_bytes());
                    }
                    height.write(&mut out);
                }
                Layer::Structure { material, kind, at } => {
                    out.push(2);
                    out.push(*material);
                    out.push(kind.tag());
                    for v in at {
                        out.extend(v.to_bits().to_le_bytes());
                    }
                }
            }
        }
        out
    }

    /// The recipe's 64-bit hash (FNV-1a over [`Self::to_bytes`]): what a cache of its chunks is
    /// keyed by. A chunk is `f(seed, recipe hash, key)`; the seed is in the hash.
    #[must_use]
    pub fn hash(&self) -> u64 {
        self.to_bytes()
            .iter()
            .fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
    }

    /// Reads a recipe from canonical bytes written by [`Self::to_bytes`], checking the format
    /// version, layer count, expression depth and node count before reserving anything, and
    /// validating every numerical bound before returning.
    ///
    /// # Errors
    /// When `bytes` is cut short, has bytes left over, names another version, passes any structural
    /// cap, or fails [`Self::validate`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, VoxelError> {
        let mut cur = RecipeCursor { bytes };
        let parsed = (|| -> Result<Self, String> {
            let version = cur.u32()?;
            if version != RECIPE_VERSION {
                return Err(format!("version {version} is not this build's {RECIPE_VERSION}"));
            }
            let seed = cur.u64()?;
            let count = cur.u32()? as usize;
            if count > MAX_RECIPE_LAYERS {
                return Err(format!("{count} layers; at most {MAX_RECIPE_LAYERS}"));
            }
            // The smallest layer is a structure: tag + material + kind + 3 floats = 27 bytes (a slab is 50,
            // a height field more): a bound that is safe for all, checked before reserving.
            if count.saturating_mul(27) > cur.bytes.len() {
                return Err("the recipe bytes are cut short".into());
            }
            let mut layers = Vec::with_capacity(count);
            for _ in 0..count {
                match cur.byte()? {
                    0 => {
                        let material = cur.byte()?;
                        let lo = [cur.f64()?, cur.f64()?, cur.f64()?];
                        let hi = [cur.f64()?, cur.f64()?, cur.f64()?];
                        layers.push(Layer::Slab { material, lo, hi });
                    }
                    1 => {
                        let material = cur.byte()?;
                        let lo = [cur.f64()?, cur.f64()?];
                        let hi = [cur.f64()?, cur.f64()?];
                        let bottom = cur.f64()?;
                        let mut nodes = 0usize;
                        let height = Expr::read(&mut cur, 1, &mut nodes)?;
                        layers.push(Layer::HeightField { material, lo, hi, bottom, height });
                    }
                    2 => {
                        let material = cur.byte()?;
                        let tag = cur.byte()?;
                        let kind = Structure::from_tag(tag)
                            .ok_or_else(|| format!("structure tag {tag} is not 0 to 6"))?;
                        let at = [cur.f64()?, cur.f64()?, cur.f64()?];
                        layers.push(Layer::Structure { material, kind, at });
                    }
                    tag => return Err(format!("layer tag {tag} is not 0, 1 or 2")),
                }
            }
            if !cur.bytes.is_empty() {
                return Err(format!("{} trailing byte(s) after recipe", cur.bytes.len()));
            }
            Ok(Self { seed, layers })
        })()
        .map_err(|why| VoxelError(format!("recipe: {why}")))?;
        parsed.validate()?;
        Ok(parsed)
    }

    /// The recipe of one `Terrain`'s hills: the rectangle's surface `level + relief·sines`, the
    /// recipe's seed the terrain's (salt 0), so the same bits as the `Terrain` solid with a zero
    /// `frame`: a recipe's hills count from the world's axes.
    ///
    /// # Panics
    /// When `t.frame` is not zero: the recipe would make other hills than the solid's.
    #[must_use]
    pub fn of_terrain(t: &crate::voxel::world::Terrain, material: u8) -> Self {
        assert!(t.frame == [0.0; 2], "of_terrain: a terrain with a frame is not a recipe's hills");
        let hills = Expr::Mul(
            Box::new(Expr::Const(t.relief)),
            Box::new(Expr::Sines { wavelength: t.wavelength, salt: 0 }),
        );
        let height = if t.relief == 0.0 {
            Expr::Const(t.level)
        } else {
            Expr::Add(Box::new(Expr::Const(t.level)), Box::new(hills))
        };
        Self {
            seed: t.seed,
            layers: vec![Layer::HeightField { material, lo: t.lo, hi: t.hi, bottom: t.bottom, height }],
        }
    }
}

fn check_material(at: &str, material: u8) -> Result<(), VoxelError> {
    if usize::from(material) >= MAX_MATERIALS {
        return Err(VoxelError(format!(
            "{at}: material {material} is past the {MAX_MATERIALS} a world holds"
        )));
    }
    Ok(())
}

fn check_box<'a>(at: &str, numbers: impl Iterator<Item = &'a f64>) -> Result<(), VoxelError> {
    for v in numbers {
        if !v.is_finite() || v.abs() > 1e15 {
            return Err(VoxelError(format!("{at}: {v} must be finite and within ±1e15 m")));
        }
    }
    Ok(())
}

struct RecipeCursor<'a> {
    bytes: &'a [u8],
}

impl<'a> RecipeCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.bytes.len() {
            return Err("the recipe bytes are cut short".into());
        }
        let (head, tail) = self.bytes.split_at(n);
        self.bytes = tail;
        Ok(head)
    }

    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_bits(self.u64()?))
    }
}

// ---------------------------------------------------------------------------------------------
// Layers as solids.

/// The bounding box of structure `kind` placed at `at`, metres.
fn structure_box(kind: Structure, at: [f64; 3]) -> Aabb {
    let size = kind.size();
    Aabb::new(Vec3::from_array(at), Vec3::new(at[0] + size[0], at[1] + size[1], at[2] + size[2]))
}

/// One layer made into a [`Solid`], with the recipe's seed.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSolid {
    layer: Layer,
    seed: u64,
    range: (f64, f64),
    slope: f64,
    max_mag: f64,
    rounding: f64,
}

impl LayerSolid {
    /// The layer `layer` of a recipe with seed `seed`.
    #[must_use]
    pub fn new(layer: Layer, seed: u64) -> Self {
        let (range, slope, max_mag, rounding) = match &layer {
            Layer::Slab { .. } | Layer::Structure { .. } => ((0.0, 0.0), 0.0, 0.0, 0.0),
            Layer::HeightField { height, .. } => {
                let c = height.summary();
                ((c.lo, c.hi), c.slope, c.max_mag, c.rounding)
            }
        };
        Self { layer, seed, range, slope, max_mag, rounding }
    }

    /// The layer's surface height at `(x, y)`, metres; `None` for a slab.
    #[must_use]
    pub fn height(&self, x: f64, y: f64) -> Option<f64> {
        match &self.layer {
            Layer::Slab { .. } | Layer::Structure { .. } => None,
            Layer::HeightField { height, .. } => Some(height.eval(x, y, self.seed)),
        }
    }

    /// The world material.
    #[must_use]
    pub fn material(&self) -> u8 {
        match &self.layer {
            Layer::Slab { material, .. }
            | Layer::HeightField { material, .. }
            | Layer::Structure { material, .. } => *material,
        }
    }
}

impl Solid for LayerSolid {
    fn bounds(&self) -> Aabb {
        match &self.layer {
            Layer::Slab { lo, hi, .. } => Aabb::new(Vec3::from_array(*lo), Vec3::from_array(*hi)),
            Layer::Structure { kind, at, .. } => structure_box(*kind, *at),
            Layer::HeightField { lo, hi, bottom, .. } => Aabb::new(
                Vec3::new(lo[0], lo[1], *bottom),
                Vec3::new(hi[0], hi[1], self.range.1 + 2.0 * self.rounding),
            ),
        }
    }

    fn contains(&self, p: Vec3) -> bool {
        match &self.layer {
            Layer::Slab { lo, hi, .. } => {
                (0..3).all(|a| p.to_array()[a] >= lo[a] && p.to_array()[a] <= hi[a])
            }
            Layer::Structure { kind, at, .. } => {
                kind.contains(p.x - at[0], p.y - at[1], p.z - at[2], self.seed)
            }
            Layer::HeightField { lo, hi, bottom, height, .. } => {
                p.x >= lo[0]
                    && p.x <= hi[0]
                    && p.y >= lo[1]
                    && p.y <= hi[1]
                    && p.z >= *bottom
                    && p.z <= height.eval(p.x, p.y, self.seed)
            }
        }
    }

    fn cover(&self, b: &Aabb) -> Cover {
        match &self.layer {
            Layer::Slab { lo, hi, .. } => {
                let whole = Aabb::new(Vec3::from_array(*lo), Vec3::from_array(*hi));
                if !b.overlaps(&whole) {
                    Cover::Outside
                } else if (0..3).all(|a| b.lo.to_array()[a] >= lo[a] && b.hi.to_array()[a] <= hi[a]) {
                    Cover::Inside
                } else {
                    Cover::Mixed
                }
            }
            // Outside its box or Mixed: a structure is mostly air and thin, so it is never
            // claimed Inside, and every sample inside its box is asked.
            Layer::Structure { kind, at, .. } => {
                if b.overlaps(&structure_box(*kind, *at)) {
                    Cover::Mixed
                } else {
                    Cover::Outside
                }
            }
            Layer::HeightField { lo, hi, bottom, height, .. } => {
                let amplitude = self.max_mag.max(2.0e9 * self.rounding);
                height_field_cover(
                    b,
                    &HeightField {
                        lo: *lo,
                        hi: *hi,
                        bottom: *bottom,
                        top: self.range.1 + 2.0 * self.rounding,
                        slope: self.slope,
                        amplitude,
                        frame: [0.0; 2],
                    },
                    |x, y| height.eval(x, y, self.seed),
                )
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Generating chunks on global integer cell coordinates.

/// A recipe made ready to generate: its layers as solids and its hash. `Sync`, so threads share
/// one.
#[derive(Clone, Debug)]
pub struct Generator {
    recipe_hash: u64,
    solids: Vec<LayerSolid>,
}

impl Generator {
    /// A generator for `recipe`.
    ///
    /// # Errors
    /// When the recipe is out of bounds ([`Recipe::validate`]).
    pub fn new(recipe: &Recipe) -> Result<Self, VoxelError> {
        recipe.validate()?;
        Ok(Self {
            recipe_hash: recipe.hash(),
            solids: recipe.layers.iter().map(|l| LayerSolid::new(l.clone(), recipe.seed)).collect(),
        })
    }

    /// The recipe's hash.
    #[must_use]
    pub fn recipe_hash(&self) -> u64 {
        self.recipe_hash
    }

    /// The layers as solids, in precedence order.
    #[must_use]
    pub fn solids(&self) -> &[LayerSolid] {
        &self.solids
    }

    /// The layers as the world's pieces ([`Piece`]), for a world built beside other pieces.
    #[must_use]
    pub fn pieces(&self) -> Vec<Piece<'_>> {
        self.solids.iter().map(|s| Piece { solid: s, material: s.material() }).collect()
    }

    /// Chunk `key` on `grid`: a pure function of the recipe, the grid and the key, with every
    /// sample point placed from its global `i64` cell index ([`sample_coordinate`]). `None` when
    /// it holds nothing.
    ///
    /// # Errors
    /// When `key` is outside ±[`MAX_KEY`], `grid` is not positive/finite or `supersample` is out
    /// of `1..=MAX_SUPERSAMPLE`, or the chunk passes [`MAX_CHUNK_WORK`].
    pub fn chunk(&self, grid: &WorldGrid, key: ChunkKey) -> Result<Option<Chunk>, VoxelError> {
        self.chunk_with_pieces(&[], grid, key)
    }

    /// Chunk `key` on `grid` with `before` (explicit world pieces in order of precedence) placed
    /// ahead of this recipe's layers, evaluated on the same global `i64` cell indices
    /// ([`sample_coordinate`]) so a world combining pieces and a recipe has no chunk-boundary float
    /// seam.
    ///
    /// # Errors
    /// As [`Self::chunk`], or when any piece in `before` has a material at or above
    /// [`MAX_MATERIALS`].
    pub fn chunk_with_pieces(
        &self,
        before: &[Piece<'_>],
        grid: &WorldGrid,
        key: ChunkKey,
    ) -> Result<Option<Chunk>, VoxelError> {
        if before.is_empty() {
            return Self::chunk_of_pieces(&self.pieces(), grid, key, &|local, sub| {
                global_sample(grid, key, local, sub)
            });
        }
        let own = self.pieces();
        let mut combined = Vec::with_capacity(before.len() + own.len());
        combined.extend_from_slice(before);
        combined.extend_from_slice(&own);
        Self::voxelise_pieces(&combined, grid, key)
    }

    /// Voxelises `pieces` (in order of precedence) for chunk `key` on `grid` using global `i64`
    /// cell sample coordinates ([`sample_coordinate`]).
    ///
    /// # Errors
    /// When `key` is outside ±[`MAX_KEY`], `grid` is invalid, a piece's material is at or above
    /// [`MAX_MATERIALS`], or the chunk passes [`MAX_CHUNK_WORK`].
    pub fn voxelise_pieces(
        pieces: &[Piece<'_>],
        grid: &WorldGrid,
        key: ChunkKey,
    ) -> Result<Option<Chunk>, VoxelError> {
        if let Some(p) = pieces.iter().find(|p| usize::from(p.material) >= MAX_MATERIALS) {
            return Err(VoxelError(format!(
                "material {} is past the {MAX_MATERIALS} a world holds",
                p.material
            )));
        }
        Self::chunk_of_pieces(pieces, grid, key, &|local, sub| global_sample(grid, key, local, sub))
    }

    /// [`Self::chunk`] with sample points computed from the chunk's own corner
    /// ([`chunk_local_sample_coordinate`]): the wrong way, kept for control arms in tests.
    ///
    /// # Errors
    /// As [`Self::chunk`].
    pub fn chunk_local(&self, grid: &WorldGrid, key: ChunkKey) -> Result<Option<Chunk>, VoxelError> {
        let corner = grid.chunk_box(key).lo;
        Self::chunk_of_pieces(&self.pieces(), grid, key, &|local, sub| {
            local_sample(corner, grid.pitch, grid.supersample, local, sub)
        })
    }

    fn chunk_of_pieces(
        pieces: &[Piece<'_>],
        grid: &WorldGrid,
        key: ChunkKey,
        sample_at: &impl Fn([u32; 3], [u32; 3]) -> Vec3,
    ) -> Result<Option<Chunk>, VoxelError> {
        check_chunk_inputs(grid, key)?;
        let whole = sample_box_by(grid.supersample, [0; 3], CHUNK_SIDE, sample_at);
        let near: Vec<Piece<'_>> =
            pieces.iter().copied().filter(|p| p.solid.bounds().overlaps(&whole)).collect();
        if near.is_empty() {
            return Ok(None);
        }
        let k3 = u32::from(grid.supersample);
        let full = (k3 * k3 * k3) as u8;
        let mut walk = GlobalChunkWalk {
            supersample: grid.supersample,
            full,
            sample_at,
            leaves: Vec::new(),
            work: 0,
            max_work: MAX_CHUNK_WORK,
        };
        walk.visit(&near, 0, CHUNK_DEPTH)?;
        if walk.leaves.is_empty() {
            return Ok(None);
        }
        let mut palette: Vec<u8> = walk.leaves.iter().map(|l| l.material).collect();
        palette.sort_unstable();
        palette.dedup();
        for leaf in &mut walk.leaves {
            leaf.material = palette.binary_search(&leaf.material).unwrap_or(0) as u8;
        }
        let samples: u64 = walk.leaves.iter().map(Leaf::samples).sum();
        let tree = VoxTree::build_within(grid.chunk_grid(key), walk.leaves, samples as f64, Budget::DEFAULT)?;
        Ok(Some(Chunk { key, tree, palette }))
    }

    /// The raster oracle for [`Self::chunk`]: every finest cell classified sample by sample from
    /// the same global `i64` cell coordinates, with no `cover` pruning. Returns `(counts, world
    /// materials)` laid out as [`Chunk::expand`].
    ///
    /// # Errors
    /// When `key` is outside ±[`MAX_KEY`] or `grid` is invalid.
    pub fn raster_chunk(&self, grid: &WorldGrid, key: ChunkKey) -> Result<(Vec<u8>, Vec<u8>), VoxelError> {
        check_chunk_inputs(grid, key)?;
        let pieces = self.pieces();
        let sample_at = |local: [u32; 3], sub: [u32; 3]| global_sample(grid, key, local, sub);
        let mut counts = vec![0u8; CHUNK_CELLS];
        let mut materials = vec![0u8; CHUNK_CELLS];
        let mut work = 0u64;
        for z in 0..CHUNK_SIDE {
            for y in 0..CHUNK_SIDE {
                for x in 0..CHUNK_SIDE {
                    if let Some((count, material)) =
                        classify_cell(&pieces, grid.supersample, [x, y, z], &sample_at, &mut work)
                    {
                        let i = cell_index([x, y, z]);
                        counts[i] = count;
                        materials[i] = material;
                    }
                }
            }
        }
        Ok((counts, materials))
    }

    /// The `32 × 32` boundary cells `(count, world_material)` on chunk `key`'s upper shared plane
    /// `local[axis] = 32` (`axis` in `0..3`), evaluated across all layers in precedence order from
    /// global `i64` cell indices. By construction (`32·key + 32 == 32·(key + 1) + 0`), this equals
    /// the low face `local[axis] = 0` of `self.chunk(grid, key + unit(axis))` bit for bit.
    ///
    /// # Errors
    /// When `key` is outside ±[`MAX_KEY`], `axis >= 3`, or `grid` is invalid.
    pub fn shared_face(
        &self,
        grid: &WorldGrid,
        key: ChunkKey,
        axis: usize,
    ) -> Result<Vec<(u8, u8)>, VoxelError> {
        self.shared_face_by(grid, key, axis, &|local, sub| global_sample(grid, key, local, sub))
    }

    /// [`Self::shared_face`] with sample points computed from chunk `key`'s own corner
    /// ([`chunk_local_sample_coordinate`]): the control arm for `neighbours_agree_on_shared_faces`.
    ///
    /// # Errors
    /// As [`Self::shared_face`].
    pub fn shared_face_chunk_local(
        &self,
        grid: &WorldGrid,
        key: ChunkKey,
        axis: usize,
    ) -> Result<Vec<(u8, u8)>, VoxelError> {
        let corner = grid.chunk_box(key).lo;
        self.shared_face_by(grid, key, axis, &|local, sub| {
            local_sample(corner, grid.pitch, grid.supersample, local, sub)
        })
    }

    fn shared_face_by(
        &self,
        grid: &WorldGrid,
        key: ChunkKey,
        axis: usize,
        sample_at: &impl Fn([u32; 3], [u32; 3]) -> Vec3,
    ) -> Result<Vec<(u8, u8)>, VoxelError> {
        check_chunk_inputs(grid, key)?;
        if axis >= 3 {
            return Err(VoxelError(format!("axis {axis} must be 0, 1 or 2")));
        }
        let pieces = self.pieces();
        let mut out = Vec::with_capacity((CHUNK_SIDE * CHUNK_SIDE) as usize);
        let mut work = 0u64;
        for b in 0..CHUNK_SIDE {
            for a in 0..CHUNK_SIDE {
                let cell = match axis {
                    0 => [CHUNK_SIDE, a, b],
                    1 => [a, CHUNK_SIDE, b],
                    _ => [a, b, CHUNK_SIDE],
                };
                out.push(
                    classify_cell(&pieces, grid.supersample, cell, sample_at, &mut work).unwrap_or((0, 0)),
                );
            }
        }
        Ok(out)
    }

    /// The surface heights of height-field layer `layer` at the `33 × 33` vertices of chunk
    /// `key`'s horizontal footprint, x fastest, metres. Each vertex's position is
    /// [`vertex_coordinate`] of its global integer index, so the vertices a chunk shares with its
    /// neighbours (the last row and column are the next chunk's first) are the same bits in both.
    /// `None` when `layer` is not a height field or `key` lies outside ±[`MAX_KEY`].
    #[must_use]
    pub fn vertex_heights(&self, layer: usize, grid: &WorldGrid, key: ChunkKey) -> Option<Vec<f64>> {
        self.vertex_heights_by(layer, grid, key, |origin, pitch, _, _, global| {
            vertex_coordinate(origin, pitch, global)
        })
    }

    /// [`Self::vertex_heights`] with each vertex's position made chunk-locally, `corner + pitch × i`
    /// ([`chunk_local_coordinate`]): the way the control arm of `neighbours_agree_on_shared_faces`
    /// goes wrong. For tests.
    #[must_use]
    pub fn vertex_heights_chunk_local(
        &self,
        layer: usize,
        grid: &WorldGrid,
        key: ChunkKey,
    ) -> Option<Vec<f64>> {
        self.vertex_heights_by(layer, grid, key, |_, pitch, corner, local, _| {
            chunk_local_coordinate(corner, pitch, local)
        })
    }

    /// The vertex lattice's heights, each axis's positions from `position(origin, pitch, corner,
    /// local index, global index)`.
    fn vertex_heights_by(
        &self,
        layer: usize,
        grid: &WorldGrid,
        key: ChunkKey,
        position: impl Fn(f64, f64, f64, u32, i64) -> f64,
    ) -> Option<Vec<f64>> {
        let key = ChunkKey::checked(key.x, key.y, key.z)?;
        let solid = self.solids.get(layer)?;
        solid.height(0.0, 0.0)?;
        let side = i64::from(CHUNK_SIDE);
        let corner = grid.chunk_box(key).lo;
        let mut out = Vec::with_capacity(FACE_VERTICES * FACE_VERTICES);
        for j in 0..=CHUNK_SIDE {
            let y = position(grid.origin.y, grid.pitch, corner.y, j, key.y * side + i64::from(j));
            for i in 0..=CHUNK_SIDE {
                let x = position(grid.origin.x, grid.pitch, corner.x, i, key.x * side + i64::from(i));
                out.push(solid.height(x, y)?);
            }
        }
        Some(out)
    }
}

fn check_chunk_inputs(grid: &WorldGrid, key: ChunkKey) -> Result<(), VoxelError> {
    if ChunkKey::checked(key.x, key.y, key.z).is_none() {
        return Err(VoxelError(format!("chunk key {:?} is outside ±{MAX_KEY}", key.to_array())));
    }
    if !(grid.pitch.is_finite() && grid.pitch > 0.0) {
        return Err(VoxelError(format!("pitch: {} m must be a positive number", grid.pitch)));
    }
    if !grid.origin.to_array().iter().all(|v| v.is_finite()) {
        return Err(VoxelError(format!("origin {:?} is not finite", grid.origin.to_array())));
    }
    if !(1..=MAX_SUPERSAMPLE).contains(&grid.supersample) {
        return Err(VoxelError(format!(
            "supersample: {} must be from 1 to {MAX_SUPERSAMPLE}",
            grid.supersample
        )));
    }
    Ok(())
}

fn global_sample(grid: &WorldGrid, key: ChunkKey, local: [u32; 3], sub: [u32; 3]) -> Vec3 {
    let side = i64::from(CHUNK_SIDE);
    Vec3::new(
        sample_coordinate(
            grid.origin.x,
            grid.pitch,
            key.x * side + i64::from(local[0]),
            sub[0],
            grid.supersample,
        ),
        sample_coordinate(
            grid.origin.y,
            grid.pitch,
            key.y * side + i64::from(local[1]),
            sub[1],
            grid.supersample,
        ),
        sample_coordinate(
            grid.origin.z,
            grid.pitch,
            key.z * side + i64::from(local[2]),
            sub[2],
            grid.supersample,
        ),
    )
}

fn local_sample(corner: Vec3, pitch: f64, supersample: u8, local: [u32; 3], sub: [u32; 3]) -> Vec3 {
    Vec3::new(
        chunk_local_sample_coordinate(corner.x, pitch, local[0], sub[0], supersample),
        chunk_local_sample_coordinate(corner.y, pitch, local[1], sub[1], supersample),
        chunk_local_sample_coordinate(corner.z, pitch, local[2], sub[2], supersample),
    )
}

fn sample_box_by(
    supersample: u8,
    corner: [u32; 3],
    side: u32,
    sample_at: &impl Fn([u32; 3], [u32; 3]) -> Vec3,
) -> Aabb {
    let last = u32::from(supersample.saturating_sub(1));
    let end = corner.map(|c| c + side - 1);
    Aabb::new(sample_at(corner, [0; 3]), sample_at(end, [last; 3]))
}

fn classify_cell(
    pieces: &[Piece<'_>],
    supersample: u8,
    cell: [u32; 3],
    sample_at: &impl Fn([u32; 3], [u32; 3]) -> Vec3,
    work: &mut u64,
) -> Option<(u8, u8)> {
    let k = u32::from(supersample);
    let mut per = [0u16; MAX_MATERIALS + 1];
    let mut inside = 0u8;
    for c in 0..k {
        for b in 0..k {
            for a in 0..k {
                let point = sample_at(cell, [a, b, c]);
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

struct GlobalChunkWalk<'a, F> {
    supersample: u8,
    full: u8,
    sample_at: &'a F,
    leaves: Vec<Leaf>,
    work: u64,
    max_work: u64,
}

impl<F: Fn([u32; 3], [u32; 3]) -> Vec3> GlobalChunkWalk<'_, F> {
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

    fn visit(&mut self, pieces: &[Piece<'_>], key: u32, level: u8) -> Result<(), VoxelError> {
        let corner = decode(key);
        let side = 1u32 << level;
        let boxed = sample_box_by(self.supersample, corner, side, self.sample_at);
        let mut active: Vec<Piece<'_>> = Vec::with_capacity(pieces.len());
        for piece in pieces {
            self.work += 1;
            match piece.solid.cover(&boxed) {
                Cover::Outside => {}
                Cover::Inside if active.is_empty() => {
                    self.spend()?;
                    self.leaves.push(Leaf { key, level, count: self.full, material: piece.material });
                    return Ok(());
                }
                _ => active.push(*piece),
            }
        }
        self.spend()?;
        if active.is_empty() {
            return Ok(());
        }
        if level == 0 {
            let found = classify_cell(&active, self.supersample, corner, self.sample_at, &mut self.work);
            self.spend()?;
            if let Some((count, material)) = found {
                self.leaves.push(Leaf { key, level, count, material });
            }
            return Ok(());
        }
        let before = self.leaves.len();
        for octant in 0..8 {
            self.visit(&active, morton::child(key, level, octant), level - 1)?;
        }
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

/// The coordinate of sub-sample `sub` (0 to `supersample − 1`) of global cell `cell` along one
/// axis: `origin + pitch × (cell + (sub + ½) / supersample)`, metres. `cell` is a signed 64-bit
/// global cell index (`32·key + local`), exact in `f64` for every key within ±[`MAX_KEY`], so
/// adjacent chunks compute identical coordinates on shared boundaries.
#[must_use]
pub fn sample_coordinate(origin: f64, pitch: f64, cell: i64, sub: u32, supersample: u8) -> f64 {
    let k = f64::from(supersample);
    origin + pitch * (cell as f64 + (f64::from(sub) + 0.5) / k)
}

/// The coordinate of sub-sample `sub` of local cell `local` built from a chunk's own `corner`:
/// `corner + pitch × (local + (sub + ½) / supersample)`. Rounds differently in adjacent chunks
/// unless `pitch` and `origin` are dyadic. The wrong way, kept as a control arm.
#[must_use]
pub fn chunk_local_sample_coordinate(corner: f64, pitch: f64, local: u32, sub: u32, supersample: u8) -> f64 {
    let k = f64::from(supersample);
    corner + pitch * (f64::from(local) + (f64::from(sub) + 0.5) / k)
}

/// The coordinate of vertex `index` (a global integer cell index) along one axis: `origin + pitch
/// × index`, metres. The integer converts to `f64` exactly (it is within 2⁵³ for any key within
/// `MAX_KEY`), so every chunk that has the vertex computes the same number.
#[must_use]
pub fn vertex_coordinate(origin: f64, pitch: f64, index: i64) -> f64 {
    origin + pitch * index as f64
}

/// The coordinate of local vertex `local` (0 to 32) of a chunk whose corner is `corner`, the way
/// a chunk would compute it from its own origin: `corner + pitch × local`. Rounds differently in
/// each chunk unless `pitch` and `corner` are dyadic. The wrong way, kept as the control arm.
#[must_use]
pub fn chunk_local_coordinate(corner: f64, pitch: f64, local: u32) -> f64 {
    corner + pitch * f64::from(local)
}

/// Whether a grid's origin and pitch are all dyadic rationals with small numerators: multiples of
/// `2⁻²⁰` m and a power of two, so that every sample point of every chunk is exact in an `f64`
/// and a chunk's own positions equal the global ones.
#[must_use]
pub fn is_dyadic(grid: &WorldGrid) -> bool {
    let bits = grid.pitch.to_bits();
    let power_of_two = grid.pitch > 0.0 && grid.pitch.is_finite() && bits & ((1u64 << 52) - 1) == 0;
    let on_lattice = |v: f64| {
        let scaled = v * exp2i(20);
        scaled.floor() == scaled && scaled.abs() < 9.0e15
    };
    power_of_two && [grid.origin.x, grid.origin.y, grid.origin.z].into_iter().all(on_lattice)
}

// ---------------------------------------------------------------------------------------------
// The reference recipe: what the web tier holds the page to.

/// A small recipe of every kind of layer and most nodes, fixed forever (a change to it is a change
/// of the digest): the page and the native build are held to the same [`reference_digest`] and the
/// same chunks of it (`web_equivalence`).
#[must_use]
pub fn reference_recipe() -> Recipe {
    let noise = |spacing_log2, amplitude, salt| Box::new(Expr::Value { spacing_log2, amplitude, salt });
    let height = Expr::Add(
        Box::new(Expr::Const(2.0)),
        Box::new(Expr::Add(
            noise(6, 20.0, 0),
            Box::new(Expr::Add(
                Box::new(Expr::Mul(Box::new(Expr::Const(0.5)), Box::new(Expr::Abs(noise(3, 4.0, 1))))),
                Box::new(Expr::Max(
                    Box::new(Expr::Sines { wavelength: 41.0, salt: 3 }),
                    Box::new(Expr::Min(noise(-2, 0.25, 2), Box::new(Expr::Const(0.1)))),
                )),
            )),
        )),
    );
    Recipe {
        seed: 12345,
        layers: vec![
            Layer::HeightField { material: 0, lo: [-64.0, -64.0], hi: [64.0, 64.0], bottom: -40.0, height },
            Layer::Slab { material: 1, lo: [10.0, 10.0, 0.0], hi: [14.0, 13.0, 3.0] },
        ],
    }
}

/// FNV-1a over the bits of 4,096 evaluations of the reference recipe's surface at fixed points
/// and over the recipe's bytes: one number that is the same on every platform, which
/// `web_equivalence` compares natively and in wasm, and a test pins.
#[must_use]
pub fn reference_digest() -> u64 {
    let recipe = reference_recipe();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut feed = |bytes: [u8; 8]| {
        for byte in bytes {
            h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    if let Layer::HeightField { height, .. } = &recipe.layers[0] {
        for i in 0..4096u64 {
            let x = (unit_from(11, 2 * i) * 2.0 - 1.0) * 300.0;
            let y = (unit_from(11, 2 * i + 1) * 2.0 - 1.0) * 300.0;
            feed(height.eval(x, y, recipe.seed).to_bits().to_le_bytes());
        }
    }
    for chunk in recipe.to_bytes().chunks(8) {
        let mut word = [0u8; 8];
        word[..chunk.len()].copy_from_slice(chunk);
        feed(word);
    }
    h
}

// ---------------------------------------------------------------------------------------------
// The lint: no platform transcendental or fused multiply-add in a generator.

/// The functions a generator may not call or name: Rust documents transcendentals' last bits as
/// non-deterministic across platforms and versions (`f64` docs, "Unspecified precision"), and
/// `mul_add` lowers to software `fma` on wasm32 without FMA (`docs/research/rigid-bodies.md` §4).
/// `sqrt`, `floor`, `ceil`, `abs`, `min`, `max` and the arithmetic operators are fixed by IEEE 754.
pub const BANNED_CALLS: [&str; 27] = [
    "sin", "cos", "tan", "sin_cos", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh",
    "acosh", "atanh", "exp", "exp2", "exp_m1", "ln", "ln_1p", "log", "log2", "log10", "powf", "powi",
    "hypot", "cbrt", "mul_add",
];

/// The calls or function-item references of [`BANNED_CALLS`] in Rust `source`: `(line, name)`,
/// 1-based lines. Comments (including nested `/* /* */ */` block comments), string literals, raw
/// string literals and character literals are stripped first. Matches `.name(` / `.name::<`
/// (method calls) and `::name` (direct calls `f64::sin(x)` as well as function-item references
/// like `.map(f64::sin)` or `let f = f64::sin;`).
#[must_use]
pub fn banned_calls(source: &str) -> Vec<(usize, &'static str)> {
    let stripped: Vec<char> = strip_source(source).chars().collect();
    let mut found = Vec::new();
    let mut line = 1usize;
    let mut i = 0usize;
    while i < stripped.len() {
        let c = stripped[i];
        if c == '\n' {
            line += 1;
            i += 1;
            continue;
        }
        if is_ident_start(c) {
            let start = i;
            i += 1;
            while i < stripped.len() && is_ident_continue(stripped[i]) {
                i += 1;
            }
            let ident: String = stripped[start..i].iter().collect();
            if let Some(&name) = BANNED_CALLS.iter().find(|&&b| b == ident) {
                let prev = prev_non_ws(&stripped, start);
                let next = next_non_ws(&stripped, i);
                let after_colon_colon = prev
                    .and_then(|p| p.checked_sub(1).map(|q| (stripped[q], stripped[p])))
                    == Some((':', ':'));
                let after_single_dot = prev.is_some_and(|p| {
                    stripped[p] == '.' && p.checked_sub(1).is_none_or(|q| stripped[q] != '.')
                });
                let before_call_or_turbofish = next.is_some_and(|n| {
                    stripped[n] == '(' || (stripped[n] == ':' && stripped.get(n + 1).copied() == Some(':'))
                });
                if after_colon_colon || (after_single_dot && before_call_or_turbofish) {
                    found.push((line, name));
                }
            }
            continue;
        }
        i += 1;
    }
    found
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn prev_non_ws(chars: &[char], from: usize) -> Option<usize> {
    let mut j = from;
    while j > 0 {
        j -= 1;
        if !chars[j].is_whitespace() {
            return Some(j);
        }
    }
    None
}

fn next_non_ws(chars: &[char], from: usize) -> Option<usize> {
    let mut j = from;
    while j < chars.len() {
        if !chars[j].is_whitespace() {
            return Some(j);
        }
        j += 1;
    }
    None
}

/// Replaces comments, string literals, raw string literals and character literals with spaces while
/// keeping every `\n` in place so 1-based line numbers stay exact.
fn strip_source(source: &str) -> String {
    let chars: Vec<char> = source.chars().collect();
    let mut out = String::with_capacity(source.len());
    let mut i = 0usize;
    let mut block_depth = 0usize;
    let mut in_string = false;
    let mut raw_hashes: Option<usize> = None;

    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c == '\n' {
            out.push('\n');
            i += 1;
            continue;
        }
        if block_depth > 0 {
            if c == '/' && next == Some('*') {
                block_depth += 1;
                out.push_str("  ");
                i += 2;
            } else if c == '*' && next == Some('/') {
                block_depth -= 1;
                out.push_str("  ");
                i += 2;
            } else {
                out.push(' ');
                i += 1;
            }
            continue;
        }
        if let Some(hashes) = raw_hashes {
            if c == '"'
                && i + 1 + hashes <= chars.len()
                && chars[i + 1..i + 1 + hashes].iter().all(|&h| h == '#')
            {
                for _ in 0..=hashes {
                    out.push(' ');
                }
                raw_hashes = None;
                i += 1 + hashes;
            } else {
                out.push(' ');
                i += 1;
            }
            continue;
        }
        if in_string {
            if c == '\\' {
                out.push(' ');
                if next == Some('\n') {
                    i += 1;
                } else if next.is_some() {
                    out.push(' ');
                    i += 2;
                } else {
                    i += 1;
                }
            } else if c == '"' {
                in_string = false;
                out.push(' ');
                i += 1;
            } else {
                out.push(' ');
                i += 1;
            }
            continue;
        }
        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                out.push(' ');
                i += 1;
            }
            continue;
        }
        if c == '/' && next == Some('*') {
            block_depth = 1;
            out.push_str("  ");
            i += 2;
            continue;
        }
        if c == 'r' && is_raw_string_prefix(&chars, i) {
            let hashes = chars[i + 1..].iter().take_while(|&&h| h == '#').count();
            if chars.get(i + 1 + hashes).copied() == Some('"') {
                raw_hashes = Some(hashes);
                for _ in 0..=hashes + 1 {
                    out.push(' ');
                }
                i += hashes + 2;
                continue;
            }
        }
        if c == '"' {
            in_string = true;
            out.push(' ');
            i += 1;
            continue;
        }
        if c == '\''
            && let Some(end) = char_literal_end(&chars, i)
        {
            for _ in i..=end {
                out.push(' ');
            }
            i = end + 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Whether `chars[i] == 'r'` can introduce a raw string (`r"..."`, `br"..."`, `cr"..."`, not the
/// tail of an identifier such as `for` or `bar`).
fn is_raw_string_prefix(chars: &[char], i: usize) -> bool {
    if i == 0 || !is_ident_continue(chars[i - 1]) {
        return true;
    }
    matches!(chars[i - 1], 'b' | 'c') && (i < 2 || !is_ident_continue(chars[i - 2]))
}

/// Inclusive end index of a character literal starting at `chars[i] == '\''`, or `None` when the
/// apostrophe is a lifetime or label (`'a`, `'static`, `'_`).
fn char_literal_end(chars: &[char], i: usize) -> Option<usize> {
    let first = *chars.get(i + 1)?;
    if first == '\n' || first == '\'' {
        return None;
    }
    if first == '\\' {
        let escaped = *chars.get(i + 2)?;
        if escaped == '\n' {
            return None;
        }
        let mut j = i + 3;
        while j < chars.len() && chars[j] != '\n' {
            if chars[j] == '\'' {
                return Some(j);
            }
            j += 1;
        }
        None
    } else if chars.get(i + 2).copied() == Some('\'') {
        Some(i + 2)
    } else {
        None
    }
}

#[cfg(test)]
mod tests;
