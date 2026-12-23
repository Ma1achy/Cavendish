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

mod forest;
mod structures;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

pub use forest::{
    ALL_TREE_SIZES, ALL_TREE_SPECIES, ForestSpecies, MAX_FOREST_DENSITY_PER_HA, MAX_FOREST_SPECIES, TreeSize,
    TreeSpecies,
};
use forest::{FoliageTone, ForestEvaluator};
pub use structures::{ALL_STRUCTURES, Structure, TreePart};

use crate::Vec3;
use crate::density::{fade, hash3};
use crate::trig::sin_turns;
use crate::voxel::morton::{self, decode, span};
use crate::voxel::shape::Cover;
use crate::voxel::world::{
    CHUNK_CELLS, CHUNK_DEPTH, CHUNK_SIDE, Chunk, ChunkKey, HeightGroupKey, MAX_CHUNK_WORK, MAX_KEY,
    MAX_MATERIALS, Piece, Solid, WorldGrid, cell_index,
};
use crate::voxel::{Aabb, Budget, Leaf, MAX_SUPERSAMPLE, VoxTree, VoxelError};

/// The most layers a recipe may have (row X7).
pub const MAX_RECIPE_LAYERS: usize = 64;
/// The deepest an expression may nest, its root at depth 1 (row X7).
pub const MAX_EXPRESSION_DEPTH: usize = 24;
/// The most nodes one expression may have (a bound on its evaluation time, row X7).
pub const MAX_EXPRESSION_NODES: usize = 1024;
/// The most octaves for [`Expr::Fbm`], [`Expr::Ridged`], and [`Expr::Warp`].
pub const MAX_FBM_OCTAVES: u8 = 8;
/// The smallest persistence gain for [`Expr::Fbm`] and [`Expr::Ridged`].
pub const MIN_FBM_GAIN: f64 = 0.1;
/// The largest persistence gain for [`Expr::Fbm`] and [`Expr::Ridged`].
pub const MAX_FBM_GAIN: f64 = 0.9;
/// The fewest knots in [`Expr::Spline`].
pub const MIN_SPLINE_POINTS: usize = 2;
/// The most knots in [`Expr::Spline`].
pub const MAX_SPLINE_POINTS: usize = 32;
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
/// The smallest spatial scale of [`Expr::Radial`], [`Expr::Gaussian`] and [`Expr::Ramp`], metres (1 mm).
pub const MIN_SPATIAL_SCALE: f64 = 1.0e-3;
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
    /// Clamps `x` to `[lo, hi]`.
    Clamp {
        /// Lower bound, metres (or dimensionless factor).
        lo: f64,
        /// Upper bound, metres (or dimensionless factor).
        hi: f64,
        /// Input expression.
        x: Box<Expr>,
    },
    /// Hermite smoothstep of `x` across `edge0..edge1`, in `[0, 1]` (`edge0 > edge1` inverts).
    Smoothstep {
        /// Edge where output reaches 0.
        edge0: f64,
        /// Edge where output reaches 1.
        edge1: f64,
        /// Input expression.
        x: Box<Expr>,
    },
    /// Convex blend `(1 − u)·a + u·b` with `u = clamp(t, 0, 1)`.
    Mix {
        /// Value at `t <= 0`.
        a: Box<Expr>,
        /// Value at `t >= 1`.
        b: Box<Expr>,
        /// Blend factor (clamped to `[0, 1]`).
        t: Box<Expr>,
    },
    /// Clamped normalised elliptical distance `min(1, sqrt(((x−cx)/rx)² + ((y−cy)/ry)²))`, in `[0, 1]`.
    Radial {
        /// Centre easting, metres.
        cx: f64,
        /// Centre northing, metres.
        cy: f64,
        /// Semi-axis along easting, metres (`>= 1e-3`).
        rx: f64,
        /// Semi-axis along northing, metres (`>= 1e-3`).
        ry: f64,
    },
    /// Portable 2-D Gaussian bell `exp(−0.5·(((x−cx)/sx)² + ((y−cy)/sy)²))`, in `[0, 1]`.
    Gaussian {
        /// Centre easting, metres.
        cx: f64,
        /// Centre northing, metres.
        cy: f64,
        /// Standard deviation along easting, metres (`>= 1e-3`).
        sx: f64,
        /// Standard deviation along northing, metres (`>= 1e-3`).
        sy: f64,
    },
    /// Clamped linear projection from `(x0, y0)` (`0`) to `(x1, y1)` (`1`), in `[0, 1]`.
    Ramp {
        /// Start easting (`0`), metres.
        x0: f64,
        /// Start northing (`0`), metres.
        y0: f64,
        /// End easting (`1`), metres.
        x1: f64,
        /// End northing (`1`), metres.
        y1: f64,
    },
    /// Multi-octave fractional Brownian motion over 2-D value noise (lacunarity 2x), in
    /// `[−max_sum, max_sum]` where `max_sum = amplitude · Σ_{k=0..octaves} gain^k`.
    Fbm {
        /// Base-2 logarithm of the coarsest lattice spacing, metres: [`MIN_SPACING_LOG2`] to [`MAX_SPACING_LOG2`].
        spacing_log2: i32,
        /// Number of octaves (`1` to [`MAX_FBM_OCTAVES`]).
        octaves: u8,
        /// Amplitude persistence per octave (`0.1` to `0.9`).
        gain: f64,
        /// Base octave amplitude, metres (`0` to [`MAX_EXPRESSION_MAGNITUDE`]).
        amplitude: f64,
        /// Keys the octave lattices, with the recipe's seed. 0 uses the seed itself.
        salt: u32,
    },
    /// Multi-octave ridged noise over 2-D value noise: per-octave `r = 1 − min(1, 2·|v|)`
    /// (`v ∈ [−0.5, 0.5]`), squared and weighted by `gain^k`, in `[0, max_sum]`.
    Ridged {
        /// Base-2 logarithm of the coarsest lattice spacing, metres: [`MIN_SPACING_LOG2`] to [`MAX_SPACING_LOG2`].
        spacing_log2: i32,
        /// Number of octaves (`1` to [`MAX_FBM_OCTAVES`]).
        octaves: u8,
        /// Amplitude persistence per octave (`0.1` to `0.9`).
        gain: f64,
        /// Base octave amplitude, metres (`0` to [`MAX_EXPRESSION_MAGNITUDE`]).
        amplitude: f64,
        /// Keys the octave lattices, with the recipe's seed. 0 uses the seed itself.
        salt: u32,
    },
    /// Domain-warped expression: samples 2 independent deterministic FBM offsets `(dx, dy)` in
    /// `[−displacement_m, +displacement_m]` and evaluates `inner(x + dx, y + dy)`.
    Warp {
        /// Base-2 logarithm of the warp's coarsest lattice spacing, metres.
        spacing_log2: i32,
        /// Number of FBM warp octaves (`1` to [`MAX_FBM_OCTAVES`]).
        octaves: u8,
        /// Maximum warp displacement along each horizontal axis, metres (`>= 0`).
        displacement_m: f64,
        /// Keys the warp's two FBM fields, with the recipe's seed.
        salt: u32,
        /// Expression evaluated at the warped horizontal position.
        inner: Box<Expr>,
    },
    /// Piecewise-linear spline remapping `x` across `2..=32` strictly increasing knots
    /// `(in_x, out_y)`, clamped outside the endpoint knots.
    Spline {
        /// Input expression.
        x: Box<Expr>,
        /// Strictly increasing `(x, y)` knots (`2` to `32`).
        points: Vec<(f64, f64)>,
    },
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
    /// A deterministic multi-species, multi-size procedural forest placed on `surface` within
    /// elevation and slope bounds.
    Forest {
        /// World material for trunks and branches, below [`MAX_MATERIALS`].
        bark_material: u8,
        /// World material for foliage canopy (mid-tone), below [`MAX_MATERIALS`].
        foliage_material: u8,
        /// Optional world material for shaded core/underside foliage, below [`MAX_MATERIALS`].
        foliage_shade_material: Option<u8>,
        /// Optional world material for sunlit outer/upper tip foliage, below [`MAX_MATERIALS`].
        foliage_tip_material: Option<u8>,
        /// South-west corner `[x, y]`, metres.
        lo: [f64; 2],
        /// North-east corner `[x, y]`, metres.
        hi: [f64; 2],
        /// Ground surface height expression `z(x, y)`, metres.
        surface: Expr,
        /// Target tree density, trees per hectare (`1e-3` to [`MAX_FOREST_DENSITY_PER_HA`]).
        density_per_ha: f64,
        /// Minimum ground elevation for tree placement, metres.
        min_elevation: f64,
        /// Maximum ground elevation for tree placement, metres.
        max_elevation: f64,
        /// Maximum terrain slope `|∇z|` (rise over run) for tree placement.
        max_slope: f64,
        /// Relative weights for `[Sapling, Medium, OldGrowth]` when a species has `size: None`.
        size_weights: [f64; 3],
        /// Species mix and relative weights (1 to [`MAX_FOREST_SPECIES`]).
        species: Vec<ForestSpecies>,
        /// Keys placement and tree variation with the recipe's seed; 0 uses the seed itself.
        salt: u32,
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

/// Conservative `[min, max]` interval of [`value_noise_2d`] over `[u_lo, u_hi] × [v_lo, v_hi]`.
fn value_noise_box(u_lo: f64, u_hi: f64, v_lo: f64, v_hi: f64, seed: u64) -> (f64, f64) {
    if u_lo.is_nan() || u_hi.is_nan() || v_lo.is_nan() || v_hi.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let (ix_lo, ix_hi) = (lattice(u_lo), lattice(u_hi));
    let (iy_lo, iy_hi) = (lattice(v_lo), lattice(v_hi));
    let nx = i128::from(ix_hi) - i128::from(ix_lo) + 2;
    let ny = i128::from(iy_hi) - i128::from(iy_lo) + 2;
    let eps = 32.0 * f64::EPSILON;
    if nx == 2 && ny == 2 {
        let (i, j) = (ix_lo, iy_lo);
        let (i1, j1) = (i.wrapping_add(1), j.wrapping_add(1));
        let l00 = lattice_value(i, j, seed);
        let l10 = lattice_value(i1, j, seed);
        let l01 = lattice_value(i, j1, seed);
        let l11 = lattice_value(i1, j1, seed);
        let mut lo = l00.min(l10).min(l01).min(l11);
        let mut hi = l00.max(l10).max(l01).max(l11);
        let u_pad = 4.0 * f64::EPSILON * (u_lo.abs().max(u_hi.abs()) + 1.0);
        let v_pad = 4.0 * f64::EPSILON * (v_lo.abs().max(v_hi.abs()) + 1.0);
        let half_u = 0.5 * (u_hi - u_lo) + u_pad;
        let half_v = 0.5 * (v_hi - v_lo) + v_pad;
        let du_max = (l10 - l00).abs().max((l11 - l01).abs());
        let dv_max = (l01 - l00).abs().max((l11 - l10).abs());
        let dev = 1.875 * (du_max * half_u + dv_max * half_v);
        if dev < 2.0 {
            let val_mid = value_noise_2d(0.5 * (u_lo + u_hi), 0.5 * (v_lo + v_hi), seed);
            lo = lo.max(val_mid - dev);
            hi = hi.min(val_mid + dev);
        }
        let lo_out = (lo - eps).max(-1.0 - eps);
        let hi_out = (hi + eps).min(1.0 + eps).max(lo_out);
        return (lo_out, hi_out);
    }
    if nx > 0 && ny > 0 && nx <= 64 && ny <= 64 && nx * ny <= 64 {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let i_end = ix_hi.saturating_add(1);
        let j_end = iy_hi.saturating_add(1);
        let mut j = iy_lo;
        loop {
            let mut i = ix_lo;
            loop {
                let val = lattice_value(i, j, seed);
                lo = lo.min(val);
                hi = hi.max(val);
                if i == i_end {
                    break;
                }
                i += 1;
            }
            if j == j_end {
                break;
            }
            j += 1;
        }
        let u_pad = 4.0 * f64::EPSILON * (u_lo.abs().max(u_hi.abs()) + 1.0);
        let v_pad = 4.0 * f64::EPSILON * (v_lo.abs().max(v_hi.abs()) + 1.0);
        let half_u = 0.5 * (u_hi - u_lo) + u_pad;
        let half_v = 0.5 * (v_hi - v_lo) + v_pad;
        if half_u + half_v < 0.5 {
            let val_mid = value_noise_2d(0.5 * (u_lo + u_hi), 0.5 * (v_lo + v_hi), seed);
            let dev = VALUE_SLOPE * (half_u + half_v);
            lo = lo.max(val_mid - dev);
            hi = hi.min(val_mid + dev);
        }
        let lo_out = (lo - eps).max(-1.0 - eps);
        let hi_out = (hi + eps).min(1.0 + eps).max(lo_out);
        return (lo_out, hi_out);
    }
    (-1.0 - eps, 1.0 + eps)
}

/// Conservative `[min, max]` interval of [`sin_turns`] over `[t_lo, t_hi]`.
fn sin_turns_box(t_lo: f64, t_hi: f64) -> (f64, f64) {
    if t_lo.is_nan() || t_hi.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let eps = 8.0 * f64::EPSILON;
    let span = t_hi - t_lo;
    if !span.is_finite() || span >= 1.0 {
        return (-1.0, 1.0);
    }
    let a = sin_turns(t_lo);
    let b = sin_turns(t_hi);
    let mut lo = a.min(b);
    let mut hi = a.max(b);
    let pad = 4.0 * f64::EPSILON * (t_lo.abs().max(t_hi.abs()) + 1.0);
    let p_lo = t_lo - pad;
    let p_hi = t_hi + pad;
    if (p_lo - 0.25).ceil() <= (p_hi - 0.25).floor() {
        hi = 1.0;
    }
    if (p_lo - 0.75).ceil() <= (p_hi - 0.75).floor() {
        lo = -1.0;
    }
    ((lo - eps).max(-1.0), (hi + eps).min(1.0))
}

#[allow(clippy::too_many_arguments)]
fn fbm_box(
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
    spacing_log2: i32,
    octaves: u8,
    gain: f64,
    base_seed: u64,
) -> (f64, f64) {
    if gain.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let mut sum_lo = 0.0;
    let mut sum_hi = 0.0;
    let mut w = 1.0;
    let mut inv_spacing = exp2i((-spacing_log2).clamp(-1022, 1023));
    for k in 0..octaves {
        let oct_seed = keyed(base_seed, 0x4642_4D00u32.wrapping_add(u32::from(k)));
        let (v_lo, v_hi) = value_noise_box(
            x_lo * inv_spacing,
            x_hi * inv_spacing,
            y_lo * inv_spacing,
            y_hi * inv_spacing,
            oct_seed,
        );
        if w >= 0.0 {
            sum_lo += w * v_lo;
            sum_hi += w * v_hi;
        } else {
            sum_lo += w * v_hi;
            sum_hi += w * v_lo;
        }
        w *= gain;
        inv_spacing *= 2.0;
    }
    let eps = 16.0 * f64::EPSILON * sum_lo.abs().max(sum_hi.abs()).max(1.0) * f64::from(octaves.max(1));
    (sum_lo - eps, sum_hi + eps)
}

#[allow(clippy::too_many_arguments)]
fn ridged_box(
    x_lo: f64,
    x_hi: f64,
    y_lo: f64,
    y_hi: f64,
    spacing_log2: i32,
    octaves: u8,
    gain: f64,
    base_seed: u64,
) -> (f64, f64) {
    if gain.is_nan() {
        return (f64::NAN, f64::NAN);
    }
    let mut sum_lo = 0.0;
    let mut sum_hi = 0.0;
    let mut w = 1.0;
    let mut inv_spacing = exp2i((-spacing_log2).clamp(-1022, 1023));
    for k in 0..octaves {
        let oct_seed = keyed(base_seed, 0x5249_4400u32.wrapping_add(u32::from(k)));
        let (vn_lo, vn_hi) = value_noise_box(
            x_lo * inv_spacing,
            x_hi * inv_spacing,
            y_lo * inv_spacing,
            y_hi * inv_spacing,
            oct_seed,
        );
        let (abs_lo, abs_hi) = if vn_lo >= 0.0 {
            (vn_lo, vn_hi)
        } else if vn_hi <= 0.0 {
            (-vn_hi, -vn_lo)
        } else {
            (0.0, (-vn_lo).max(vn_hi))
        };
        let r_lo = (1.0 - abs_hi).clamp(0.0, 1.0);
        let r_hi = (1.0 - abs_lo).clamp(0.0, 1.0);
        let (r2_lo, r2_hi) = (r_lo * r_lo, r_hi * r_hi);
        if w >= 0.0 {
            sum_lo += w * r2_lo;
            sum_hi += w * r2_hi;
        } else {
            sum_lo += w * r2_hi;
            sum_hi += w * r2_lo;
        }
        w *= gain;
        inv_spacing *= 2.0;
    }
    let eps = 16.0 * f64::EPSILON * sum_hi.abs().max(1.0) * f64::from(octaves.max(1));
    let lo = if gain >= 0.0 { (sum_lo - eps).max(0.0) } else { sum_lo - eps };
    (lo, sum_hi + eps)
}

fn mul_intervals((al, ah): (f64, f64), (bl, bh): (f64, f64)) -> (f64, f64) {
    let p = [al * bl, al * bh, ah * bl, ah * bh];
    if p.iter().any(|v| v.is_nan()) {
        (f64::NAN, f64::NAN)
    } else {
        (p.iter().copied().fold(f64::INFINITY, f64::min), p.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    }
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

fn smoothstep_scalar(edge0: f64, edge1: f64, v: f64) -> f64 {
    let t = ((v - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn fbm_weight_sum(octaves: u8, gain: f64) -> f64 {
    let mut sum = 0.0;
    let mut w = 1.0;
    for _ in 0..octaves {
        sum += w;
        w *= gain;
    }
    sum
}

fn fbm_slope_sum(octaves: u8, gain: f64) -> f64 {
    let mut sum = 0.0;
    let mut w = 1.0;
    for _ in 0..octaves {
        sum += w;
        w *= 2.0 * gain;
    }
    sum
}

fn eval_fbm(x: f64, y: f64, spacing_log2: i32, octaves: u8, gain: f64, seed: u64) -> f64 {
    let mut sum = 0.0;
    let mut w = 1.0;
    let mut inv_spacing = exp2i(-spacing_log2);
    for k in 0..octaves {
        let oct_seed = keyed(seed, 0x4642_4D00u32.wrapping_add(u32::from(k)));
        sum += w * value_noise_2d(x * inv_spacing, y * inv_spacing, oct_seed);
        w *= gain;
        inv_spacing *= 2.0;
    }
    sum
}

fn eval_ridged(x: f64, y: f64, spacing_log2: i32, octaves: u8, gain: f64, seed: u64) -> f64 {
    let mut sum = 0.0;
    let mut w = 1.0;
    let mut inv_spacing = exp2i(-spacing_log2);
    for k in 0..octaves {
        let oct_seed = keyed(seed, 0x5249_4400u32.wrapping_add(u32::from(k)));
        let v = 0.5 * value_noise_2d(x * inv_spacing, y * inv_spacing, oct_seed);
        let r = 1.0 - (2.0 * v.abs()).min(1.0);
        sum += w * r * r;
        w *= gain;
        inv_spacing *= 2.0;
    }
    sum
}

fn eval_spline(t: f64, points: &[(f64, f64)]) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    if t <= points[0].0 {
        return points[0].1;
    }
    let last = points.len() - 1;
    if t >= points[last].0 {
        return points[last].1;
    }
    for win in points.windows(2) {
        let (x0, y0) = win[0];
        let (x1, y1) = win[1];
        if t <= x1 {
            let u = (t - x0) / (x1 - x0);
            return y0 * (1.0 - u) + y1 * u;
        }
    }
    points[last].1
}

fn spline_range(xl: f64, xh: f64, points: &[(f64, f64)]) -> (f64, f64) {
    if points.is_empty()
        || xl.is_nan()
        || xh.is_nan()
        || points.iter().any(|(kx, ky)| kx.is_nan() || ky.is_nan())
    {
        return (f64::NAN, f64::NAN);
    }
    let a = eval_spline(xl, points);
    let b = eval_spline(xh, points);
    let mut lo = a.min(b);
    let mut hi = a.max(b);
    for &(kx, ky) in points {
        if kx > xl && kx < xh {
            lo = lo.min(ky);
            hi = hi.max(ky);
        }
    }
    (lo, hi)
}

fn spline_slope_factor(xl: f64, xh: f64, points: &[(f64, f64)]) -> f64 {
    if points.len() < 2 || xh <= points[0].0 || xl >= points[points.len() - 1].0 {
        return 0.0;
    }
    let mut max_s = 0.0_f64;
    for win in points.windows(2) {
        let (x0, y0) = win[0];
        let (x1, y1) = win[1];
        if x1 > xl && x0 < xh {
            max_s = max_s.max(((y1 - y0) / (x1 - x0)).abs());
        }
    }
    max_s
}

#[derive(Clone, Hash, PartialEq, Eq)]
enum CompiledKey {
    Const(u64),
    Value(i32, u64, u32),
    Sines(u64, u32),
    Add(u32, u32),
    Mul(u32, u32),
    Min(u32, u32),
    Max(u32, u32),
    Abs(u32),
    Clamp(u64, u64, u32),
    Smoothstep(u64, u64, u32),
    Mix(u32, u32, u32),
    Radial(u64, u64, u64, u64),
    Gaussian(u64, u64, u64, u64),
    Ramp(u64, u64, u64, u64),
    Fbm(i32, u8, u64, u64, u32),
    Ridged(i32, u8, u64, u64, u32),
    Warp(i32, u8, u64, u32, u32),
    Spline(u32, u32),
}

#[derive(Clone, Copy, Debug)]
enum CompiledOp {
    Const(f64),
    Value { inv: f64, amplitude: f64, salt: u32 },
    Sines { wavelength: f64, salt: u32 },
    Add(u32, u32),
    Mul(u32, u32),
    Min(u32, u32),
    Max(u32, u32),
    Abs(u32),
    Clamp { lo: f64, hi: f64, x: u32 },
    Smoothstep { edge0: f64, edge1: f64, x: u32 },
    Mix { a: u32, b: u32, t: u32 },
    Radial { cx: f64, cy: f64, rx: f64, ry: f64 },
    Gaussian { cx: f64, cy: f64, sx: f64, sy: f64 },
    Ramp { x0: f64, y0: f64, dx: f64, dy: f64, len2: f64 },
    Fbm { spacing_log2: i32, octaves: u8, gain: f64, amplitude: f64, salt: u32 },
    Ridged { spacing_log2: i32, octaves: u8, gain: f64, amplitude: f64, salt: u32 },
    Warp { spacing_log2: i32, octaves: u8, displacement_m: f64, scale: f64, salt: u32, inner_idx: u32 },
    Spline { x: u32, spline_idx: u32 },
}

#[derive(Clone, Debug)]
pub(crate) struct CompiledExpr {
    ops: Vec<CompiledOp>,
    inners: Vec<CompiledExpr>,
    splines: Vec<Vec<(f64, f64)>>,
}

struct CompileCtx {
    ops: Vec<CompiledOp>,
    inners: Vec<CompiledExpr>,
    inner_map: HashMap<Vec<u8>, u32>,
    splines: Vec<Vec<(f64, f64)>>,
    spline_map: HashMap<Vec<(u64, u64)>, u32>,
    dedup: HashMap<CompiledKey, u32>,
}

impl CompileCtx {
    fn emit(&mut self, expr: &Expr) -> u32 {
        let (key, op) = match expr {
            Expr::Const(v) => (CompiledKey::Const(v.to_bits()), CompiledOp::Const(*v)),
            Expr::Value { spacing_log2, amplitude, salt } => (
                CompiledKey::Value(*spacing_log2, amplitude.to_bits(), *salt),
                CompiledOp::Value {
                    inv: exp2i((-spacing_log2).clamp(-1022, 1023)),
                    amplitude: *amplitude,
                    salt: *salt,
                },
            ),
            Expr::Sines { wavelength, salt } => (
                CompiledKey::Sines(wavelength.to_bits(), *salt),
                CompiledOp::Sines { wavelength: *wavelength, salt: *salt },
            ),
            Expr::Add(a, b) => {
                let ia = self.emit(a);
                let ib = self.emit(b);
                (CompiledKey::Add(ia, ib), CompiledOp::Add(ia, ib))
            }
            Expr::Mul(a, b) => {
                let ia = self.emit(a);
                let ib = self.emit(b);
                (CompiledKey::Mul(ia, ib), CompiledOp::Mul(ia, ib))
            }
            Expr::Min(a, b) => {
                let ia = self.emit(a);
                let ib = self.emit(b);
                (CompiledKey::Min(ia, ib), CompiledOp::Min(ia, ib))
            }
            Expr::Max(a, b) => {
                let ia = self.emit(a);
                let ib = self.emit(b);
                (CompiledKey::Max(ia, ib), CompiledOp::Max(ia, ib))
            }
            Expr::Abs(a) => {
                let ia = self.emit(a);
                (CompiledKey::Abs(ia), CompiledOp::Abs(ia))
            }
            Expr::Clamp { lo, hi, x } => {
                let ix = self.emit(x);
                (
                    CompiledKey::Clamp(lo.to_bits(), hi.to_bits(), ix),
                    CompiledOp::Clamp { lo: *lo, hi: *hi, x: ix },
                )
            }
            Expr::Smoothstep { edge0, edge1, x } => {
                let ix = self.emit(x);
                (
                    CompiledKey::Smoothstep(edge0.to_bits(), edge1.to_bits(), ix),
                    CompiledOp::Smoothstep { edge0: *edge0, edge1: *edge1, x: ix },
                )
            }
            Expr::Mix { a, b, t } => {
                let ia = self.emit(a);
                let ib = self.emit(b);
                let it = self.emit(t);
                (CompiledKey::Mix(ia, ib, it), CompiledOp::Mix { a: ia, b: ib, t: it })
            }
            Expr::Radial { cx, cy, rx, ry } => (
                CompiledKey::Radial(cx.to_bits(), cy.to_bits(), rx.to_bits(), ry.to_bits()),
                CompiledOp::Radial { cx: *cx, cy: *cy, rx: *rx, ry: *ry },
            ),
            Expr::Gaussian { cx, cy, sx, sy } => (
                CompiledKey::Gaussian(cx.to_bits(), cy.to_bits(), sx.to_bits(), sy.to_bits()),
                CompiledOp::Gaussian { cx: *cx, cy: *cy, sx: *sx, sy: *sy },
            ),
            Expr::Ramp { x0, y0, x1, y1 } => {
                let (dx, dy) = (*x1 - *x0, *y1 - *y0);
                let len2 = dx * dx + dy * dy;
                (
                    CompiledKey::Ramp(x0.to_bits(), y0.to_bits(), x1.to_bits(), y1.to_bits()),
                    CompiledOp::Ramp { x0: *x0, y0: *y0, dx, dy, len2 },
                )
            }
            Expr::Fbm { spacing_log2, octaves, gain, amplitude, salt } => (
                CompiledKey::Fbm(*spacing_log2, *octaves, gain.to_bits(), amplitude.to_bits(), *salt),
                CompiledOp::Fbm {
                    spacing_log2: *spacing_log2,
                    octaves: *octaves,
                    gain: *gain,
                    amplitude: *amplitude,
                    salt: *salt,
                },
            ),
            Expr::Ridged { spacing_log2, octaves, gain, amplitude, salt } => (
                CompiledKey::Ridged(*spacing_log2, *octaves, gain.to_bits(), amplitude.to_bits(), *salt),
                CompiledOp::Ridged {
                    spacing_log2: *spacing_log2,
                    octaves: *octaves,
                    gain: *gain,
                    amplitude: *amplitude,
                    salt: *salt,
                },
            ),
            Expr::Warp { spacing_log2, octaves, displacement_m, salt, inner } => {
                let mut raw = Vec::new();
                inner.write(&mut raw);
                let inner_idx = if let Some(&idx) = self.inner_map.get(&raw) {
                    idx
                } else {
                    let compiled = CompiledExpr::compile(inner);
                    let idx = self.inners.len() as u32;
                    self.inners.push(compiled);
                    self.inner_map.insert(raw, idx);
                    idx
                };
                (
                    CompiledKey::Warp(*spacing_log2, *octaves, displacement_m.to_bits(), *salt, inner_idx),
                    CompiledOp::Warp {
                        spacing_log2: *spacing_log2,
                        octaves: *octaves,
                        displacement_m: *displacement_m,
                        scale: *displacement_m / fbm_weight_sum(*octaves, 0.5),
                        salt: *salt,
                        inner_idx,
                    },
                )
            }
            Expr::Spline { x, points } => {
                let ix = self.emit(x);
                let pts_key: Vec<(u64, u64)> =
                    points.iter().map(|&(kx, ky)| (kx.to_bits(), ky.to_bits())).collect();
                let spline_idx = if let Some(&idx) = self.spline_map.get(&pts_key) {
                    idx
                } else {
                    let idx = self.splines.len() as u32;
                    self.splines.push(points.clone());
                    self.spline_map.insert(pts_key, idx);
                    idx
                };
                (CompiledKey::Spline(ix, spline_idx), CompiledOp::Spline { x: ix, spline_idx })
            }
        };
        if let Some(&idx) = self.dedup.get(&key) {
            return idx;
        }
        let idx = self.ops.len() as u32;
        self.ops.push(op);
        self.dedup.insert(key, idx);
        idx
    }
}

impl CompiledExpr {
    pub(crate) fn compile(expr: &Expr) -> Self {
        let mut ctx = CompileCtx {
            ops: Vec::new(),
            inners: Vec::new(),
            inner_map: HashMap::new(),
            splines: Vec::new(),
            spline_map: HashMap::new(),
            dedup: HashMap::new(),
        };
        ctx.emit(expr);
        Self { ops: ctx.ops, inners: ctx.inners, splines: ctx.splines }
    }

    pub(crate) fn compile_many(exprs: &[&Expr]) -> (Self, Vec<u32>) {
        let mut ctx = CompileCtx {
            ops: Vec::new(),
            inners: Vec::new(),
            inner_map: HashMap::new(),
            splines: Vec::new(),
            spline_map: HashMap::new(),
            dedup: HashMap::new(),
        };
        let roots = exprs.iter().map(|e| ctx.emit(e)).collect();
        (Self { ops: ctx.ops, inners: ctx.inners, splines: ctx.splines }, roots)
    }

    pub(crate) fn eval(&self, x: f64, y: f64, seed: u64) -> f64 {
        let n = self.ops.len();
        if n <= 64 {
            let mut regs = [0.0_f64; 64];
            self.eval_into(x, y, seed, &mut regs[..n])
        } else if n <= 192 {
            let mut regs = [0.0_f64; 192];
            self.eval_into(x, y, seed, &mut regs[..n])
        } else if n <= 512 {
            let mut regs = [0.0_f64; 512];
            self.eval_into(x, y, seed, &mut regs[..n])
        } else {
            let mut regs = vec![0.0_f64; n];
            self.eval_into(x, y, seed, &mut regs)
        }
    }

    fn eval_into(&self, x: f64, y: f64, seed: u64, regs: &mut [f64]) -> f64 {
        for (pc, op) in self.ops.iter().copied().enumerate() {
            regs[pc] = match op {
                CompiledOp::Const(v) => v,
                CompiledOp::Value { inv, amplitude, salt } => {
                    amplitude * value_noise_2d(x * inv, y * inv, keyed(seed, salt))
                }
                CompiledOp::Sines { wavelength, salt } => sines(x, y, wavelength, keyed(seed, salt)),
                CompiledOp::Add(a, b) => regs[a as usize] + regs[b as usize],
                CompiledOp::Mul(a, b) => regs[a as usize] * regs[b as usize],
                CompiledOp::Min(a, b) => regs[a as usize].min(regs[b as usize]),
                CompiledOp::Max(a, b) => regs[a as usize].max(regs[b as usize]),
                CompiledOp::Abs(a) => regs[a as usize].abs(),
                CompiledOp::Clamp { lo, hi, x: ix } => regs[ix as usize].clamp(lo, hi),
                CompiledOp::Smoothstep { edge0, edge1, x: ix } => {
                    smoothstep_scalar(edge0, edge1, regs[ix as usize])
                }
                CompiledOp::Mix { a, b, t } => {
                    let u = regs[t as usize].clamp(0.0, 1.0);
                    regs[a as usize] * (1.0 - u) + regs[b as usize] * u
                }
                CompiledOp::Radial { cx, cy, rx, ry } => {
                    let u = (x - cx) / rx;
                    let v = (y - cy) / ry;
                    (u * u + v * v).sqrt().min(1.0)
                }
                CompiledOp::Gaussian { cx, cy, sx, sy } => {
                    let u = (x - cx) / sx;
                    let v = (y - cy) / sy;
                    let q = 0.5 * (u * u + v * v);
                    if q >= 700.0 { 0.0 } else { crate::portable::portable_exp(-q) }
                }
                CompiledOp::Ramp { x0, y0, dx, dy, len2 } => {
                    (((x - x0) * dx + (y - y0) * dy) / len2).clamp(0.0, 1.0)
                }
                CompiledOp::Fbm { spacing_log2, octaves, gain, amplitude, salt } => {
                    amplitude * eval_fbm(x, y, spacing_log2, octaves, gain, keyed(seed, salt))
                }
                CompiledOp::Ridged { spacing_log2, octaves, gain, amplitude, salt } => {
                    amplitude * eval_ridged(x, y, spacing_log2, octaves, gain, keyed(seed, salt))
                }
                CompiledOp::Warp { spacing_log2, octaves, scale, salt, inner_idx, .. } => {
                    let base_seed = keyed(seed, salt);
                    let sx = keyed(base_seed, 0x5741_5200);
                    let sy = keyed(base_seed, 0x5741_5280);
                    let dx = scale * eval_fbm(x, y, spacing_log2, octaves, 0.5, sx);
                    let dy = scale * eval_fbm(x, y, spacing_log2, octaves, 0.5, sy);
                    self.inners[inner_idx as usize].eval(x + dx, y + dy, seed)
                }
                CompiledOp::Spline { x: ix, spline_idx } => {
                    eval_spline(regs[ix as usize], &self.splines[spline_idx as usize])
                }
            };
        }
        *regs.last().unwrap_or(&0.0)
    }

    pub(crate) fn eval_box(&self, x_lo: f64, x_hi: f64, y_lo: f64, y_hi: f64, seed: u64) -> (f64, f64) {
        if x_lo.is_nan() || x_hi.is_nan() || y_lo.is_nan() || y_hi.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let (x_lo, x_hi) = (x_lo.min(x_hi), x_lo.max(x_hi));
        let (y_lo, y_hi) = (y_lo.min(y_hi), y_lo.max(y_hi));
        let n = self.ops.len();
        if n <= 512 {
            let mut regs = [(0.0_f64, 0.0_f64); 512];
            self.eval_box_into(x_lo, x_hi, y_lo, y_hi, seed, &mut regs[..n])
        } else {
            let mut regs = vec![(0.0_f64, 0.0_f64); n];
            self.eval_box_into(x_lo, x_hi, y_lo, y_hi, seed, &mut regs)
        }
    }

    fn eval_box_into(
        &self,
        x_lo: f64,
        x_hi: f64,
        y_lo: f64,
        y_hi: f64,
        seed: u64,
        regs: &mut [(f64, f64)],
    ) -> (f64, f64) {
        for (pc, op) in self.ops.iter().copied().enumerate() {
            regs[pc] = match op {
                CompiledOp::Const(v) => (v, v),
                CompiledOp::Value { inv, amplitude, salt } => {
                    if amplitude.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let (n_lo, n_hi) = value_noise_box(
                            x_lo * inv,
                            x_hi * inv,
                            y_lo * inv,
                            y_hi * inv,
                            keyed(seed, salt),
                        );
                        let (lo, hi) = if amplitude >= 0.0 {
                            (amplitude * n_lo, amplitude * n_hi)
                        } else {
                            (amplitude * n_hi, amplitude * n_lo)
                        };
                        let eps = 8.0 * f64::EPSILON * amplitude.abs();
                        (lo - eps, hi + eps)
                    }
                }
                CompiledOp::Sines { wavelength, salt } => {
                    if wavelength.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let s = keyed(seed, salt);
                        let mut sum_lo = 0.0;
                        let mut sum_hi = 0.0;
                        for (o, &weight) in OCTAVES.iter().enumerate() {
                            let scale = f64::from(1u32 << o);
                            let (px, py) = (unit_from(s, 2 * o as u64), unit_from(s, 2 * o as u64 + 1));
                            let tx_lo = x_lo * scale / wavelength + px;
                            let tx_hi = x_hi * scale / wavelength + px;
                            let ty_lo = y_lo * scale / wavelength + py;
                            let ty_hi = y_hi * scale / wavelength + py;
                            let sx = sin_turns_box(tx_lo.min(tx_hi), tx_lo.max(tx_hi));
                            let sy = sin_turns_box(ty_lo.min(ty_hi), ty_lo.max(ty_hi));
                            let (p_lo, p_hi) = mul_intervals(sx, sy);
                            sum_lo += weight * p_lo;
                            sum_hi += weight * p_hi;
                        }
                        let eps = 16.0 * f64::EPSILON;
                        ((sum_lo - eps).max(-1.0), (sum_hi + eps).min(1.0))
                    }
                }
                CompiledOp::Add(a, b) => {
                    let (al, ah) = regs[a as usize];
                    let (bl, bh) = regs[b as usize];
                    (al + bl, ah + bh)
                }
                CompiledOp::Mul(a, b) => mul_intervals(regs[a as usize], regs[b as usize]),
                CompiledOp::Min(a, b) => {
                    let (al, ah) = regs[a as usize];
                    let (bl, bh) = regs[b as usize];
                    if al.is_nan() || ah.is_nan() || bl.is_nan() || bh.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        (al.min(bl), ah.min(bh))
                    }
                }
                CompiledOp::Max(a, b) => {
                    let (al, ah) = regs[a as usize];
                    let (bl, bh) = regs[b as usize];
                    if al.is_nan() || ah.is_nan() || bl.is_nan() || bh.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        (al.max(bl), ah.max(bh))
                    }
                }
                CompiledOp::Abs(a) => {
                    let (l, h) = regs[a as usize];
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
                CompiledOp::Clamp { lo, hi, x: ix } => {
                    let (xl, xh) = regs[ix as usize];
                    if lo.is_nan() || hi.is_nan() || xl.is_nan() || xh.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        (xl.clamp(lo, hi), xh.clamp(lo, hi))
                    }
                }
                CompiledOp::Smoothstep { edge0, edge1, x: ix } => {
                    let (xl, xh) = regs[ix as usize];
                    if edge0.is_nan() || edge1.is_nan() || xl.is_nan() || xh.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let a = smoothstep_scalar(edge0, edge1, xl);
                        let b = smoothstep_scalar(edge0, edge1, xh);
                        let eps = 8.0 * f64::EPSILON;
                        ((a.min(b) - eps).max(0.0), (a.max(b) + eps).min(1.0))
                    }
                }
                CompiledOp::Mix { a, b, t } => {
                    let (al, ah) = regs[a as usize];
                    let (bl, bh) = regs[b as usize];
                    let (tl, th) = regs[t as usize];
                    if al.is_nan() || ah.is_nan() || bl.is_nan() || bh.is_nan() || tl.is_nan() || th.is_nan()
                    {
                        (f64::NAN, f64::NAN)
                    } else {
                        let (ul, uh) = (tl.clamp(0.0, 1.0), th.clamp(0.0, 1.0));
                        let lo = (al * (1.0 - ul) + bl * ul).min(al * (1.0 - uh) + bl * uh);
                        let hi = (ah * (1.0 - ul) + bh * ul).max(ah * (1.0 - uh) + bh * uh);
                        let mag = al.abs().max(ah.abs()).max(bl.abs()).max(bh.abs());
                        let eps = 8.0 * f64::EPSILON * mag.max(1.0);
                        (lo - eps, hi + eps)
                    }
                }
                CompiledOp::Radial { cx, cy, rx, ry } => {
                    if cx.is_nan() || cy.is_nan() || rx.is_nan() || ry.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let dx_min = if x_lo <= cx && cx <= x_hi {
                            0.0
                        } else {
                            (x_lo - cx).abs().min((x_hi - cx).abs())
                        };
                        let dx_max = (x_lo - cx).abs().max((x_hi - cx).abs());
                        let dy_min = if y_lo <= cy && cy <= y_hi {
                            0.0
                        } else {
                            (y_lo - cy).abs().min((y_hi - cy).abs())
                        };
                        let dy_max = (y_lo - cy).abs().max((y_hi - cy).abs());
                        let (u_min, u_max) = (dx_min / rx.abs(), dx_max / rx.abs());
                        let (v_min, v_max) = (dy_min / ry.abs(), dy_max / ry.abs());
                        let eps = 8.0 * f64::EPSILON;
                        let lo = ((u_min * u_min + v_min * v_min).sqrt().min(1.0) - eps).max(0.0);
                        let hi = ((u_max * u_max + v_max * v_max).sqrt().min(1.0) + eps).min(1.0);
                        (lo, hi)
                    }
                }
                CompiledOp::Gaussian { cx, cy, sx, sy } => {
                    if cx.is_nan() || cy.is_nan() || sx.is_nan() || sy.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let dx_min = if x_lo <= cx && cx <= x_hi {
                            0.0
                        } else {
                            (x_lo - cx).abs().min((x_hi - cx).abs())
                        };
                        let dx_max = (x_lo - cx).abs().max((x_hi - cx).abs());
                        let dy_min = if y_lo <= cy && cy <= y_hi {
                            0.0
                        } else {
                            (y_lo - cy).abs().min((y_hi - cy).abs())
                        };
                        let dy_max = (y_lo - cy).abs().max((y_hi - cy).abs());
                        let (u_min, u_max) = (dx_min / sx.abs(), dx_max / sx.abs());
                        let (v_min, v_max) = (dy_min / sy.abs(), dy_max / sy.abs());
                        let q_min = 0.5 * (u_min * u_min + v_min * v_min);
                        let q_max = 0.5 * (u_max * u_max + v_max * v_max);
                        let eps = 8.0 * f64::EPSILON;
                        let lo = if q_max >= 700.0 {
                            0.0
                        } else {
                            (crate::portable::portable_exp(-q_max) - eps).max(0.0)
                        };
                        let hi = if q_min >= 700.0 {
                            0.0
                        } else {
                            (crate::portable::portable_exp(-q_min) + eps).min(1.0)
                        };
                        (lo, hi)
                    }
                }
                CompiledOp::Ramp { x0, y0, dx, dy, len2 } => {
                    if x0.is_nan() || y0.is_nan() || dx.is_nan() || dy.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let (tx0, tx1) = ((x_lo - x0) * dx, (x_hi - x0) * dx);
                        let (ty0, ty1) = ((y_lo - y0) * dy, (y_hi - y0) * dy);
                        let (tx_lo, tx_hi) = (tx0.min(tx1), tx0.max(tx1));
                        let (ty_lo, ty_hi) = (ty0.min(ty1), ty0.max(ty1));
                        let eps = 8.0 * f64::EPSILON;
                        let lo = (((tx_lo + ty_lo) / len2).clamp(0.0, 1.0) - eps).max(0.0);
                        let hi = (((tx_hi + ty_hi) / len2).clamp(0.0, 1.0) + eps).min(1.0);
                        (lo, hi)
                    }
                }
                CompiledOp::Fbm { spacing_log2, octaves, gain, amplitude, salt } => {
                    if amplitude.is_nan() || gain.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let (s_lo, s_hi) =
                            fbm_box(x_lo, x_hi, y_lo, y_hi, spacing_log2, octaves, gain, keyed(seed, salt));
                        let (lo, hi) = if amplitude >= 0.0 {
                            (amplitude * s_lo, amplitude * s_hi)
                        } else {
                            (amplitude * s_hi, amplitude * s_lo)
                        };
                        let eps = 16.0 * f64::EPSILON * lo.abs().max(hi.abs()).max(1.0);
                        (lo - eps, hi + eps)
                    }
                }
                CompiledOp::Ridged { spacing_log2, octaves, gain, amplitude, salt } => {
                    if amplitude.is_nan() || gain.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let (s_lo, s_hi) = ridged_box(
                            x_lo,
                            x_hi,
                            y_lo,
                            y_hi,
                            spacing_log2,
                            octaves,
                            gain,
                            keyed(seed, salt),
                        );
                        let (lo, hi) = if amplitude >= 0.0 {
                            (amplitude * s_lo, amplitude * s_hi)
                        } else {
                            (amplitude * s_hi, amplitude * s_lo)
                        };
                        let eps = 16.0 * f64::EPSILON * lo.abs().max(hi.abs()).max(1.0);
                        (lo - eps, hi + eps)
                    }
                }
                CompiledOp::Warp { spacing_log2, octaves, displacement_m, scale, salt, inner_idx } => {
                    if displacement_m.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let base_seed = keyed(seed, salt);
                        let sx = keyed(base_seed, 0x5741_5200);
                        let sy = keyed(base_seed, 0x5741_5280);
                        let (fx_lo, fx_hi) = fbm_box(x_lo, x_hi, y_lo, y_hi, spacing_log2, octaves, 0.5, sx);
                        let (fy_lo, fy_hi) = fbm_box(x_lo, x_hi, y_lo, y_hi, spacing_log2, octaves, 0.5, sy);
                        let disp = displacement_m.abs();
                        let disp_pad = disp * (1.0 + 32.0 * f64::EPSILON);
                        let (dx_lo, dx_hi) = if scale >= 0.0 {
                            ((scale * fx_lo).max(-disp_pad), (scale * fx_hi).min(disp_pad))
                        } else {
                            ((scale * fx_hi).max(-disp_pad), (scale * fx_lo).min(disp_pad))
                        };
                        let (dy_lo, dy_hi) = if scale >= 0.0 {
                            ((scale * fy_lo).max(-disp_pad), (scale * fy_hi).min(disp_pad))
                        } else {
                            ((scale * fy_hi).max(-disp_pad), (scale * fy_lo).min(disp_pad))
                        };
                        let x_pad = 4.0 * f64::EPSILON * (x_lo.abs().max(x_hi.abs()) + disp);
                        let y_pad = 4.0 * f64::EPSILON * (y_lo.abs().max(y_hi.abs()) + disp);
                        self.inners[inner_idx as usize].eval_box(
                            x_lo + dx_lo - x_pad,
                            x_hi + dx_hi + x_pad,
                            y_lo + dy_lo - y_pad,
                            y_hi + dy_hi + y_pad,
                            seed,
                        )
                    }
                }
                CompiledOp::Spline { x: ix, spline_idx } => {
                    let (xl, xh) = regs[ix as usize];
                    let (lo, hi) = spline_range(xl, xh, &self.splines[spline_idx as usize]);
                    if lo.is_nan() || hi.is_nan() {
                        (f64::NAN, f64::NAN)
                    } else {
                        let eps = 16.0 * f64::EPSILON * lo.abs().max(hi.abs()).max(1.0);
                        (lo - eps, hi + eps)
                    }
                }
            };
        }
        *regs.last().unwrap_or(&(0.0, 0.0))
    }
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
            Self::Clamp { lo, hi, x: inner } => inner.eval(x, y, seed).clamp(*lo, *hi),
            Self::Smoothstep { edge0, edge1, x: inner } => {
                smoothstep_scalar(*edge0, *edge1, inner.eval(x, y, seed))
            }
            Self::Mix { a, b, t } => {
                let u = t.eval(x, y, seed).clamp(0.0, 1.0);
                a.eval(x, y, seed) * (1.0 - u) + b.eval(x, y, seed) * u
            }
            Self::Radial { cx, cy, rx, ry } => {
                let u = (x - cx) / rx;
                let v = (y - cy) / ry;
                (u * u + v * v).sqrt().min(1.0)
            }
            Self::Gaussian { cx, cy, sx, sy } => {
                let u = (x - cx) / sx;
                let v = (y - cy) / sy;
                let q = 0.5 * (u * u + v * v);
                if q >= 700.0 { 0.0 } else { crate::portable::portable_exp(-q) }
            }
            Self::Ramp { x0, y0, x1, y1 } => {
                let (dx, dy) = (x1 - x0, y1 - y0);
                let len2 = dx * dx + dy * dy;
                (((x - x0) * dx + (y - y0) * dy) / len2).clamp(0.0, 1.0)
            }
            Self::Fbm { spacing_log2, octaves, gain, amplitude, salt } => {
                amplitude * eval_fbm(x, y, *spacing_log2, *octaves, *gain, keyed(seed, *salt))
            }
            Self::Ridged { spacing_log2, octaves, gain, amplitude, salt } => {
                amplitude * eval_ridged(x, y, *spacing_log2, *octaves, *gain, keyed(seed, *salt))
            }
            Self::Warp { spacing_log2, octaves, displacement_m, salt, inner } => {
                let base_seed = keyed(seed, *salt);
                let sx = keyed(base_seed, 0x5741_5200);
                let sy = keyed(base_seed, 0x5741_5280);
                let scale = displacement_m / fbm_weight_sum(*octaves, 0.5);
                let dx = scale * eval_fbm(x, y, *spacing_log2, *octaves, 0.5, sx);
                let dy = scale * eval_fbm(x, y, *spacing_log2, *octaves, 0.5, sy);
                inner.eval(x + dx, y + dy, seed)
            }
            Self::Spline { x: inner, points } => eval_spline(inner.eval(x, y, seed), points),
        }
    }

    /// Guaranteed conservative `[min, max]` interval over `[x_lo, x_hi] × [y_lo, y_hi]` for `seed`.
    #[must_use]
    pub fn eval_box(&self, x_lo: f64, x_hi: f64, y_lo: f64, y_hi: f64, seed: u64) -> (f64, f64) {
        if x_lo.is_nan() || x_hi.is_nan() || y_lo.is_nan() || y_hi.is_nan() {
            return (f64::NAN, f64::NAN);
        }
        let (x_lo, x_hi) = (x_lo.min(x_hi), x_lo.max(x_hi));
        let (y_lo, y_hi) = (y_lo.min(y_hi), y_lo.max(y_hi));
        match self {
            Self::Const(v) => (*v, *v),
            Self::Value { spacing_log2, amplitude, salt } => {
                if amplitude.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                let inv = exp2i((-spacing_log2).clamp(-1022, 1023));
                let (n_lo, n_hi) =
                    value_noise_box(x_lo * inv, x_hi * inv, y_lo * inv, y_hi * inv, keyed(seed, *salt));
                let (lo, hi) = if *amplitude >= 0.0 {
                    (*amplitude * n_lo, *amplitude * n_hi)
                } else {
                    (*amplitude * n_hi, *amplitude * n_lo)
                };
                let eps = 8.0 * f64::EPSILON * amplitude.abs();
                (lo - eps, hi + eps)
            }
            Self::Sines { wavelength, salt } => {
                if wavelength.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                let s = keyed(seed, *salt);
                let mut sum_lo = 0.0;
                let mut sum_hi = 0.0;
                for (o, &weight) in OCTAVES.iter().enumerate() {
                    let scale = f64::from(1u32 << o);
                    let (px, py) = (unit_from(s, 2 * o as u64), unit_from(s, 2 * o as u64 + 1));
                    let tx_lo = x_lo * scale / wavelength + px;
                    let tx_hi = x_hi * scale / wavelength + px;
                    let ty_lo = y_lo * scale / wavelength + py;
                    let ty_hi = y_hi * scale / wavelength + py;
                    let sx = sin_turns_box(tx_lo.min(tx_hi), tx_lo.max(tx_hi));
                    let sy = sin_turns_box(ty_lo.min(ty_hi), ty_lo.max(ty_hi));
                    let (p_lo, p_hi) = mul_intervals(sx, sy);
                    sum_lo += weight * p_lo;
                    sum_hi += weight * p_hi;
                }
                let eps = 16.0 * f64::EPSILON;
                ((sum_lo - eps).max(-1.0), (sum_hi + eps).min(1.0))
            }
            Self::Add(a, b) => {
                let (al, ah) = a.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                let (bl, bh) = b.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                (al + bl, ah + bh)
            }
            Self::Mul(a, b) => {
                let va = a.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                let vb = b.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                mul_intervals(va, vb)
            }
            Self::Min(a, b) => {
                let (al, ah) = a.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                let (bl, bh) = b.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                if al.is_nan() || ah.is_nan() || bl.is_nan() || bh.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (al.min(bl), ah.min(bh))
                }
            }
            Self::Max(a, b) => {
                let (al, ah) = a.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                let (bl, bh) = b.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                if al.is_nan() || ah.is_nan() || bl.is_nan() || bh.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (al.max(bl), ah.max(bh))
                }
            }
            Self::Abs(a) => {
                let (l, h) = a.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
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
            Self::Clamp { lo, hi, x: inner } => {
                let (xl, xh) = inner.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                if lo.is_nan() || hi.is_nan() || xl.is_nan() || xh.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (xl.clamp(*lo, *hi), xh.clamp(*lo, *hi))
                }
            }
            Self::Smoothstep { edge0, edge1, x: inner } => {
                let (xl, xh) = inner.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                if edge0.is_nan() || edge1.is_nan() || xl.is_nan() || xh.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    let a = smoothstep_scalar(*edge0, *edge1, xl);
                    let b = smoothstep_scalar(*edge0, *edge1, xh);
                    let eps = 8.0 * f64::EPSILON;
                    ((a.min(b) - eps).max(0.0), (a.max(b) + eps).min(1.0))
                }
            }
            Self::Mix { a, b, t } => {
                let (al, ah) = a.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                let (bl, bh) = b.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                let (tl, th) = t.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                if al.is_nan() || ah.is_nan() || bl.is_nan() || bh.is_nan() || tl.is_nan() || th.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    let (ul, uh) = (tl.clamp(0.0, 1.0), th.clamp(0.0, 1.0));
                    let lo = (al * (1.0 - ul) + bl * ul).min(al * (1.0 - uh) + bl * uh);
                    let hi = (ah * (1.0 - ul) + bh * ul).max(ah * (1.0 - uh) + bh * uh);
                    let mag = al.abs().max(ah.abs()).max(bl.abs()).max(bh.abs());
                    let eps = 8.0 * f64::EPSILON * mag.max(1.0);
                    (lo - eps, hi + eps)
                }
            }
            Self::Radial { cx, cy, rx, ry } => {
                if cx.is_nan() || cy.is_nan() || rx.is_nan() || ry.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                let dx_min =
                    if x_lo <= *cx && *cx <= x_hi { 0.0 } else { (x_lo - cx).abs().min((x_hi - cx).abs()) };
                let dx_max = (x_lo - cx).abs().max((x_hi - cx).abs());
                let dy_min =
                    if y_lo <= *cy && *cy <= y_hi { 0.0 } else { (y_lo - cy).abs().min((y_hi - cy).abs()) };
                let dy_max = (y_lo - cy).abs().max((y_hi - cy).abs());
                let (u_min, u_max) = (dx_min / rx.abs(), dx_max / rx.abs());
                let (v_min, v_max) = (dy_min / ry.abs(), dy_max / ry.abs());
                let eps = 8.0 * f64::EPSILON;
                let lo = ((u_min * u_min + v_min * v_min).sqrt().min(1.0) - eps).max(0.0);
                let hi = ((u_max * u_max + v_max * v_max).sqrt().min(1.0) + eps).min(1.0);
                (lo, hi)
            }
            Self::Gaussian { cx, cy, sx, sy } => {
                if cx.is_nan() || cy.is_nan() || sx.is_nan() || sy.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                let dx_min =
                    if x_lo <= *cx && *cx <= x_hi { 0.0 } else { (x_lo - cx).abs().min((x_hi - cx).abs()) };
                let dx_max = (x_lo - cx).abs().max((x_hi - cx).abs());
                let dy_min =
                    if y_lo <= *cy && *cy <= y_hi { 0.0 } else { (y_lo - cy).abs().min((y_hi - cy).abs()) };
                let dy_max = (y_lo - cy).abs().max((y_hi - cy).abs());
                let (u_min, u_max) = (dx_min / sx.abs(), dx_max / sx.abs());
                let (v_min, v_max) = (dy_min / sy.abs(), dy_max / sy.abs());
                let q_min = 0.5 * (u_min * u_min + v_min * v_min);
                let q_max = 0.5 * (u_max * u_max + v_max * v_max);
                let eps = 8.0 * f64::EPSILON;
                let lo =
                    if q_max >= 700.0 { 0.0 } else { (crate::portable::portable_exp(-q_max) - eps).max(0.0) };
                let hi =
                    if q_min >= 700.0 { 0.0 } else { (crate::portable::portable_exp(-q_min) + eps).min(1.0) };
                (lo, hi)
            }
            Self::Ramp { x0, y0, x1, y1 } => {
                if x0.is_nan() || y0.is_nan() || x1.is_nan() || y1.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                let (dx, dy) = (x1 - x0, y1 - y0);
                let len2 = dx * dx + dy * dy;
                let (tx0, tx1) = ((x_lo - x0) * dx, (x_hi - x0) * dx);
                let (ty0, ty1) = ((y_lo - y0) * dy, (y_hi - y0) * dy);
                let (tx_lo, tx_hi) = (tx0.min(tx1), tx0.max(tx1));
                let (ty_lo, ty_hi) = (ty0.min(ty1), ty0.max(ty1));
                let eps = 8.0 * f64::EPSILON;
                let lo = (((tx_lo + ty_lo) / len2).clamp(0.0, 1.0) - eps).max(0.0);
                let hi = (((tx_hi + ty_hi) / len2).clamp(0.0, 1.0) + eps).min(1.0);
                (lo, hi)
            }
            Self::Fbm { spacing_log2, octaves, gain, amplitude, salt } => {
                if amplitude.is_nan() || gain.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                let (s_lo, s_hi) =
                    fbm_box(x_lo, x_hi, y_lo, y_hi, *spacing_log2, *octaves, *gain, keyed(seed, *salt));
                let (lo, hi) = if *amplitude >= 0.0 {
                    (*amplitude * s_lo, *amplitude * s_hi)
                } else {
                    (*amplitude * s_hi, *amplitude * s_lo)
                };
                let eps = 16.0 * f64::EPSILON * lo.abs().max(hi.abs()).max(1.0);
                (lo - eps, hi + eps)
            }
            Self::Ridged { spacing_log2, octaves, gain, amplitude, salt } => {
                if amplitude.is_nan() || gain.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                let (s_lo, s_hi) =
                    ridged_box(x_lo, x_hi, y_lo, y_hi, *spacing_log2, *octaves, *gain, keyed(seed, *salt));
                let (lo, hi) = if *amplitude >= 0.0 {
                    (*amplitude * s_lo, *amplitude * s_hi)
                } else {
                    (*amplitude * s_hi, *amplitude * s_lo)
                };
                let eps = 16.0 * f64::EPSILON * lo.abs().max(hi.abs()).max(1.0);
                (lo - eps, hi + eps)
            }
            Self::Warp { spacing_log2, octaves, displacement_m, salt, inner } => {
                if displacement_m.is_nan() {
                    return (f64::NAN, f64::NAN);
                }
                let base_seed = keyed(seed, *salt);
                let sx = keyed(base_seed, 0x5741_5200);
                let sy = keyed(base_seed, 0x5741_5280);
                let scale = displacement_m / fbm_weight_sum(*octaves, 0.5);
                let (fx_lo, fx_hi) = fbm_box(x_lo, x_hi, y_lo, y_hi, *spacing_log2, *octaves, 0.5, sx);
                let (fy_lo, fy_hi) = fbm_box(x_lo, x_hi, y_lo, y_hi, *spacing_log2, *octaves, 0.5, sy);
                let disp = displacement_m.abs();
                let disp_pad = disp * (1.0 + 32.0 * f64::EPSILON);
                let (dx_lo, dx_hi) = if scale >= 0.0 {
                    ((scale * fx_lo).max(-disp_pad), (scale * fx_hi).min(disp_pad))
                } else {
                    ((scale * fx_hi).max(-disp_pad), (scale * fx_lo).min(disp_pad))
                };
                let (dy_lo, dy_hi) = if scale >= 0.0 {
                    ((scale * fy_lo).max(-disp_pad), (scale * fy_hi).min(disp_pad))
                } else {
                    ((scale * fy_hi).max(-disp_pad), (scale * fy_lo).min(disp_pad))
                };
                let x_pad = 4.0 * f64::EPSILON * (x_lo.abs().max(x_hi.abs()) + disp);
                let y_pad = 4.0 * f64::EPSILON * (y_lo.abs().max(y_hi.abs()) + disp);
                inner.eval_box(
                    x_lo + dx_lo - x_pad,
                    x_hi + dx_hi + x_pad,
                    y_lo + dy_lo - y_pad,
                    y_hi + dy_hi + y_pad,
                    seed,
                )
            }
            Self::Spline { x: inner, points } => {
                let (xl, xh) = inner.eval_box(x_lo, x_hi, y_lo, y_hi, seed);
                let (lo, hi) = spline_range(xl, xh, points);
                if lo.is_nan() || hi.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    let eps = 16.0 * f64::EPSILON * lo.abs().max(hi.abs()).max(1.0);
                    (lo - eps, hi + eps)
                }
            }
        }
    }

    /// Compiles this expression into a hash-consed flat register program for fast evaluation.
    pub(crate) fn compile(&self) -> CompiledExpr {
        CompiledExpr::compile(self)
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
            Self::Clamp { lo, hi, x } => {
                let (xl, xh) = x.range();
                if lo.is_nan() || hi.is_nan() || xl.is_nan() || xh.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (xl.clamp(*lo, *hi), xh.clamp(*lo, *hi))
                }
            }
            Self::Smoothstep { edge0, edge1, x } => {
                let (xl, xh) = x.range();
                if edge0.is_nan() || edge1.is_nan() || xl.is_nan() || xh.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    let a = smoothstep_scalar(*edge0, *edge1, xl);
                    let b = smoothstep_scalar(*edge0, *edge1, xh);
                    (a.min(b), a.max(b))
                }
            }
            Self::Mix { a, b, t } => {
                let ((al, ah), (bl, bh), (tl, th)) = (a.range(), b.range(), t.range());
                if al.is_nan() || ah.is_nan() || bl.is_nan() || bh.is_nan() || tl.is_nan() || th.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    let (ul, uh) = (tl.clamp(0.0, 1.0), th.clamp(0.0, 1.0));
                    let lo = (al * (1.0 - ul) + bl * ul).min(al * (1.0 - uh) + bl * uh);
                    let hi = (ah * (1.0 - ul) + bh * ul).max(ah * (1.0 - uh) + bh * uh);
                    (lo, hi)
                }
            }
            Self::Radial { cx, cy, rx, ry } => {
                if cx.is_nan() || cy.is_nan() || rx.is_nan() || ry.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (0.0, 1.0)
                }
            }
            Self::Gaussian { cx, cy, sx, sy } => {
                if cx.is_nan() || cy.is_nan() || sx.is_nan() || sy.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (0.0, 1.0)
                }
            }
            Self::Ramp { x0, y0, x1, y1 } => {
                if x0.is_nan() || y0.is_nan() || x1.is_nan() || y1.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (0.0, 1.0)
                }
            }
            Self::Fbm { octaves, gain, amplitude, .. } => {
                if gain.is_nan() || amplitude.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    let max_sum = amplitude.abs() * fbm_weight_sum(*octaves, *gain);
                    (-max_sum, max_sum)
                }
            }
            Self::Ridged { octaves, gain, amplitude, .. } => {
                if gain.is_nan() || amplitude.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    let max_sum = amplitude.abs() * fbm_weight_sum(*octaves, *gain);
                    (0.0, max_sum)
                }
            }
            Self::Warp { displacement_m, inner, .. } => {
                if displacement_m.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    inner.range()
                }
            }
            Self::Spline { x, points } => {
                let (xl, xh) = x.range();
                spline_range(xl, xh, points)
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
            Self::Clamp { lo, hi, x } => {
                let (xl, xh) = x.range();
                if xh <= *lo || xl >= *hi { 0.0 } else { x.slope() }
            }
            Self::Smoothstep { edge0, edge1, x } => {
                let (xl, xh) = x.range();
                let (min_e, max_e) = (edge0.min(*edge1), edge0.max(*edge1));
                if xh <= min_e || xl >= max_e { 0.0 } else { (1.5 / (edge1 - edge0).abs()) * x.slope() }
            }
            Self::Mix { a, b, t } => {
                let ((al, ah), (bl, bh), (tl, th)) = (a.range(), b.range(), t.range());
                let (ul, uh) = (tl.clamp(0.0, 1.0), th.clamp(0.0, 1.0));
                let (sa, sb) = (a.slope(), b.slope());
                let mix_slope = ((1.0 - ul) * sa + ul * sb).max((1.0 - uh) * sa + uh * sb);
                let diff = (bh - al).abs().max((ah - bl).abs());
                let st = if th <= 0.0 || tl >= 1.0 { 0.0 } else { t.slope() };
                mix_slope + diff * st
            }
            Self::Radial { rx, ry, .. } => 1.0 / rx.abs().min(ry.abs()),
            Self::Gaussian { sx, sy, .. } => 0.61 / sx.abs().min(sy.abs()),
            Self::Ramp { x0, y0, x1, y1 } => {
                let (dx, dy) = (x1 - x0, y1 - y0);
                1.0 / (dx * dx + dy * dy).sqrt()
            }
            Self::Fbm { spacing_log2, octaves, gain, amplitude, .. } => {
                std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * amplitude.abs()
                    * exp2i((-spacing_log2).clamp(-1022, 1023))
                    * fbm_slope_sum(*octaves, *gain)
            }
            Self::Ridged { spacing_log2, octaves, gain, amplitude, .. } => {
                2.0 * std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * amplitude.abs()
                    * exp2i((-spacing_log2).clamp(-1022, 1023))
                    * fbm_slope_sum(*octaves, *gain)
            }
            Self::Warp { spacing_log2, octaves, displacement_m, inner, .. } => {
                let warp_slope_axis = std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * (displacement_m.abs() / fbm_weight_sum(*octaves, 0.5))
                    * exp2i((-spacing_log2).clamp(-1022, 1023))
                    * fbm_slope_sum(*octaves, 0.5);
                inner.slope() * (1.0 + warp_slope_axis + warp_slope_axis)
            }
            Self::Spline { x, points } => {
                let (xl, xh) = x.range();
                spline_slope_factor(xl, xh, points) * x.slope()
            }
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
            Self::Clamp { lo, hi, x } => {
                let cx = x.summary();
                let (r_lo, r_hi) = if lo.is_nan() || hi.is_nan() || cx.lo.is_nan() || cx.hi.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    (cx.lo.clamp(*lo, *hi), cx.hi.clamp(*lo, *hi))
                };
                let slope = if cx.hi <= *lo || cx.lo >= *hi { 0.0 } else { cx.slope };
                let own_mag = r_lo.abs().max(r_hi.abs());
                CheckedExpr {
                    lo: r_lo,
                    hi: r_hi,
                    slope,
                    max_mag: cx.max_mag.max(own_mag),
                    rounding: cx.rounding,
                }
            }
            Self::Smoothstep { edge0, edge1, x } => {
                let cx = x.summary();
                let (r_lo, r_hi) = if edge0.is_nan() || edge1.is_nan() || cx.lo.is_nan() || cx.hi.is_nan() {
                    (f64::NAN, f64::NAN)
                } else {
                    let a = smoothstep_scalar(*edge0, *edge1, cx.lo);
                    let b = smoothstep_scalar(*edge0, *edge1, cx.hi);
                    (a.min(b), a.max(b))
                };
                let span = (edge1 - edge0).abs();
                let (min_e, max_e) = (edge0.min(*edge1), edge0.max(*edge1));
                let slope = if cx.hi <= min_e || cx.lo >= max_e { 0.0 } else { (1.5 / span) * cx.slope };
                let x_mag = cx.lo.abs().max(cx.hi.abs());
                let rounding = (1.5 / span) * (cx.rounding + f64::EPSILON * (x_mag + edge0.abs() + span))
                    + 8.0 * f64::EPSILON;
                CheckedExpr { lo: r_lo, hi: r_hi, slope, max_mag: cx.max_mag.max(1.0), rounding }
            }
            Self::Mix { a, b, t } => {
                let (ca, cb, ct) = (a.summary(), b.summary(), t.summary());
                let (ul, uh) = (ct.lo.clamp(0.0, 1.0), ct.hi.clamp(0.0, 1.0));
                let (lo, hi) = if ca.lo.is_nan()
                    || ca.hi.is_nan()
                    || cb.lo.is_nan()
                    || cb.hi.is_nan()
                    || ct.lo.is_nan()
                    || ct.hi.is_nan()
                {
                    (f64::NAN, f64::NAN)
                } else {
                    (
                        (ca.lo * (1.0 - ul) + cb.lo * ul).min(ca.lo * (1.0 - uh) + cb.lo * uh),
                        (ca.hi * (1.0 - ul) + cb.hi * ul).max(ca.hi * (1.0 - uh) + cb.hi * uh),
                    )
                };
                let mix_slope =
                    ((1.0 - ul) * ca.slope + ul * cb.slope).max((1.0 - uh) * ca.slope + uh * cb.slope);
                let diff = (cb.hi - ca.lo).abs().max((ca.hi - cb.lo).abs());
                let st = if ct.hi <= 0.0 || ct.lo >= 1.0 { 0.0 } else { ct.slope };
                let (mag_a, mag_b) = (ca.lo.abs().max(ca.hi.abs()), cb.lo.abs().max(cb.hi.abs()));
                let own_mag = lo.abs().max(hi.abs());
                let rounding = ca.rounding.max(cb.rounding)
                    + diff * ct.rounding
                    + f64::EPSILON * (mag_a + mag_b + ca.rounding + cb.rounding + 4.0);
                CheckedExpr {
                    lo,
                    hi,
                    slope: mix_slope + diff * st,
                    max_mag: ca.max_mag.max(cb.max_mag).max(ct.max_mag).max(own_mag),
                    rounding,
                }
            }
            Self::Radial { cx, cy, rx, ry } => CheckedExpr {
                lo: 0.0,
                hi: 1.0,
                slope: 1.0 / rx.abs().min(ry.abs()),
                max_mag: 1.0,
                rounding: 16.0 * f64::EPSILON * (1.0 + cx.abs() / rx.abs() + cy.abs() / ry.abs()),
            },
            Self::Gaussian { cx, cy, sx, sy } => CheckedExpr {
                lo: 0.0,
                hi: 1.0,
                slope: 0.61 / sx.abs().min(sy.abs()),
                max_mag: 1.0,
                rounding: 16.0 * f64::EPSILON * (1.0 + cx.abs() / sx.abs() + cy.abs() / sy.abs()),
            },
            Self::Ramp { x0, y0, x1, y1 } => {
                let (dx, dy) = (x1 - x0, y1 - y0);
                let len = (dx * dx + dy * dy).sqrt();
                CheckedExpr {
                    lo: 0.0,
                    hi: 1.0,
                    slope: 1.0 / len,
                    max_mag: 1.0,
                    rounding: 16.0 * f64::EPSILON * (1.0 + (x0.abs() + y0.abs()) / len),
                }
            }
            Self::Fbm { spacing_log2, octaves, gain, amplitude, .. } => {
                let max_sum = amplitude.abs() * fbm_weight_sum(*octaves, *gain);
                let slope = std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * amplitude.abs()
                    * exp2i((-spacing_log2).clamp(-1022, 1023))
                    * fbm_slope_sum(*octaves, *gain);
                CheckedExpr {
                    lo: -max_sum,
                    hi: max_sum,
                    slope,
                    max_mag: max_sum,
                    rounding: 16.0 * f64::EPSILON * max_sum * f64::from(*octaves),
                }
            }
            Self::Ridged { spacing_log2, octaves, gain, amplitude, .. } => {
                let max_sum = amplitude.abs() * fbm_weight_sum(*octaves, *gain);
                let slope = 2.0
                    * std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * amplitude.abs()
                    * exp2i((-spacing_log2).clamp(-1022, 1023))
                    * fbm_slope_sum(*octaves, *gain);
                CheckedExpr {
                    lo: 0.0,
                    hi: max_sum,
                    slope,
                    max_mag: max_sum,
                    rounding: 24.0 * f64::EPSILON * max_sum * f64::from(*octaves),
                }
            }
            Self::Warp { spacing_log2, octaves, displacement_m, inner, .. } => {
                let ci = inner.summary();
                let warp_slope_axis = std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * (displacement_m.abs() / fbm_weight_sum(*octaves, 0.5))
                    * exp2i((-spacing_log2).clamp(-1022, 1023))
                    * fbm_slope_sum(*octaves, 0.5);
                let warp_rounding =
                    ci.slope * (16.0 * f64::EPSILON * displacement_m.abs() * f64::from(*octaves));
                CheckedExpr {
                    lo: ci.lo,
                    hi: ci.hi,
                    slope: ci.slope * (1.0 + warp_slope_axis + warp_slope_axis),
                    max_mag: ci.max_mag,
                    rounding: ci.rounding + warp_rounding,
                }
            }
            Self::Spline { x, points } => {
                let cx = x.summary();
                let (lo, hi) = spline_range(cx.lo, cx.hi, points);
                let factor = spline_slope_factor(cx.lo, cx.hi, points);
                let own_mag = lo.abs().max(hi.abs());
                let x_mag = cx.lo.abs().max(cx.hi.abs());
                let rounding =
                    factor * (cx.rounding + f64::EPSILON * (x_mag + 1.0)) + 8.0 * f64::EPSILON * own_mag;
                CheckedExpr { lo, hi, slope: factor * cx.slope, max_mag: cx.max_mag.max(own_mag), rounding }
            }
        }
    }

    /// The nodes of the expression, and its depth (a leaf is depth 1).
    #[cfg(test)]
    fn size(&self) -> (usize, usize) {
        match self {
            Self::Const(_)
            | Self::Value { .. }
            | Self::Sines { .. }
            | Self::Radial { .. }
            | Self::Gaussian { .. }
            | Self::Ramp { .. }
            | Self::Fbm { .. }
            | Self::Ridged { .. } => (1, 1),
            Self::Abs(a)
            | Self::Clamp { x: a, .. }
            | Self::Smoothstep { x: a, .. }
            | Self::Warp { inner: a, .. }
            | Self::Spline { x: a, .. } => {
                let (n, d) = a.size();
                (n + 1, d + 1)
            }
            Self::Add(a, b) | Self::Mul(a, b) | Self::Min(a, b) | Self::Max(a, b) => {
                let ((an, ad), (bn, bd)) = (a.size(), b.size());
                (an + bn + 1, ad.max(bd) + 1)
            }
            Self::Mix { a, b, t } => {
                let ((an, ad), (bn, bd), (tn, td)) = (a.size(), b.size(), t.size());
                (an + bn + tn + 1, ad.max(bd).max(td) + 1)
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
            Self::Clamp { lo, hi, x } => {
                if !(lo.is_finite()
                    && hi.is_finite()
                    && lo.abs() <= MAX_EXPRESSION_MAGNITUDE
                    && hi.abs() <= MAX_EXPRESSION_MAGNITUDE
                    && lo <= hi)
                {
                    return Err(VoxelError(format!(
                        "{at}: clamp bounds [{lo}, {hi}] must be finite, ordered, and within ±{MAX_EXPRESSION_MAGNITUDE}"
                    )));
                }
                let cx = x.check_tree(at, depth + 1, nodes)?;
                let r_lo = cx.lo.clamp(*lo, *hi);
                let r_hi = cx.hi.clamp(*lo, *hi);
                let slope = if cx.hi <= *lo || cx.lo >= *hi { 0.0 } else { cx.slope };
                CheckedExpr { lo: r_lo, hi: r_hi, slope, max_mag: cx.max_mag, rounding: cx.rounding }
            }
            Self::Smoothstep { edge0, edge1, x } => {
                if !(edge0.is_finite()
                    && edge1.is_finite()
                    && edge0.abs() <= MAX_EXPRESSION_MAGNITUDE
                    && edge1.abs() <= MAX_EXPRESSION_MAGNITUDE
                    && (edge1 - edge0).abs() >= MIN_WAVELENGTH)
                {
                    return Err(VoxelError(format!(
                        "{at}: smoothstep edges ({edge0}, {edge1}) must be finite, within ±{MAX_EXPRESSION_MAGNITUDE}, and differ by at least {MIN_WAVELENGTH}"
                    )));
                }
                let cx = x.check_tree(at, depth + 1, nodes)?;
                let a = smoothstep_scalar(*edge0, *edge1, cx.lo);
                let b = smoothstep_scalar(*edge0, *edge1, cx.hi);
                let (lo, hi) = (a.min(b), a.max(b));
                let span = (edge1 - edge0).abs();
                let (min_e, max_e) = (edge0.min(*edge1), edge0.max(*edge1));
                let slope = if cx.hi <= min_e || cx.lo >= max_e { 0.0 } else { (1.5 / span) * cx.slope };
                let x_mag = cx.lo.abs().max(cx.hi.abs());
                let rounding = (1.5 / span) * (cx.rounding + f64::EPSILON * (x_mag + edge0.abs() + span))
                    + 8.0 * f64::EPSILON;
                CheckedExpr { lo, hi, slope, max_mag: cx.max_mag.max(1.0), rounding }
            }
            Self::Mix { a, b, t } => {
                let ca = a.check_tree(at, depth + 1, nodes)?;
                let cb = b.check_tree(at, depth + 1, nodes)?;
                let ct = t.check_tree(at, depth + 1, nodes)?;
                let (ul, uh) = (ct.lo.clamp(0.0, 1.0), ct.hi.clamp(0.0, 1.0));
                let lo = (ca.lo * (1.0 - ul) + cb.lo * ul).min(ca.lo * (1.0 - uh) + cb.lo * uh);
                let hi = (ca.hi * (1.0 - ul) + cb.hi * ul).max(ca.hi * (1.0 - uh) + cb.hi * uh);
                let mix_slope =
                    ((1.0 - ul) * ca.slope + ul * cb.slope).max((1.0 - uh) * ca.slope + uh * cb.slope);
                let diff = (cb.hi - ca.lo).abs().max((ca.hi - cb.lo).abs());
                let st = if ct.hi <= 0.0 || ct.lo >= 1.0 { 0.0 } else { ct.slope };
                let (mag_a, mag_b) = (ca.lo.abs().max(ca.hi.abs()), cb.lo.abs().max(cb.hi.abs()));
                let rounding = ca.rounding.max(cb.rounding)
                    + diff * ct.rounding
                    + f64::EPSILON * (mag_a + mag_b + ca.rounding + cb.rounding + 4.0);
                CheckedExpr {
                    lo,
                    hi,
                    slope: mix_slope + diff * st,
                    max_mag: ca.max_mag.max(cb.max_mag).max(ct.max_mag),
                    rounding,
                }
            }
            Self::Radial { cx, cy, rx, ry } => {
                if !(cx.is_finite()
                    && cy.is_finite()
                    && cx.abs() <= MAX_EXPRESSION_MAGNITUDE
                    && cy.abs() <= MAX_EXPRESSION_MAGNITUDE)
                {
                    return Err(VoxelError(format!(
                        "{at}: radial centre ({cx}, {cy}) must be finite and within ±{MAX_EXPRESSION_MAGNITUDE} m"
                    )));
                }
                if !(rx.is_finite()
                    && ry.is_finite()
                    && *rx >= MIN_SPATIAL_SCALE
                    && *ry >= MIN_SPATIAL_SCALE
                    && *rx <= MAX_EXPRESSION_MAGNITUDE
                    && *ry <= MAX_EXPRESSION_MAGNITUDE)
                {
                    return Err(VoxelError(format!(
                        "{at}: radial radii ({rx}, {ry}) m must be in {MIN_SPATIAL_SCALE}..={MAX_EXPRESSION_MAGNITUDE}"
                    )));
                }
                CheckedExpr {
                    lo: 0.0,
                    hi: 1.0,
                    slope: 1.0 / rx.min(*ry),
                    max_mag: 1.0,
                    rounding: 16.0 * f64::EPSILON * (1.0 + cx.abs() / rx + cy.abs() / ry),
                }
            }
            Self::Gaussian { cx, cy, sx, sy } => {
                if !(cx.is_finite()
                    && cy.is_finite()
                    && cx.abs() <= MAX_EXPRESSION_MAGNITUDE
                    && cy.abs() <= MAX_EXPRESSION_MAGNITUDE)
                {
                    return Err(VoxelError(format!(
                        "{at}: gaussian centre ({cx}, {cy}) must be finite and within ±{MAX_EXPRESSION_MAGNITUDE} m"
                    )));
                }
                if !(sx.is_finite()
                    && sy.is_finite()
                    && *sx >= MIN_SPATIAL_SCALE
                    && *sy >= MIN_SPATIAL_SCALE
                    && *sx <= MAX_EXPRESSION_MAGNITUDE
                    && *sy <= MAX_EXPRESSION_MAGNITUDE)
                {
                    return Err(VoxelError(format!(
                        "{at}: gaussian sigmas ({sx}, {sy}) m must be in {MIN_SPATIAL_SCALE}..={MAX_EXPRESSION_MAGNITUDE}"
                    )));
                }
                CheckedExpr {
                    lo: 0.0,
                    hi: 1.0,
                    slope: 0.61 / sx.min(*sy),
                    max_mag: 1.0,
                    rounding: 16.0 * f64::EPSILON * (1.0 + cx.abs() / sx + cy.abs() / sy),
                }
            }
            Self::Ramp { x0, y0, x1, y1 } => {
                for (name, v) in [("x0", x0), ("y0", y0), ("x1", x1), ("y1", y1)] {
                    if !(v.is_finite() && v.abs() <= MAX_EXPRESSION_MAGNITUDE) {
                        return Err(VoxelError(format!(
                            "{at}: ramp {name} = {v} m must be finite and within ±{MAX_EXPRESSION_MAGNITUDE}"
                        )));
                    }
                }
                let (dx, dy) = (x1 - x0, y1 - y0);
                let len = (dx * dx + dy * dy).sqrt();
                if !(len.is_finite() && len >= MIN_SPATIAL_SCALE) {
                    return Err(VoxelError(format!(
                        "{at}: ramp span {len} m must be at least {MIN_SPATIAL_SCALE} m"
                    )));
                }
                CheckedExpr {
                    lo: 0.0,
                    hi: 1.0,
                    slope: 1.0 / len,
                    max_mag: 1.0,
                    rounding: 16.0 * f64::EPSILON * (1.0 + (x0.abs() + y0.abs()) / len),
                }
            }
            Self::Fbm { spacing_log2, octaves, gain, amplitude, .. } => {
                if !(MIN_SPACING_LOG2..=MAX_SPACING_LOG2).contains(spacing_log2) {
                    return Err(VoxelError(format!(
                        "{at}: spacing_log2 {spacing_log2} must be from {MIN_SPACING_LOG2} to {MAX_SPACING_LOG2}"
                    )));
                }
                if !(1..=MAX_FBM_OCTAVES).contains(octaves) {
                    return Err(VoxelError(format!(
                        "{at}: octaves {octaves} must be from 1 to {MAX_FBM_OCTAVES}"
                    )));
                }
                if !(gain.is_finite() && (MIN_FBM_GAIN..=MAX_FBM_GAIN).contains(gain)) {
                    return Err(VoxelError(format!(
                        "{at}: gain {gain} must be finite and in {MIN_FBM_GAIN}..={MAX_FBM_GAIN}"
                    )));
                }
                if !(amplitude.is_finite() && *amplitude >= 0.0 && *amplitude <= MAX_EXPRESSION_MAGNITUDE) {
                    return Err(VoxelError(format!(
                        "{at}: amplitude {amplitude} m must be finite and in 0..={MAX_EXPRESSION_MAGNITUDE}"
                    )));
                }
                let max_sum = *amplitude * fbm_weight_sum(*octaves, *gain);
                let slope = std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * *amplitude
                    * exp2i(-spacing_log2)
                    * fbm_slope_sum(*octaves, *gain);
                CheckedExpr {
                    lo: -max_sum,
                    hi: max_sum,
                    slope,
                    max_mag: max_sum,
                    rounding: 16.0 * f64::EPSILON * max_sum * f64::from(*octaves),
                }
            }
            Self::Ridged { spacing_log2, octaves, gain, amplitude, .. } => {
                if !(MIN_SPACING_LOG2..=MAX_SPACING_LOG2).contains(spacing_log2) {
                    return Err(VoxelError(format!(
                        "{at}: spacing_log2 {spacing_log2} must be from {MIN_SPACING_LOG2} to {MAX_SPACING_LOG2}"
                    )));
                }
                if !(1..=MAX_FBM_OCTAVES).contains(octaves) {
                    return Err(VoxelError(format!(
                        "{at}: octaves {octaves} must be from 1 to {MAX_FBM_OCTAVES}"
                    )));
                }
                if !(gain.is_finite() && (MIN_FBM_GAIN..=MAX_FBM_GAIN).contains(gain)) {
                    return Err(VoxelError(format!(
                        "{at}: gain {gain} must be finite and in {MIN_FBM_GAIN}..={MAX_FBM_GAIN}"
                    )));
                }
                if !(amplitude.is_finite() && *amplitude >= 0.0 && *amplitude <= MAX_EXPRESSION_MAGNITUDE) {
                    return Err(VoxelError(format!(
                        "{at}: amplitude {amplitude} m must be finite and in 0..={MAX_EXPRESSION_MAGNITUDE}"
                    )));
                }
                let max_sum = *amplitude * fbm_weight_sum(*octaves, *gain);
                let slope = 2.0
                    * std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * *amplitude
                    * exp2i(-spacing_log2)
                    * fbm_slope_sum(*octaves, *gain);
                CheckedExpr {
                    lo: 0.0,
                    hi: max_sum,
                    slope,
                    max_mag: max_sum,
                    rounding: 24.0 * f64::EPSILON * max_sum * f64::from(*octaves),
                }
            }
            Self::Warp { spacing_log2, octaves, displacement_m, inner, .. } => {
                if !(MIN_SPACING_LOG2..=MAX_SPACING_LOG2).contains(spacing_log2) {
                    return Err(VoxelError(format!(
                        "{at}: spacing_log2 {spacing_log2} must be from {MIN_SPACING_LOG2} to {MAX_SPACING_LOG2}"
                    )));
                }
                if !(1..=MAX_FBM_OCTAVES).contains(octaves) {
                    return Err(VoxelError(format!(
                        "{at}: octaves {octaves} must be from 1 to {MAX_FBM_OCTAVES}"
                    )));
                }
                if !(displacement_m.is_finite()
                    && *displacement_m >= 0.0
                    && *displacement_m <= MAX_EXPRESSION_MAGNITUDE)
                {
                    return Err(VoxelError(format!(
                        "{at}: displacement_m {displacement_m} m must be finite and in 0..={MAX_EXPRESSION_MAGNITUDE}"
                    )));
                }
                let ci = inner.check_tree(at, depth + 1, nodes)?;
                let warp_slope_axis = std::f64::consts::SQRT_2
                    * VALUE_SLOPE
                    * (*displacement_m / fbm_weight_sum(*octaves, 0.5))
                    * exp2i(-spacing_log2)
                    * fbm_slope_sum(*octaves, 0.5);
                let warp_rounding = ci.slope * (16.0 * f64::EPSILON * *displacement_m * f64::from(*octaves));
                CheckedExpr {
                    lo: ci.lo,
                    hi: ci.hi,
                    slope: ci.slope * (1.0 + warp_slope_axis + warp_slope_axis),
                    max_mag: ci.max_mag,
                    rounding: ci.rounding + warp_rounding,
                }
            }
            Self::Spline { x, points } => {
                if !(MIN_SPLINE_POINTS..=MAX_SPLINE_POINTS).contains(&points.len()) {
                    return Err(VoxelError(format!(
                        "{at}: spline has {} points; must be {MIN_SPLINE_POINTS}..={MAX_SPLINE_POINTS}",
                        points.len()
                    )));
                }
                for (k, &(kx, ky)) in points.iter().enumerate() {
                    if !(kx.is_finite()
                        && ky.is_finite()
                        && kx.abs() <= MAX_EXPRESSION_MAGNITUDE
                        && ky.abs() <= MAX_EXPRESSION_MAGNITUDE)
                    {
                        return Err(VoxelError(format!(
                            "{at}: spline point[{k}] ({kx}, {ky}) must be finite and within ±{MAX_EXPRESSION_MAGNITUDE}"
                        )));
                    }
                    if k > 0 {
                        let prev = points[k - 1];
                        let dx = kx - prev.0;
                        if !(dx >= MIN_WAVELENGTH && ((ky - prev.1) / dx).is_finite()) {
                            return Err(VoxelError(format!(
                                "{at}: spline x knots must strictly increase by at least {MIN_WAVELENGTH} (at index {k}: {} -> {kx})",
                                prev.0
                            )));
                        }
                    }
                }
                let cx = x.check_tree(at, depth + 1, nodes)?;
                let (lo, hi) = spline_range(cx.lo, cx.hi, points);
                let factor = spline_slope_factor(cx.lo, cx.hi, points);
                let own_mag = lo.abs().max(hi.abs());
                let x_mag = cx.lo.abs().max(cx.hi.abs());
                let rounding =
                    factor * (cx.rounding + f64::EPSILON * (x_mag + 1.0)) + 8.0 * f64::EPSILON * own_mag;
                CheckedExpr { lo, hi, slope: factor * cx.slope, max_mag: cx.max_mag.max(own_mag), rounding }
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
            Self::Abs(a) | Self::Clamp { x: a, .. } | Self::Smoothstep { x: a, .. } => {
                a.check_coordinates(at, reach_coord)
            }
            Self::Mix { a, b, t } => {
                a.check_coordinates(at, reach_coord)?;
                b.check_coordinates(at, reach_coord)?;
                t.check_coordinates(at, reach_coord)
            }
            Self::Radial { cx, cy, rx, ry } => {
                let u = (reach_coord + cx.abs()) / *rx;
                let v = (reach_coord + cy.abs()) / *ry;
                if !(u.is_finite() && v.is_finite() && u < MAX_PHASE_COORD && v < MAX_PHASE_COORD) {
                    return Err(VoxelError(format!(
                        "{at}: coordinate {reach_coord:e} m at radial scale ({rx}, {ry}) m exceeds precision"
                    )));
                }
                Ok(())
            }
            Self::Gaussian { cx, cy, sx, sy } => {
                let u = (reach_coord + cx.abs()) / *sx;
                let v = (reach_coord + cy.abs()) / *sy;
                if !(u.is_finite() && v.is_finite() && u < MAX_PHASE_COORD && v < MAX_PHASE_COORD) {
                    return Err(VoxelError(format!(
                        "{at}: coordinate {reach_coord:e} m at gaussian scale ({sx}, {sy}) m exceeds precision"
                    )));
                }
                Ok(())
            }
            Self::Ramp { x0, y0, x1, y1 } => {
                let (dx, dy) = (x1 - x0, y1 - y0);
                let len = (dx * dx + dy * dy).sqrt();
                let u = (reach_coord + x0.abs().max(y0.abs())) / len;
                if !(u.is_finite() && u < MAX_PHASE_COORD) {
                    return Err(VoxelError(format!(
                        "{at}: coordinate {reach_coord:e} m at ramp span {len:e} m exceeds precision"
                    )));
                }
                Ok(())
            }
            Self::Fbm { spacing_log2, octaves, .. } | Self::Ridged { spacing_log2, octaves, .. } => {
                let lattice_coord = reach_coord * exp2i(i32::from(*octaves - 1) - *spacing_log2);
                if !(lattice_coord.is_finite() && lattice_coord < MAX_PHASE_COORD) {
                    return Err(VoxelError(format!(
                        "{at}: coordinate {reach_coord:e} m at spacing 2^{spacing_log2} m ({octaves} octaves) exceeds lattice precision"
                    )));
                }
                Ok(())
            }
            Self::Warp { spacing_log2, octaves, displacement_m, inner, .. } => {
                let lattice_coord = reach_coord * exp2i(i32::from(*octaves - 1) - *spacing_log2);
                if !(lattice_coord.is_finite() && lattice_coord < MAX_PHASE_COORD) {
                    return Err(VoxelError(format!(
                        "{at}: coordinate {reach_coord:e} m at warp spacing 2^{spacing_log2} m ({octaves} octaves) exceeds lattice precision"
                    )));
                }
                inner.check_coordinates(at, reach_coord + *displacement_m)
            }
            Self::Spline { x, .. } => x.check_coordinates(at, reach_coord),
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
            Self::Clamp { lo, hi, x } => {
                out.push(8);
                out.extend(lo.to_bits().to_le_bytes());
                out.extend(hi.to_bits().to_le_bytes());
                x.write(out);
            }
            Self::Smoothstep { edge0, edge1, x } => {
                out.push(9);
                out.extend(edge0.to_bits().to_le_bytes());
                out.extend(edge1.to_bits().to_le_bytes());
                x.write(out);
            }
            Self::Mix { a, b, t } => {
                out.push(10);
                a.write(out);
                b.write(out);
                t.write(out);
            }
            Self::Radial { cx, cy, rx, ry } => {
                out.push(11);
                for v in [cx, cy, rx, ry] {
                    out.extend(v.to_bits().to_le_bytes());
                }
            }
            Self::Gaussian { cx, cy, sx, sy } => {
                out.push(12);
                for v in [cx, cy, sx, sy] {
                    out.extend(v.to_bits().to_le_bytes());
                }
            }
            Self::Ramp { x0, y0, x1, y1 } => {
                out.push(13);
                for v in [x0, y0, x1, y1] {
                    out.extend(v.to_bits().to_le_bytes());
                }
            }
            Self::Fbm { spacing_log2, octaves, gain, amplitude, salt } => {
                out.push(14);
                out.extend(spacing_log2.to_le_bytes());
                out.push(*octaves);
                out.extend(gain.to_bits().to_le_bytes());
                out.extend(amplitude.to_bits().to_le_bytes());
                out.extend(salt.to_le_bytes());
            }
            Self::Ridged { spacing_log2, octaves, gain, amplitude, salt } => {
                out.push(15);
                out.extend(spacing_log2.to_le_bytes());
                out.push(*octaves);
                out.extend(gain.to_bits().to_le_bytes());
                out.extend(amplitude.to_bits().to_le_bytes());
                out.extend(salt.to_le_bytes());
            }
            Self::Warp { spacing_log2, octaves, displacement_m, salt, inner } => {
                out.push(16);
                out.extend(spacing_log2.to_le_bytes());
                out.push(*octaves);
                out.extend(displacement_m.to_bits().to_le_bytes());
                out.extend(salt.to_le_bytes());
                inner.write(out);
            }
            Self::Spline { x, points } => {
                out.push(17);
                out.extend((points.len() as u32).to_le_bytes());
                for (kx, ky) in points {
                    out.extend(kx.to_bits().to_le_bytes());
                    out.extend(ky.to_bits().to_le_bytes());
                }
                x.write(out);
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
            8 => Ok(Self::Clamp {
                lo: cur.f64()?,
                hi: cur.f64()?,
                x: Box::new(Self::read(cur, depth + 1, nodes)?),
            }),
            9 => Ok(Self::Smoothstep {
                edge0: cur.f64()?,
                edge1: cur.f64()?,
                x: Box::new(Self::read(cur, depth + 1, nodes)?),
            }),
            10 => Ok(Self::Mix {
                a: Box::new(Self::read(cur, depth + 1, nodes)?),
                b: Box::new(Self::read(cur, depth + 1, nodes)?),
                t: Box::new(Self::read(cur, depth + 1, nodes)?),
            }),
            11 => Ok(Self::Radial { cx: cur.f64()?, cy: cur.f64()?, rx: cur.f64()?, ry: cur.f64()? }),
            12 => Ok(Self::Gaussian { cx: cur.f64()?, cy: cur.f64()?, sx: cur.f64()?, sy: cur.f64()? }),
            13 => Ok(Self::Ramp { x0: cur.f64()?, y0: cur.f64()?, x1: cur.f64()?, y1: cur.f64()? }),
            14 => Ok(Self::Fbm {
                spacing_log2: cur.i32()?,
                octaves: cur.byte()?,
                gain: cur.f64()?,
                amplitude: cur.f64()?,
                salt: cur.u32()?,
            }),
            15 => Ok(Self::Ridged {
                spacing_log2: cur.i32()?,
                octaves: cur.byte()?,
                gain: cur.f64()?,
                amplitude: cur.f64()?,
                salt: cur.u32()?,
            }),
            16 => Ok(Self::Warp {
                spacing_log2: cur.i32()?,
                octaves: cur.byte()?,
                displacement_m: cur.f64()?,
                salt: cur.u32()?,
                inner: Box::new(Self::read(cur, depth + 1, nodes)?),
            }),
            17 => {
                let len = cur.u32()? as usize;
                if !(MIN_SPLINE_POINTS..=MAX_SPLINE_POINTS).contains(&len) {
                    return Err(format!(
                        "spline point count {len} must be {MIN_SPLINE_POINTS}..={MAX_SPLINE_POINTS}"
                    ));
                }
                if len.saturating_mul(16) > cur.bytes.len() {
                    return Err("the recipe bytes are cut short".into());
                }
                let mut points = Vec::with_capacity(len);
                for _ in 0..len {
                    points.push((cur.f64()?, cur.f64()?));
                }
                let x = Box::new(Self::read(cur, depth + 1, nodes)?);
                Ok(Self::Spline { x, points })
            }
            tag => Err(format!("expression node tag {tag} is not 0..=17")),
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
                Layer::Forest {
                    bark_material,
                    foliage_material,
                    foliage_shade_material,
                    foliage_tip_material,
                    lo,
                    hi,
                    surface,
                    density_per_ha,
                    min_elevation,
                    max_elevation,
                    max_slope,
                    size_weights,
                    species,
                    ..
                } => {
                    check_material(&format!("{at}.bark_material"), *bark_material)?;
                    check_material(&format!("{at}.foliage_material"), *foliage_material)?;
                    if let Some(m) = foliage_shade_material {
                        check_material(&format!("{at}.foliage_shade_material"), *m)?;
                    }
                    if let Some(m) = foliage_tip_material {
                        check_material(&format!("{at}.foliage_tip_material"), *m)?;
                    }
                    check_box(&at, lo.iter().chain(hi.iter()))?;
                    if !(lo[0] < hi[0] && lo[1] < hi[1]) {
                        return Err(VoxelError(format!("{at}: lo {lo:?} must be south-west of hi {hi:?}")));
                    }
                    let surface_at = format!("{at}.surface");
                    let mut nodes = 0usize;
                    surface.check_tree(&surface_at, 1, &mut nodes)?;
                    let reach_coord = lo[0].abs().max(hi[0].abs()).max(lo[1].abs()).max(hi[1].abs()) + 1024.0;
                    surface.check_coordinates(&surface_at, reach_coord)?;
                    if !(density_per_ha.is_finite()
                        && *density_per_ha >= 1.0e-3
                        && *density_per_ha <= MAX_FOREST_DENSITY_PER_HA)
                    {
                        return Err(VoxelError(format!(
                            "{at}.density_per_ha: {density_per_ha} must be in 1e-3..={MAX_FOREST_DENSITY_PER_HA}"
                        )));
                    }
                    if !(min_elevation.is_finite()
                        && max_elevation.is_finite()
                        && min_elevation.abs() <= MAX_EXPRESSION_MAGNITUDE
                        && max_elevation.abs() <= MAX_EXPRESSION_MAGNITUDE
                        && min_elevation <= max_elevation)
                    {
                        return Err(VoxelError(format!(
                            "{at}: elevation bounds [{min_elevation}, {max_elevation}] m must be finite, ordered, and within ±{MAX_EXPRESSION_MAGNITUDE}"
                        )));
                    }
                    if !(max_slope.is_finite() && *max_slope >= 0.0 && *max_slope <= 1.0e6) {
                        return Err(VoxelError(format!(
                            "{at}.max_slope: {max_slope} must be finite and in 0..=1e6"
                        )));
                    }
                    let sw_sum: f64 = size_weights.iter().sum();
                    if !(size_weights.iter().all(|w| w.is_finite() && *w >= 0.0 && *w <= 1.0e6)
                        && sw_sum > 0.0)
                    {
                        return Err(VoxelError(format!(
                            "{at}.size_weights: weights must be finite in 0..=1e6 with a positive sum"
                        )));
                    }
                    if species.is_empty() || species.len() > MAX_FOREST_SPECIES {
                        return Err(VoxelError(format!(
                            "{at}.species: {} entries; must be 1..={MAX_FOREST_SPECIES}",
                            species.len()
                        )));
                    }
                    let mut weight_sum = 0.0_f64;
                    for (k, entry) in species.iter().enumerate() {
                        if !(entry.weight.is_finite() && entry.weight >= 0.0 && entry.weight <= 1.0e6) {
                            return Err(VoxelError(format!(
                                "{at}.species[{k}].weight: {} must be finite and in 0..=1e6",
                                entry.weight
                            )));
                        }
                        weight_sum += entry.weight;
                    }
                    if weight_sum <= 0.0 || weight_sum.is_nan() {
                        return Err(VoxelError(format!("{at}.species: total weight must be positive")));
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
                Layer::Forest {
                    bark_material,
                    foliage_material,
                    foliage_shade_material,
                    foliage_tip_material,
                    lo,
                    hi,
                    surface,
                    density_per_ha,
                    min_elevation,
                    max_elevation,
                    max_slope,
                    size_weights,
                    species,
                    salt,
                } => {
                    let has_tones = foliage_shade_material.is_some() || foliage_tip_material.is_some();
                    out.push(if has_tones { 4 } else { 3 });
                    out.push(*bark_material);
                    out.push(*foliage_material);
                    if has_tones {
                        out.push(foliage_shade_material.unwrap_or(255));
                        out.push(foliage_tip_material.unwrap_or(255));
                    }
                    for v in lo
                        .iter()
                        .chain(hi)
                        .chain([density_per_ha, min_elevation, max_elevation, max_slope])
                        .chain(size_weights)
                    {
                        out.extend(v.to_bits().to_le_bytes());
                    }
                    out.extend(salt.to_le_bytes());
                    out.extend((species.len() as u32).to_le_bytes());
                    for entry in species {
                        out.push(entry.species.tag());
                        out.push(entry.size.map_or(255, TreeSize::tag));
                        out.extend(entry.weight.to_bits().to_le_bytes());
                    }
                    surface.write(&mut out);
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
                    tag @ (3 | 4) => {
                        let bark_material = cur.byte()?;
                        let foliage_material = cur.byte()?;
                        let (foliage_shade_material, foliage_tip_material) = if tag == 4 {
                            let s = cur.byte()?;
                            let t = cur.byte()?;
                            ((s != 255).then_some(s), (t != 255).then_some(t))
                        } else {
                            (None, None)
                        };
                        let lo = [cur.f64()?, cur.f64()?];
                        let hi = [cur.f64()?, cur.f64()?];
                        let density_per_ha = cur.f64()?;
                        let min_elevation = cur.f64()?;
                        let max_elevation = cur.f64()?;
                        let max_slope = cur.f64()?;
                        let size_weights = [cur.f64()?, cur.f64()?, cur.f64()?];
                        let salt = cur.u32()?;
                        let sp_count = cur.u32()? as usize;
                        if sp_count == 0 || sp_count > MAX_FOREST_SPECIES {
                            return Err(format!(
                                "forest species count {sp_count} must be 1..={MAX_FOREST_SPECIES}"
                            ));
                        }
                        if sp_count.saturating_mul(10) > cur.bytes.len() {
                            return Err("the recipe bytes are cut short".into());
                        }
                        let mut species = Vec::with_capacity(sp_count);
                        for _ in 0..sp_count {
                            let sp_tag = cur.byte()?;
                            let sp = TreeSpecies::from_tag(sp_tag)
                                .ok_or_else(|| format!("tree species tag {sp_tag} is not 0..=6"))?;
                            let sz_tag = cur.byte()?;
                            let sz = if sz_tag == 255 {
                                None
                            } else {
                                Some(
                                    TreeSize::from_tag(sz_tag)
                                        .ok_or_else(|| format!("tree size tag {sz_tag} is not 0..=2"))?,
                                )
                            };
                            let weight = cur.f64()?;
                            species.push(ForestSpecies { species: sp, size: sz, weight });
                        }
                        let mut nodes = 0usize;
                        let surface = Expr::read(&mut cur, 1, &mut nodes)?;
                        layers.push(Layer::Forest {
                            bark_material,
                            foliage_material,
                            foliage_shade_material,
                            foliage_tip_material,
                            lo,
                            hi,
                            surface,
                            density_per_ha,
                            min_elevation,
                            max_elevation,
                            max_slope,
                            size_weights,
                            species,
                            salt,
                        });
                    }
                    tag => return Err(format!("layer tag {tag} is not 0..=4")),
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

/// Which part of a [`Layer::Forest`] a [`ForestPartSolid`] represents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ForestPartKind {
    Wood,
    FoliageMid,
    FoliageShade,
    FoliageTip,
}

#[derive(Clone, Debug, PartialEq)]
struct ForestPartSolid {
    eval: Arc<ForestEvaluator>,
    kind: ForestPartKind,
}

impl Solid for ForestPartSolid {
    fn bounds(&self) -> Aabb {
        self.eval.bounds()
    }

    fn contains(&self, p: Vec3) -> bool {
        match self.kind {
            ForestPartKind::Wood => self.eval.contains_wood(p),
            ForestPartKind::FoliageMid => self.eval.contains_foliage_for_slot(p, FoliageTone::Mid),
            ForestPartKind::FoliageShade => self.eval.contains_foliage_for_slot(p, FoliageTone::Shade),
            ForestPartKind::FoliageTip => self.eval.contains_foliage_for_slot(p, FoliageTone::Tip),
        }
    }

    fn cover(&self, b: &Aabb) -> Cover {
        match self.kind {
            ForestPartKind::Wood => self.eval.cover_wood(b),
            ForestPartKind::FoliageMid | ForestPartKind::FoliageShade | ForestPartKind::FoliageTip => {
                self.eval.cover_foliage(b)
            }
        }
    }

    fn coarse_forest_role(&self) -> Option<(u64, bool)> {
        Some((self.eval.forest_id(), matches!(self.kind, ForestPartKind::Wood)))
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ForestPartSolids {
    bark_material: u8,
    foliage_material: u8,
    foliage_shade_material: Option<u8>,
    foliage_tip_material: Option<u8>,
    wood: ForestPartSolid,
    foliage: ForestPartSolid,
    foliage_shade: Option<ForestPartSolid>,
    foliage_tip: Option<ForestPartSolid>,
}

impl Layer {
    /// Trunk collision boxes for a [`Layer::Forest`] overlapping `[min, max]`, metres (empty for
    /// non-forest layers).
    #[must_use]
    pub fn forest_trunk_boxes(&self, min: [f64; 3], max: [f64; 3], seed: u64) -> Vec<([f64; 3], [f64; 3])> {
        let Self::Forest {
            lo,
            hi,
            surface,
            density_per_ha,
            min_elevation,
            max_elevation,
            max_slope,
            size_weights,
            species,
            salt,
            foliage_shade_material,
            foliage_tip_material,
            ..
        } = self
        else {
            return Vec::new();
        };
        let eval = ForestEvaluator::new(
            *lo,
            *hi,
            surface.clone(),
            *density_per_ha,
            *min_elevation,
            *max_elevation,
            *max_slope,
            *size_weights,
            species.clone(),
            seed,
            keyed(seed, *salt),
            *foliage_shade_material,
            *foliage_tip_material,
        );
        eval.trunk_boxes_in(min, max)
    }
}

const HEIGHT_TILE_GRID_SIDE: usize = 64;

#[derive(Clone, Debug)]
struct HeightTileGrid {
    origin_x: f64,
    origin_y: f64,
    tile_w: f64,
    tile_h: f64,
    inv_w: f64,
    inv_h: f64,
    tiles: Vec<(f64, f64)>,
    coarse: [(f64, f64); 64],
}

impl HeightTileGrid {
    fn build(lo: [f64; 2], hi: [f64; 2], height: &CompiledExpr, seed: u64) -> Option<Self> {
        let span_x = hi[0] - lo[0];
        let span_y = hi[1] - lo[1];
        if !(lo[0].is_finite()
            && hi[0].is_finite()
            && lo[1].is_finite()
            && hi[1].is_finite()
            && span_x > 0.0
            && span_y > 0.0)
        {
            return None;
        }
        let n = HEIGHT_TILE_GRID_SIDE;
        let tile_w = span_x / n as f64;
        let tile_h = span_y / n as f64;
        if !(tile_w > 0.0 && tile_h > 0.0 && tile_w.is_finite() && tile_h.is_finite()) {
            return None;
        }
        let max_coord = lo[0].abs().max(hi[0].abs()).max(lo[1].abs()).max(hi[1].abs()).max(1.0);
        let edge_slack = 1.0e-11 * max_coord;
        let mut tiles = Vec::with_capacity(n * n);
        let mut coarse = [(f64::INFINITY, f64::NEG_INFINITY); 64];
        for ty in 0..n {
            let y0 = lo[1] + ty as f64 * tile_h;
            let y1 = if ty + 1 == n { hi[1] } else { lo[1] + (ty + 1) as f64 * tile_h };
            for tx in 0..n {
                let x0 = lo[0] + tx as f64 * tile_w;
                let x1 = if tx + 1 == n { hi[0] } else { lo[0] + (tx + 1) as f64 * tile_w };
                let (h_lo, h_hi) =
                    height.eval_box(x0 - edge_slack, x1 + edge_slack, y0 - edge_slack, y1 + edge_slack, seed);
                tiles.push((h_lo, h_hi));
                let c_idx = (ty / 8) * 8 + (tx / 8);
                coarse[c_idx].0 = coarse[c_idx].0.min(h_lo);
                coarse[c_idx].1 = coarse[c_idx].1.max(h_hi);
            }
        }
        Some(Self {
            origin_x: lo[0],
            origin_y: lo[1],
            tile_w,
            tile_h,
            inv_w: 1.0 / tile_w,
            inv_h: 1.0 / tile_h,
            tiles,
            coarse,
        })
    }

    fn query(&self, qx_lo: f64, qx_hi: f64, qy_lo: f64, qy_hi: f64) -> (f64, f64) {
        let max_idx = (HEIGHT_TILE_GRID_SIDE - 1) as isize;
        let tx0 = (((qx_lo - self.origin_x) * self.inv_w).floor() as isize).clamp(0, max_idx) as usize;
        let tx1 = (((qx_hi - self.origin_x) * self.inv_w).floor() as isize).clamp(0, max_idx) as usize;
        let ty0 = (((qy_lo - self.origin_y) * self.inv_h).floor() as isize).clamp(0, max_idx) as usize;
        let ty1 = (((qy_hi - self.origin_y) * self.inv_h).floor() as isize).clamp(0, max_idx) as usize;
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) <= 16 {
            for ty in ty0..=ty1 {
                let row = ty * HEIGHT_TILE_GRID_SIDE;
                for tx in tx0..=tx1 {
                    let (t_lo, t_hi) = self.tiles[row + tx];
                    lo = lo.min(t_lo);
                    hi = hi.max(t_hi);
                }
            }
        } else {
            let (cx0, cx1) = (tx0 / 8, tx1 / 8);
            let (cy0, cy1) = (ty0 / 8, ty1 / 8);
            for cy in cy0..=cy1 {
                let row = cy * 8;
                for cx in cx0..=cx1 {
                    let (c_lo, c_hi) = self.coarse[row + cx];
                    lo = lo.min(c_lo);
                    hi = hi.max(c_hi);
                }
            }
        }
        (lo, hi)
    }
}

static NEXT_HEIGHT_GROUP: AtomicU64 = AtomicU64::new(1);

#[derive(Debug)]
struct SharedHeightMember {
    lo: [f64; 2],
    hi: [f64; 2],
    bottom: f64,
    root_reg: u32,
}

#[derive(Debug)]
struct SharedHeightProgram {
    group_id: u64,
    seed: u64,
    prog: CompiledExpr,
    members: Vec<SharedHeightMember>,
}

impl SharedHeightProgram {
    fn eval_all(&self, x: f64, y: f64, out: &mut Vec<(f64, f64)>) {
        out.clear();
        let n = self.prog.ops.len();
        let emit_members = |regs: &[f64], out: &mut Vec<(f64, f64)>| {
            for m in &self.members {
                if x >= m.lo[0] && x <= m.hi[0] && y >= m.lo[1] && y <= m.hi[1] {
                    out.push((m.bottom, regs[m.root_reg as usize]));
                } else {
                    out.push((f64::INFINITY, f64::NEG_INFINITY));
                }
            }
        };
        if n <= 64 {
            let mut regs = [0.0_f64; 64];
            self.prog.eval_into(x, y, self.seed, &mut regs[..n]);
            emit_members(&regs[..n], out);
        } else if n <= 192 {
            let mut regs = [0.0_f64; 192];
            self.prog.eval_into(x, y, self.seed, &mut regs[..n]);
            emit_members(&regs[..n], out);
        } else if n <= 512 {
            let mut regs = [0.0_f64; 512];
            self.prog.eval_into(x, y, self.seed, &mut regs[..n]);
            emit_members(&regs[..n], out);
        } else {
            let mut regs = vec![0.0_f64; n];
            self.prog.eval_into(x, y, self.seed, &mut regs);
            emit_members(&regs, out);
        }
    }

    fn eval_box_all(
        &self,
        b_lo_x: f64,
        b_hi_x: f64,
        b_lo_y: f64,
        b_hi_y: f64,
        out: &mut Vec<Option<(f64, f64)>>,
    ) {
        out.clear();
        let (x_lo, x_hi) = (b_lo_x.min(b_hi_x), b_lo_x.max(b_hi_x));
        let (y_lo, y_hi) = (b_lo_y.min(b_hi_y), b_lo_y.max(b_hi_y));
        if x_lo.is_nan() || x_hi.is_nan() || y_lo.is_nan() || y_hi.is_nan() {
            out.resize(self.members.len(), None);
            return;
        }
        let n = self.prog.ops.len();
        let emit_members = |regs: &[(f64, f64)], out: &mut Vec<Option<(f64, f64)>>| {
            for m in &self.members {
                if x_lo >= m.lo[0] && x_hi <= m.hi[0] && y_lo >= m.lo[1] && y_hi <= m.hi[1] {
                    out.push(Some(regs[m.root_reg as usize]));
                } else {
                    out.push(None);
                }
            }
        };
        if n <= 512 {
            let mut regs = [(0.0_f64, 0.0_f64); 512];
            self.prog.eval_box_into(x_lo, x_hi, y_lo, y_hi, self.seed, &mut regs[..n]);
            emit_members(&regs[..n], out);
        } else {
            let mut regs = vec![(0.0_f64, 0.0_f64); n];
            self.prog.eval_box_into(x_lo, x_hi, y_lo, y_hi, self.seed, &mut regs);
            emit_members(&regs, out);
        }
    }
}

/// One layer made into a [`Solid`], with the recipe's seed.
#[derive(Clone, Debug)]
pub struct LayerSolid {
    layer: Layer,
    seed: u64,
    range: (f64, f64),
    rounding: f64,
    compiled: Option<Arc<CompiledExpr>>,
    shared_group: Option<(Arc<SharedHeightProgram>, usize)>,
    forest: Option<Box<ForestPartSolids>>,
    tile_grid: Arc<OnceLock<Option<HeightTileGrid>>>,
}

impl PartialEq for LayerSolid {
    fn eq(&self, other: &Self) -> bool {
        self.layer == other.layer
            && self.seed == other.seed
            && self.range == other.range
            && self.rounding == other.rounding
            && self.forest == other.forest
    }
}

type SurfaceCompileEntry = (Expr, (f64, f64), f64, Arc<CompiledExpr>);

impl LayerSolid {
    /// The layer `layer` of a recipe with seed `seed`.
    #[must_use]
    pub fn new(layer: Layer, seed: u64) -> Self {
        Self::new_with_surface_cache(layer, seed, &mut Vec::new())
    }

    fn new_with_surface_cache(layer: Layer, seed: u64, surface_cache: &mut Vec<SurfaceCompileEntry>) -> Self {
        let lookup_or_compile =
            |expr: &Expr, cache: &mut Vec<SurfaceCompileEntry>| -> ((f64, f64), f64, Arc<CompiledExpr>) {
                if let Some((_, range, rounding, compiled)) = cache.iter().find(|(e, _, _, _)| e == expr) {
                    return (*range, *rounding, Arc::clone(compiled));
                }
                let c = expr.summary();
                let range = (c.lo, c.hi);
                let rounding = c.rounding;
                let compiled = Arc::new(expr.compile());
                cache.push((expr.clone(), range, rounding, Arc::clone(&compiled)));
                (range, rounding, compiled)
            };
        let (range, rounding, compiled, forest) = match &layer {
            Layer::Slab { .. } | Layer::Structure { .. } => ((0.0, 0.0), 0.0, None, None),
            Layer::HeightField { height, .. } => {
                let (range, rounding, compiled) = lookup_or_compile(height, surface_cache);
                (range, rounding, Some(compiled), None)
            }
            Layer::Forest {
                bark_material,
                foliage_material,
                foliage_shade_material,
                foliage_tip_material,
                lo,
                hi,
                surface,
                density_per_ha,
                min_elevation,
                max_elevation,
                max_slope,
                size_weights,
                species,
                salt,
            } => {
                let shade = foliage_shade_material.filter(|&m| m != *foliage_material);
                let tip = foliage_tip_material.filter(|&m| m != *foliage_material);
                let (range, rounding, surface_compiled) = lookup_or_compile(surface, surface_cache);
                let s_bounds = (range.0 - 2.0 * rounding, range.1 + 2.0 * rounding);
                let eval = Arc::new(ForestEvaluator::with_compiled_surface(
                    *lo,
                    *hi,
                    surface.clone(),
                    s_bounds,
                    surface_compiled,
                    *density_per_ha,
                    *min_elevation,
                    *max_elevation,
                    *max_slope,
                    *size_weights,
                    species.clone(),
                    seed,
                    keyed(seed, *salt),
                    shade,
                    tip,
                ));
                let parts = Box::new(ForestPartSolids {
                    bark_material: *bark_material,
                    foliage_material: *foliage_material,
                    foliage_shade_material: shade,
                    foliage_tip_material: tip,
                    wood: ForestPartSolid { eval: Arc::clone(&eval), kind: ForestPartKind::Wood },
                    foliage: ForestPartSolid { eval: Arc::clone(&eval), kind: ForestPartKind::FoliageMid },
                    foliage_shade: shade.map(|_| ForestPartSolid {
                        eval: Arc::clone(&eval),
                        kind: ForestPartKind::FoliageShade,
                    }),
                    foliage_tip: tip.map(|_| ForestPartSolid { eval, kind: ForestPartKind::FoliageTip }),
                });
                ((0.0, 0.0), 0.0, None, Some(parts))
            }
        };
        Self {
            layer,
            seed,
            range,
            rounding,
            compiled,
            shared_group: None,
            forest,
            tile_grid: Arc::new(OnceLock::new()),
        }
    }

    fn tile_grid(&self) -> Option<&HeightTileGrid> {
        let (Layer::HeightField { lo, hi, .. }, Some(compiled)) = (&self.layer, &self.compiled) else {
            return None;
        };
        self.tile_grid.get_or_init(|| HeightTileGrid::build(*lo, *hi, compiled, self.seed)).as_ref()
    }

    /// The layer's surface height at `(x, y)`, metres; `None` for a slab.
    #[must_use]
    pub fn height(&self, x: f64, y: f64) -> Option<f64> {
        match &self.layer {
            Layer::Slab { .. } | Layer::Structure { .. } => None,
            Layer::HeightField { height, .. } => Some(
                self.compiled
                    .as_deref()
                    .map_or_else(|| height.eval(x, y, self.seed), |c| c.eval(x, y, self.seed)),
            ),
            Layer::Forest { surface, .. } => Some(surface.eval(x, y, self.seed)),
        }
    }

    /// Evaluates whether any part of this layer (including all forest wood & foliage parts)
    /// may overlap or cover `b`, avoiding duplicate per-part forest checks during coarse probes.
    #[must_use]
    pub fn probe_cover(&self, b: &Aabb) -> Cover {
        match &self.layer {
            Layer::Forest { .. } => self.forest.as_ref().expect("forest").wood.eval.cover(b),
            _ => self.cover(b),
        }
    }

    /// The underlying [`Layer`] specification.
    #[must_use]
    pub const fn layer(&self) -> &Layer {
        &self.layer
    }

    /// The world material.
    #[must_use]
    pub fn material(&self) -> u8 {
        match &self.layer {
            Layer::Slab { material, .. }
            | Layer::HeightField { material, .. }
            | Layer::Structure { material, .. } => *material,
            Layer::Forest { bark_material, .. } => *bark_material,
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
            Layer::Forest { .. } => self.forest.as_ref().expect("forest").wood.bounds(),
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
                    && p.z
                        <= self
                            .compiled
                            .as_deref()
                            .map_or_else(|| height.eval(p.x, p.y, self.seed), |c| c.eval(p.x, p.y, self.seed))
            }
            Layer::Forest { .. } => self.forest.as_ref().expect("forest").wood.eval.contains_any(p),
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
                let whole = Aabb::new(
                    Vec3::new(lo[0], lo[1], *bottom),
                    Vec3::new(hi[0], hi[1], self.range.1 + 2.0 * self.rounding),
                );
                let scale = whole.lo.length().max(whole.hi.length()).max(b.lo.length()).max(b.hi.length());
                let slack = 1.0e-12 * scale;
                if !b.grown(slack).overlaps(&whole) {
                    return Cover::Outside;
                }
                let qx_lo = b.lo.x.max(lo[0]);
                let qx_hi = b.hi.x.min(hi[0]);
                let qy_lo = b.lo.y.max(lo[1]);
                let qy_hi = b.hi.y.min(hi[1]);
                let (qx_lo, qx_hi) = if qx_lo <= qx_hi { (qx_lo, qx_hi) } else { (b.lo.x, b.hi.x) };
                let (qy_lo, qy_hi) = if qy_lo <= qy_hi { (qy_lo, qy_hi) } else { (b.lo.y, b.hi.y) };
                let pad = 2.0 * self.rounding + slack;
                let within = b.lo.x > lo[0] + slack
                    && b.hi.x < hi[0] - slack
                    && b.lo.y > lo[1] + slack
                    && b.hi.y < hi[1] - slack
                    && b.lo.z > *bottom + slack;
                if let Some(grid) = self.tile_grid() {
                    let (t_lo, t_hi) = grid.query(qx_lo, qx_hi, qy_lo, qy_hi);
                    let th_lo = (t_lo - pad).max(self.range.0 - 2.0 * self.rounding);
                    let th_hi = (t_hi + pad).min(self.range.1 + 2.0 * self.rounding);
                    if th_lo.is_finite() && th_hi.is_finite() {
                        if b.lo.z > th_hi {
                            return Cover::Outside;
                        }
                        if within && b.hi.z < th_lo {
                            return Cover::Inside;
                        }
                        if (qx_hi - qx_lo) >= 0.70 * grid.tile_w && (qy_hi - qy_lo) >= 0.70 * grid.tile_h {
                            return Cover::Mixed;
                        }
                    }
                }
                let (raw_lo, raw_hi) = self.compiled.as_deref().map_or_else(
                    || height.eval_box(qx_lo, qx_hi, qy_lo, qy_hi, self.seed),
                    |c| c.eval_box(qx_lo, qx_hi, qy_lo, qy_hi, self.seed),
                );
                let h_lo = (raw_lo - pad).max(self.range.0 - 2.0 * self.rounding);
                let h_hi = (raw_hi + pad).min(self.range.1 + 2.0 * self.rounding);
                if !h_lo.is_finite() || !h_hi.is_finite() {
                    return Cover::Mixed;
                }
                if b.lo.z > h_hi {
                    return Cover::Outside;
                }
                if within && b.hi.z < h_lo { Cover::Inside } else { Cover::Mixed }
            }
            Layer::Forest { .. } => self.forest.as_ref().expect("forest").wood.cover(b),
        }
    }

    fn height_at(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        match &self.layer {
            Layer::HeightField { lo, hi, bottom, height, .. } => {
                if x >= lo[0] && x <= hi[0] && y >= lo[1] && y <= hi[1] {
                    let h = self
                        .compiled
                        .as_deref()
                        .map_or_else(|| height.eval(x, y, self.seed), |c| c.eval(x, y, self.seed));
                    Some((*bottom, h))
                } else {
                    Some((f64::INFINITY, f64::NEG_INFINITY))
                }
            }
            Layer::Slab { .. } | Layer::Structure { .. } | Layer::Forest { .. } => None,
        }
    }

    fn height_group(&self) -> Option<HeightGroupKey> {
        self.shared_group.as_ref().map(|(g, m)| HeightGroupKey {
            group: g.group_id,
            member: *m,
            count: g.members.len(),
        })
    }

    fn eval_height_group(&self, x: f64, y: f64, out: &mut Vec<(f64, f64)>) -> bool {
        let Some((g, _)) = &self.shared_group else {
            return false;
        };
        g.eval_all(x, y, out);
        true
    }

    fn height_box_raw(&self, b_lo_x: f64, b_hi_x: f64, b_lo_y: f64, b_hi_y: f64) -> Option<(f64, f64)> {
        let Layer::HeightField { lo, hi, height, .. } = &self.layer else {
            return None;
        };
        let qx_lo = b_lo_x.max(lo[0]);
        let qx_hi = b_hi_x.min(hi[0]);
        let qy_lo = b_lo_y.max(lo[1]);
        let qy_hi = b_hi_y.min(hi[1]);
        let (qx_lo, qx_hi) = if qx_lo <= qx_hi { (qx_lo, qx_hi) } else { (b_lo_x, b_hi_x) };
        let (qy_lo, qy_hi) = if qy_lo <= qy_hi { (qy_lo, qy_hi) } else { (b_lo_y, b_hi_y) };
        if let Some(grid) = self.tile_grid()
            && (qx_hi - qx_lo) >= 0.70 * grid.tile_w
            && (qy_hi - qy_lo) >= 0.70 * grid.tile_h
        {
            return Some(grid.query(qx_lo, qx_hi, qy_lo, qy_hi));
        }
        Some(self.compiled.as_deref().map_or_else(
            || height.eval_box(qx_lo, qx_hi, qy_lo, qy_hi, self.seed),
            |c| c.eval_box(qx_lo, qx_hi, qy_lo, qy_hi, self.seed),
        ))
    }

    fn cover_with_height_box(&self, b: &Aabb, raw_lo: f64, raw_hi: f64) -> Cover {
        let Layer::HeightField { lo, hi, bottom, .. } = &self.layer else {
            return self.cover(b);
        };
        let whole = Aabb::new(
            Vec3::new(lo[0], lo[1], *bottom),
            Vec3::new(hi[0], hi[1], self.range.1 + 2.0 * self.rounding),
        );
        let scale = whole.lo.length().max(whole.hi.length()).max(b.lo.length()).max(b.hi.length());
        let slack = 1.0e-12 * scale;
        if !b.grown(slack).overlaps(&whole) {
            return Cover::Outside;
        }
        let pad = 2.0 * self.rounding + slack;
        let within = b.lo.x > lo[0] + slack
            && b.hi.x < hi[0] - slack
            && b.lo.y > lo[1] + slack
            && b.hi.y < hi[1] - slack
            && b.lo.z > *bottom + slack;
        let h_lo = (raw_lo - pad).max(self.range.0 - 2.0 * self.rounding);
        let h_hi = (raw_hi + pad).min(self.range.1 + 2.0 * self.rounding);
        if !h_lo.is_finite() || !h_hi.is_finite() {
            return Cover::Mixed;
        }
        if b.lo.z > h_hi {
            return Cover::Outside;
        }
        if within && b.hi.z < h_lo { Cover::Inside } else { Cover::Mixed }
    }

    fn eval_height_group_box(
        &self,
        b_lo_x: f64,
        b_hi_x: f64,
        b_lo_y: f64,
        b_hi_y: f64,
        out: &mut Vec<Option<(f64, f64)>>,
    ) -> bool {
        let Some((g, _)) = &self.shared_group else {
            return false;
        };
        if let Some(grid) = self.tile_grid()
            && (b_hi_x - b_lo_x) >= 0.70 * grid.tile_w
            && (b_hi_y - b_lo_y) >= 0.70 * grid.tile_h
        {
            return false;
        }
        g.eval_box_all(b_lo_x, b_hi_x, b_lo_y, b_hi_y, out);
        true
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
        let mut surface_cache = Vec::new();
        let mut solids: Vec<LayerSolid> = recipe
            .layers
            .iter()
            .map(|l| LayerSolid::new_with_surface_cache(l.clone(), recipe.seed, &mut surface_cache))
            .collect();
        let hf_indices: Vec<usize> = solids
            .iter()
            .enumerate()
            .filter_map(|(i, s)| matches!(s.layer, Layer::HeightField { .. }).then_some(i))
            .collect();
        if hf_indices.len() >= 2 {
            let exprs: Vec<&Expr> = hf_indices
                .iter()
                .map(|&i| match &solids[i].layer {
                    Layer::HeightField { height, .. } => height,
                    _ => unreachable!(),
                })
                .collect();
            let (prog, roots) = CompiledExpr::compile_many(&exprs);
            let members: Vec<SharedHeightMember> = hf_indices
                .iter()
                .zip(roots)
                .map(|(&i, root_reg)| match &solids[i].layer {
                    Layer::HeightField { lo, hi, bottom, .. } => {
                        SharedHeightMember { lo: *lo, hi: *hi, bottom: *bottom, root_reg }
                    }
                    _ => unreachable!(),
                })
                .collect();
            let group = Arc::new(SharedHeightProgram {
                group_id: NEXT_HEIGHT_GROUP.fetch_add(1, Ordering::Relaxed),
                seed: recipe.seed,
                prog,
                members,
            });
            for (member_idx, &solid_idx) in hf_indices.iter().enumerate() {
                solids[solid_idx].shared_group = Some((Arc::clone(&group), member_idx));
            }
        }
        Ok(Self { recipe_hash: recipe.hash(), solids })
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

    /// Appends every layer piece whose bounding box overlaps `boxed` into `out` without building a
    /// temporary piece list for the whole recipe.
    pub fn push_overlapping_pieces<'a>(&'a self, boxed: &Aabb, out: &mut Vec<Piece<'a>>) {
        for s in &self.solids {
            if let Some(parts) = &s.forest {
                if !parts.wood.bounds().overlaps(boxed) {
                    continue;
                }
                out.push(Piece { solid: &parts.wood, material: parts.bark_material });
                out.push(Piece { solid: &parts.foliage, material: parts.foliage_material });
                if let (Some(solid), Some(mat)) = (&parts.foliage_shade, parts.foliage_shade_material) {
                    out.push(Piece { solid, material: mat });
                }
                if let (Some(solid), Some(mat)) = (&parts.foliage_tip, parts.foliage_tip_material) {
                    out.push(Piece { solid, material: mat });
                }
            } else if s.bounds().overlaps(boxed) {
                out.push(Piece { solid: s, material: s.material() });
            }
        }
    }

    /// The layers as the world's pieces ([`Piece`]), for a world built beside other pieces.
    #[must_use]
    pub fn pieces(&self) -> Vec<Piece<'_>> {
        let mut out = Vec::with_capacity(self.solids.len());
        for s in &self.solids {
            if let Some(parts) = &s.forest {
                out.push(Piece { solid: &parts.wood, material: parts.bark_material });
                out.push(Piece { solid: &parts.foliage, material: parts.foliage_material });
                if let (Some(solid), Some(mat)) = (&parts.foliage_shade, parts.foliage_shade_material) {
                    out.push(Piece { solid, material: mat });
                }
                if let (Some(solid), Some(mat)) = (&parts.foliage_tip, parts.foliage_tip_material) {
                    out.push(Piece { solid, material: mat });
                }
            } else {
                out.push(Piece { solid: s, material: s.material() });
            }
        }
        out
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
        check_chunk_inputs(grid, key)?;
        if let Some(p) = before.iter().find(|p| usize::from(p.material) >= MAX_MATERIALS) {
            return Err(VoxelError(format!(
                "material {} is past the {MAX_MATERIALS} a world holds",
                p.material
            )));
        }
        let sample_at = |local: [u32; 3], sub: [u32; 3]| global_sample(grid, key, local, sub);
        let whole = sample_box_by(grid.supersample, [0; 3], CHUNK_SIDE, &sample_at);
        let mut near: Vec<Piece<'_>> = Vec::with_capacity(before.len() + 8);
        for &p in before {
            if p.solid.bounds().overlaps(&whole) {
                near.push(p);
            }
        }
        self.push_overlapping_pieces(&whole, &mut near);
        Self::chunk_of_near(near, grid, key, &sample_at)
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
        Self::chunk_of_near(near, grid, key, sample_at)
    }

    fn chunk_of_near(
        near: Vec<Piece<'_>>,
        grid: &WorldGrid,
        key: ChunkKey,
        sample_at: &impl Fn([u32; 3], [u32; 3]) -> Vec3,
    ) -> Result<Option<Chunk>, VoxelError> {
        if near.is_empty() {
            return Ok(None);
        }
        let k3 = u32::from(grid.supersample);
        let full = (k3 * k3 * k3) as u8;
        let active_buf: Vec<usize> = (0..near.len()).collect();
        let col_caches = (0..near.len()).map(|_| ColCache::Unknown).collect();
        let col_boxes = vec![GlobalColBox::Unknown; near.len()];
        let mut walk = GlobalChunkWalk {
            near: &near,
            col_caches,
            col_boxes,
            shared_groups: Vec::new(),
            group_box_buf: Vec::new(),
            active_buf,
            supersample: grid.supersample,
            full,
            sample_at,
            leaves: Vec::new(),
            work: 0,
            max_work: MAX_CHUNK_WORK,
        };
        walk.visit(0, near.len(), 0, CHUNK_DEPTH)?;
        if walk.leaves.is_empty() {
            return Ok(None);
        }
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
    if supersample == 1 {
        let point = sample_at(cell, [0, 0, 0]);
        for piece in pieces {
            *work += 1;
            if piece.solid.contains(point) {
                return Some((1, piece.material));
            }
        }
        return None;
    }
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

#[derive(Clone, Copy)]
struct HeightCellMip {
    bot_min: f64,
    bot_max: f64,
    top_min: f64,
    top_max: f64,
    any_in: bool,
    all_in: bool,
}

impl HeightCellMip {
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

struct HeightBlock8 {
    cols: usize,
    cols_data: Vec<(f64, f64)>,
    m0: [HeightCellMip; 64],
    m1: [HeightCellMip; 16],
    m2: [HeightCellMip; 4],
    m3: HeightCellMip,
}

impl HeightBlock8 {
    fn from_cols(k: usize, cols: usize, cols_data: Vec<(f64, f64)>) -> Self {
        let mut m0 = [HeightCellMip::EMPTY; 64];
        for ly in 0..8usize {
            for lx in 0..8usize {
                let mut cell = HeightCellMip::EMPTY;
                for b in 0..k {
                    let row = (ly * k + b) * cols;
                    for a in 0..k {
                        let (bot, top) = cols_data[row + lx * k + a];
                        if bot <= top {
                            cell.any_in = true;
                            cell.bot_min = cell.bot_min.min(bot);
                            cell.bot_max = cell.bot_max.max(bot);
                            cell.top_min = cell.top_min.min(top);
                            cell.top_max = cell.top_max.max(top);
                        } else {
                            cell.all_in = false;
                        }
                    }
                }
                m0[ly * 8 + lx] = cell;
            }
        }
        let mut m1 = [HeightCellMip::EMPTY; 16];
        for y in 0..4usize {
            for x in 0..4usize {
                let r0 = (2 * y) * 8 + 2 * x;
                let r1 = (2 * y + 1) * 8 + 2 * x;
                m1[y * 4 + x] = HeightCellMip::merge(
                    HeightCellMip::merge(m0[r0], m0[r0 + 1]),
                    HeightCellMip::merge(m0[r1], m0[r1 + 1]),
                );
            }
        }
        let mut m2 = [HeightCellMip::EMPTY; 4];
        for y in 0..2usize {
            for x in 0..2usize {
                let r0 = (2 * y) * 4 + 2 * x;
                let r1 = (2 * y + 1) * 4 + 2 * x;
                m2[y * 2 + x] = HeightCellMip::merge(
                    HeightCellMip::merge(m1[r0], m1[r0 + 1]),
                    HeightCellMip::merge(m1[r1], m1[r1 + 1]),
                );
            }
        }
        let m3 = HeightCellMip::merge(HeightCellMip::merge(m2[0], m2[1]), HeightCellMip::merge(m2[2], m2[3]));
        Self { cols, cols_data, m0, m1, m2, m3 }
    }

    fn try_build(
        solid: &dyn Solid,
        supersample: u8,
        bx: usize,
        by: usize,
        sample_at: &impl Fn([u32; 3], [u32; 3]) -> Vec3,
    ) -> Option<Self> {
        let x0 = (bx * 8) as u32;
        let y0 = (by * 8) as u32;
        let p0 = sample_at([x0, y0, 0], [0, 0, 0]);
        let first = solid.height_at(p0.x, p0.y)?;
        let k = usize::from(supersample);
        let cols = 8 * k;
        let mut cols_data = Vec::with_capacity(cols * cols);
        for ly in 0..8usize {
            let cy = y0 + ly as u32;
            for b in 0..k {
                for lx in 0..8usize {
                    let cx = x0 + lx as u32;
                    for a in 0..k {
                        if ly == 0 && b == 0 && lx == 0 && a == 0 {
                            cols_data.push(first);
                        } else {
                            let p = sample_at([cx, cy, 0], [a as u32, b as u32, 0]);
                            cols_data.push(solid.height_at(p.x, p.y).expect("height_at consistent"));
                        }
                    }
                }
            }
        }
        Some(Self::from_cols(k, cols, cols_data))
    }

    #[inline]
    fn cover(&self, level: u8, corner: [u32; 3], z_lo: f64, z_hi: f64) -> Cover {
        match level {
            3 => self.m3.cover(z_lo, z_hi),
            2 => {
                let lx = ((corner[0] & 7) >> 2) as usize;
                let ly = ((corner[1] & 7) >> 2) as usize;
                self.m2[ly * 2 + lx].cover(z_lo, z_hi)
            }
            1 => {
                let lx = ((corner[0] & 7) >> 1) as usize;
                let ly = ((corner[1] & 7) >> 1) as usize;
                self.m1[ly * 4 + lx].cover(z_lo, z_hi)
            }
            _ => {
                let lx = (corner[0] & 7) as usize;
                let ly = (corner[1] & 7) as usize;
                self.m0[ly * 8 + lx].cover(z_lo, z_hi)
            }
        }
    }
}

struct HeightChunkGrid {
    blocks: [Option<Box<HeightBlock8>>; 16],
}

impl HeightChunkGrid {
    fn new() -> Self {
        Self { blocks: std::array::from_fn(|_| None) }
    }
}

enum ColCache {
    Unknown,
    None,
    Grid(HeightChunkGrid),
}

fn classify_cell_cached(
    near: &[Piece<'_>],
    col_caches: &mut [ColCache],
    active: &[usize],
    supersample: u8,
    cell: [u32; 3],
    sample_at: &impl Fn([u32; 3], [u32; 3]) -> Vec3,
    work: &mut u64,
) -> Option<(u8, u8)> {
    let b_idx = ((cell[1] >> 3) as usize) * 4 + ((cell[0] >> 3) as usize);
    let lx = (cell[0] & 7) as usize;
    let ly = (cell[1] & 7) as usize;
    if supersample == 1 {
        let point = sample_at(cell, [0, 0, 0]);
        for &idx in active {
            *work += 1;
            let piece = &near[idx];
            let hit = match &col_caches[idx] {
                ColCache::None | ColCache::Unknown => piece.solid.contains(point),
                ColCache::Grid(grid) => match &grid.blocks[b_idx] {
                    Some(block) => {
                        let (bot, top) = block.cols_data[ly * block.cols + lx];
                        point.z >= bot && point.z <= top
                    }
                    None => piece.solid.contains(point),
                },
            };
            if hit {
                return Some((1, piece.material));
            }
        }
        return None;
    }
    let k = usize::from(supersample);
    if active.len() == 1 {
        let idx = active[0];
        let piece = &near[idx];
        let mut inside = 0u8;
        for c in 0..k {
            for b in 0..k {
                let row_in_block = ly * k + b;
                for a in 0..k {
                    let point = sample_at(cell, [a as u32, b as u32, c as u32]);
                    *work += 1;
                    let hit = match &col_caches[idx] {
                        ColCache::None | ColCache::Unknown => piece.solid.contains(point),
                        ColCache::Grid(grid) => match &grid.blocks[b_idx] {
                            Some(block) => {
                                let (bot, top) = block.cols_data[row_in_block * block.cols + lx * k + a];
                                point.z >= bot && point.z <= top
                            }
                            None => piece.solid.contains(point),
                        },
                    };
                    if hit {
                        inside += 1;
                    }
                }
            }
        }
        return (inside > 0).then_some((inside, piece.material));
    }
    let mut per = [0u16; MAX_MATERIALS + 1];
    let mut inside = 0u8;
    for c in 0..k {
        for b in 0..k {
            let row_in_block = ly * k + b;
            for a in 0..k {
                let point = sample_at(cell, [a as u32, b as u32, c as u32]);
                for &idx in active {
                    *work += 1;
                    let piece = &near[idx];
                    let hit = match &col_caches[idx] {
                        ColCache::None | ColCache::Unknown => piece.solid.contains(point),
                        ColCache::Grid(grid) => match &grid.blocks[b_idx] {
                            Some(block) => {
                                let (bot, top) = block.cols_data[row_in_block * block.cols + lx * k + a];
                                point.z >= bot && point.z <= top
                            }
                            None => piece.solid.contains(point),
                        },
                    };
                    if hit {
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

struct SharedChunkCols {
    cols: usize,
    by_member: Vec<Option<Vec<(f64, f64)>>>,
}

struct SharedChunkGrid {
    group: u64,
    blocks: Vec<Option<SharedChunkCols>>,
}

#[derive(Clone)]
enum GlobalColBox {
    Unknown,
    None,
    Slots([Option<(f64, f64)>; 5]),
}

struct GlobalChunkWalk<'a, F> {
    near: &'a [Piece<'a>],
    col_caches: Vec<ColCache>,
    col_boxes: Vec<GlobalColBox>,
    shared_groups: Vec<SharedChunkGrid>,
    group_box_buf: Vec<Option<(f64, f64)>>,
    active_buf: Vec<usize>,
    supersample: u8,
    full: u8,
    sample_at: &'a F,
    leaves: Vec<Leaf>,
    work: u64,
    max_work: u64,
}

fn build_height_block8(
    solid: &dyn Solid,
    shared_groups: &mut Vec<SharedChunkGrid>,
    supersample: u8,
    bx: usize,
    by: usize,
    sample_at: &impl Fn([u32; 3], [u32; 3]) -> Vec3,
) -> Option<HeightBlock8> {
    let Some(gk) = solid.height_group() else {
        return HeightBlock8::try_build(solid, supersample, bx, by, sample_at);
    };
    let b_idx = by * 4 + bx;
    let g_idx = if let Some(pos) = shared_groups.iter().position(|g| g.group == gk.group) {
        pos
    } else {
        shared_groups.push(SharedChunkGrid { group: gk.group, blocks: (0..16).map(|_| None).collect() });
        shared_groups.len() - 1
    };
    let slot = &mut shared_groups[g_idx].blocks[b_idx];
    if slot.is_none() {
        let k = usize::from(supersample);
        let cols = 8 * k;
        let n_cols = cols * cols;
        let mut by_member: Vec<Vec<(f64, f64)>> = (0..gk.count).map(|_| Vec::with_capacity(n_cols)).collect();
        let mut row_out = Vec::with_capacity(gk.count);
        let x0 = (bx * 8) as u32;
        let y0 = (by * 8) as u32;
        for ly in 0..8usize {
            let cy = y0 + ly as u32;
            for b in 0..k {
                for lx in 0..8usize {
                    let cx = x0 + lx as u32;
                    for a in 0..k {
                        let p = sample_at([cx, cy, 0], [a as u32, b as u32, 0]);
                        solid.eval_height_group(p.x, p.y, &mut row_out);
                        for (dst, &val) in by_member.iter_mut().zip(&row_out) {
                            dst.push(val);
                        }
                    }
                }
            }
        }
        *slot = Some(SharedChunkCols { cols, by_member: by_member.into_iter().map(Some).collect() });
    }
    let shared = slot.as_mut()?;
    if let Some(cols_data) = shared.by_member.get_mut(gk.member).and_then(Option::take) {
        Some(HeightBlock8::from_cols(usize::from(supersample), shared.cols, cols_data))
    } else {
        HeightBlock8::try_build(solid, supersample, bx, by, sample_at)
    }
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

    fn cover_high(&mut self, idx: usize, block: &Aabb, level: u8, corner: [u32; 3]) -> Cover {
        let piece = &self.near[idx];
        let slot =
            if level >= 5 { 0 } else { 1 + ((corner[1] >> 4) as usize) * 2 + ((corner[0] >> 4) as usize) };
        match &self.col_boxes[idx] {
            GlobalColBox::None => return piece.solid.cover(block),
            GlobalColBox::Slots(slots) => {
                if let Some((raw_lo, raw_hi)) = slots[slot] {
                    return piece.solid.cover_with_height_box(block, raw_lo, raw_hi);
                }
            }
            GlobalColBox::Unknown => {
                if piece.solid.height_box_raw(block.lo.x, block.hi.x, block.lo.y, block.hi.y).is_none() {
                    self.col_boxes[idx] = GlobalColBox::None;
                    return piece.solid.cover(block);
                }
                self.col_boxes[idx] = GlobalColBox::Slots([None; 5]);
            }
        }
        if let Some(gk) = piece.solid.height_group()
            && piece.solid.eval_height_group_box(
                block.lo.x,
                block.hi.x,
                block.lo.y,
                block.hi.y,
                &mut self.group_box_buf,
            )
        {
            for (other_idx, other) in self.near.iter().enumerate() {
                if let Some(ogk) = other.solid.height_group()
                    && ogk.group == gk.group
                    && let Some(Some(raw)) = self.group_box_buf.get(ogk.member).copied()
                {
                    if matches!(self.col_boxes[other_idx], GlobalColBox::Unknown) {
                        self.col_boxes[other_idx] = GlobalColBox::Slots([None; 5]);
                    }
                    if let GlobalColBox::Slots(slots) = &mut self.col_boxes[other_idx] {
                        slots[slot] = Some(raw);
                    }
                }
            }
            if let GlobalColBox::Slots(slots) = &self.col_boxes[idx]
                && let Some((raw_lo, raw_hi)) = slots[slot]
            {
                return piece.solid.cover_with_height_box(block, raw_lo, raw_hi);
            }
        }
        let raw = piece
            .solid
            .height_box_raw(block.lo.x, block.hi.x, block.lo.y, block.hi.y)
            .expect("height_box_raw consistent");
        if let GlobalColBox::Slots(slots) = &mut self.col_boxes[idx] {
            slots[slot] = Some(raw);
        }
        piece.solid.cover_with_height_box(block, raw.0, raw.1)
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
        let boxed = sample_box_by(self.supersample, corner, side, self.sample_at);
        let out_start = self.active_buf.len();
        for pos in active_start..active_start + active_len {
            let idx = self.active_buf[pos];
            self.work += 1;
            let cover = if level <= 3 {
                let piece = &self.near[idx];
                let bx = (corner[0] >> 3) as usize;
                let by = (corner[1] >> 3) as usize;
                let b_idx = by * 4 + bx;
                match &mut self.col_caches[idx] {
                    ColCache::None => piece.solid.cover(&boxed),
                    ColCache::Grid(grid) => {
                        if let Some(block) = &grid.blocks[b_idx] {
                            block.cover(level, corner, boxed.lo.z, boxed.hi.z)
                        } else {
                            let block = build_height_block8(
                                piece.solid,
                                &mut self.shared_groups,
                                self.supersample,
                                bx,
                                by,
                                self.sample_at,
                            )
                            .expect("height_at consistent");
                            let c = block.cover(level, corner, boxed.lo.z, boxed.hi.z);
                            grid.blocks[b_idx] = Some(Box::new(block));
                            c
                        }
                    }
                    ColCache::Unknown => {
                        if let Some(block) = build_height_block8(
                            piece.solid,
                            &mut self.shared_groups,
                            self.supersample,
                            bx,
                            by,
                            self.sample_at,
                        ) {
                            let c = block.cover(level, corner, boxed.lo.z, boxed.hi.z);
                            let mut grid = HeightChunkGrid::new();
                            grid.blocks[b_idx] = Some(Box::new(block));
                            self.col_caches[idx] = ColCache::Grid(grid);
                            c
                        } else {
                            self.col_caches[idx] = ColCache::None;
                            piece.solid.cover(&boxed)
                        }
                    }
                }
            } else {
                self.cover_high(idx, &boxed, level, corner)
            };
            let piece = &self.near[idx];
            match cover {
                Cover::Outside => {}
                Cover::Inside => {
                    if self.active_buf.len() == out_start {
                        self.spend()?;
                        self.leaves.push(Leaf { key, level, count: self.full, material: piece.material });
                        return Ok(());
                    }
                    self.active_buf.push(idx);
                    break;
                }
                Cover::Mixed => self.active_buf.push(idx),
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
            let found = classify_cell_cached(
                self.near,
                &mut self.col_caches,
                &self.active_buf[out_start..out_start + out_len],
                self.supersample,
                corner,
                self.sample_at,
                &mut self.work,
            );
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
