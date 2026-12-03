//! A world as a recipe, made into chunks that are the same bits everywhere (S25, TASK-S24-05;
//! `docs/research/worlds.md` §1, §2 and §4; `docs/extending/a-world-recipe.md`).
//!
//! A **recipe** is data: a seed and an ordered list of [`Layer`]s, each a box ([`Layer::Slab`]) or
//! a height field whose surface is an expression ([`Layer::HeightField`], [`Expr`]). The first
//! layer that holds a point owns it, as the world's pieces always did. A recipe is bounded
//! ([`MAX_RECIPE_LAYERS`], [`MAX_EXPRESSION_DEPTH`], [`MAX_EXPRESSION_NODES`], row X7 of
//! `docs/slices/S25.md`), versioned ([`RECIPE_VERSION`]) and hashed ([`Recipe::hash`]).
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
//!    ([`crate::trig::sin_turns`], itself only `+ − ×`). **No platform transcendental** (`sin`,
//!    `cos`, `exp`, `ln`, `powf`, `powi`, `hypot`, …): Rust documents their last bits as able to
//!    differ between platforms and versions. The source check [`banned_calls`] refuses them in
//!    this module (`generators_call_no_transcendentals`).
//! 3. **Positions from integer cell indices.** A vertex of the chunk lattice is
//!    `origin + pitch × (32·key + i)` with the index an `i64` ([`vertex_coordinate`]), so the two
//!    chunks that share a face compute the same number for the same vertex. A position built from
//!    the chunk's own corner (`corner + pitch × i`, [`chunk_local_coordinate`]) rounds differently
//!    in each and the face disagrees. The voxeliser's own sample points are made from the chunk's
//!    corner (`Grid::coordinate`); they are exact, and so equal in every chunk, whenever the
//!    grid's origin and pitch are dyadic (`2⁻ᵏ` m, [`is_dyadic`]); for any other pitch each
//!    chunk is still the same bits on every platform, which is what the determinism rows hold.
//!
//! Frames and units: the world's frame (x east, y north, z up), metres; a height field's
//! expression is a height in metres of a point `(x, y)`; materials are the world's indices.
//!
//! Not here: the compressed form of a chunk (TASK-S24-06), the saved delta (TASK-S24-07), the
//! mass-consistent levels of detail (TASK-S24-08), the Minecraft-style stages (TASK-S24-09).
//! Those stages are further layers and expressions on this format.

use crate::Vec3;
use crate::density::{fade, hash3};
use crate::trig::sin_turns;
use crate::voxel::shape::Cover;
use crate::voxel::world::{
    CHUNK_SIDE, Chunk, ChunkKey, HeightField, MAX_MATERIALS, Piece, Solid, WorldGrid, height_field_cover,
    voxelise_chunk,
};
use crate::voxel::{Aabb, VoxelError};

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
/// Vertices along each side of a chunk's lattice: `32 + 1`, the last shared with the neighbour.
pub const FACE_VERTICES: usize = CHUNK_SIDE as usize + 1;

/// A height as a function of horizontal position, as data. Every node has a range and a slope
/// bound ([`Self::range`], [`Self::slope`]) so a layer's `cover` can say Inside, Outside or Mixed
/// without sampling every cell (`docs/research/worlds.md` §1).
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    /// A constant, metres (or a dimensionless factor).
    Const(f64),
    /// Value noise on a lattice of spacing `2^spacing_log2` metres through the origin, in
    /// `[−amplitude, amplitude]` (integer-hashed lattice values blended by Perlin's quintic
    /// fade; [`value_noise_2d`]). `salt` separates two noises of one recipe.
    Value {
        /// Base-2 logarithm of the lattice spacing, metres: [`MIN_SPACING_LOG2`] to [`MAX_SPACING_LOG2`].
        spacing_log2: i32,
        /// The noise's largest magnitude, metres.
        amplitude: f64,
        /// Keys the lattice values, with the recipe's seed. 0 uses the seed itself.
        salt: u32,
    },
    /// Three octaves of crossed sines of wavelengths `wavelength`, half and a quarter of it, in
    /// `[−1, 1]`: the rolling hills of the first terrain (`Terrain`, which this is bit for bit),
    /// with the portable sine. Phases from the keyed seed.
    Sines {
        /// The longest wavelength, metres; positive.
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
/// the phases `p` (turns) from `seed`. The portable sine of an angle in turns.
#[must_use]
pub fn sines(x: f64, y: f64, wavelength: f64, seed: u64) -> f64 {
    let mut sum = 0.0;
    for (o, weight) in OCTAVES.iter().enumerate() {
        let k = f64::from(1u32 << o) / wavelength;
        let (px, py) = (unit_from(seed, 2 * o as u64), unit_from(seed, 2 * o as u64 + 1));
        sum += weight * sin_turns(x * f64::from(1u32 << o) / wavelength + px) * sin_turns(y * k + py);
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
    #[must_use]
    pub fn range(&self) -> (f64, f64) {
        match self {
            Self::Const(v) => (*v, *v),
            Self::Value { amplitude, .. } => (-amplitude.abs(), amplitude.abs()),
            Self::Sines { .. } => (-1.0, 1.0),
            Self::Add(a, b) => {
                let ((al, ah), (bl, bh)) = (a.range(), b.range());
                (al + bl, ah + bh)
            }
            Self::Mul(a, b) => {
                let ((al, ah), (bl, bh)) = (a.range(), b.range());
                let p = [al * bl, al * bh, ah * bl, ah * bh];
                (
                    p.iter().copied().fold(f64::INFINITY, f64::min),
                    p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                )
            }
            Self::Min(a, b) => {
                let ((al, ah), (bl, bh)) = (a.range(), b.range());
                (al.min(bl), ah.min(bh))
            }
            Self::Max(a, b) => {
                let ((al, ah), (bl, bh)) = (a.range(), b.range());
                (al.max(bl), ah.max(bh))
            }
            Self::Abs(a) => {
                let (l, h) = a.range();
                if l >= 0.0 {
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
                std::f64::consts::SQRT_2 * VALUE_SLOPE * amplitude.abs() * exp2i(-spacing_log2)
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

    /// The nodes of the expression, and its depth (a leaf is depth 1).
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
    /// The depth is checked before recursing into a child, so a tree built too deep is refused
    /// at [`MAX_EXPRESSION_DEPTH`] and never walked to its end. (Building one has already used
    /// the stack; a reader of untrusted files must bound its own nesting, as the scene loader
    /// does.)
    ///
    /// # Errors
    /// When it nests deeper than [`MAX_EXPRESSION_DEPTH`], has more than [`MAX_EXPRESSION_NODES`]
    /// nodes, or a number is not finite or out of range.
    pub fn validate(&self, at: &str) -> Result<(), VoxelError> {
        self.validate_at(at, 1)?;
        let (nodes, _) = self.size();
        if nodes > MAX_EXPRESSION_NODES {
            return Err(VoxelError(format!("{at}: {nodes} nodes; at most {MAX_EXPRESSION_NODES}")));
        }
        Ok(())
    }

    fn validate_at(&self, at: &str, depth: usize) -> Result<(), VoxelError> {
        if depth > MAX_EXPRESSION_DEPTH {
            return Err(VoxelError(format!("{at}: nests deeper than {MAX_EXPRESSION_DEPTH}")));
        }
        match self {
            Self::Const(v) if !v.is_finite() => Err(VoxelError(format!("{at}: constant {v} is not finite"))),
            Self::Value { spacing_log2, amplitude, .. } => {
                if !(MIN_SPACING_LOG2..=MAX_SPACING_LOG2).contains(spacing_log2) {
                    return Err(VoxelError(format!(
                        "{at}: spacing_log2 {spacing_log2} must be from {MIN_SPACING_LOG2} to {MAX_SPACING_LOG2}"
                    )));
                }
                if !amplitude.is_finite() {
                    return Err(VoxelError(format!("{at}: amplitude {amplitude} is not finite")));
                }
                Ok(())
            }
            Self::Sines { wavelength, .. }
                if !(wavelength.is_finite() && *wavelength > 0.0 && *wavelength < 1e12) =>
            {
                Err(VoxelError(format!("{at}: wavelength {wavelength} m must be positive and below 1e12")))
            }
            Self::Const(_) | Self::Sines { .. } => Ok(()),
            Self::Add(a, b) | Self::Mul(a, b) | Self::Min(a, b) | Self::Max(a, b) => {
                a.validate_at(at, depth + 1)?;
                b.validate_at(at, depth + 1)
            }
            Self::Abs(a) => a.validate_at(at, depth + 1),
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
}

impl Recipe {
    /// Checks every bound and number.
    ///
    /// # Errors
    /// When there are more than [`MAX_RECIPE_LAYERS`] layers, a material is not below
    /// [`MAX_MATERIALS`], a box or rectangle is empty or not finite, a height field's underside
    /// is not below the lowest its surface can be, or an expression is out of bounds.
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
                Layer::HeightField { material, lo, hi, bottom, height } => {
                    check_material(&at, *material)?;
                    check_box(&at, lo.iter().chain(hi.iter()).chain([bottom]))?;
                    if !(lo[0] < hi[0] && lo[1] < hi[1]) {
                        return Err(VoxelError(format!("{at}: lo {lo:?} must be south-west of hi {hi:?}")));
                    }
                    height.validate(&format!("{at}.height"))?;
                    let lowest = height.range().0;
                    if *bottom >= lowest {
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

    /// The recipe of one `Terrain`'s hills: the rectangle's surface `level + relief·sines`, the
    /// recipe's seed the terrain's (salt 0), so the same bits as the `Terrain` solid.
    #[must_use]
    pub fn of_terrain(t: &crate::voxel::world::Terrain, material: u8) -> Self {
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

// ---------------------------------------------------------------------------------------------
// Layers as solids.

/// One layer made into a [`Solid`], with the recipe's seed.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSolid {
    layer: Layer,
    seed: u64,
    range: (f64, f64),
    slope: f64,
}

impl LayerSolid {
    /// The layer `layer` of a recipe with seed `seed`.
    #[must_use]
    pub fn new(layer: Layer, seed: u64) -> Self {
        let (range, slope) = match &layer {
            Layer::Slab { .. } => ((0.0, 0.0), 0.0),
            Layer::HeightField { height, .. } => (height.range(), height.slope()),
        };
        Self { layer, seed, range, slope }
    }

    /// The layer's surface height at `(x, y)`, metres; `None` for a slab.
    #[must_use]
    pub fn height(&self, x: f64, y: f64) -> Option<f64> {
        match &self.layer {
            Layer::Slab { .. } => None,
            Layer::HeightField { height, .. } => Some(height.eval(x, y, self.seed)),
        }
    }

    /// The world material.
    #[must_use]
    pub fn material(&self) -> u8 {
        match &self.layer {
            Layer::Slab { material, .. } | Layer::HeightField { material, .. } => *material,
        }
    }
}

impl Solid for LayerSolid {
    fn bounds(&self) -> Aabb {
        match &self.layer {
            Layer::Slab { lo, hi, .. } => Aabb::new(Vec3::from_array(*lo), Vec3::from_array(*hi)),
            Layer::HeightField { lo, hi, bottom, .. } => {
                Aabb::new(Vec3::new(lo[0], lo[1], *bottom), Vec3::new(hi[0], hi[1], self.range.1))
            }
        }
    }

    fn contains(&self, p: Vec3) -> bool {
        match &self.layer {
            Layer::Slab { lo, hi, .. } => {
                (0..3).all(|a| p.to_array()[a] >= lo[a] && p.to_array()[a] <= hi[a])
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
            Layer::HeightField { lo, hi, bottom, height, .. } => {
                let amplitude = self.range.0.abs().max(self.range.1.abs());
                height_field_cover(
                    b,
                    &HeightField {
                        lo: *lo,
                        hi: *hi,
                        bottom: *bottom,
                        top: self.range.1,
                        slope: self.slope,
                        amplitude,
                    },
                    |x, y| height.eval(x, y, self.seed),
                )
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Generating chunks.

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

    /// The layers as the world's pieces ([`Piece`]), for the voxeliser or a world built beside
    /// other pieces.
    #[must_use]
    pub fn pieces(&self) -> Vec<Piece<'_>> {
        self.solids.iter().map(|s| Piece { solid: s, material: s.material() }).collect()
    }

    /// Chunk `key` on `grid`: a pure function of the recipe, the grid and the key. `None` when it
    /// holds nothing.
    ///
    /// # Errors
    /// As [`voxelise_chunk`].
    pub fn chunk(&self, grid: &WorldGrid, key: ChunkKey) -> Result<Option<Chunk>, VoxelError> {
        voxelise_chunk(&self.pieces(), grid, key)
    }

    /// The surface heights of height-field layer `layer` at the `33 × 33` vertices of chunk
    /// `key`'s horizontal footprint, x fastest, metres. Each vertex's position is
    /// [`vertex_coordinate`] of its global integer index, so the vertices a chunk shares with its
    /// neighbours (the last row and column are the next chunk's first) are the same bits in both.
    /// `None` when `layer` is not a height field.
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
// The lint: no platform transcendental in a generator.

/// The functions a generator may not call: Rust documents their last bits as non-deterministic
/// across platforms and versions (`f64` docs, "Unspecified precision"). `sqrt`, `floor`, `abs`,
/// `min`, `max`, `mul_add` and the arithmetic operators are exactly specified and not listed.
pub const BANNED_CALLS: [&str; 26] = [
    "sin", "cos", "tan", "sin_cos", "asin", "acos", "atan", "atan2", "sinh", "cosh", "tanh", "asinh",
    "acosh", "atanh", "exp", "exp2", "exp_m1", "ln", "ln_1p", "log", "log2", "log10", "powf", "powi",
    "hypot", "cbrt",
];

/// The calls of [`BANNED_CALLS`] in Rust source `source`: `(line, name)`, 1-based lines. Comments
/// and string literals are not code and are skipped. A call is `.name(` (a method) or `::name(` (a
/// path), anything else (a variable `sin`, a function `fn sin_turns`) is not.
#[must_use]
pub fn banned_calls(source: &str) -> Vec<(usize, &'static str)> {
    let mut found = Vec::new();
    let mut in_block = false;
    for (n, line) in source.lines().enumerate() {
        let code = strip_line(line, &mut in_block);
        for name in BANNED_CALLS {
            for needle in [format!(".{name}("), format!("::{name}("), format!(".{name}::<")] {
                if code.contains(&needle) {
                    found.push((n + 1, name));
                }
            }
        }
    }
    found
}

/// `line` without comments and the insides of string literals; `in_block` carries `/* */`.
fn strip_line(line: &str, in_block: &mut bool) -> String {
    let mut out = String::new();
    let bytes: Vec<char> = line.chars().collect();
    let mut i = 0;
    let mut in_string = false;
    while i < bytes.len() {
        let c = bytes[i];
        let next = bytes.get(i + 1).copied();
        if *in_block {
            if c == '*' && next == Some('/') {
                *in_block = false;
                i += 1;
            }
        } else if in_string {
            if c == '\\' {
                i += 1;
            } else if c == '"' {
                in_string = false;
            }
        } else if c == '/' && next == Some('/') {
            break;
        } else if c == '/' && next == Some('*') {
            *in_block = true;
            i += 1;
        } else if c == '"' {
            in_string = true;
        } else {
            out.push(c);
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests;
