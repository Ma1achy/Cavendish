//! Density as a function of position (TASK-S6-07, `docs/slices/S6.md` §2 "Density functions").
//!
//! A material may carry a **field**: its density is `ρ(x) = density + field(x)`, kg/m³, with `x`
//! in metres in the frame of the body (or world piece) it is in, so a body's density does not
//! change when it moves. The field is data ([`DensityField`]): polynomials, improved Perlin and
//! value noise, an integer hash, piecewise values along an axis, a sampled 3-D texture, and sums
//! and products of these. Any other function a Rust caller has can be integrated through the
//! [`Field`] trait.
//!
//! **How it is read.** Not point by point: each leaf of a voxel tree gets the exact mass moments
//! of the density over its cell, to third order ([`Moments`]), once, when the tree is built
//! (`docs/research/s6-density-and-skinning.md` §2, §6 — "[D]" below). The forward model then reads
//! those moments (`voxel::kernel::TreeBody`), so it never evaluates the field.
//!
//! - **Piecewise polynomials are integrated exactly.** Every kind of [`DensityField`] is a
//!   polynomial on the boxes between known planes: a polynomial everywhere (degree ≤ 3); improved
//!   noise between its lattice planes (degree ≤ 6 an axis, [D] B1), value noise (≤ 5); a hash and
//!   piecewise values (constant); a texture between its texel planes (trilinear, 1). A box is
//!   split at those planes and each part integrated by an `n`-point Gauss–Legendre rule an axis
//!   with `n = ⌈(d + 4)/2⌉`, exact for the moments to third order (degree `d + 3 ≤ 2n − 1`, DLMF
//!   §3.5(v)). A sum takes the planes of all its terms and the largest degree, a product the
//!   planes of all and the sum of the degrees. So the moments are exact to rounding: [`Exactness::Exact`].
//! - **A cut cell** (a convex polyhedron, or a signed sum of them) is split the same way by
//!   clipping, cut into tetrahedra, and each integrated by the collapsed (Duffy) product rule,
//!   which is exact for a polynomial of total degree `D` with `n = ⌈(D + 3)/2⌉` an axis.
//! - **Anything else** is integrated by the `n`-point rule against the `(n + 2)`-point one. A
//!   [`Field`] with no structure is accepted where they agree within the cell's share
//!   ([`ADAPTIVE_SHARE`] of its mass, each moment against its own scale), otherwise the cell is
//!   bisected, at most [`MAX_DENSITY_BISECTIONS`] times. A field whose planes are too many for one
//!   cell (past [`MAX_CELL_PIECES`]: noise far finer than the pitch, which mostly averages out) is
//!   estimated once, without bisecting. The difference is the cell's error
//!   estimate, and the worst one goes into the [`DensityLedger`]. [`gauss_legendre_bound`] is the
//!   DLMF 3.5.19 bound for a field whose derivatives are known (a band-limited field, D7).
//!
//! **Determinism.** The noise and the hash use integer hashing (splitmix64's finaliser) and only
//! `floor`, `+`, `−`, `×` in `f64` ([D] §3), with no fused multiply-add. The quadrature rules'
//! nodes are found by Newton's method from a guess made by a series (no platform cosine), so a
//! body's mass is the same bits on every platform. [`noise_digest`] pins it (D5).
//!
//! Units: kg/m³ for densities and fields, metres for positions (the body's frame), kilograms and
//! metres for moments. Not for: a field evaluated on the GPU (it never is); a field that makes a
//! cell's mass negative (refused, [`DensityError`]).

use std::sync::OnceLock;

use crate::Vec3;
use crate::voxel::cut::{Convex, Raw};
use crate::voxel::{Aabb, Moments, VoxTree, morton};

#[cfg(test)]
mod tests;

/// The most terms a field may have, counting every node of its tree of sums and products.
pub const MAX_DENSITY_TERMS: usize = 64;
/// The most samples a texture ([`DensityField::Sampled`]) may have.
pub const MAX_TEXTURE_SAMPLES: usize = 1 << 24;
/// The most times a cell is bisected by the adaptive rule before its estimate is accepted and the
/// cell counted in the ledger ([`DensityLedger::capped`]).
pub const MAX_DENSITY_BISECTIONS: u32 = 6;
/// The most boxes one cell is split into at its field's planes for the exact rule; past it the
/// cell is read by the adaptive rule (the field is finer than the cell: it mostly averages out).
pub const MAX_CELL_PIECES: usize = 4096;
/// The highest total degree of a [`DensityField::Polynomial`].
pub const MAX_POLYNOMIAL_DEGREE: u32 = 3;
/// The adaptive rule's acceptance, relative: `|Q_n − Q_{n+2}|` of each moment against the cell's
/// `|mass| × side^order` (and, for the mass, against the cell's mass at its base density).
pub const ADAPTIVE_SHARE: f64 = 1e-12;
/// The points an axis of the adaptive rule: `n` against `n + 2`.
pub const ADAPTIVE_POINTS: usize = 5;
/// The most field evaluations one tree's grading may make: past it the grading is refused before
/// it finishes (about 30 s at 15 ns an evaluation).
pub const MAX_DENSITY_WORK: u64 = 2_000_000_000;

/// Why a field or a grading was refused, in words that name what is at fault.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DensityError(pub String);

impl std::fmt::Display for DensityError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DensityError {}

/// Which lattice noise ([`DensityField::Noise`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseKind {
    /// Perlin's improved noise (Perlin 2002): the fade `6t⁵ − 15t⁴ + 10t³` and the twelve
    /// cube-edge gradients chosen by [`hash3`] mod 12, in −1 to 1 roughly; degree 6 an axis in a
    /// lattice cell.
    Perlin,
    /// Value noise: a value in [−1, 1) at each lattice point from [`hash3`], blended by the same
    /// fade; degree 5 an axis in a lattice cell.
    Value,
}

/// A density field as data: what is added to a material's density, kg/m³, at a point of the
/// body's frame (metres). Built by `cav_sim::materials` from a scene's file; checked by
/// [`DensityField::validate`] before it is integrated.
#[derive(Clone, Debug, PartialEq)]
pub enum DensityField {
    /// `Σ c · x^a y^b z^c`: each term its powers (total at most [`MAX_POLYNOMIAL_DEGREE`]) and its
    /// coefficient, kg/m^(3 + a + b + c).
    Polynomial(Vec<([u8; 3], f64)>),
    /// `amplitude × noise(x / wavelength)`: lattice planes every `wavelength` metres along each
    /// axis, through the origin. `seed` keys the hash.
    Noise {
        /// Which noise.
        kind: NoiseKind,
        /// The lattice's spacing, metres.
        wavelength: f64,
        /// kg/m³.
        amplitude: f64,
        /// Keys the lattice's values.
        seed: u64,
    },
    /// `amplitude × (2u − 1)`, `u` in [0, 1) from [`hash3`] of the cell of side `cell` metres the
    /// point is in: constant on each cell of a lattice through the origin.
    Hash {
        /// The cell's side, metres.
        cell: f64,
        /// kg/m³.
        amplitude: f64,
        /// Keys the values.
        seed: u64,
    },
    /// Constant pieces along one axis (0, 1, 2 for x, y, z): `values[0]` below `breaks[0]`,
    /// `values[i]` from `breaks[i − 1]` up to `breaks[i]`, the last above the last break; breaks
    /// rising, metres; values kg/m³. One more value than breaks.
    Piecewise {
        /// 0, 1 or 2.
        axis: u8,
        /// Metres, strictly rising.
        breaks: Vec<f64>,
        /// kg/m³.
        values: Vec<f64>,
    },
    /// A sampled texture: `values[i + nx (j + ny k)]` at `origin + pitch (i, j, k)`, blended
    /// trilinearly between samples, 0 outside the box of its samples. kg/m³.
    Sampled {
        /// The first sample's place, metres.
        origin: Vec3,
        /// Metres between samples.
        pitch: f64,
        /// Samples along x, y and z, at least 2 each.
        dims: [u32; 3],
        /// kg/m³, x fastest.
        values: Vec<f64>,
    },
    /// The terms added.
    Sum(Vec<DensityField>),
    /// The terms multiplied (each kg/m³ as a number: the product is read as kg/m³).
    Product(Vec<DensityField>),
}

/// A function of position the integrator can take: [`DensityField`] is one; a test or a caller with
/// a function of its own (an expression, a closed form) is another.
pub trait Field: Sync {
    /// The field at `p` (metres, the body's frame), kg/m³.
    fn at(&self, p: Vec3) -> f64;
    /// Its degree along each axis on each box between its planes, if it is a polynomial there;
    /// `None` when it is not (it is then integrated by the adaptive rule).
    fn degree(&self) -> Option<[u32; 3]>;
    /// Pushes onto `out` the planes `x_axis = c` strictly inside `(lo, hi)` where it is not one
    /// polynomial, and returns `false` (with `out` unspecified) when there would be more than
    /// `most`.
    fn planes(&self, axis: usize, lo: f64, hi: f64, most: usize, out: &mut Vec<f64>) -> bool;
    /// A range `(least, greatest)` that encloses the field over the box `lo..hi` (metres, the
    /// body's frame), kg/m³: sound, not tight (an interval bound). `None` (the default) where the
    /// field gives none; the check that the density stays above 0 is then of its quadrature nodes
    /// and the cell's corners only, which cannot see a dip between them.
    fn range(&self, lo: Vec3, hi: Vec3) -> Option<(f64, f64)> {
        let _ = (lo, hi);
        None
    }
    /// Bounds on the field and its first and second derivatives over the box `lo..hi` ([`Jet`]):
    /// what a graded leaf's residual is bounded by ([`Graded::residual`]). `None` (the default)
    /// where the field gives none (a step across the box has no second derivative); the residual is
    /// then bounded by the leaf's mass alone, which does not shrink with the curvature.
    fn jet(&self, lo: Vec3, hi: Vec3) -> Option<Jet> {
        let _ = (lo, hi);
        None
    }
}

/// Bounds over a box on a field and its derivatives, in the field's own units and metres: the
/// largest `|f|` (kg/m³), each `|∂f/∂x_a|` (kg/m⁴) and each `|∂²f/∂x_a∂x_b|` (kg/m⁵).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Jet {
    /// `max |f|`, kg/m³.
    pub value: f64,
    /// `max |∂_a f|` for each axis `a`, kg/m⁴.
    pub gradient: [f64; 3],
    /// `max |∂_a ∂_b f|` for each pair of axes, kg/m⁵ (symmetric).
    pub hessian: [[f64; 3]; 3],
}

impl Jet {
    /// A jet with the same bound on every derivative of each order.
    fn uniform(value: f64, gradient: f64, hessian: f64) -> Self {
        Self { value, gradient: [gradient; 3], hessian: [[hessian; 3]; 3] }
    }

    /// The jet of a sum.
    fn plus(self, o: Self) -> Self {
        Self {
            value: self.value + o.value,
            gradient: std::array::from_fn(|a| self.gradient[a] + o.gradient[a]),
            hessian: std::array::from_fn(|a| std::array::from_fn(|b| self.hessian[a][b] + o.hessian[a][b])),
        }
    }

    /// The jet of a product (Leibniz's rule, entry by entry).
    fn times(self, o: Self) -> Self {
        Self {
            value: self.value * o.value,
            gradient: std::array::from_fn(|a| self.gradient[a] * o.value + self.value * o.gradient[a]),
            hessian: std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    self.hessian[a][b] * o.value
                        + self.gradient[a] * o.gradient[b]
                        + self.gradient[b] * o.gradient[a]
                        + self.value * o.hessian[a][b]
                })
            }),
        }
    }
}

/// Bounds on improved noise `n(x/λ)` in lattice units: `|n|`, each `|∂n|` and each `|∂²n|`, the
/// worst gradient assignment's supremum over a cell on a 61-point grid, rounded up by 5 %
/// (`docs/slices/S6/TASK-S6-07-fix-report.md`, I-1: 4.886, 22.06). Value noise: 3.75 and 14.06
/// from the weights' derivatives alone (`|v| ≤ 1`).
const PERLIN_JET: (f64, f64, f64) = (PERLIN_RANGE, 5.13, 23.2);
/// See [`PERLIN_JET`].
const VALUE_JET: (f64, f64, f64) = (1.0, 3.94, 14.8);

impl DensityField {
    /// How many terms it has, counting the sums and products.
    #[must_use]
    pub fn terms(&self) -> usize {
        match self {
            Self::Sum(t) | Self::Product(t) => 1 + t.iter().map(Self::terms).sum::<usize>(),
            _ => 1,
        }
    }

    /// Checks every number and size, under `at` (`materials[2].field`).
    ///
    /// # Errors
    /// The first thing out of range, by its path.
    pub fn validate(&self, at: &str) -> Result<(), DensityError> {
        let terms = self.terms();
        if terms > MAX_DENSITY_TERMS {
            return Err(DensityError(format!("{at}: {terms} terms is more than {MAX_DENSITY_TERMS}")));
        }
        self.check(at)
    }

    fn check(&self, at: &str) -> Result<(), DensityError> {
        let finite = |name: &str, v: f64| {
            if v.is_finite() {
                Ok(())
            } else {
                Err(DensityError(format!("{at}.{name}: {v} is not a number")))
            }
        };
        // A lattice spacing: positive, and not so fine that a coordinate of a kilometre over it
        // passes 2⁵² (where `floor` and the cast to an integer stop being exact).
        let spacing = |name: &str, v: f64| {
            if v.is_finite() && v >= 1e-9 {
                Ok(())
            } else {
                Err(DensityError(format!("{at}.{name}: {v} m must be at least 1e-9 m")))
            }
        };
        match self {
            Self::Polynomial(terms) => {
                for (n, (powers, c)) in terms.iter().enumerate() {
                    let degree: u32 = powers.iter().map(|p| u32::from(*p)).sum();
                    if degree > MAX_POLYNOMIAL_DEGREE {
                        return Err(DensityError(format!(
                            "{at}[{n}]: degree {degree} is more than {MAX_POLYNOMIAL_DEGREE}"
                        )));
                    }
                    finite(&format!("[{n}]"), *c)?;
                }
                Ok(())
            }
            Self::Noise { wavelength, amplitude, .. } => {
                spacing("wavelength", *wavelength)?;
                finite("amplitude", *amplitude)
            }
            Self::Hash { cell, amplitude, .. } => {
                spacing("cell", *cell)?;
                finite("amplitude", *amplitude)
            }
            Self::Piecewise { axis, breaks, values } => {
                if *axis > 2 {
                    return Err(DensityError(format!("{at}.axis: {axis} is not 0, 1 or 2")));
                }
                if values.len() != breaks.len() + 1 {
                    return Err(DensityError(format!(
                        "{at}.values: {} values for {} breaks: one more value than breaks",
                        values.len(),
                        breaks.len()
                    )));
                }
                if breaks.len() > MAX_TEXTURE_SAMPLES {
                    return Err(DensityError(format!("{at}.breaks: more than {MAX_TEXTURE_SAMPLES}")));
                }
                if !breaks.iter().all(|b| b.is_finite()) || breaks.windows(2).any(|w| w[1] <= w[0]) {
                    return Err(DensityError(format!("{at}.breaks: must be numbers, strictly rising")));
                }
                values.iter().try_for_each(|v| finite("values", *v))
            }
            Self::Sampled { origin, pitch, dims, values } => {
                spacing("pitch", *pitch)?;
                if !origin.to_array().iter().all(|c| c.is_finite()) {
                    return Err(DensityError(format!("{at}.origin: not a point")));
                }
                if dims.iter().any(|d| *d < 2) {
                    return Err(DensityError(format!("{at}.dims: {dims:?}: at least 2 samples an axis")));
                }
                let count = dims.iter().map(|d| *d as usize).product::<usize>();
                if count > MAX_TEXTURE_SAMPLES {
                    return Err(DensityError(format!(
                        "{at}.dims: {count} samples is more than {MAX_TEXTURE_SAMPLES}"
                    )));
                }
                if values.len() != count {
                    return Err(DensityError(format!(
                        "{at}.values: {} values for {dims:?} = {count} samples",
                        values.len()
                    )));
                }
                values.iter().try_for_each(|v| finite("values", *v))
            }
            Self::Sum(terms) | Self::Product(terms) => {
                if terms.is_empty() {
                    return Err(DensityError(format!("{at}: a sum or a product needs a term")));
                }
                terms.iter().enumerate().try_for_each(|(n, t)| t.check(&format!("{at}[{n}]")))
            }
        }
    }

    /// The field's linear part when it is a polynomial of degree at most 1: `(value at the origin,
    /// gradient)`, kg/m³ and kg/m⁴. What the linear closed form reads near.
    #[must_use]
    pub fn linear(&self) -> Option<(f64, Vec3)> {
        let Self::Polynomial(terms) = self else { return None };
        let (mut a, mut g) = (0.0, [0.0; 3]);
        for (powers, c) in terms {
            match powers {
                [0, 0, 0] => a += c,
                [1, 0, 0] => g[0] += c,
                [0, 1, 0] => g[1] += c,
                [0, 0, 1] => g[2] += c,
                _ => return None,
            }
        }
        Some((a, Vec3::from_array(g)))
    }
}

/// `x^p` by repeated multiplication (no platform `powi`).
fn power(x: f64, p: u8) -> f64 {
    let mut out = 1.0;
    for _ in 0..p {
        out *= x;
    }
    out
}

/// The lattice index of `x`: `floor(x)` as an integer. Exact for `|x| < 2⁵²`, which
/// [`DensityField::validate`]'s least spacing keeps for any body under 4,000 km; beyond, the
/// index saturates (never a wrong cast silently: it is the same bits everywhere).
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

/// A 64-bit integer mix of a lattice point (splitmix64's finaliser on a weighted sum), as
/// `docs/research/s6-density-and-skinning/density_bench.py`'s `hash3`: integers only, so the
/// same on every platform.
#[must_use]
pub fn hash3(i: i64, j: i64, k: i64, seed: u64) -> u64 {
    let mut z = (i as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add((j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add((k as u64).wrapping_mul(0x1656_67B1_9E37_79F9))
        .wrapping_add(seed);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Perlin's interpolant `6t⁵ − 15t⁴ + 10t³`, in Horner's form (its bits are pinned by D5).
#[must_use]
pub fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// The twelve cube-edge gradients of improved noise.
const GRADS: [[f64; 3]; 12] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
];

/// Improved noise at `(x, y, z)` in lattice units, keyed by `seed`: the port of
/// `density_bench.py`'s `noise()` (its seed 0), operation for operation, so that its bits are the
/// script's ([`noise_digest`]).
#[must_use]
pub fn perlin(x: f64, y: f64, z: f64, seed: u64) -> f64 {
    perlin_by(x, y, z, seed, fade)
}

/// [`perlin`] with the fade `fade` (a test's control: the fade term by term changes the bits).
fn perlin_by(x: f64, y: f64, z: f64, seed: u64, fade: fn(f64) -> f64) -> f64 {
    let (i, j, k) = (lattice(x), lattice(y), lattice(z));
    let (u, v, w) = (x - x.floor(), y - y.floor(), z - z.floor());
    let (fu, fv, fw) = (fade(u), fade(v), fade(w));
    let mut acc = 0.0;
    for corner in 0..8u32 {
        let (di, dj, dk) = (i64::from(corner >> 2 & 1), i64::from(corner >> 1 & 1), i64::from(corner & 1));
        let g =
            GRADS[(hash3(i.wrapping_add(di), j.wrapping_add(dj), k.wrapping_add(dk), seed) % 12) as usize];
        let dot = g[0] * (u - di as f64) + g[1] * (v - dj as f64) + g[2] * (w - dk as f64);
        let wt = (if di == 1 { fu } else { 1.0 - fu })
            * (if dj == 1 { fv } else { 1.0 - fv })
            * (if dk == 1 { fw } else { 1.0 - fw });
        acc += wt * dot;
    }
    acc
}

/// A lattice point's value in [−1, 1): the top 53 bits of [`hash3`] as a fraction, doubled, less 1.
fn lattice_value(i: i64, j: i64, k: i64, seed: u64) -> f64 {
    (hash3(i, j, k, seed) >> 11) as f64 * (2.0 / 9_007_199_254_740_992.0) - 1.0
}

/// Value noise at `(x, y, z)` in lattice units: the eight corners' [`lattice_value`]s blended by
/// [`fade`] along each axis.
#[must_use]
pub fn value_noise(x: f64, y: f64, z: f64, seed: u64) -> f64 {
    let (i, j, k) = (lattice(x), lattice(y), lattice(z));
    let (fu, fv, fw) = (fade(x - x.floor()), fade(y - y.floor()), fade(z - z.floor()));
    let mut acc = 0.0;
    for corner in 0..8u32 {
        let (di, dj, dk) = (i64::from(corner >> 2 & 1), i64::from(corner >> 1 & 1), i64::from(corner & 1));
        let wt = (if di == 1 { fu } else { 1.0 - fu })
            * (if dj == 1 { fv } else { 1.0 - fv })
            * (if dk == 1 { fw } else { 1.0 - fw });
        acc += wt * lattice_value(i.wrapping_add(di), j.wrapping_add(dj), k.wrapping_add(dk), seed);
    }
    acc
}

/// [D]'s B2 points: improved noise (seed 0) at 4,096 stated points, each value's little-endian
/// bytes in order: what [`noise_digest`] hashes (D5).
#[must_use]
pub fn noise_digest_bytes() -> Vec<u8> {
    noise_digest_bytes_by(fade)
}

fn noise_digest_bytes_by(fade: fn(f64) -> f64) -> Vec<u8> {
    let mut out = Vec::with_capacity(4096 * 8);
    for a in 0..4096 {
        let a = f64::from(a);
        let (x, y, z) = (-37.25 + a * 0.0371, 11.5 - a * 0.0213, 1e3 + a * 0.0157);
        out.extend_from_slice(&perlin_by(x, y, z, 0, fade).to_le_bytes());
    }
    out
}

/// The SHA-256 of [`noise_digest_bytes`], hex: [D] B2's golden value is
/// `716059ddfb2c41a728818d58c93dbb4c5bd040582d5c082e7d711045b303319e`.
#[must_use]
pub fn noise_digest() -> String {
    sha256_hex(&noise_digest_bytes())
}

/// SHA-256 (FIPS 180-4) of `data`, as lower-case hex: small, so that the core needs no crate for
/// its determinism check.
#[must_use]
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut message = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&bits.to_be_bytes());
    for block in message.chunks(64) {
        let mut w = [0u32; 64];
        for t in 0..16 {
            w[t] = u32::from_be_bytes([block[4 * t], block[4 * t + 1], block[4 * t + 2], block[4 * t + 3]]);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16].wrapping_add(s0).wrapping_add(w[t - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[t]).wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// Pushes the planes `c = k·step` (integer `k`) strictly inside `(lo, hi)`, or returns `false`
/// when they would be more than `most`.
fn lattice_planes(step: f64, lo: f64, hi: f64, most: usize, out: &mut Vec<f64>) -> bool {
    let (first, last) = ((lo / step).floor() + 1.0, (hi / step).ceil() - 1.0);
    if last - first + 1.0 > most as f64 {
        return false;
    }
    let mut k = first;
    while k <= last {
        let c = k * step;
        if c > lo && c < hi {
            out.push(c);
        }
        k += 1.0;
    }
    true
}

impl Field for DensityField {
    fn at(&self, p: Vec3) -> f64 {
        match self {
            Self::Polynomial(terms) => {
                terms.iter().map(|([a, b, c], k)| k * power(p.x, *a) * power(p.y, *b) * power(p.z, *c)).sum()
            }
            Self::Noise { kind, wavelength, amplitude, seed } => {
                let (x, y, z) = (p.x / wavelength, p.y / wavelength, p.z / wavelength);
                amplitude
                    * match kind {
                        NoiseKind::Perlin => perlin(x, y, z, *seed),
                        NoiseKind::Value => value_noise(x, y, z, *seed),
                    }
            }
            Self::Hash { cell, amplitude, seed } => {
                let (i, j, k) = (lattice(p.x / cell), lattice(p.y / cell), lattice(p.z / cell));
                amplitude * lattice_value(i, j, k, *seed)
            }
            Self::Piecewise { axis, breaks, values } => {
                let c = p.to_array()[usize::from(*axis)];
                values[breaks.partition_point(|b| *b <= c)]
            }
            Self::Sampled { origin, pitch, dims, values } => {
                let q = ((p - *origin) * (1.0 / pitch)).to_array();
                let mut base = [0usize; 3];
                let mut frac = [0.0; 3];
                for a in 0..3 {
                    let top = f64::from(dims[a] - 1);
                    if !(q[a] >= 0.0 && q[a] <= top) {
                        return 0.0;
                    }
                    let f = q[a].floor().min(top - 1.0);
                    base[a] = f as usize;
                    frac[a] = q[a] - f;
                }
                let (nx, ny) = (dims[0] as usize, dims[1] as usize);
                let mut acc = 0.0;
                for corner in 0..8usize {
                    let d = [corner & 1, corner >> 1 & 1, corner >> 2 & 1];
                    let mut wt = 1.0;
                    for a in 0..3 {
                        wt *= if d[a] == 1 { frac[a] } else { 1.0 - frac[a] };
                    }
                    acc += wt * values[(base[0] + d[0]) + nx * ((base[1] + d[1]) + ny * (base[2] + d[2]))];
                }
                acc
            }
            Self::Sum(terms) => terms.iter().map(|t| t.at(p)).sum(),
            Self::Product(terms) => terms.iter().map(|t| t.at(p)).product(),
        }
    }

    fn degree(&self) -> Option<[u32; 3]> {
        Some(match self {
            Self::Polynomial(terms) => {
                let mut d = [0u32; 3];
                for (powers, _) in terms {
                    for a in 0..3 {
                        d[a] = d[a].max(u32::from(powers[a]));
                    }
                }
                d
            }
            Self::Noise { kind: NoiseKind::Perlin, .. } => [6; 3],
            Self::Noise { kind: NoiseKind::Value, .. } => [5; 3],
            Self::Hash { .. } | Self::Piecewise { .. } => [0; 3],
            Self::Sampled { .. } => [1; 3],
            Self::Sum(terms) => {
                let mut d = [0u32; 3];
                for t in terms {
                    let e = t.degree()?;
                    for a in 0..3 {
                        d[a] = d[a].max(e[a]);
                    }
                }
                d
            }
            Self::Product(terms) => {
                let mut d = [0u32; 3];
                for t in terms {
                    let e = t.degree()?;
                    for a in 0..3 {
                        d[a] += e[a];
                    }
                }
                d
            }
        })
    }

    fn planes(&self, axis: usize, lo: f64, hi: f64, most: usize, out: &mut Vec<f64>) -> bool {
        match self {
            Self::Polynomial(_) => true,
            Self::Noise { wavelength, .. } => lattice_planes(*wavelength, lo, hi, most, out),
            Self::Hash { cell, .. } => lattice_planes(*cell, lo, hi, most, out),
            Self::Piecewise { axis: a, breaks, .. } => {
                if usize::from(*a) != axis {
                    return true;
                }
                let inside = breaks.iter().filter(|b| **b > lo && **b < hi);
                if inside.clone().count() > most {
                    return false;
                }
                out.extend(inside);
                true
            }
            Self::Sampled { origin, pitch, dims, .. } => {
                // The texel planes `o + k·pitch`, k = 0 to dims − 1 (the outer two bound the
                // texture, outside which it is 0).
                let o = origin.to_array()[axis];
                let last = f64::from(dims[axis] - 1);
                let first = ((lo - o) / pitch).floor().max(0.0);
                let end = ((hi - o) / pitch).ceil().min(last);
                if end - first + 1.0 > most as f64 {
                    return false;
                }
                let mut k = first;
                while k <= end {
                    let c = o + k * pitch;
                    if c > lo && c < hi {
                        out.push(c);
                    }
                    k += 1.0;
                }
                true
            }
            Self::Sum(terms) | Self::Product(terms) => {
                terms.iter().all(|t| t.planes(axis, lo, hi, most, out) && out.len() <= most)
            }
        }
    }

    fn jet(&self, lo: Vec3, hi: Vec3) -> Option<Jet> {
        let (l, h) = (lo.to_array(), hi.to_array());
        match self {
            Self::Polynomial(terms) => {
                let amax: [f64; 3] = std::array::from_fn(|a| l[a].abs().max(h[a].abs()));
                let entry = |d: &[usize]| -> f64 {
                    terms
                        .iter()
                        .map(|(e, c)| {
                            let mut e = *e;
                            let mut f = c.abs();
                            for &i in d {
                                if e[i] == 0 {
                                    return 0.0;
                                }
                                f *= f64::from(e[i]);
                                e[i] -= 1;
                            }
                            (0..3).fold(f, |f, a| f * power(amax[a], e[a]))
                        })
                        .sum()
                };
                Some(Jet {
                    value: entry(&[]),
                    gradient: std::array::from_fn(|a| entry(&[a])),
                    hessian: std::array::from_fn(|a| std::array::from_fn(|b| entry(&[a, b]))),
                })
            }
            Self::Noise { kind, wavelength, amplitude, .. } => {
                let (v, g, q) = match kind {
                    NoiseKind::Perlin => PERLIN_JET,
                    NoiseKind::Value => VALUE_JET,
                };
                let a = amplitude.abs();
                Some(Jet::uniform(a * v, a * g / wavelength, a * q / (wavelength * wavelength)))
            }
            Self::Hash { cell, amplitude, .. } => {
                // Constant inside one lattice cell; across a boundary it jumps.
                (0..3).all(|a| lattice(l[a] / cell) == lattice(h[a] / cell)).then_some(Jet::uniform(
                    amplitude.abs(),
                    0.0,
                    0.0,
                ))
            }
            Self::Piecewise { axis, breaks, values } => {
                let a = usize::from(*axis);
                let (first, last) =
                    (breaks.partition_point(|b| *b <= l[a]), breaks.partition_point(|b| *b <= h[a]));
                (first == last).then(|| Jet::uniform(values[first].abs(), 0.0, 0.0))
            }
            Self::Sampled { origin, pitch, dims, values } => {
                // Inside one texel (its eight samples), where the blend is trilinear.
                let (o, inv) = (origin.to_array(), 1.0 / pitch);
                let mut at = [0usize; 3];
                for a in 0..3 {
                    let top = f64::from(dims[a] - 1);
                    let (q0, q1) = ((l[a] - o[a]) * inv, (h[a] - o[a]) * inv);
                    let first = q0.floor().min(top - 1.0);
                    if !(q0 >= 0.0 && q1 <= top && q1 <= first + 1.0) {
                        return None;
                    }
                    at[a] = first as usize;
                }
                let (nx, ny) = (dims[0] as usize, dims[1] as usize);
                let (mut least, mut greatest) = (f64::INFINITY, f64::NEG_INFINITY);
                for c in 0..8usize {
                    let v = values
                        [(at[0] + (c & 1)) + nx * ((at[1] + (c >> 1 & 1)) + ny * (at[2] + (c >> 2 & 1)))];
                    least = least.min(v);
                    greatest = greatest.max(v);
                }
                let spread = greatest - least;
                Some(Jet::uniform(least.abs().max(greatest.abs()), spread * inv, 2.0 * spread * inv * inv))
            }
            Self::Sum(terms) => {
                let mut sum = Jet::uniform(0.0, 0.0, 0.0);
                for t in terms {
                    sum = sum.plus(t.jet(lo, hi)?);
                }
                Some(sum)
            }
            Self::Product(terms) => {
                let mut product = Jet { value: 1.0, ..Jet::uniform(1.0, 0.0, 0.0) };
                for t in terms {
                    product = product.times(t.jet(lo, hi)?);
                }
                Some(product)
            }
        }
    }

    fn range(&self, lo: Vec3, hi: Vec3) -> Option<(f64, f64)> {
        let (l, h) = (lo.to_array(), hi.to_array());
        match self {
            Self::Polynomial(terms) => {
                let mut sum = (0.0, 0.0);
                for ([a, b, c], k) in terms {
                    let x = interval_power(l[0], h[0], *a);
                    let y = interval_power(l[1], h[1], *b);
                    let z = interval_power(l[2], h[2], *c);
                    let (t0, t1) = interval_product(interval_product(x, y), z);
                    let (u, v) = (k * t0, k * t1);
                    sum = (sum.0 + u.min(v), sum.1 + u.max(v));
                }
                Some(sum)
            }
            Self::Noise { kind: NoiseKind::Perlin, amplitude, .. } => {
                let m = PERLIN_RANGE * amplitude.abs();
                Some((-m, m))
            }
            Self::Noise { kind: NoiseKind::Value, wavelength, amplitude, seed } => {
                // The blend is a convex combination of the lattice points' values: the range of the
                // values of every lattice point whose cell the box touches.
                let (i0, i1) = (l.map(|c| lattice(c / wavelength)), h.map(|c| lattice(c / wavelength)));
                let count =
                    (0..3).try_fold(1u64, |n, a| n.checked_mul((i1[a] - i0[a]).unsigned_abs() + 2))?;
                let m = amplitude.abs();
                if count > MAX_RANGE_LATTICE {
                    return Some((-m, m));
                }
                let (mut least, mut greatest) = (f64::INFINITY, f64::NEG_INFINITY);
                for i in i0[0]..=i1[0].saturating_add(1) {
                    for j in i0[1]..=i1[1].saturating_add(1) {
                        for k in i0[2]..=i1[2].saturating_add(1) {
                            let v = lattice_value(i, j, k, *seed) * amplitude;
                            least = least.min(v);
                            greatest = greatest.max(v);
                        }
                    }
                }
                Some((least, greatest))
            }
            Self::Hash { cell, amplitude, seed } => {
                let (i0, i1) = (l.map(|c| lattice(c / cell)), h.map(|c| lattice(c / cell)));
                let count =
                    (0..3).try_fold(1u64, |n, a| n.checked_mul((i1[a] - i0[a]).unsigned_abs() + 1))?;
                let m = amplitude.abs();
                if count > MAX_RANGE_LATTICE {
                    return Some((-m, m));
                }
                let (mut least, mut greatest) = (f64::INFINITY, f64::NEG_INFINITY);
                for i in i0[0]..=i1[0] {
                    for j in i0[1]..=i1[1] {
                        for k in i0[2]..=i1[2] {
                            let v = lattice_value(i, j, k, *seed) * amplitude;
                            least = least.min(v);
                            greatest = greatest.max(v);
                        }
                    }
                }
                Some((least, greatest))
            }
            Self::Piecewise { axis, breaks, values } => {
                let a = usize::from(*axis);
                let (first, last) =
                    (breaks.partition_point(|b| *b <= l[a]), breaks.partition_point(|b| *b <= h[a]));
                let slice = &values[first..=last.min(values.len() - 1)];
                Some((
                    slice.iter().copied().fold(f64::INFINITY, f64::min),
                    slice.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                ))
            }
            Self::Sampled { origin, pitch, dims, values } => {
                // Blended trilinearly inside its samples' box (a convex combination of the samples
                // of the cells touched), 0 outside it.
                let (o, inv) = (origin.to_array(), 1.0 / pitch);
                let (mut first, mut end, mut outside) = ([0usize; 3], [0usize; 3], false);
                for a in 0..3 {
                    let top = f64::from(dims[a] - 1);
                    let (q0, q1) = ((l[a] - o[a]) * inv, (h[a] - o[a]) * inv);
                    if q1 < 0.0 || q0 > top {
                        return Some((0.0, 0.0));
                    }
                    outside |= q0 < 0.0 || q1 > top;
                    first[a] = q0.max(0.0).floor() as usize;
                    end[a] = (q1.min(top).ceil() as usize).min(dims[a] as usize - 1);
                }
                let (nx, ny) = (dims[0] as usize, dims[1] as usize);
                let (mut least, mut greatest) =
                    if outside { (0.0, 0.0) } else { (f64::INFINITY, f64::NEG_INFINITY) };
                for k in first[2]..=end[2] {
                    for j in first[1]..=end[1] {
                        for i in first[0]..=end[0] {
                            let v = values[i + nx * (j + ny * k)];
                            least = least.min(v);
                            greatest = greatest.max(v);
                        }
                    }
                }
                Some((least, greatest))
            }
            Self::Sum(terms) => {
                let mut sum = (0.0, 0.0);
                for t in terms {
                    let r = t.range(lo, hi)?;
                    sum = (sum.0 + r.0, sum.1 + r.1);
                }
                Some(sum)
            }
            Self::Product(terms) => {
                let mut product = (1.0, 1.0);
                for t in terms {
                    product = interval_product(product, t.range(lo, hi)?);
                }
                Some(product)
            }
        }
    }
}

/// The most that improved noise reaches, over `|amplitude|`: the worst of any assignment of the
/// twelve gradients to the lattice corners, as the supremum over the cell of the blend of each
/// corner's largest dot product (`max_g g·(p − corner)`), 1.0363 on a grid of 101 points an axis
/// (`docs/slices/S6/TASK-S6-07-fix-report.md`, M3), rounded up by 1.3 %: a bound, not the range
/// the noise reaches for its own gradients.
pub const PERLIN_RANGE: f64 = 1.05;

/// The most lattice points [`Field::range`] looks at for a box of noise or hash before it gives the
/// field's whole range. (A texture's samples under the box are all looked at: the cost over all
/// the leaves is the texture's size, as each sample is under about one leaf.)
const MAX_RANGE_LATTICE: u64 = 4096;

/// `[lo, hi]^p`, an interval.
fn interval_power(lo: f64, hi: f64, p: u8) -> (f64, f64) {
    if p == 0 {
        return (1.0, 1.0);
    }
    let (a, b) = (power(lo, p), power(hi, p));
    if p.is_multiple_of(2) {
        if lo <= 0.0 && hi >= 0.0 { (0.0, a.max(b)) } else { (a.min(b), a.max(b)) }
    } else {
        (a, b)
    }
}

/// The product of two intervals.
fn interval_product(x: (f64, f64), y: (f64, f64)) -> (f64, f64) {
    let q = [x.0 * y.0, x.0 * y.1, x.1 * y.0, x.1 * y.1];
    (q.iter().copied().fold(f64::INFINITY, f64::min), q.iter().copied().fold(f64::NEG_INFINITY, f64::max))
}

// ------------------------------------------------------------------------------------------------
// Quadrature rules.

/// `cos x` for `0 ≤ x ≤ π` by its Taylor series (40 terms, every term to rounding): no platform
/// transcendental, for the rules' starting guesses.
fn series_cos(x: f64) -> f64 {
    let (mut term, mut sum) = (1.0, 1.0);
    let x2 = x * x;
    for k in 1..40 {
        let k = f64::from(k);
        term *= -x2 / ((2.0 * k - 1.0) * (2.0 * k));
        sum += term;
    }
    sum
}

/// The `n`-point Gauss–Legendre rule on [−1, 1], `(node, weight)`, nodes rising: Newton's method
/// on the three-term recurrence from Chebyshev's guess by [`series_cos`], a fixed number of steps,
/// so the bits are the same on every platform.
fn rule_by_newton(n: usize) -> Vec<(f64, f64)> {
    let legendre = |x: f64| {
        let (mut previous, mut current) = (1.0, x);
        for k in 2..=n {
            let k = k as f64;
            (previous, current) = (current, ((2.0 * k - 1.0) * x * current - (k - 1.0) * previous) / k);
        }
        (current, n as f64 * (x * current - previous) / (x * x - 1.0))
    };
    if n == 1 {
        return vec![(0.0, 2.0)];
    }
    let mut rule = (0..n)
        .map(|i| {
            let mut x = -series_cos(std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5));
            for _ in 0..12 {
                let (p, dp) = legendre(x);
                x -= p / dp;
            }
            let (_, dp) = legendre(x);
            (x, 2.0 / ((1.0 - x * x) * dp * dp))
        })
        .collect::<Vec<_>>();
    // Symmetric to the bit (the rule is: Newton from two guesses need not land on mirrored bits),
    // so that an odd moment of a symmetric box is zero by construction; then the weights scaled
    // to sum to 2, so that a constant density weighs its volume to the last bit or two.
    for i in 0..n / 2 {
        let j = n - 1 - i;
        let x = 0.5 * (rule[j].0 - rule[i].0);
        let w = 0.5 * (rule[i].1 + rule[j].1);
        rule[i] = (-x, w);
        rule[j] = (x, w);
    }
    if n % 2 == 1 {
        rule[n / 2].0 = 0.0;
    }
    let total: f64 = rule.iter().map(|(_, w)| w).sum();
    for (_, w) in &mut rule {
        *w *= 2.0 / total;
    }
    rule
}

/// The most points an axis any rule here uses.
const MAX_RULE: usize = 24;

/// The `n`-point rule ([`rule_by_newton`]), made once.
///
/// # Panics
/// When `n` is 0 or more than 24 (no field here needs more).
fn rule(n: usize) -> &'static [(f64, f64)] {
    static RULES: OnceLock<Vec<Vec<(f64, f64)>>> = OnceLock::new();
    assert!((1..=MAX_RULE).contains(&n), "a rule of {n} points");
    &RULES
        .get_or_init(|| (0..=MAX_RULE).map(|n| if n == 0 { Vec::new() } else { rule_by_newton(n) }).collect())
        [n]
}

/// The DLMF 3.5.19 bound on the `n`-point Gauss–Legendre rule's error for `∫ f` over an interval
/// of length `h`, where `|f^(2n)| ≤ derivative` on it: `h^(2n+1) (n!)⁴ / ((2n + 1) ((2n)!)³) ·
/// derivative`. For a field of least wavelength `λ` and amplitude `A`, `derivative = A (2π/λ)^(2n)`
/// (Bernstein's inequality).
#[must_use]
pub fn gauss_legendre_bound(n: usize, h: f64, derivative: f64) -> f64 {
    let factorial = |k: usize| (1..=k).fold(1.0, |f, i| f * i as f64);
    let (nf, n2f) = (factorial(n), factorial(2 * n));
    h.powi(2 * n as i32 + 1) * nf.powi(4) / ((2 * n + 1) as f64 * n2f.powi(3)) * derivative
}

/// `∫_a^b f` by the `n`-point rule (for the tests of [`gauss_legendre_bound`]).
#[must_use]
pub fn integrate_1d(f: &dyn Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let (m, h) = (0.5 * (a + b), 0.5 * (b - a));
    rule(n).iter().map(|(x, w)| h * w * f(m + h * x)).sum()
}

// ------------------------------------------------------------------------------------------------
// Moments of a box and of a polyhedron.

/// The twenty monomials `x^p y^q z^r` with `p + q + r ≤ 3`, accumulated at `16p + 4q + r` with
/// Neumaier's compensation (the rules sum hundreds of terms a cell; D6 asks for 1e-16 of the
/// scale, below the rounding of a plain sum).
#[derive(Clone, Copy, Debug)]
struct Table {
    sum: [f64; 64],
    carry: [f64; 64],
}

impl Table {
    const ZERO: Self = Self { sum: [0.0; 64], carry: [0.0; 64] };

    /// Adds `x` to entry `i`.
    fn add(&mut self, i: usize, x: f64) {
        let s = self.sum[i];
        let t = s + x;
        self.carry[i] += if s.abs() >= x.abs() { (s - t) + x } else { (x - t) + s };
        self.sum[i] = t;
    }

    /// Entry `i`.
    fn value(&self, i: usize) -> f64 {
        self.sum[i] + self.carry[i]
    }

    /// Adds every entry of `other`.
    fn merge(&mut self, other: &Self) {
        for i in 0..64 {
            self.add(i, other.sum[i]);
            self.add(i, other.carry[i]);
        }
    }
}

/// The [`Raw`] of a table (the mass in `volume`: `∫ρ`, `∫ρ x_a`, …).
fn table_raw(t: &Table) -> Raw {
    Raw::from_monomials(|e| t.value(e[0] * 16 + e[1] * 4 + e[2]))
}

/// Adds `w × x^p y^q z^r` for every `p + q + r ≤ 3` at the offset `d`.
#[allow(clippy::needless_range_loop)] // the exponents index three tables and the result
fn accumulate(t: &mut Table, w: f64, d: Vec3) {
    let xp = [1.0, d.x, d.x * d.x, d.x * d.x * d.x];
    let yp = [1.0, d.y, d.y * d.y, d.y * d.y * d.y];
    let zp = [1.0, d.z, d.z * d.z, d.z * d.z * d.z];
    for p in 0..4 {
        for q in 0..4 - p {
            let wxy = w * xp[p] * yp[q];
            for r in 0..4 - p - q {
                t.add(p * 16 + q * 4 + r, wxy * zp[r]);
            }
        }
    }
}

/// What the integrators share: the density, the field, and the work done.
struct Integrator<'a> {
    base: f64,
    field: &'a dyn Field,
    work: u64,
    /// The least density met at a node since it was last reset, kg/m³.
    least: f64,
}

/// One cell's integral: its moments about the cell's centre ([`Raw`] with the mass in `volume`),
/// the error estimate (kg, the worst moment's, as a mass), and whether the adaptive rule hit its
/// cap.
#[derive(Clone, Copy, Debug)]
struct Integral {
    raw: Raw,
    error: f64,
    capped: bool,
    /// Whether the adaptive rule (not an exact one) integrated some of it: its `error` is then an
    /// estimate, even where it is exactly 0.
    estimated: bool,
}

impl Integrator<'_> {
    fn spend(&mut self, n: u64) -> Result<(), DensityError> {
        self.work = self.work.saturating_add(n);
        if self.work > MAX_DENSITY_WORK {
            return Err(DensityError(format!(
                "integrating the density field would take more than {MAX_DENSITY_WORK} evaluations: the \
                 field's detail is too fine for the body's pitch (use a coarser field or a finer pitch)"
            )));
        }
        Ok(())
    }

    /// The tensor rule of `n[a]` points an axis on the box `lo`–`hi`, moments about `c`, added to `t`.
    fn tensor(
        &mut self,
        lo: Vec3,
        hi: Vec3,
        n: [usize; 3],
        c: Vec3,
        t: &mut Table,
    ) -> Result<(), DensityError> {
        self.spend((n[0] * n[1] * n[2]) as u64)?;
        let axis = |a: usize| {
            let (l, h) = (lo.to_array()[a], hi.to_array()[a]);
            let (m, half) = (0.5 * (l + h), 0.5 * (h - l));
            rule(n[a]).iter().map(move |(x, w)| (m + half * x, half * w))
        };
        for (x, wx) in axis(0) {
            for (y, wy) in axis(1) {
                for (z, wz) in axis(2) {
                    let p = Vec3::new(x, y, z);
                    let rho = self.base + self.field.at(p);
                    self.least = self.least.min(rho);
                    accumulate(t, wx * wy * wz * rho, p - c);
                }
            }
        }
        Ok(())
    }

    /// The least that `base + field` can be shown to stay above over `b`, kg/m³: the interval
    /// bound of [`Field::range`] over the box, bisected to [`RANGE_DEPTH`] levels where it is below
    /// 0 (the dependency of an interval bound loses a little; halving wins it back). A bound, so it
    /// may be below the density's true least, never above it. `None` where the field gives no range.
    fn guaranteed_least(&self, b: &Aabb) -> Option<f64> {
        fn walk(base: f64, field: &dyn Field, lo: Vec3, hi: Vec3, depth: u32) -> Option<f64> {
            let (least, greatest) = field.range(lo, hi)?;
            // The rounding of the interval's own arithmetic, widened for.
            let least = base + least - 1e-12 * (least.abs() + greatest.abs());
            if least >= 0.0 || depth == 0 {
                return Some(least);
            }
            let mid = (lo + hi) * 0.5;
            let mut worst = f64::INFINITY;
            for octant in 0..8u8 {
                let pick =
                    |bit: u8, a: f64, m: f64, b: f64| if octant >> bit & 1 == 0 { (a, m) } else { (m, b) };
                let (x, y, z) =
                    (pick(0, lo.x, mid.x, hi.x), pick(1, lo.y, mid.y, hi.y), pick(2, lo.z, mid.z, hi.z));
                worst = worst.min(walk(
                    base,
                    field,
                    Vec3::new(x.0, y.0, z.0),
                    Vec3::new(x.1, y.1, z.1),
                    depth - 1,
                )?);
            }
            Some(worst)
        }
        walk(self.base, self.field, b.lo, b.hi, RANGE_DEPTH)
    }

    /// The box `b`'s moments about its centre: exact where the field allows, else adaptive.
    fn boxed(&mut self, b: &Aabb) -> Result<Integral, DensityError> {
        self.boxed_at(b, b.centre(), 0)
    }

    #[allow(clippy::needless_range_loop)] // `a` is the axis of the box, the planes and the cuts
    fn boxed_at(&mut self, b: &Aabb, c: Vec3, depth: u32) -> Result<Integral, DensityError> {
        // The corners too: a polynomial's least on a box is often at one, where no node is.
        for i in 0..8 {
            self.least = self.least.min(self.base + self.field.at(b.corner(i)));
        }
        if let Some(degree) = self.field.degree() {
            let mut cuts: [Vec<f64>; 3] = Default::default();
            let mut fits = true;
            let mut pieces = 1usize;
            for a in 0..3 {
                let (lo, hi) = (b.lo.to_array()[a], b.hi.to_array()[a]);
                let mut planes = Vec::new();
                if !self.field.planes(a, lo, hi, MAX_CELL_PIECES, &mut planes) {
                    fits = false;
                    break;
                }
                planes.retain(|p| *p > lo && *p < hi);
                planes.sort_by(f64::total_cmp);
                planes.dedup();
                let mut edges = vec![lo];
                edges.extend(planes);
                edges.push(hi);
                pieces = pieces.saturating_mul(edges.len() - 1);
                cuts[a] = edges;
            }
            if fits && pieces <= MAX_CELL_PIECES {
                let n = degree.map(|d| (d as usize + 4).div_ceil(2));
                if n.iter().all(|n| *n <= MAX_RULE) {
                    let mut t = Table::ZERO;
                    for xs in cuts[0].windows(2) {
                        for ys in cuts[1].windows(2) {
                            for zs in cuts[2].windows(2) {
                                let lo = Vec3::new(xs[0], ys[0], zs[0]);
                                let hi = Vec3::new(xs[1], ys[1], zs[1]);
                                self.tensor(lo, hi, n, c, &mut t)?;
                            }
                        }
                    }
                    return Ok(Integral { raw: table_raw(&t), error: 0.0, capped: false, estimated: false });
                }
            }
        }
        // A field of known structure too fine for the cell is estimated once (it mostly averages
        // out; bisecting would cost the exact rule's work anyway); one of none is bisected.
        let bisect = self.field.degree().is_none();
        self.adaptive(b, c, depth, bisect)
    }

    /// `n` against `n + 2`, bisecting (when `bisect`) where they differ by more than the share.
    fn adaptive(&mut self, b: &Aabb, c: Vec3, depth: u32, bisect: bool) -> Result<Integral, DensityError> {
        let n = ADAPTIVE_POINTS;
        let (mut low, mut high) = (Table::ZERO, Table::ZERO);
        self.tensor(b.lo, b.hi, [n; 3], c, &mut low)?;
        self.tensor(b.lo, b.hi, [n + 2; 3], c, &mut high)?;
        let size = b.size();
        let side = size.x.max(size.y).max(size.z);
        let volume = size.x * size.y * size.z;
        // Each moment's difference over its own scale, as a mass.
        let scale_mass = high.value(0).abs().max(self.base.abs() * volume).max(f64::MIN_POSITIVE);
        let mut error = 0f64;
        for p in 0..4 {
            for q in 0..4 - p {
                for r in 0..4 - p - q {
                    let i = p * 16 + q * 4 + r;
                    let order = (p + q + r) as i32;
                    let reach = (0.5 * side * 3f64.sqrt() + (b.centre() - c).length()).powi(order);
                    error = error.max((high.value(i) - low.value(i)).abs() / reach);
                }
            }
        }
        if error <= ADAPTIVE_SHARE * scale_mass {
            return Ok(Integral { raw: table_raw(&high), error, capped: false, estimated: true });
        }
        if !bisect {
            return Ok(Integral { raw: table_raw(&high), error, capped: false, estimated: true });
        }
        if depth >= MAX_DENSITY_BISECTIONS {
            return Ok(Integral { raw: table_raw(&high), error, capped: true, estimated: true });
        }
        let mid = b.centre();
        let mut out = Integral { raw: Raw::default(), error: 0.0, capped: false, estimated: true };
        for octant in 0..8u32 {
            let pick = |bit: u32, lo: f64, m: f64, hi: f64| if octant & bit == 0 { (lo, m) } else { (m, hi) };
            let (x0, x1) = pick(1, b.lo.x, mid.x, b.hi.x);
            let (y0, y1) = pick(2, b.lo.y, mid.y, b.hi.y);
            let (z0, z1) = pick(4, b.lo.z, mid.z, b.hi.z);
            let part =
                self.boxed_at(&Aabb::new(Vec3::new(x0, y0, z0), Vec3::new(x1, y1, z1)), c, depth + 1)?;
            out.raw = out.raw.plus(1.0, &part.raw);
            out.error += part.error;
            out.capped |= part.capped;
        }
        Ok(out)
    }

    /// The signed convex pieces `parts` (in the frame of `centre`, metres) as one integral about
    /// `centre`: each split at the field's planes by clipping, cut into tetrahedra from the mean of
    /// its corners, each by the collapsed product rule.
    #[allow(clippy::needless_range_loop)] // `a` is the axis of the box, the planes and the cuts
    fn convex(&mut self, parts: &[(f64, Convex)], centre: Vec3) -> Result<Integral, DensityError> {
        let mut t = Table::ZERO;
        let mut error = 0.0;
        let mut estimated = false;
        for (sign, part) in parts {
            if part.is_empty() {
                continue;
            }
            // The part's box, in the body's frame.
            let mut lo = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
            let mut hi = -lo;
            for face in &part.faces {
                for &i in face {
                    let v = (part.vertices[i as usize] + centre).to_array();
                    lo = Vec3::new(lo.x.min(v[0]), lo.y.min(v[1]), lo.z.min(v[2]));
                    hi = Vec3::new(hi.x.max(v[0]), hi.y.max(v[1]), hi.z.max(v[2]));
                }
            }
            let degree = self.field.degree();
            let mut cuts: [Vec<f64>; 3] = Default::default();
            let mut pieces = 1usize;
            for a in 0..3 {
                let (l, h) = (lo.to_array()[a], hi.to_array()[a]);
                let mut planes = Vec::new();
                if degree.is_some() && !self.field.planes(a, l, h, MAX_CELL_PIECES, &mut planes) {
                    return Err(DensityError(
                        "a cut cell's density field has more lattice planes across it than a cell is split into: \
                         use a finer pitch or a coarser field"
                            .into(),
                    ));
                }
                planes.retain(|p| *p > l && *p < h);
                planes.sort_by(f64::total_cmp);
                planes.dedup();
                let mut edges = vec![f64::NEG_INFINITY];
                edges.extend(planes);
                edges.push(f64::INFINITY);
                pieces = pieces.saturating_mul(edges.len() - 1);
                cuts[a] = edges;
            }
            if pieces > MAX_CELL_PIECES {
                return Err(DensityError(format!(
                    "a cut cell would be split into {pieces} parts at its density field's planes, more than \
                     {MAX_CELL_PIECES}: use a finer pitch or a coarser field"
                )));
            }
            let total = degree.map(|d| d[0] + d[1] + d[2]);
            for xs in cuts[0].windows(2) {
                for ys in cuts[1].windows(2) {
                    for zs in cuts[2].windows(2) {
                        let mut piece = part.clone();
                        let bounds = [(xs, 0), (ys, 1), (zs, 2)];
                        for (edges, a) in bounds {
                            let mut n = [0.0; 3];
                            n[a] = 1.0;
                            let n = Vec3::from_array(n);
                            let c = centre.to_array()[a];
                            if edges[1].is_finite() {
                                piece.clip(n, edges[1] - c, 1e-15 * (hi - lo).length());
                            }
                            if edges[0].is_finite() {
                                piece.clip(-n, -(edges[0] - c), 1e-15 * (hi - lo).length());
                            }
                        }
                        if piece.is_empty() {
                            continue;
                        }
                        // Exact for a total degree D (the field's and the moment's) with ⌈(D + 3)/2⌉
                        // points an axis; past the longest rule, estimated as a field of none.
                        match total.map(|d| (d as usize + 3 + 3).div_ceil(2)).filter(|n| *n <= MAX_RULE) {
                            Some(n) => self.tetrahedra(&piece, centre, *sign, n, &mut t)?,
                            None => {
                                let mut low = Table::ZERO;
                                self.tetrahedra(&piece, centre, *sign, 8, &mut low)?;
                                let mut high = Table::ZERO;
                                self.tetrahedra(&piece, centre, *sign, 10, &mut high)?;
                                error += (high.value(0) - low.value(0)).abs();
                                estimated = true;
                                t.merge(&high);
                            }
                        }
                    }
                }
            }
        }
        Ok(Integral { raw: table_raw(&t), error, capped: false, estimated })
    }

    /// The convex `piece` (frame of `centre`) as a fan of tetrahedra from the mean of its corners,
    /// each by the collapsed rule of `n` points an axis, `sign` times, added to `t` (moments about
    /// `centre`).
    fn tetrahedra(
        &mut self,
        piece: &Convex,
        centre: Vec3,
        sign: f64,
        n: usize,
        t: &mut Table,
    ) -> Result<(), DensityError> {
        let corners = piece.faces.iter().map(Vec::len).sum::<usize>() as f64;
        let o = piece.faces.iter().flatten().fold(Vec3::ZERO, |s, &i| s + piece.vertices[i as usize])
            * (1.0 / corners);
        let r = rule(n);
        for face in &piece.faces {
            let first = piece.vertices[face[0] as usize];
            for k in 1..face.len() - 1 {
                let q = [o, first, piece.vertices[face[k] as usize], piece.vertices[face[k + 1] as usize]];
                let six_v = (q[1] - q[0]).dot((q[2] - q[0]).cross(q[3] - q[0]));
                if six_v == 0.0 {
                    continue;
                }
                self.spend((n * n * n) as u64)?;
                let (e1, e2, e3) = (q[1] - q[0], q[2] - q[1], q[3] - q[2]);
                for (xu, wu) in r {
                    let u = 0.5 * (xu + 1.0);
                    for (xv, wv) in r {
                        let v = 0.5 * (xv + 1.0);
                        for (xw, ww) in r {
                            let w = 0.5 * (xw + 1.0);
                            let local = q[0] + (e1 + (e2 + e3 * w) * v) * u;
                            let jac = six_v * u * u * v * 0.125 * wu * wv * ww;
                            let rho = self.base + self.field.at(local + centre);
                            self.least = self.least.min(rho);
                            accumulate(t, sign * jac * rho, local);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------------
// Grading a tree.

/// How exactly a tree's graded moments were found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exactness {
    /// Every cell by an exact rule: the moments are exact to rounding.
    Exact,
    /// Some cell by the adaptive rule: the ledger's estimate stands for them.
    Estimated,
}

/// The density line of a read's ledger: how well a graded body's moments were integrated.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DensityLedger {
    /// The worst cell's estimated error over its mass's scale (1; 0 when every cell is exact).
    pub worst: f64,
    /// That cell's Morton key and level (`None` when every cell is exact).
    pub at: Option<(u32, u8)>,
    /// How many cells hit [`MAX_DENSITY_BISECTIONS`] with their estimate still over the share.
    pub capped: usize,
    /// How many cells were read by the adaptive rule.
    pub estimated: usize,
    /// How many cells were graded.
    pub cells: usize,
}

impl DensityLedger {
    /// Whether every cell was integrated exactly.
    #[must_use]
    pub fn exactness(&self) -> Exactness {
        if self.estimated == 0 { Exactness::Exact } else { Exactness::Estimated }
    }
}

/// A tree's graded leaves: each leaf's moments under the density, in the order of the tree's
/// leaves, and the ledger.
#[derive(Clone, Debug, PartialEq)]
pub struct Graded {
    /// One for each leaf of the tree, in its order.
    pub moments: Vec<Moments>,
    /// For each leaf, a bound on the absolute mass of its residual, `∫|ρ − ρ_lin| dV` (kg), `ρ_lin`
    /// the leaf's best linear density (the one with its mass and first moment): the least that
    /// [`Field::jet`] gives (infinity where it gives none, and for a field of no curvature the
    /// residual is 0 and this is tiny). See [`residual_mass`].
    pub residual: Vec<f64>,
    /// How well they were found.
    pub ledger: DensityLedger,
}

/// A bound on `∫|ρ − ρ_lin| dV` (kg) over the leaf of block `block`, `ρ = base + field` and `ρ_lin`
/// its best linear density (the L² projection of `ρ` on `1, x, y, z` over the leaf's matter), from
/// the field's second derivatives ([`Field::jet`]); infinity where the field has none.
///
/// With `T` the Taylor polynomial of `ρ` of degree 1 at the block's centre and `H_ab` the bounds on
/// the second derivatives, `|ρ − T| ≤ ½ Σ_ab H_ab h_a h_b =: E` over the block (`h_a` the half
/// sides). `T` is affine, so `ρ_lin = Pρ` gives `ρ − ρ_lin = (I − P)(ρ − T)`, and a projection does
/// not lengthen: `‖ρ − ρ_lin‖₂ ≤ ‖ρ − T‖₂ ≤ E √W` over the matter of volume `W`, so, by Cauchy–Schwarz,
/// `∫|ρ − ρ_lin| ≤ √W ‖ρ − ρ_lin‖₂ ≤ W E`. The same for a cut cell (its piece is the matter, of
/// volume `piece.volume`) and for a sampled leaf, whose fill scales `ρ` and `ρ_lin` alike.
#[must_use]
pub fn residual_mass(field: &dyn Field, block: &Aabb, volume: Option<f64>) -> f64 {
    let Some(jet) = field.jet(block.lo, block.hi) else { return f64::INFINITY };
    let half = (block.size() * 0.5).to_array();
    let e =
        0.5 * (0..3).map(|a| (0..3).map(|b| jet.hessian[a][b] * half[a] * half[b]).sum::<f64>()).sum::<f64>();
    let size = block.size();
    volume.unwrap_or(size.x * size.y * size.z) * e
}

/// The moments of `ρ = base + field` over the box `b` (the body's frame): its mass, centre of mass
/// and central moments, and the error estimate (kg; 0 where exact).
///
/// # Errors
/// When the mass is not positive or the density is below 0 at a node (the field drives it there),
/// or the work would pass
/// [`MAX_DENSITY_WORK`].
pub fn box_moments(base: f64, field: &dyn Field, b: &Aabb) -> Result<(Moments, f64), DensityError> {
    let mut it = Integrator { base, field, work: 0, least: f64::INFINITY };
    let integral = it.boxed(b)?;
    negative(it.least, "the box")?;
    not_shown(it.guaranteed_least(b), "the box")?;
    Ok((moments_of(&integral.raw, b.centre(), "the box")?, integral.error))
}

/// The moments of `ρ = base + field` over the signed convex pieces `parts` in the frame of
/// `centre` (as a cut cell's clipper gives them), and the error estimate (kg).
///
/// # Errors
/// As [`box_moments`], and when the pieces would be split into more than [`MAX_CELL_PIECES`].
pub fn convex_moments(
    base: f64,
    field: &dyn Field,
    parts: &[(f64, Convex)],
    centre: Vec3,
) -> Result<(Moments, f64), DensityError> {
    let mut it = Integrator { base, field, work: 0, least: f64::INFINITY };
    let integral = it.convex(parts, centre)?;
    negative(it.least, "the piece")?;
    // The pieces lie within the box of their vertices (in the frame of `centre`).
    let mut hull: Option<([f64; 3], [f64; 3])> = None;
    for (_, part) in parts {
        for v in &part.vertices {
            let p = (*v + centre).to_array();
            hull = Some(hull.map_or((p, p), |(lo, hi)| {
                (std::array::from_fn(|a| lo[a].min(p[a])), std::array::from_fn(|a| hi[a].max(p[a])))
            }));
        }
    }
    if let Some((lo, hi)) = hull {
        not_shown(it.guaranteed_least(&Aabb::new(Vec3::from_array(lo), Vec3::from_array(hi))), "the piece")?;
    }
    Ok((moments_of(&integral.raw, centre, "the piece")?, integral.error))
}

/// How many times [`Integrator::guaranteed_least`] halves a box where its interval bound is below 0.
const RANGE_DEPTH: u32 = 3;

/// Refuses a density that cannot be shown to stay above 0 over `b` (`guaranteed`, kg/m³, from
/// [`Integrator::guaranteed_least`]; `None`: the field gives no range, and the nodes' check
/// stands): matter is never negative, which the read's bounds take.
fn not_shown(guaranteed: Option<f64>, what: &str) -> Result<(), DensityError> {
    match guaranteed {
        Some(least) if least < 0.0 => Err(DensityError(format!(
            "{what}: the density field cannot be shown to keep the density above 0 (it may reach {least} kg/m³ \
             there): matter cannot weigh less than nothing; make the field gentler or the base density larger"
        ))),
        _ => Ok(()),
    }
}

/// Refuses a density below 0 met at a quadrature node of `what` (`least`, kg/m³): the read's bounds
/// take a body's matter as never negative.
fn negative(least: f64, what: &str) -> Result<(), DensityError> {
    if least < 0.0 {
        return Err(DensityError(format!(
            "{what}: the density field drives the density to {least} kg/m³, below 0: matter cannot weigh less than nothing"
        )));
    }
    Ok(())
}

/// The [`Moments`] of a mass-weighted [`Raw`] about `origin`.
fn moments_of(raw: &Raw, origin: Vec3, what: &str) -> Result<Moments, DensityError> {
    let mass = raw.volume;
    if !(mass.is_finite() && mass > 0.0) {
        return Err(DensityError(format!(
            "{what} weighs {mass} kg under the density field: a cell's mass must be above 0"
        )));
    }
    let piece = raw.piece(origin);
    Ok(Moments { mass, centre: piece.centroid, second: piece.second, third: piece.third })
}

/// Every leaf of `tree` under the density `base + field` (kg/m³, the tree's frame):
///
/// - a full leaf (count `k³`, not a cut cell): the exact moments of its block;
/// - a leaf of a sampled tree with fewer samples inside: its block's moments with the mass scaled
///   by its fill, `count / k³` (what a sampled leaf stands for: the fraction of its cell inside);
/// - a cut cell ([`VoxTree::cuts`]): its piece's moments, from `pieces` (one entry a cut, in the
///   order of the tree's cuts, each the signed convex parts in the frame of the cell's centre, as
///   `voxel::cut::CellClip::convex` gives them).
///
/// # Errors
/// When a leaf's mass is not above 0, or the density is below 0 at any of its quadrature nodes
/// (naming its cell), a cut cell has no pieces (a curved solid's
/// cut cells cannot be graded yet: read it `Sampled`), or the work would pass
/// [`MAX_DENSITY_WORK`].
pub fn grade(
    tree: &VoxTree,
    base: f64,
    field: &dyn Field,
    pieces: Option<&[Vec<(f64, Convex)>]>,
) -> Result<Graded, DensityError> {
    if !tree.cuts.is_empty() && pieces.is_none_or(|p| p.len() != tree.cuts.len()) {
        return Err(DensityError(
            "this body's cut cells are not polyhedra: a curved solid read by exact cut cells cannot carry a \
             density field yet (read it Sampled, or use a polyhedron or a mesh)"
                .into(),
        ));
    }
    let mut it = Integrator { base, field, work: 0, least: f64::INFINITY };
    let full = f64::from(tree.grid.samples_per_cell());
    let mut moments = Vec::with_capacity(tree.leaves.len());
    let mut residual = Vec::with_capacity(tree.leaves.len());
    let mut ledger =
        DensityLedger { worst: 0.0, at: None, capped: 0, estimated: 0, cells: tree.leaves.len() };
    for leaf in &tree.leaves {
        let corner = morton::decode(leaf.key);
        let side = 1u32 << leaf.level;
        let block = tree.grid.block_box(corner, side);
        it.least = f64::INFINITY;
        let cut = tree.cuts.binary_search_by_key(&leaf.key, |c| c.key).ok().filter(|_| leaf.level == 0);
        let integral = match (cut, pieces) {
            (Some(i), Some(pieces)) => it.convex(&pieces[i], block.centre())?,
            _ => {
                let mut integral = it.boxed(&block)?;
                let fill = f64::from(leaf.count) / full;
                if tree.cuts.is_empty() && fill < 1.0 {
                    integral.raw = Raw::default().plus(fill, &integral.raw);
                    integral.error *= fill;
                }
                integral
            }
        };
        let what = format!("the cell at {corner:?} (level {}, key {})", leaf.level, leaf.key);
        negative(it.least, &what)?;
        not_shown(it.guaranteed_least(&block), &what)?;
        let m = moments_of(&integral.raw, block.centre(), &what)?;
        if integral.estimated {
            ledger.estimated += 1;
            let relative = integral.error / m.mass;
            if relative > ledger.worst || ledger.at.is_none() {
                ledger.worst = relative;
                ledger.at = Some((leaf.key, leaf.level));
            }
        }
        ledger.capped += usize::from(integral.capped);
        moments.push(m);
        residual.push(residual_mass(field, &block, cut.map(|i| tree.cuts[i].piece.volume)));
    }
    Ok(Graded { moments, residual, ledger })
}
