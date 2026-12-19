//! The potential of a uniform cube, exact to rounding, and a voxel body as a source of the
//! forward model.
//!
//! **The cube series.** Outside a uniform cube of mass `M` and side `s`, at `r = R·n` from its
//! centre,
//!
//! ```text
//! V/G = −M [ 1/R + Σ_{l = 4, 6, 8, …} (s/2)^l Q_l(n) / R^{l+1} ]
//! ```
//!
//! where `Q_l(n) = ⟨r'^l P_l(n·r̂')⟩ / (s/2)^l` is the cube's average of the Legendre term:
//! a polynomial in `n` derived here from the cube's moments (`⟨x^e⟩ = (s/2)^e/(e + 1)` for even
//! `e`). Odd `l` and `l = 2` vanish by symmetry; `Q_4 = −(7/60)(5Σnᵢ⁴ − 3)`, which is
//! `reference/design/voxel.md` §5.2's term. Since `|P_l| ≤ 1` and `|r'| ≤ a = s√3/2`, the terms past
//! order `L` are bounded by `(M/R)·q^{L'}/(1 − q)`, `q = a/R`, `L'` the next order (6 after 4, and
//! so on): [`series_bound`]. That bound is what chooses the order.
//!
//! **The kernel** ([`cube_potential`], [`cube_difference`]) takes the lowest order whose bound is
//! under the rounding of the monopole, up to [`MAX_ORDER`]; closer than that it takes the
//! closed-form prism ([`prism_potential`], Nagy's formula), which holds inside and on the cube
//! too. Between two arm points the monopole is differenced without cancellation (as
//! `forward::Mass` does), so a far cube's tiny difference keeps its digits.
//!
//! **The closed form's difference** (TASK-S5-24). Near a cube the arms' difference is the
//! difference of two closed-form potentials, whose rounding (a few `ε` of the size of their terms)
//! does not shrink with the gap. A large block (an octree's merged interior) beside an arm, at a
//! moment when the arms are close together, loses digits that way. So [`cube_difference`] takes
//! the closed form only where that rounding, estimated from the terms themselves, is within
//! [`DIFFERENCE_EPSILON`] of the difference's scale; otherwise it splits the cube into its eight
//! halves (exact) and takes each the same way, so the parts near the arms get small and the rest
//! go to the series. Measured in `docs/slices/S5.md` §7.4.

use crate::forward::Source;
use crate::time::Time;
use crate::{Quat, Vec3};

use super::tree::VoxTree;

/// The highest order of the series the kernel uses; closer cubes are taken by the prism.
pub const MAX_ORDER: usize = 16;
/// The bound under which the series is taken, relative to the monopole `M/R`: the rounding of one
/// `f64`.
pub const SERIES_EPSILON: f64 = f64::EPSILON / 2.0;
/// The most cube evaluations one read of a voxel body may make: leaves × flight nodes × 2 points ×
/// 2 interferometers, over every rule the audited read tries. Past it the read is refused before
/// it starts (see `cav_sim::read`).
pub const MAX_KERNEL_WORK: u64 = 2_000_000_000;

/// One monomial `coef · n_x^a n_y^b n_z^c` of a `Q_l`.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
struct Term {
    powers: [usize; 3],
    coef: f64,
}

#[cfg(test)]
fn factorial(n: usize) -> f64 {
    (1..=n).fold(1.0, |f, k| f * k as f64)
}

/// `⟨u^e⟩` for `u` uniform on `[−1, 1]`.
#[cfg(test)]
fn mean_power(e: usize) -> f64 {
    if e % 2 == 1 { 0.0 } else { 1.0 / (e as f64 + 1.0) }
}

/// The monomials of `Q_l`, collected by their powers of `n`: the derivation [`INVARIANT`] comes
/// from, kept as the tests' reference.
#[cfg(test)]
fn q_terms(l: usize) -> Vec<Term> {
    let mut terms: Vec<Term> = Vec::new();
    for j in 0..=l / 2 {
        // P_l(x) = Σ_j c_{l,j} x^{l−2j}.
        let c = if j % 2 == 0 { 1.0 } else { -1.0 } * factorial(2 * l - 2 * j)
            / (2f64.powi(l as i32) * factorial(j) * factorial(l - j) * factorial(l - 2 * j));
        let m = l - 2 * j;
        // (n·r')^m |r'|^{2j}, averaged over the cube of half-side 1.
        for a in 0..=m {
            for b in 0..=m - a {
                let cc = m - a - b;
                let multinomial = factorial(m) / (factorial(a) * factorial(b) * factorial(cc));
                let mut average = 0.0;
                for p in 0..=j {
                    for q in 0..=j - p {
                        let t = j - p - q;
                        let w = factorial(j) / (factorial(p) * factorial(q) * factorial(t));
                        average += w * mean_power(a + 2 * p) * mean_power(b + 2 * q) * mean_power(cc + 2 * t);
                    }
                }
                let coef = c * multinomial * average;
                if coef == 0.0 {
                    continue;
                }
                match terms.iter_mut().find(|t| t.powers == [a, b, cc]) {
                    Some(term) => term.coef += coef,
                    None => terms.push(Term { powers: [a, b, cc], coef }),
                }
            }
        }
    }
    terms.retain(|t| t.coef.abs() > 1e-18);
    terms
}

/// `Q_l` for every even `l` from 4 to [`MAX_ORDER`] as monomials of `n` (S3's form), made once:
/// the reference [`INVARIANT`] is checked against.
#[cfg(test)]
fn table() -> &'static [Vec<Term>] {
    static TABLE: std::sync::OnceLock<Vec<Vec<Term>>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        (0..=MAX_ORDER).map(|l| if l >= 4 && l % 2 == 0 { q_terms(l) } else { Vec::new() }).collect()
    })
}

/// `Q_l` in the cube's invariants (TASK-S25-05, `docs/research/performance-plan.md` §3.2): on the
/// unit sphere `Q_l` is unchanged by the cube's 48 symmetries, so it is a polynomial in
/// `σ₂ = X Y + Y Z + Z X` and `σ₃ = X Y Z` (`X = n_x²` and so on; `σ₁ = X + Y + Z = 1`), 2 to 10
/// terms an order against `q_terms`' 10 to 165. Each entry is `(i, j, numerator, denominator)`
/// of the coefficient of `σ₂^i σ₃^j`: exact rationals derived from `q_terms`' own (the cube's
/// moments and Legendre's coefficients, homogenised by `σ₁` and reduced to the elementary
/// symmetric polynomials; `docs/slices/S25/invariant/derive.py`), checked against it exactly by
/// `the_invariant_coefficients_are_q_terms_exactly`. Index `(l − 4) / 2`.
pub const INVARIANT: [&[(u8, u8, i64, i64)]; 7] = [
    &[(0, 0, -7, 30), (1, 0, 7, 6)],
    &[(0, 0, 2, 21), (0, 1, 11, 1), (1, 0, -1, 1)],
    &[(0, 0, 11, 40), (0, 1, -143, 10), (1, 0, -99, 20), (2, 0, 143, 8)],
    &[(0, 0, -13, 33), (0, 1, -1157, 6), (1, 0, 65, 6), (1, 1, 4199, 6), (2, 0, -221, 6)],
    &[
        (0, 0, -1999, 7280),
        (0, 1, 60197, 140),
        (0, 2, 29716, 5),
        (1, 0, 5997, 560),
        (1, 1, -45543, 20),
        (2, 0, -81073, 560),
        (3, 0, 7429, 16),
    ],
    &[
        (0, 0, 17, 12),
        (0, 1, 15181, 8),
        (0, 2, -37145, 2),
        (1, 0, -595, 8),
        (1, 1, -66861, 4),
        (2, 0, 646, 1),
        (2, 1, 334305, 8),
        (3, 0, -37145, 24),
    ],
    &[
        (0, 0, -6175, 6528),
        (0, 1, -367175, 48),
        (0, 2, -2064825, 8),
        (1, 0, 6175, 96),
        (1, 1, 2112895, 24),
        (1, 2, 1964315, 2),
        (2, 0, -10925, 192),
        (2, 1, -3611805, 16),
        (3, 0, -146395, 32),
        (4, 0, 1964315, 128),
    ],
];

/// [`INVARIANT`] as `const` `f64` polynomial coefficients `[order_idx][j][i]` of `σ₂^i σ₃^j`,
/// lowest power first (`(l - 4) / 2` for `order_idx = 0..7`). Each entry is `numerator / denominator`
/// in `f64`, which is the rational correctly rounded (both integers under 2⁵³, IEEE division).
const INVARIANT_POLY: [[[f64; 5]; 3]; 7] = {
    let mut out = [[[0.0; 5]; 3]; 7];
    let mut k = 0;
    while k < 7 {
        let terms = INVARIANT[k];
        let mut t = 0;
        while t < terms.len() {
            let (i, j, num, den) = terms[t];
            out[k][j as usize][i as usize] = num as f64 / den as f64;
            t += 1;
        }
        k += 1;
    }
    out
};

/// Evaluates `Q_l(n)` in scalar `f64` from `(σ₂, σ₃)` using the `const` flat Horner table.
#[inline(always)]
fn q_invariants(order_idx: usize, s2: f64, s3: f64) -> f64 {
    let c = &INVARIANT_POLY[order_idx];
    match order_idx {
        0 => c[0][1] * s2 + c[0][0],
        1 => c[1][0] * s3 + (c[0][1] * s2 + c[0][0]),
        2 => c[1][0] * s3 + ((c[0][2] * s2 + c[0][1]) * s2 + c[0][0]),
        3 => (c[1][1] * s2 + c[1][0]) * s3 + ((c[0][2] * s2 + c[0][1]) * s2 + c[0][0]),
        4 => {
            (c[2][0] * s3 + (c[1][1] * s2 + c[1][0])) * s3
                + (((c[0][3] * s2 + c[0][2]) * s2 + c[0][1]) * s2 + c[0][0])
        }
        5 => {
            (c[2][0] * s3 + ((c[1][2] * s2 + c[1][1]) * s2 + c[1][0])) * s3
                + (((c[0][3] * s2 + c[0][2]) * s2 + c[0][1]) * s2 + c[0][0])
        }
        _ => {
            ((c[2][1] * s2 + c[2][0]) * s3 + ((c[1][2] * s2 + c[1][1]) * s2 + c[1][0])) * s3
                + ((((c[0][4] * s2 + c[0][3]) * s2 + c[0][2]) * s2 + c[0][1]) * s2 + c[0][0])
        }
    }
}

/// Evaluates `Q_l(n)` in 4-wide `[f64; 4]` SIMD-friendly lanes from `(σ₂, σ₃)`.
#[inline(always)]
fn q_invariants_4(order_idx: usize, s2: [f64; 4], s3: [f64; 4]) -> [f64; 4] {
    [
        q_invariants(order_idx, s2[0], s3[0]),
        q_invariants(order_idx, s2[1], s3[1]),
        q_invariants(order_idx, s2[2], s3[2]),
        q_invariants(order_idx, s2[3], s3[3]),
    ]
}

/// `Q_l(n)` at a unit vector `n`: the cube's Legendre term of order `l`, over `(s/2)^l`. In the
/// cube's invariants ([`INVARIANT`]) by Horner's rule; zero for an odd `l` or one under 4, `NaN`
/// past [`MAX_ORDER`].
#[must_use]
pub fn q(l: usize, n: Vec3) -> f64 {
    if l > MAX_ORDER {
        return f64::NAN;
    }
    if l < 4 || l % 2 == 1 {
        return 0.0;
    }
    let (x, y, z) = (n.x * n.x, n.y * n.y, n.z * n.z);
    let (s2, s3) = (x * y + y * z + z * x, x * y * z);
    q_invariants((l - 4) / 2, s2, s3)
}

/// `Q_l(n)` from its monomials of `n` (S3's form, `q_terms`): the reference of [`q`].
#[cfg(test)]
fn q_monomials(l: usize, n: Vec3) -> f64 {
    if l > MAX_ORDER {
        return f64::NAN;
    }
    let powers = |x: f64| {
        let mut p = [1.0; MAX_ORDER + 1];
        for k in 1..=MAX_ORDER {
            p[k] = p[k - 1] * x;
        }
        p
    };
    let (px, py, pz) = (powers(n.x), powers(n.y), powers(n.z));
    table()[l].iter().map(|t| t.coef * px[t.powers[0]] * py[t.powers[1]] * pz[t.powers[2]]).sum()
}

/// The order of the first term past order `order` (the series has no `l = 2`).
const fn next_order(order: usize) -> usize {
    if order < 4 { 4 } else { order + 2 }
}

/// The bound on what the series to order `order` leaves out, relative to the monopole `M/R`:
/// `q^{L'}/(1 − q)` with `q = (s√3/2)/R` and `L'` the next order. Infinite when `q ≥ 1` (the
/// series does not converge there).
#[must_use]
pub fn series_bound(order: usize, side: f64, distance: f64) -> f64 {
    let q = side * 3f64.sqrt() / 2.0 / distance;
    if q >= 1.0 { f64::INFINITY } else { q.powi(next_order(order) as i32) / (1.0 - q) }
}

/// Shared implementation of [`order_needed`] and [`order_within`], computing `q` once while
/// preserving bit-exact agreement with `series_bound(l, side, distance) <= epsilon`.
#[inline]
fn order_within_impl(side: f64, distance: f64, epsilon: f64) -> Option<usize> {
    let q = side * 3f64.sqrt() / 2.0 / distance;
    if q >= 1.0 {
        return None;
    }
    let denom = 1.0 - q;
    if q.powi(4) / denom <= epsilon {
        return Some(0);
    }
    if q.powi(6) / denom <= epsilon {
        return Some(4);
    }
    if q.powi(8) / denom <= epsilon {
        return Some(6);
    }
    if q.powi(10) / denom <= epsilon {
        return Some(8);
    }
    if q.powi(12) / denom <= epsilon {
        return Some(10);
    }
    if q.powi(14) / denom <= epsilon {
        return Some(12);
    }
    if q.powi(16) / denom <= epsilon {
        return Some(14);
    }
    if q.powi(18) / denom <= epsilon {
        return Some(16);
    }
    None
}

/// The order the kernel takes for a cube of side `side` at `distance` (both metres): the lowest
/// whose bound is under [`SERIES_EPSILON`], or `None` when even [`MAX_ORDER`]'s is not.
#[must_use]
pub fn order_needed(side: f64, distance: f64) -> Option<usize> {
    order_within_impl(side, distance, SERIES_EPSILON)
}

/// The lowest order whose bound ([`series_bound`]) is at most `epsilon` of the monopole for a cube
/// of side `side` at `distance` (both metres), or `None` when even [`MAX_ORDER`]'s is not: the
/// read's budgeted order (TASK-S25-07), `epsilon` from the read's tolerance rather than the
/// rounding of one `f64` ([`order_needed`]). Must not be given an `epsilon` below
/// [`SERIES_EPSILON`] (it would ask more than the kernel's own order gives).
#[must_use]
pub fn order_within(side: f64, distance: f64, epsilon: f64) -> Option<usize> {
    order_within_impl(side, distance, epsilon)
}

/// `(V(upper) − V(lower))/G` (kg/m) of a uniform cube by its series to `order`, the monopole
/// differenced without cancellation: [`cube_difference`]'s series branch at a given order (its
/// arguments the same). What the series leaves out is at most [`series_bound`]`(order, side, r)`
/// of `|M|/r` at each point `r` from the centre; the caller holds the order to its budget.
#[must_use]
pub fn series_difference(
    mass: f64,
    side: f64,
    across: [f64; 2],
    below: f64,
    above: f64,
    gap: f64,
    order: usize,
) -> f64 {
    let horizontal = across[0] * across[0] + across[1] * across[1];
    let (b, a) = ((horizontal + below * below).sqrt(), (horizontal + above * above).sqrt());
    let monopole = -mass * gap * (below + above) / (a * b * (a + b));
    if order < 4 {
        return monopole;
    }
    let du = Vec3::new(across[0], across[1], above);
    let dl = Vec3::new(across[0], across[1], below);
    monopole - mass * (correction(order, side, du, a) - correction(order, side, dl, b))
}

/// The series' correction to order `order`: `Σ_{l=4..order} (s/2)^l Q_l(n)/R^{l+1}`, metres⁻¹
/// (multiply by `−M` for `V/G`). Computes `(σ₂, σ₃)` once per point.
#[inline]
fn correction(order: usize, side: f64, d: Vec3, distance: f64) -> f64 {
    if order < 4 {
        return 0.0;
    }
    let inv_r = 1.0 / distance;
    let nx = d.x * inv_r;
    let ny = d.y * inv_r;
    let nz = d.z * inv_r;
    let (x, y, z) = (nx * nx, ny * ny, nz * nz);
    let (s2, s3) = (x * y + y * z + z * x, x * y * z);
    let ratio = 0.5 * side / distance;
    let ratio2 = ratio * ratio;
    let mut sum = 0.0;
    let mut scale = (ratio2 * ratio2) / distance;
    let max_idx = (order.min(MAX_ORDER) - 4) / 2;
    for idx in 0..=max_idx {
        sum += scale * q_invariants(idx, s2, s3);
        scale *= ratio2;
    }
    sum
}

/// `correction` for 4 points in `[f64; 4]` SIMD-friendly lanes at a fixed `order >= 4`.
#[inline(always)]
fn correction_4(
    order: usize,
    side: [f64; 4],
    dx: [f64; 4],
    dy: [f64; 4],
    dz: [f64; 4],
    dist: [f64; 4],
) -> [f64; 4] {
    let inv_r = [1.0 / dist[0], 1.0 / dist[1], 1.0 / dist[2], 1.0 / dist[3]];
    let inv_r2 = [inv_r[0] * inv_r[0], inv_r[1] * inv_r[1], inv_r[2] * inv_r[2], inv_r[3] * inv_r[3]];
    let x = [
        dx[0] * dx[0] * inv_r2[0],
        dx[1] * dx[1] * inv_r2[1],
        dx[2] * dx[2] * inv_r2[2],
        dx[3] * dx[3] * inv_r2[3],
    ];
    let y = [
        dy[0] * dy[0] * inv_r2[0],
        dy[1] * dy[1] * inv_r2[1],
        dy[2] * dy[2] * inv_r2[2],
        dy[3] * dy[3] * inv_r2[3],
    ];
    let z = [
        dz[0] * dz[0] * inv_r2[0],
        dz[1] * dz[1] * inv_r2[1],
        dz[2] * dz[2] * inv_r2[2],
        dz[3] * dz[3] * inv_r2[3],
    ];
    let s2 = [
        x[0] * y[0] + y[0] * z[0] + z[0] * x[0],
        x[1] * y[1] + y[1] * z[1] + z[1] * x[1],
        x[2] * y[2] + y[2] * z[2] + z[2] * x[2],
        x[3] * y[3] + y[3] * z[3] + z[3] * x[3],
    ];
    let s3 = [x[0] * y[0] * z[0], x[1] * y[1] * z[1], x[2] * y[2] * z[2], x[3] * y[3] * z[3]];
    let ratio =
        [0.5 * side[0] / dist[0], 0.5 * side[1] / dist[1], 0.5 * side[2] / dist[2], 0.5 * side[3] / dist[3]];
    let ratio2 = [ratio[0] * ratio[0], ratio[1] * ratio[1], ratio[2] * ratio[2], ratio[3] * ratio[3]];
    let mut scale = [
        (ratio2[0] * ratio2[0]) / dist[0],
        (ratio2[1] * ratio2[1]) / dist[1],
        (ratio2[2] * ratio2[2]) / dist[2],
        (ratio2[3] * ratio2[3]) / dist[3],
    ];
    let mut sum = [0.0; 4];
    let max_idx = (order.min(MAX_ORDER) - 4) / 2;
    for idx in 0..=max_idx {
        let qv = q_invariants_4(idx, s2, s3);
        sum[0] += scale[0] * qv[0];
        sum[1] += scale[1] * qv[1];
        sum[2] += scale[2] * qv[2];
        sum[3] += scale[3] * qv[3];
        scale[0] *= ratio2[0];
        scale[1] *= ratio2[1];
        scale[2] *= ratio2[2];
        scale[3] *= ratio2[3];
    }
    sum
}

/// Structure-of-arrays storage of uniform cubes `(centre, mass, side)` for cache-friendly
/// 4-wide `[f64; 4]` SIMD gravity kernels.
#[derive(Clone, Debug, Default)]
pub struct SoaCubes {
    /// Cube centres' x coordinates, metres.
    pub cx: Vec<f64>,
    /// Cube centres' y coordinates, metres.
    pub cy: Vec<f64>,
    /// Cube centres' z coordinates, metres.
    pub cz: Vec<f64>,
    /// Cube masses, kg.
    pub mass: Vec<f64>,
    /// Cube side lengths, metres.
    pub side: Vec<f64>,
}

impl SoaCubes {
    /// Empty SoA buffer with pre-allocated capacity for `cap` cubes.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            cx: Vec::with_capacity(cap),
            cy: Vec::with_capacity(cap),
            cz: Vec::with_capacity(cap),
            mass: Vec::with_capacity(cap),
            side: Vec::with_capacity(cap),
        }
    }

    /// Builds an `SoaCubes` from `(centre, mass, side)` cubes.
    #[must_use]
    pub fn from_cubes(cubes: &[(Vec3, f64, f64)]) -> Self {
        let mut out = Self::with_capacity(cubes.len());
        for &(c, m, s) in cubes {
            out.push(c, m, s);
        }
        out
    }

    /// Appends one cube.
    #[inline]
    pub fn push(&mut self, centre: Vec3, mass: f64, side: f64) {
        self.cx.push(centre.x);
        self.cy.push(centre.y);
        self.cz.push(centre.z);
        self.mass.push(mass);
        self.side.push(side);
    }

    /// Number of cubes stored.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.cx.len()
    }

    /// Whether empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.cx.is_empty()
    }

    /// Total mass of all cubes in order.
    #[must_use]
    pub fn total_mass(&self) -> f64 {
        self.mass.iter().sum()
    }

    /// Evaluates paired interferometer differences `[lower_ifo, upper_ifo]` across all cubes in
    /// this SoA buffer assuming every cube uses series order `order`.
    #[inline]
    #[must_use]
    pub fn sum_series_paired(
        &self,
        origin: Vec3,
        heights: [f64; 2],
        lower: f64,
        upper: f64,
        order: usize,
    ) -> [f64; 2] {
        let mut sums = [0.0; 2];
        self.sum_series_range_paired_into(0..self.len(), &mut sums, origin, heights, lower, upper, order);
        sums
    }

    /// Evaluates paired interferometer series differences for `range` into running accumulators
    /// `sums`, preserving exact cube-order floating-point addition.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn sum_series_range_paired_into(
        &self,
        range: std::ops::Range<usize>,
        sums: &mut [f64; 2],
        origin: Vec3,
        heights: [f64; 2],
        lower: f64,
        upper: f64,
        order: usize,
    ) {
        let gap = lower - upper;
        let len = range.len();
        if len == 0 {
            return;
        }
        let chunks = len / 4;
        let start = range.start;
        let rem_start = start + chunks * 4;
        for i in 0..chunks {
            let b = start + i * 4;
            let cx = [self.cx[b], self.cx[b + 1], self.cx[b + 2], self.cx[b + 3]];
            let cy = [self.cy[b], self.cy[b + 1], self.cy[b + 2], self.cy[b + 3]];
            let cz = [self.cz[b], self.cz[b + 1], self.cz[b + 2], self.cz[b + 3]];
            let mass = [self.mass[b], self.mass[b + 1], self.mass[b + 2], self.mass[b + 3]];
            let side = [self.side[b], self.side[b + 1], self.side[b + 2], self.side[b + 3]];
            let (v0, v1) =
                series_difference_4_paired(cx, cy, cz, mass, side, origin, heights, lower, upper, order);
            sums[0] = (((sums[0] + v0[0]) + v0[1]) + v0[2]) + v0[3];
            sums[1] = (((sums[1] + v1[0]) + v1[1]) + v1[2]) + v1[3];
        }
        let hl0 = heights[0] + lower;
        let hu0 = heights[0] + upper;
        let hl1 = heights[1] + lower;
        let hu1 = heights[1] + upper;
        for i in rem_start..range.end {
            let at_x = self.cx[i] - origin.x;
            let at_y = self.cy[i] - origin.y;
            let at_z = self.cz[i] - origin.z;
            let [v0, v1] = series_difference_paired_at(
                self.mass[i],
                self.side[i],
                [-at_x, -at_y],
                [hl0 - at_z, hl1 - at_z],
                [hu0 - at_z, hu1 - at_z],
                gap,
                order,
            );
            sums[0] += v0;
            sums[1] += v1;
        }
    }

    /// Evaluates paired interferometer differences for `range` using the adaptive `cube_difference`
    /// rule, vectorizing 4-wide chunks in SIMD whenever all 4 lanes share the same series order
    /// per height and preserving exact cube-order addition and optional [`KernelCounts`].
    ///
    /// When `SUBTRACT_SHIFT` is true, cube coordinates are world-frame and displaced by `c - shift`
    /// (`WorldSource`, `shift = tower`). When false, cube coordinates are body-frame and displaced
    /// by `shift + c` (`TreeBody`, `shift = offset`).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn sum_adaptive_range_paired_into<const SUBTRACT_SHIFT: bool, const COUNT: bool>(
        &self,
        range: std::ops::Range<usize>,
        sums: &mut [f64; 2],
        counts: &mut KernelCounts,
        shift: Vec3,
        heights: [f64; 2],
        lower: f64,
        upper: f64,
    ) {
        let len = range.len();
        if len == 0 {
            return;
        }
        let gap = lower - upper;
        let hl0 = heights[0] + lower;
        let hu0 = heights[0] + upper;
        let hl1 = heights[1] + lower;
        let hu1 = heights[1] + upper;
        let chunks = len / 4;
        let rem_start = range.start + chunks * 4;
        for c in 0..chunks {
            let b = range.start + c * 4;
            let (at_x, at_y, at_z) = if SUBTRACT_SHIFT {
                (
                    [
                        self.cx[b] - shift.x,
                        self.cx[b + 1] - shift.x,
                        self.cx[b + 2] - shift.x,
                        self.cx[b + 3] - shift.x,
                    ],
                    [
                        self.cy[b] - shift.y,
                        self.cy[b + 1] - shift.y,
                        self.cy[b + 2] - shift.y,
                        self.cy[b + 3] - shift.y,
                    ],
                    [
                        self.cz[b] - shift.z,
                        self.cz[b + 1] - shift.z,
                        self.cz[b + 2] - shift.z,
                        self.cz[b + 3] - shift.z,
                    ],
                )
            } else {
                (
                    [
                        shift.x + self.cx[b],
                        shift.x + self.cx[b + 1],
                        shift.x + self.cx[b + 2],
                        shift.x + self.cx[b + 3],
                    ],
                    [
                        shift.y + self.cy[b],
                        shift.y + self.cy[b + 1],
                        shift.y + self.cy[b + 2],
                        shift.y + self.cy[b + 3],
                    ],
                    [
                        shift.z + self.cz[b],
                        shift.z + self.cz[b + 1],
                        shift.z + self.cz[b + 2],
                        shift.z + self.cz[b + 3],
                    ],
                )
            };
            let mass = [self.mass[b], self.mass[b + 1], self.mass[b + 2], self.mass[b + 3]];
            let side = [self.side[b], self.side[b + 1], self.side[b + 2], self.side[b + 3]];
            let dx = [-at_x[0], -at_x[1], -at_x[2], -at_x[3]];
            let dy = [-at_y[0], -at_y[1], -at_y[2], -at_y[3]];
            let horiz = [
                dx[0] * dx[0] + dy[0] * dy[0],
                dx[1] * dx[1] + dy[1] * dy[1],
                dx[2] * dx[2] + dy[2] * dy[2],
                dx[3] * dx[3] + dy[3] * dy[3],
            ];
            let below0 = [hl0 - at_z[0], hl0 - at_z[1], hl0 - at_z[2], hl0 - at_z[3]];
            let above0 = [hu0 - at_z[0], hu0 - at_z[1], hu0 - at_z[2], hu0 - at_z[3]];
            let below1 = [hl1 - at_z[0], hl1 - at_z[1], hl1 - at_z[2], hl1 - at_z[3]];
            let above1 = [hu1 - at_z[0], hu1 - at_z[1], hu1 - at_z[2], hu1 - at_z[3]];
            let r2_b0 = [
                horiz[0] + below0[0] * below0[0],
                horiz[1] + below0[1] * below0[1],
                horiz[2] + below0[2] * below0[2],
                horiz[3] + below0[3] * below0[3],
            ];
            let r2_a0 = [
                horiz[0] + above0[0] * above0[0],
                horiz[1] + above0[1] * above0[1],
                horiz[2] + above0[2] * above0[2],
                horiz[3] + above0[3] * above0[3],
            ];
            let r2_b1 = [
                horiz[0] + below1[0] * below1[0],
                horiz[1] + below1[1] * below1[1],
                horiz[2] + below1[2] * below1[2],
                horiz[3] + below1[3] * below1[3],
            ];
            let r2_a1 = [
                horiz[0] + above1[0] * above1[0],
                horiz[1] + above1[1] * above1[1],
                horiz[2] + above1[2] * above1[2],
                horiz[3] + above1[3] * above1[3],
            ];
            let o0 = [
                order_needed(side[0], r2_b0[0].min(r2_a0[0]).sqrt()),
                order_needed(side[1], r2_b0[1].min(r2_a0[1]).sqrt()),
                order_needed(side[2], r2_b0[2].min(r2_a0[2]).sqrt()),
                order_needed(side[3], r2_b0[3].min(r2_a0[3]).sqrt()),
            ];
            let o1 = [
                order_needed(side[0], r2_b1[0].min(r2_a1[0]).sqrt()),
                order_needed(side[1], r2_b1[1].min(r2_a1[1]).sqrt()),
                order_needed(side[2], r2_b1[2].min(r2_a1[2]).sqrt()),
                order_needed(side[3], r2_b1[3].min(r2_a1[3]).sqrt()),
            ];
            if let (Some(ord0), Some(ord1)) = (o0[0], o1[0])
                && o0[1] == Some(ord0)
                && o0[2] == Some(ord0)
                && o0[3] == Some(ord0)
                && o1[1] == Some(ord1)
                && o1[2] == Some(ord1)
                && o1[3] == Some(ord1)
            {
                let b0 = [r2_b0[0].sqrt(), r2_b0[1].sqrt(), r2_b0[2].sqrt(), r2_b0[3].sqrt()];
                let a0 = [r2_a0[0].sqrt(), r2_a0[1].sqrt(), r2_a0[2].sqrt(), r2_a0[3].sqrt()];
                let b1 = [r2_b1[0].sqrt(), r2_b1[1].sqrt(), r2_b1[2].sqrt(), r2_b1[3].sqrt()];
                let a1 = [r2_a1[0].sqrt(), r2_a1[1].sqrt(), r2_a1[2].sqrt(), r2_a1[3].sqrt()];
                let (v0, v1) = series_difference_4_paired_geom(
                    mass, side, dx, dy, below0, above0, b0, a0, below1, above1, b1, a1, gap, ord0, ord1,
                );
                if COUNT {
                    counts.series += 8;
                    counts.series_terms += 4 * (series_terms_for_order(ord0) + series_terms_for_order(ord1));
                }
                sums[0] = (((sums[0] + v0[0]) + v0[1]) + v0[2]) + v0[3];
                sums[1] = (((sums[1] + v1[0]) + v1[1]) + v1[2]) + v1[3];
            } else if COUNT {
                for k in 0..4 {
                    let ([v0, v1], cnt) = cube_difference_paired_counted(
                        mass[k],
                        side[k],
                        [dx[k], dy[k]],
                        [below0[k], below1[k]],
                        [above0[k], above1[k]],
                        gap,
                    );
                    counts.add_assign(cnt);
                    sums[0] += v0;
                    sums[1] += v1;
                }
            } else {
                for k in 0..4 {
                    sums[0] += cube_difference(mass[k], side[k], [dx[k], dy[k]], below0[k], above0[k], gap);
                    sums[1] += cube_difference(mass[k], side[k], [dx[k], dy[k]], below1[k], above1[k], gap);
                }
            }
        }
        for i in rem_start..range.end {
            let (at_x, at_y, at_z) = if SUBTRACT_SHIFT {
                (self.cx[i] - shift.x, self.cy[i] - shift.y, self.cz[i] - shift.z)
            } else {
                (shift.x + self.cx[i], shift.y + self.cy[i], shift.z + self.cz[i])
            };
            let across = [-at_x, -at_y];
            if COUNT {
                let ([v0, v1], cnt) = cube_difference_paired_counted(
                    self.mass[i],
                    self.side[i],
                    across,
                    [hl0 - at_z, hl1 - at_z],
                    [hu0 - at_z, hu1 - at_z],
                    gap,
                );
                counts.add_assign(cnt);
                sums[0] += v0;
                sums[1] += v1;
            } else {
                sums[0] += cube_difference(self.mass[i], self.side[i], across, hl0 - at_z, hu0 - at_z, gap);
                sums[1] += cube_difference(self.mass[i], self.side[i], across, hl1 - at_z, hu1 - at_z, gap);
            }
        }
    }
}

/// Evaluates paired interferometer series differences for 4 cubes given precomputed frame-local
/// displacements and endpoint distances `b0, a0, b1, a1` and independent orders `(order0, order1)`.
///
/// The arithmetic mirrors scalar `series_difference` / `cube_difference` down to IEEE rounding
/// order so callers can accumulate `v0[0..4]` and `v1[0..4]` sequentially for bit-exact results.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn series_difference_4_paired_geom(
    mass: [f64; 4],
    side: [f64; 4],
    dx: [f64; 4],
    dy: [f64; 4],
    below0: [f64; 4],
    above0: [f64; 4],
    b0: [f64; 4],
    a0: [f64; 4],
    below1: [f64; 4],
    above1: [f64; 4],
    b1: [f64; 4],
    a1: [f64; 4],
    gap: f64,
    order0: usize,
    order1: usize,
) -> ([f64; 4], [f64; 4]) {
    let mut out0 = [
        -mass[0] * gap * (below0[0] + above0[0]) / (a0[0] * b0[0] * (a0[0] + b0[0])),
        -mass[1] * gap * (below0[1] + above0[1]) / (a0[1] * b0[1] * (a0[1] + b0[1])),
        -mass[2] * gap * (below0[2] + above0[2]) / (a0[2] * b0[2] * (a0[2] + b0[2])),
        -mass[3] * gap * (below0[3] + above0[3]) / (a0[3] * b0[3] * (a0[3] + b0[3])),
    ];
    let mut out1 = [
        -mass[0] * gap * (below1[0] + above1[0]) / (a1[0] * b1[0] * (a1[0] + b1[0])),
        -mass[1] * gap * (below1[1] + above1[1]) / (a1[1] * b1[1] * (a1[1] + b1[1])),
        -mass[2] * gap * (below1[2] + above1[2]) / (a1[2] * b1[2] * (a1[2] + b1[2])),
        -mass[3] * gap * (below1[3] + above1[3]) / (a1[3] * b1[3] * (a1[3] + b1[3])),
    ];
    if order0 >= 4 {
        let ca0 = correction_4(order0, side, dx, dy, above0, a0);
        let cb0 = correction_4(order0, side, dx, dy, below0, b0);
        out0 = [
            out0[0] - mass[0] * (ca0[0] - cb0[0]),
            out0[1] - mass[1] * (ca0[1] - cb0[1]),
            out0[2] - mass[2] * (ca0[2] - cb0[2]),
            out0[3] - mass[3] * (ca0[3] - cb0[3]),
        ];
    }
    if order1 >= 4 {
        let ca1 = correction_4(order1, side, dx, dy, above1, a1);
        let cb1 = correction_4(order1, side, dx, dy, below1, b1);
        out1 = [
            out1[0] - mass[0] * (ca1[0] - cb1[0]),
            out1[1] - mass[1] * (ca1[1] - cb1[1]),
            out1[2] - mass[2] * (ca1[2] - cb1[2]),
            out1[3] - mass[3] * (ca1[3] - cb1[3]),
        ];
    }
    (out0, out1)
}

/// Evaluates paired interferometer series differences for 4 cubes in `[f64; 4]` SIMD-friendly
/// lanes, sharing horizontal offsets `(dx, dy)` and `dx² + dy²` across both interferometers.
///
/// `origin` is `tower` when cube centres are in the world frame (`WorldSource`).
#[inline]
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn series_difference_4_paired(
    cx: [f64; 4],
    cy: [f64; 4],
    cz: [f64; 4],
    mass: [f64; 4],
    side: [f64; 4],
    origin: Vec3,
    heights: [f64; 2],
    lower: f64,
    upper: f64,
    order: usize,
) -> ([f64; 4], [f64; 4]) {
    let gap = lower - upper;
    let at_x = [cx[0] - origin.x, cx[1] - origin.x, cx[2] - origin.x, cx[3] - origin.x];
    let at_y = [cy[0] - origin.y, cy[1] - origin.y, cy[2] - origin.y, cy[3] - origin.y];
    let at_z = [cz[0] - origin.z, cz[1] - origin.z, cz[2] - origin.z, cz[3] - origin.z];
    let dx = [-at_x[0], -at_x[1], -at_x[2], -at_x[3]];
    let dy = [-at_y[0], -at_y[1], -at_y[2], -at_y[3]];
    let horiz = [
        dx[0] * dx[0] + dy[0] * dy[0],
        dx[1] * dx[1] + dy[1] * dy[1],
        dx[2] * dx[2] + dy[2] * dy[2],
        dx[3] * dx[3] + dy[3] * dy[3],
    ];
    let hl0 = heights[0] + lower;
    let hu0 = heights[0] + upper;
    let hl1 = heights[1] + lower;
    let hu1 = heights[1] + upper;
    let below0 = [hl0 - at_z[0], hl0 - at_z[1], hl0 - at_z[2], hl0 - at_z[3]];
    let above0 = [hu0 - at_z[0], hu0 - at_z[1], hu0 - at_z[2], hu0 - at_z[3]];
    let below1 = [hl1 - at_z[0], hl1 - at_z[1], hl1 - at_z[2], hl1 - at_z[3]];
    let above1 = [hu1 - at_z[0], hu1 - at_z[1], hu1 - at_z[2], hu1 - at_z[3]];
    let b0 = [
        (horiz[0] + below0[0] * below0[0]).sqrt(),
        (horiz[1] + below0[1] * below0[1]).sqrt(),
        (horiz[2] + below0[2] * below0[2]).sqrt(),
        (horiz[3] + below0[3] * below0[3]).sqrt(),
    ];
    let a0 = [
        (horiz[0] + above0[0] * above0[0]).sqrt(),
        (horiz[1] + above0[1] * above0[1]).sqrt(),
        (horiz[2] + above0[2] * above0[2]).sqrt(),
        (horiz[3] + above0[3] * above0[3]).sqrt(),
    ];
    let b1 = [
        (horiz[0] + below1[0] * below1[0]).sqrt(),
        (horiz[1] + below1[1] * below1[1]).sqrt(),
        (horiz[2] + below1[2] * below1[2]).sqrt(),
        (horiz[3] + below1[3] * below1[3]).sqrt(),
    ];
    let a1 = [
        (horiz[0] + above1[0] * above1[0]).sqrt(),
        (horiz[1] + above1[1] * above1[1]).sqrt(),
        (horiz[2] + above1[2] * above1[2]).sqrt(),
        (horiz[3] + above1[3] * above1[3]).sqrt(),
    ];
    series_difference_4_paired_geom(
        mass, side, dx, dy, below0, above0, b0, a0, below1, above1, b1, a1, gap, order, order,
    )
}

/// Scalar paired interferometer series evaluation at a given `order`, sharing `across` and
/// `horizontal = across[0]² + across[1]²`.
#[inline]
fn series_difference_paired_at(
    mass: f64,
    side: f64,
    across: [f64; 2],
    below: [f64; 2],
    above: [f64; 2],
    gap: f64,
    order: usize,
) -> [f64; 2] {
    let horizontal = across[0] * across[0] + across[1] * across[1];
    let (b0, a0) = ((horizontal + below[0] * below[0]).sqrt(), (horizontal + above[0] * above[0]).sqrt());
    let (b1, a1) = ((horizontal + below[1] * below[1]).sqrt(), (horizontal + above[1] * above[1]).sqrt());
    let m0 = -mass * gap * (below[0] + above[0]) / (a0 * b0 * (a0 + b0));
    let m1 = -mass * gap * (below[1] + above[1]) / (a1 * b1 * (a1 + b1));
    if order < 4 {
        return [m0, m1];
    }
    let du0 = Vec3::new(across[0], across[1], above[0]);
    let dl0 = Vec3::new(across[0], across[1], below[0]);
    let du1 = Vec3::new(across[0], across[1], above[1]);
    let dl1 = Vec3::new(across[0], across[1], below[1]);
    [
        m0 - mass * (correction(order, side, du0, a0) - correction(order, side, dl0, b0)),
        m1 - mass * (correction(order, side, du1, a1) - correction(order, side, dl1, b1)),
    ]
}

/// Paired interferometer evaluation of [`cube_difference_counted`], sharing `across` and
/// `horizontal` across both interferometers.
#[inline]
#[must_use]
pub fn cube_difference_paired_counted(
    mass: f64,
    side: f64,
    across: [f64; 2],
    below: [f64; 2],
    above: [f64; 2],
    gap: f64,
) -> ([f64; 2], KernelCounts) {
    let mut counts = KernelCounts::default();
    let v0 = difference_within_counted(
        mass,
        side,
        across,
        below[0],
        above[0],
        gap,
        DIFFERENCE_EPSILON,
        0,
        &mut counts,
    );
    let v1 = difference_within_counted(
        mass,
        side,
        across,
        below[1],
        above[1],
        gap,
        DIFFERENCE_EPSILON,
        0,
        &mut counts,
    );
    ([v0, v1], counts)
}

/// Paired interferometer evaluation of [`cube_difference`].
#[inline]
#[must_use]
pub fn cube_difference_paired(
    mass: f64,
    side: f64,
    across: [f64; 2],
    below: [f64; 2],
    above: [f64; 2],
    gap: f64,
) -> [f64; 2] {
    [
        cube_difference(mass, side, across, below[0], above[0], gap),
        cube_difference(mass, side, across, below[1], above[1], gap),
    ]
}

#[cfg(test)]
mod edge_tests {
    use super::*;

    #[test]
    fn a_point_beside_an_edge_past_its_end_is_finite() {
        // The point on the planes of two faces, below the cube (S4's town: a tower's base on a
        // cell's corner line): the corner terms' `z + r` rounds to zero there.
        let side = 0.4;
        let d = Vec3::new(0.2 + 1.8e-16, 0.2 + 1.8e-16, 1.0);
        let at = cube_potential(115.2, side, d);
        assert!(at.is_finite(), "{at}");
        // Continuous with points a hair away, on either side.
        for e in [1e-9, -1e-9] {
            let near = cube_potential(115.2, side, Vec3::new(0.2 + e, 0.2 + e, 1.0));
            assert!((near - at).abs() <= 1e-7 * at.abs(), "{near} {at}");
        }
        // And with the quadrature far enough out to trust it.
        let far = Vec3::new(0.2, 0.2, 3.0);
        let q = cube_by_quadrature(115.2, side, far, 40);
        assert!((cube_potential(115.2, side, far) - q).abs() <= 1e-10 * q.abs());
    }

    #[test]
    fn cube_difference_counted_is_bit_identical_and_counts_every_regime() {
        let mut total = KernelCounts::default();
        for (across, below, above) in [
            ([25.0, -10.0], 2.0, 2.5),  // far -> series
            ([1.8, 0.5], 0.2, 0.7),     // medium -> 8-way split into series
            ([0.1, -0.05], -0.1, 0.25), // inside/near -> prism (and/or rounding split)
        ] {
            let gap = below - above;
            let bare = cube_difference(80.0, 0.5, across, below, above, gap);
            let (counted, kc) = cube_difference_counted(80.0, 0.5, across, below, above, gap);
            assert_eq!(counted.to_bits(), bare.to_bits(), "0-ulp identity at {across:?}");
            total.add_assign(kc);
        }
        assert!(total.series > 0 && total.split > 0 && total.prism > 0, "{total:?}");
        assert!(total.series_terms >= total.series, "{total:?}");
        // Control: perturbing `counted` by 1 ulp fails bit identity.
        assert_ne!(1.0_f64.next_up().to_bits(), 1.0_f64.to_bits());
    }
}

/// The series to order `order` for a cube of `mass` kg and side `side` m at offset `d` (metres,
/// from its centre): `V/G`, kg/m. For tests; the kernel chooses its own order.
#[must_use]
pub fn cube_series(order: usize, mass: f64, side: f64, d: Vec3) -> f64 {
    let r = d.length();
    -mass * (1.0 / r + correction(order, side, d, r))
}

/// Nagy's term for one corner of a prism at offset `(x, y, z)` from the point, m², and the size
/// its rounding scales with, m²: the sum of its six terms' magnitudes and `r²` (what rounding the
/// logarithm's argument `u + r` can cost where it nearly cancels, at most about `2εr²`).
fn corner(x: f64, y: f64, z: f64) -> (f64, f64) {
    let r = (x * x + y * y + z * z).sqrt();
    // A term whose coefficient is zero is zero, whatever its logarithm or angle would be.
    // `u + r` cancels when `u` is negative and nearly `−r` (the point beside an edge, past its
    // end: S4 found NaN there, the sum rounding to zero or below). Then it is formed as
    // `(r² − u²)/(r − u)`, the other two squares over a sum, which never cancels. Elsewhere the
    // plain sum, so that every other value is the same bits as before.
    let log = |c: f64, u: f64, others: f64| {
        if c == 0.0 {
            return 0.0;
        }
        let sum = u + r;
        let sum = if u < 0.0 && sum < 1e-6 * r { others / (r - u) } else { sum };
        c * sum.ln()
    };
    let angle = |p: f64, q: f64, w: f64| if p == 0.0 { 0.0 } else { 0.5 * p * p * (q * w / (p * r)).atan() };
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let terms = [
        log(x * y, z, xx + yy),
        log(y * z, x, yy + zz),
        log(z * x, y, zz + xx),
        angle(x, y, z),
        angle(y, z, x),
        angle(z, x, y),
    ];
    // The same sum, in the same order, as before the magnitude was kept: the same bits.
    let value = terms[0] + terms[1] + terms[2] - terms[3] - terms[4] - terms[5];
    (value, terms.iter().map(|t| t.abs()).sum::<f64>() + xx + yy + zz)
}

/// [`prism_potential`] and the size its rounding scales with, kg/m: `density` times the sum over
/// the corners of each corner term's magnitude (see `corner`). The value's rounding is a few
/// `f64::EPSILON` of that size; the value itself may be far smaller, which is how the closed form
/// loses digits far away.
fn prism_terms(density: f64, lo: Vec3, hi: Vec3) -> (f64, f64) {
    let (mut total, mut size) = (0.0, 0.0);
    for (i, x) in [lo.x, hi.x].into_iter().enumerate() {
        for (j, y) in [lo.y, hi.y].into_iter().enumerate() {
            for (k, z) in [lo.z, hi.z].into_iter().enumerate() {
                let sign = if (i + j + k) % 2 == 0 { -1.0 } else { 1.0 };
                let (value, magnitude) = corner(x, y, z);
                total += sign * value;
                size += magnitude;
            }
        }
    }
    (-density * total, density.abs() * size)
}

/// The potential of a uniform rectangular prism of `density` kg/m³ spanning `lo` to `hi` (its
/// corners as offsets from the point asked about, metres), over G: kg/m. Exact in closed form,
/// finite inside and on the prism. Far away its terms cancel: the kernel uses it only near.
#[must_use]
pub fn prism_potential(density: f64, lo: Vec3, hi: Vec3) -> f64 {
    prism_terms(density, lo, hi).0
}

/// Closer than this many sides the prism is taken; between here and where the series converges
/// to rounding, the cube is split into its eight halves (exact: eight uniform cubes of the same
/// density are the cube), each taken the same way. The prism's own rounding grows with distance
/// (its terms cancel): measured 2.8e-14 of |V| at three sides, 4.6e-13 at 6.7
/// (`kernel_error_by_distance`), so it is kept close.
pub const PRISM_WITHIN: f64 = 3.0;

/// The eight half-cubes' centres relative to the cube's, for a cube of side `side`.
fn octants(side: f64) -> [Vec3; 8] {
    let q = 0.25 * side;
    std::array::from_fn(|i| {
        Vec3::new(
            if i & 1 == 0 { -q } else { q },
            if i & 2 == 0 { -q } else { q },
            if i & 4 == 0 { -q } else { q },
        )
    })
}

/// The potential over G (kg/m) of a uniform cube of `mass` kg and side `side` m at the point
/// `d` metres from its centre: the series to the order its bound asks; or, nearer, the cube's
/// eight halves the same way; or, nearer still (within [`PRISM_WITHIN`] sides), the prism.
#[must_use]
pub fn cube_potential(mass: f64, side: f64, d: Vec3) -> f64 {
    potential_and_size(mass, side, d).0
}

/// [`cube_potential`] (the same bits) and the size its rounding scales with, kg/m: `|M|/r` where
/// the series is taken (its monopole), the prism's terms where the prism is (`prism_terms`), the
/// sum of the halves' where the cube is split.
fn potential_and_size(mass: f64, side: f64, d: Vec3) -> (f64, f64) {
    let r = d.length();
    match order_needed(side, r) {
        Some(order) => (-mass * (1.0 / r + correction(order, side, d, r)), mass.abs() / r),
        None if r >= PRISM_WITHIN * side => {
            let (mut value, mut size) = (0.0, 0.0);
            for c in octants(side) {
                let (v, s) = potential_and_size(0.125 * mass, 0.5 * side, d - c);
                value += v;
                size += s;
            }
            (value, size)
        }
        None => {
            let h = 0.5 * side;
            let half = Vec3::new(h, h, h);
            prism_terms(mass / side.powi(3), -d - half, -d + half)
        }
    }
}

/// How much of the difference's scale the closed form's rounding may cost before the cube is
/// split instead: the closed form `V(upper) − V(lower)` of [`cube_difference`] is taken only where
/// its estimated rounding is at most this fraction of the scale `S = |M|·min(|gap|/ρ², 1/ρ)`,
/// `ρ = max(r, side)`, `r` the nearer point's distance from the cube's centre (`S` is the size of
/// the difference when nothing cancels by symmetry). TASK-S5-24.
pub const DIFFERENCE_EPSILON: f64 = 1e-12;

/// The closed form's estimated rounding over `f64::EPSILON` times the size of its terms
/// (`prism_terms`, at both points): the ratio measured, with room (`closed_form_rounding` in the
/// tests; docs/slices/S5.md §7.4).
pub const CLOSED_FORM_ROUNDING: f64 = 1.0;

/// The most times [`cube_difference`] halves a cube to keep the closed form's difference within
/// [`DIFFERENCE_EPSILON`]: past it (a gap of nanometres beside a large block) the closed form is
/// taken as it is. Splitting stops long before for any gap the flight has (§7.4).
pub const MAX_SPLIT_DEPTH: u32 = 16;

/// Deterministic kernel evaluation counts by regime (`docs/research/profiler.md` §5).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelCounts {
    /// Evaluations taken by the multipole series (`l = 0..=MAX_ORDER`).
    pub series: u64,
    /// Recursive 8-way cube halvings performed.
    pub split: u64,
    /// Closed-form Nagy prism differences evaluated.
    pub prism: u64,
    /// Total series terms evaluated (`1` monopole + `2 * ((order - 2) / 2)` Legendre `q` terms).
    pub series_terms: u64,
}

impl KernelCounts {
    /// Adds `other`'s regime and term counts into `self`.
    #[inline]
    pub fn add_assign(&mut self, other: Self) {
        self.series += other.series;
        self.split += other.split;
        self.prism += other.prism;
        self.series_terms += other.series_terms;
    }
}

/// Deterministic number of series terms evaluated by [`series_difference`] at `order`:
/// one differenced monopole plus `q(l, n)` at both arm heights for each even `l` in `4..=order`.
#[inline]
#[must_use]
pub const fn series_terms_for_order(order: usize) -> u64 {
    if order < 4 { 1 } else { 1 + 2 * (((order - 2) / 2) as u64) }
}

/// [`cube_difference`] returning the identical `f64` bits alongside deterministic [`KernelCounts`].
#[must_use]
pub fn cube_difference_counted(
    mass: f64,
    side: f64,
    across: [f64; 2],
    below: f64,
    above: f64,
    gap: f64,
) -> (f64, KernelCounts) {
    let mut counts = KernelCounts::default();
    let val =
        difference_within_counted(mass, side, across, below, above, gap, DIFFERENCE_EPSILON, 0, &mut counts);
    (val, counts)
}

#[allow(clippy::too_many_arguments)]
fn difference_within_counted(
    mass: f64,
    side: f64,
    across: [f64; 2],
    below: f64,
    above: f64,
    gap: f64,
    epsilon: f64,
    depth: u32,
    counts: &mut KernelCounts,
) -> f64 {
    let horizontal = across[0] * across[0] + across[1] * across[1];
    let (b, a) = ((horizontal + below * below).sqrt(), (horizontal + above * above).sqrt());
    let nearer = a.min(b);
    let halves = |counts: &mut KernelCounts| -> f64 {
        counts.split += 1;
        let mut sum = 0.0;
        for c in &octants(side) {
            let across = [across[0] - c.x, across[1] - c.y];
            sum += difference_within_counted(
                0.125 * mass,
                0.5 * side,
                across,
                below - c.z,
                above - c.z,
                gap,
                epsilon,
                depth + 1,
                counts,
            );
        }
        sum
    };
    match order_needed(side, nearer) {
        Some(order) => {
            counts.series += 1;
            counts.series_terms += series_terms_for_order(order);
            let monopole = -mass * gap * (below + above) / (a * b * (a + b));
            let du = Vec3::new(across[0], across[1], above);
            let dl = Vec3::new(across[0], across[1], below);
            monopole - mass * (correction(order, side, du, a) - correction(order, side, dl, b))
        }
        None if nearer >= PRISM_WITHIN * side => halves(counts),
        None => {
            let (upper, upper_size) = potential_and_size(mass, side, Vec3::new(across[0], across[1], above));
            let (lower, lower_size) = potential_and_size(mass, side, Vec3::new(across[0], across[1], below));
            let rho = nearer.max(side);
            let scale = mass.abs() * (gap.abs() / (rho * rho)).min(1.0 / rho);
            let rounding = CLOSED_FORM_ROUNDING * f64::EPSILON * (upper_size + lower_size);
            if epsilon.is_infinite() || gap == 0.0 || depth >= MAX_SPLIT_DEPTH || rounding <= epsilon * scale
            {
                counts.prism += 1;
                upper - lower
            } else {
                halves(counts)
            }
        }
    }
}

/// `(V(upper) − V(lower))/G` (kg/m) for a uniform cube of `mass` kg and side `side` m, the two
/// points on a vertical line `across` (horizontal offset from the cube's centre, metres) at
/// heights `below` and `above` metres over the centre. `gap` is `below − above` as the caller
/// knows it exactly (the arms' rise, lower minus upper), so the monopole's difference is formed
/// without cancellation.
///
/// Where the series converges to rounding at the nearer point it is taken, differenced without
/// cancellation. Nearer, the cube is split into its eight halves (exact) until each half's series
/// converges, or, within [`PRISM_WITHIN`] sides, until the difference of the two closed-form
/// potentials keeps its digits: its rounding, estimated from the size of its terms, within
/// [`DIFFERENCE_EPSILON`] of the difference's scale (at most [`MAX_SPLIT_DEPTH`] halvings).
#[must_use]
pub fn cube_difference(mass: f64, side: f64, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
    difference_within(mass, side, across, below, above, gap, DIFFERENCE_EPSILON, 0)
}

/// [`cube_difference`] with the closed form's allowance `epsilon` (a fraction of the scale;
/// infinite for S3's fixed switch, the closed form for every cube within [`PRISM_WITHIN`] sides),
/// `depth` the halvings so far.
#[allow(clippy::too_many_arguments)]
fn difference_within(
    mass: f64,
    side: f64,
    across: [f64; 2],
    below: f64,
    above: f64,
    gap: f64,
    epsilon: f64,
    depth: u32,
) -> f64 {
    let horizontal = across[0] * across[0] + across[1] * across[1];
    let (b, a) = ((horizontal + below * below).sqrt(), (horizontal + above * above).sqrt());
    let nearer = a.min(b);
    let halves = || -> f64 {
        octants(side)
            .iter()
            .map(|c| {
                let across = [across[0] - c.x, across[1] - c.y];
                difference_within(
                    0.125 * mass,
                    0.5 * side,
                    across,
                    below - c.z,
                    above - c.z,
                    gap,
                    epsilon,
                    depth + 1,
                )
            })
            .sum()
    };
    match order_needed(side, nearer) {
        Some(order) => {
            // 1/a − 1/b = (b² − a²)/(ab(a + b)), b² − a² = (below − above)(below + above).
            let monopole = -mass * gap * (below + above) / (a * b * (a + b));
            let du = Vec3::new(across[0], across[1], above);
            let dl = Vec3::new(across[0], across[1], below);
            monopole - mass * (correction(order, side, du, a) - correction(order, side, dl, b))
        }
        None if nearer >= PRISM_WITHIN * side => halves(),
        None => {
            let (upper, upper_size) = potential_and_size(mass, side, Vec3::new(across[0], across[1], above));
            let (lower, lower_size) = potential_and_size(mass, side, Vec3::new(across[0], across[1], below));
            let rho = nearer.max(side);
            let scale = mass.abs() * (gap.abs() / (rho * rho)).min(1.0 / rho);
            let rounding = CLOSED_FORM_ROUNDING * f64::EPSILON * (upper_size + lower_size);
            if epsilon.is_infinite() || gap == 0.0 || depth >= MAX_SPLIT_DEPTH || rounding <= epsilon * scale
            {
                upper - lower
            } else {
                halves()
            }
        }
    }
}

/// `(V(d − shift) − V(d))/G` (kg/m): how much the potential at offset `d` (metres, from the
/// cube's centre) changes when a uniform cube of `mass` kg and side `side` m moves by `shift`
/// metres. Formed without the cancellation of two nearly equal potentials, as the arms' difference
/// is: for a cube moved by micrometres the change is a millionth of the potential, and a body of
/// many leaves whose first-order changes cancel (a scaffold vibrating about its axis) keeps its
/// digits only this way.
#[must_use]
pub fn cube_shift(mass: f64, side: f64, d: Vec3, shift: Vec3) -> f64 {
    let moved = d - shift;
    let (r, s) = (d.length(), moved.length());
    match (order_needed(side, r), order_needed(side, s)) {
        (Some(a), Some(b)) => {
            let order = a.max(b);
            // 1/s − 1/r = (r² − s²)/(rs(r + s)), r² − s² = shift·(2d − shift).
            let monopole = -mass * shift.dot(d * 2.0 - shift) / (r * s * (r + s));
            monopole - mass * (correction(order, side, moved, s) - correction(order, side, d, r))
        }
        _ => cube_potential(mass, side, moved) - cube_potential(mass, side, d),
    }
}

/// [`cube_shift`] for each of `shifts` at one offset `d`: the same bits as calling it once a
/// shift, with the part that depends on `d` alone (its distance, its order, its series correction
/// or its closed-form potential) worked out once rather than once a shift. Units and frames as
/// [`cube_shift`]. For a table of one point's change at several displacements (the oracle's
/// scaffold, five a point); it is not faster for one shift.
#[must_use]
pub fn cube_shifts<const N: usize>(mass: f64, side: f64, d: Vec3, shifts: &[Vec3; N]) -> [f64; N] {
    let r = d.length();
    let at_d = order_needed(side, r);
    // The correction at `d` for the last order asked, and the potential at `d`, once each.
    let mut series: Option<(usize, f64)> = None;
    let mut whole: Option<f64> = None;
    shifts.map(|shift| {
        let moved = d - shift;
        let s = moved.length();
        match (at_d, order_needed(side, s)) {
            (Some(a), Some(b)) => {
                let order = a.max(b);
                let monopole = -mass * shift.dot(d * 2.0 - shift) / (r * s * (r + s));
                let here = match series {
                    Some((o, c)) if o == order => c,
                    _ => {
                        let c = correction(order, side, d, r);
                        series = Some((order, c));
                        c
                    }
                };
                monopole - mass * (correction(order, side, moved, s) - here)
            }
            _ => {
                cube_potential(mass, side, moved)
                    - *whole.get_or_insert_with(|| cube_potential(mass, side, d))
            }
        }
    })
}

/// `(V(upper) − V(lower))/G` (kg/m) for a point of `mass` kg with the second central moments
/// `second` (kg m², xx, yy, zz, xy, xz, yz) about it, the two points as [`cube_difference`] takes
/// them (`across`, `below`, `above` from the point, metres; `gap` = `below − above`). To the
/// quadrupole: `V/G = −M/R − (3 d·S·d − R² tr S)/(2R⁵)`; the monopole's difference is formed
/// without cancellation, the quadrupole's (smaller by `(s/R)²`) directly.
#[must_use]
pub fn quadrupole_difference(
    mass: f64,
    second: &[f64; 6],
    across: [f64; 2],
    below: f64,
    above: f64,
    gap: f64,
) -> f64 {
    if gap == 0.0 {
        return 0.0;
    }
    let horizontal = across[0] * across[0] + across[1] * across[1];
    let (b2, a2) = (horizontal + below * below, horizontal + above * above);
    let (b, a) = (b2.sqrt(), a2.sqrt());
    let monopole = -mass * gap * (below + above) / (a * b * (a + b));
    let trace = second[0] + second[1] + second[2];
    let quadrupole = |d: [f64; 3], r2: f64| {
        let s = &second;
        let dsd = s[0] * d[0] * d[0]
            + s[1] * d[1] * d[1]
            + s[2] * d[2] * d[2]
            + 2.0 * (s[3] * d[0] * d[1] + s[4] * d[0] * d[2] + s[5] * d[1] * d[2]);
        (3.0 * dsd - r2 * trace) / (2.0 * r2 * r2 * r2.sqrt())
    };
    let upper = quadrupole([across[0], across[1], above], a2);
    let lower = quadrupole([across[0], across[1], below], b2);
    monopole - (upper - lower)
}

/// `(V_3(upper) − V_3(lower))/G` (kg/m): the octupole term of a mass distribution with the third
/// central moments `third` (kg m³, in `Moments::third`'s order) about its centre of mass, at the
/// two points as [`cube_difference`] takes them:
/// `V_3/G = −(5 Σ T_abc d_a d_b d_c − 3R² Σ T_aac d_c)/(2R⁷)`. Formed directly: it is smaller than
/// the monopole by `(s/R)³`.
#[must_use]
pub fn octupole_difference(third: &[f64; 10], across: [f64; 2], below: f64, above: f64) -> f64 {
    use super::tree::third_index;
    let term = |d: [f64; 3]| {
        let r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        let (mut cubic, mut trace) = (0.0, 0.0);
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    cubic += third[third_index(a, b, c)] * d[a] * d[b] * d[c];
                }
            }
            for c in 0..3 {
                trace += third[third_index(a, a, c)] * d[c];
            }
        }
        -(5.0 * cubic - 3.0 * r2 * trace) / (2.0 * r2.powi(3) * r2.sqrt())
    };
    term([across[0], across[1], above]) - term([across[0], across[1], below])
}

// ---------------------------------------------------------------------------------------------
// The kernels along any line (TASK-S6-09; `docs/slices/S6.md` §2 "The read of a turned body").
//
// A body that is turned is read in its own frame: the arm points and the line between them are
// taken into it (`Rᵀ(p − x)`, `Rᵀẑ`), where the cube is axis-aligned and the line is no longer
// vertical. The functions below are the vertical ones of this module with the line given by a
// point, a unit direction and a signed gap. An unturned body never reaches them: it takes the
// vertical code above, which is what keeps it bit for bit as it was.
// ---------------------------------------------------------------------------------------------

/// The upper arm point of one interferometer in the body's frame, metres from the body's origin:
/// `Rᵀ(p − x)` for the world-frame point `p` at `height + upper` over the tower's base, `turn` the
/// body's turn `R` and `offset` the body's origin `x` less the tower's base (metres, world frame).
/// The arm line's direction in the same frame is `turn.rotate_inverse(Vec3::Z)` and the lower
/// point is `lower − upper` along it. The one place the turned reads and the tests form it.
#[must_use]
pub fn upper_point_in_body(turn: Quat, offset: Vec3, height: f64, upper: f64) -> Vec3 {
    turn.rotate_inverse(Vec3::new(0.0, 0.0, height + upper) - offset)
}

/// `(V(upper) − V(lower))/G` (kg/m) for a uniform cube of `mass` kg and side `side` m whose
/// centre is the origin, the two points on a line along the unit vector `direction`: the upper
/// at `d` (metres, from the cube's centre, the cube's own axes) and the lower at
/// `d + gap · direction`. `gap` is the lower point's distance from the upper along `direction`, as
/// the caller knows it exactly (for the vertical arm line, `lower − upper` with `direction` ẑ), so
/// the monopole's difference is formed without cancellation, as [`cube_difference`] forms it, with
/// the same split and [`DIFFERENCE_EPSILON`] rule. With `direction` ẑ it is [`cube_difference`]
/// to about 1e-15 of its scale (the lower point is rebuilt as `d + gap ẑ`).
#[must_use]
pub fn cube_difference_along(mass: f64, side: f64, d: Vec3, direction: Vec3, gap: f64) -> f64 {
    difference_along_within(mass, side, d, direction, gap, DIFFERENCE_EPSILON, 0)
}

/// [`cube_difference_along`] with the closed form's allowance `epsilon` and `depth` halvings so
/// far (as `difference_within`).
fn difference_along_within(
    mass: f64,
    side: f64,
    upper: Vec3,
    direction: Vec3,
    gap: f64,
    epsilon: f64,
    depth: u32,
) -> f64 {
    let lower = upper + direction * gap;
    let (a, b) = (upper.length(), lower.length());
    let nearer = a.min(b);
    let halves = || -> f64 {
        octants(side)
            .iter()
            .map(|c| {
                difference_along_within(
                    0.125 * mass,
                    0.5 * side,
                    upper - *c,
                    direction,
                    gap,
                    epsilon,
                    depth + 1,
                )
            })
            .sum()
    };
    match order_needed(side, nearer) {
        Some(order) => {
            // 1/a − 1/b = (b² − a²)/(ab(a + b)), b² − a² = gap · direction·(upper + lower).
            let monopole = -mass * gap * direction.dot(upper + lower) / (a * b * (a + b));
            monopole - mass * (correction(order, side, upper, a) - correction(order, side, lower, b))
        }
        None if nearer >= PRISM_WITHIN * side => halves(),
        None => {
            let (u, u_size) = potential_and_size(mass, side, upper);
            let (l, l_size) = potential_and_size(mass, side, lower);
            let rho = nearer.max(side);
            let scale = mass.abs() * (gap.abs() / (rho * rho)).min(1.0 / rho);
            let rounding = CLOSED_FORM_ROUNDING * f64::EPSILON * (u_size + l_size);
            if epsilon.is_infinite() || gap == 0.0 || depth >= MAX_SPLIT_DEPTH || rounding <= epsilon * scale
            {
                u - l
            } else {
                halves()
            }
        }
    }
}

/// [`quadrupole_difference`] on a line along the unit vector `direction`: the upper point at `d`
/// metres from the point mass, the lower at `d + gap · direction`. `second` is in the same axes as
/// `d` and `direction` (the matter's own frame), kg m².
#[must_use]
pub fn quadrupole_difference_along(mass: f64, second: &[f64; 6], d: Vec3, direction: Vec3, gap: f64) -> f64 {
    if gap == 0.0 {
        return 0.0;
    }
    let lower = d + direction * gap;
    let (a2, b2) = (d.dot(d), lower.dot(lower));
    let (a, b) = (a2.sqrt(), b2.sqrt());
    let monopole = -mass * gap * direction.dot(d + lower) / (a * b * (a + b));
    let trace = second[0] + second[1] + second[2];
    let quadrupole = |p: Vec3, r2: f64| {
        let s = second;
        let dsd = s[0] * p.x * p.x
            + s[1] * p.y * p.y
            + s[2] * p.z * p.z
            + 2.0 * (s[3] * p.x * p.y + s[4] * p.x * p.z + s[5] * p.y * p.z);
        (3.0 * dsd - r2 * trace) / (2.0 * r2 * r2 * r2.sqrt())
    };
    monopole - (quadrupole(d, a2) - quadrupole(lower, b2))
}

/// [`octupole_difference`] on a line along the unit vector `direction`: the upper point at `d`
/// metres from the matter's centre of mass, the lower at `d + gap · direction`; `third` in the
/// same axes (the matter's own frame), kg m³.
#[must_use]
pub fn octupole_difference_along(third: &[f64; 10], d: Vec3, direction: Vec3, gap: f64) -> f64 {
    use super::tree::third_index;
    let term = |p: Vec3| {
        let d = p.to_array();
        let r2 = p.dot(p);
        let (mut cubic, mut trace) = (0.0, 0.0);
        for a in 0..3 {
            for b in 0..3 {
                for c in 0..3 {
                    cubic += third[third_index(a, b, c)] * d[a] * d[b] * d[c];
                }
            }
            for c in 0..3 {
                trace += third[third_index(a, a, c)] * d[c];
            }
        }
        -(5.0 * cubic - 3.0 * r2 * trace) / (2.0 * r2.powi(3) * r2.sqrt())
    };
    term(d) - term(d + direction * gap)
}

/// [`moments_bound`] for a line along the unit vector `direction`: matter of `mass` kg within
/// `reach` metres of the expansion centre, read at the upper point `d` (metres from the centre)
/// and the lower at `d + gap · direction`. Frames and the bound as [`moments_bound`]: the bound
/// depends on distances only, so it is the same however the pair is turned.
#[must_use]
pub fn moments_bound_along(mass: f64, reach: f64, first: usize, d: Vec3, direction: Vec3, gap: f64) -> f64 {
    let mass = mass.abs();
    if mass == 0.0 {
        return 0.0;
    }
    let order = i32::try_from(first).unwrap_or(i32::MAX);
    let lower = d + direction * gap;
    let point = |r: f64| {
        let q = reach / r;
        if q < 1.0 { mass / r * q.powi(order) / (1.0 - q) } else { f64::INFINITY }
    };
    let ends = point(d.length()) + point(lower.length());
    // The segment's least distance from the centre: the foot of the perpendicular, kept on it.
    let foot = (-d.dot(direction)).clamp(gap.min(0.0), gap.max(0.0));
    let nearest = (d + direction * foot).length();
    let q = reach / nearest;
    let path = if q < 1.0 {
        let l = first as f64;
        gap.abs() * mass / (nearest * nearest)
            * q.powi(order)
            * ((l + 1.0) / (1.0 - q) + q / ((1.0 - q) * (1.0 - q)))
    } else {
        f64::INFINITY
    };
    ends.min(path)
}

/// A cut cell read as a point with its piece's quadrupole ([`super::cut::Representation::Second`]).
#[derive(Clone, Copy, Debug)]
struct Quad {
    /// The piece's centroid, metres, the body's frame.
    centre: Vec3,
    /// Kilograms.
    mass: f64,
    /// Its second central moments, kg m².
    second: [f64; 6],
    /// Its third central moments, kg m³ (read only by `Pieces` with its octupole, a measurement).
    third: [f64; 10],
    /// The cell's side, metres: within [`PRISM_WITHIN`] of it the piece is read as a cube there.
    side: f64,
    /// Metres: all of the piece is within this of `centre`: the centroid's distance from the cell's
    /// centre plus the cell's half-diagonal, or, for `Pieces` ([`TreeBody::with_pieces_within`]),
    /// its piece's farthest vertex from `centre` where that is nearer (TASK-S5-32). What
    /// [`moments_bound`] needs.
    reach: f64,
}

/// The most the orders from `first` on that a point read of matter leaves out can change
/// `(V(upper) − V(lower))/G`, kg/m: `mass` kg (its absolute value is taken), all of it within
/// `reach` metres of the expansion centre, read at two points on a vertical line whose horizontal
/// offset from the centre is `across` and whose heights over it are `below` and `above` (metres,
/// as [`cube_difference`] takes them).
///
/// With `A_l ≤ |M| e^l` (`e` the reach) the order-`l` term of the potential is at most
/// `A_l/R^{l+1}` and its gradient at most `(l + 1) A_l/R^{l+2}` (S4's
/// `the_legendre_gradient_bound_holds`). The bound is the smaller of the two points' potential
/// bounds added, `Σ_p (M/R_p) q_p^L/(1 − q_p)` with `q_p = e/R_p`, and the gradient's along the
/// segment, `|above − below| (M/R²) q^L [(L + 1)/(1 − q) + q/(1 − q)²]` with `R` the segment's
/// least distance from the centre; each is infinite where its series does not converge (`q ≥ 1`).
/// The left-out orders only: the rounding of the read is not in it.
#[must_use]
pub fn moments_bound(mass: f64, reach: f64, first: usize, across: [f64; 2], below: f64, above: f64) -> f64 {
    let mass = mass.abs();
    if mass == 0.0 {
        return 0.0;
    }
    let horizontal = across[0].hypot(across[1]);
    let order = i32::try_from(first).unwrap_or(i32::MAX);
    let point = |height: f64| {
        let r = horizontal.hypot(height);
        let q = reach / r;
        if q < 1.0 { mass / r * q.powi(order) / (1.0 - q) } else { f64::INFINITY }
    };
    let ends = point(below) + point(above);
    let nearest = if below.min(above) <= 0.0 && below.max(above) >= 0.0 {
        horizontal
    } else {
        horizontal.hypot(below.abs().min(above.abs()))
    };
    let q = reach / nearest;
    let path = if q < 1.0 {
        let l = first as f64;
        (above - below).abs() * mass / (nearest * nearest)
            * q.powi(order)
            * ((l + 1.0) / (1.0 - q) + q / ((1.0 - q) * (1.0 - q)))
    } else {
        f64::INFINITY
    };
    ends.min(path)
}

/// A voxel body as the forward model sees it: every leaf of a tree a uniform cube, the tree's
/// frame carried to where the body is.
pub struct TreeBody<P: Fn(Time) -> Vec3 + Sync> {
    /// The leaves in Morton order as SoA `(cx, cy, cz, mass, side)`.
    cubes: SoaCubes,
    /// The cut cells read as points with quadrupoles (`Second`), after the cubes; empty
    /// otherwise.
    quads: Vec<Quad>,
    /// The cut cells read as their exact pieces near an arm and as `quads` are beyond (`Pieces`),
    /// at the tree's density, after the quads; empty otherwise.
    solids: Vec<(super::cut::PieceSolid, Quad)>,
    /// Kilograms per cubic metre of the solids.
    density: f64,
    /// The graded leaves (TASK-S6-07), after the solids, when the tree is graded
    /// ([`VoxTree::graded`]): each read by [`super::graded::GradedCube::difference`]. Empty for a
    /// uniform body, whose read is then what it was.
    graded: Vec<super::graded::GradedCube>,
    /// For a graded `Pieces` body: each solid's best linear density `(a, b)` in the frame of its
    /// cell's centre (kg/m³, kg/m⁴), read near by the linear closed form; empty otherwise.
    linear: Vec<(f64, Vec3)>,
    /// For a graded `Pieces` body: a bound on each solid's residual's absolute mass, kg
    /// (`m + (|a| + Σ|b_i| s/2) V`, the piece's mass and its best linear density's); empty otherwise.
    residual: Vec<f64>,
    /// Whether the graded density has curvature across a leaf ([`VoxTree::graded_curved`]): its
    /// residual is then left out near and bounded by [`GradedLedger`].
    curved: bool,
    /// Within this many cells of an arm point a solid is read exactly.
    within: f64,
    /// Whether a solid beyond `within` adds its piece's octupole to `Second`'s read.
    octupole: bool,
    /// Where the body's frame is at a time: seconds on the scene's clock in, metres in the world's
    /// frame out. Whether and how it turns is [`Self::turn`].
    pub position: P,
    /// How the body is turned at a time (an instant on the scene's clock in; body frame to world
    /// frame out), or `None` (the default) for a body that does not turn. A body with none, or
    /// whose turn is exactly [`Quat::IDENTITY`] at the time asked, is read by the vertical code
    /// above, bit for bit as before turning existed; otherwise the arm points and the arm line
    /// are taken into the body's frame (`Rᵀ(p − x)`, `Rᵀẑ`) and read by the `_along` kernels.
    /// Set it with [`Self::turned`].
    turn: Option<Turn>,
    /// `(from, until)` on the scene's clock: it exists from the first up to the second.
    pub exists: (Time, Time),
    /// Times at which its motion is not smooth, on the scene's clock.
    pub breaks: Vec<Time>,
}

/// How a body is turned as a function of time: seconds on the scene's clock in, the turn from the
/// body's frame to the world's out.
pub type Turn = Box<dyn Fn(Time) -> Quat + Send + Sync>;

impl<P: Fn(Time) -> Vec3 + Sync> TreeBody<P> {
    /// The same body, turned as `turn` says at each time (see [`Self::turn`]'s documentation).
    /// `position` is then the position of the body's origin, the point the body turns about
    /// (for a spin about an offset pivot, the pose's position, not the pivot).
    #[must_use]
    pub fn turned(mut self, turn: impl Fn(Time) -> Quat + Send + Sync + 'static) -> Self {
        self.turn = Some(Box::new(turn));
        self
    }

    /// The body of `tree` (its leaves are copied: the tree need not outlive it), at `position`,
    /// always there.
    pub fn new(tree: &VoxTree, position: P) -> Self {
        let graded = tree
            .leaves
            .iter()
            .zip(&tree.graded)
            .enumerate()
            .map(|(n, (leaf, m))| {
                super::graded::GradedCube::of(
                    m,
                    tree.block_centre(leaf.key, leaf.level),
                    tree.side(leaf.level),
                    tree.graded_curved,
                    tree.graded_residual.get(n).copied().unwrap_or(f64::INFINITY),
                )
            })
            .collect::<Vec<_>>();
        let cubes = if graded.is_empty() {
            let mut out = SoaCubes::with_capacity(tree.leaves.len());
            for leaf in &tree.leaves {
                out.push(
                    tree.block_centre(leaf.key, leaf.level),
                    tree.leaf_mass(leaf),
                    tree.side(leaf.level),
                );
            }
            out
        } else {
            SoaCubes::default()
        };
        Self {
            cubes,
            quads: Vec::new(),
            solids: Vec::new(),
            density: 0.0,
            graded,
            linear: Vec::new(),
            residual: Vec::new(),
            curved: tree.graded_curved,
            within: 0.0,
            octupole: false,
            position,
            turn: None,
            exists: (Time::MIN, Time::MAX),
            breaks: Vec::new(),
        }
    }

    /// The body of `tree` read as `representation` says for its cut cells
    /// ([`super::cut::Representation`]); its other leaves are cubes, as [`Self::new`]. For a tree
    /// with no cuts, or `Sampled` or `Fill`, it is [`Self::new`] exactly (a cut leaf already
    /// weighs its piece and sits at its cell's centre). `Centroid` moves each cut cell's cube to
    /// its piece's centroid; `Second` reads it as a point with the piece's quadrupole there, or the
    /// `Centroid` cube within [`PRISM_WITHIN`] cells of the point asked about.
    /// `Pieces` needs its solids ([`Self::with_pieces`]); given only the tree it reads as `Second`.
    pub fn read_as(tree: &VoxTree, representation: super::cut::Representation, position: P) -> Self {
        use super::cut::Representation;
        let mut body = Self::new(tree, position);
        if tree.cuts.is_empty() || matches!(representation, Representation::Sampled | Representation::Fill) {
            return body;
        }
        if !body.graded.is_empty() {
            // A graded body: its cut cells as points with their graded moments (`Second`,
            // `Pieces`); its other leaves graded cubes. `Centroid` keeps every leaf a graded cube.
            if matches!(representation, Representation::Second | Representation::Pieces) {
                let graded = std::mem::take(&mut body.graded);
                for (leaf, g) in tree.leaves.iter().zip(graded) {
                    if tree.cut_of(leaf).is_some() {
                        let m = tree.leaf_moments(leaf);
                        let side = tree.side(0);
                        body.quads.push(Quad {
                            centre: m.centre,
                            mass: m.mass,
                            second: m.second,
                            third: m.third,
                            side,
                            reach: (m.centre - g.centre).length() + 0.5 * side * 3f64.sqrt(),
                        });
                    } else {
                        body.graded.push(g);
                    }
                }
            }
            return body;
        }
        let mut cubes = SoaCubes::with_capacity(body.cubes.len());
        for (i, leaf) in tree.leaves.iter().enumerate() {
            let Some(cut) = tree.cut_of(leaf) else {
                cubes.push(
                    Vec3::new(body.cubes.cx[i], body.cubes.cy[i], body.cubes.cz[i]),
                    body.cubes.mass[i],
                    body.cubes.side[i],
                );
                continue;
            };
            let mass = tree.leaf_mass(leaf);
            let side = tree.side(0);
            let cell = tree.block_centre(leaf.key, leaf.level);
            match representation {
                Representation::Second | Representation::Pieces => body.quads.push(Quad {
                    centre: cut.piece.centroid,
                    mass,
                    second: cut.piece.second.map(|s| tree.density * s),
                    third: cut.piece.third.map(|t| tree.density * t),
                    side,
                    reach: (cut.piece.centroid - cell).length() + 0.5 * side * 3f64.sqrt(),
                }),
                _ => cubes.push(cut.piece.centroid, mass, side),
            }
        }
        body.cubes = cubes;
        body
    }

    /// The body of `tree` read as [`super::cut::Representation::Pieces`]: each cut cell within
    /// [`super::cut::PIECE_WITHIN`] cells of the point asked about (from the cell's centre) as its
    /// exact piece, `solids` (from [`super::cut::piece_solids`], in the order of the tree's
    /// cuts), by the polyhedral closed form; beyond, as `Second` with the piece's octupole added
    /// (its third moments are kept anyway: 4 to 13 times nearer, `docs/slices/S5.md` §7.7). A tree with no cuts reads as
    /// [`Self::new`].
    ///
    /// # Panics
    /// When `solids` are not one for each cut cell of `tree`.
    pub fn with_pieces(tree: &VoxTree, solids: Vec<super::cut::PieceSolid>, position: P) -> Self {
        Self::with_pieces_within(tree, solids, super::cut::PIECE_WITHIN, true, position)
    }

    /// [`Self::with_pieces`] with the exact pieces read within `cells` cells of an arm point in
    /// place of [`super::cut::PIECE_WITHIN`], and beyond them, with `octupole`, `Second` and the
    /// piece's octupole: for measuring how far they must reach (infinite: every cut cell exact)
    /// and what the far read costs the near one.
    ///
    /// # Panics
    /// As [`Self::with_pieces`].
    pub fn with_pieces_within(
        tree: &VoxTree,
        solids: Vec<super::cut::PieceSolid>,
        cells: f64,
        octupole: bool,
        position: P,
    ) -> Self {
        let mut body = Self::read_as(tree, super::cut::Representation::Pieces, position);
        body.within = cells;
        body.octupole = octupole;
        assert_eq!(solids.len(), body.quads.len(), "one solid a cut cell");
        body.density = tree.density;
        if !tree.graded.is_empty() {
            body.linear = tree
                .cuts
                .iter()
                .map(|cut| {
                    let leaf = super::Leaf { key: cut.key, level: 0, count: 1, material: 0 };
                    let cell = tree.block_centre(cut.key, 0);
                    super::graded::best_linear(&cut.piece, &tree.leaf_moments(&leaf), cell)
                })
                .collect();
            let side = tree.side(0);
            body.residual = tree
                .cuts
                .iter()
                .zip(&body.linear)
                .map(|(cut, &(a, b))| {
                    let leaf = super::Leaf { key: cut.key, level: 0, count: 1, material: 0 };
                    let linear =
                        (a.abs() + (b.x.abs() + b.y.abs() + b.z.abs()) * 0.5 * side) * cut.piece.volume;
                    // Never more than the grading's own bound, where it has one.
                    let own = tree
                        .leaves
                        .binary_search_by_key(&cut.key, |l| l.key)
                        .ok()
                        .and_then(|n| tree.graded_residual.get(n))
                        .copied()
                        .unwrap_or(f64::INFINITY);
                    (tree.leaf_mass(&leaf) + linear).min(own)
                })
                .collect();
        }
        // Each far cell's reach from its piece's own vertices, where that is nearer than the
        // centroid's distance from the cell's centre plus the half-diagonal: every point of a
        // polyhedron is within its farthest vertex of any point (the distance is convex), and the
        // piece is within its parts. A margin of 4 ulps for the rounding of the distances.
        body.solids = solids
            .into_iter()
            .zip(std::mem::take(&mut body.quads))
            .map(|(solid, mut q)| {
                let far = solid
                    .parts
                    .iter()
                    .flat_map(|(_, f)| f.vertices().iter().map(|v| (solid.centre + *v - q.centre).length()))
                    .fold(0.0, f64::max);
                q.reach = q.reach.min(far * (1.0 + 4.0 * f64::EPSILON));
                (solid, q)
            })
            .collect();
        body
    }

    /// One leaf of `tree` alone, at `position`, always there: what that leaf adds. A graded tree's
    /// leaf is read as the graded cube it is ([`super::graded::GradedCube`]), so that the leaves'
    /// reads sum to the body's; a cut cell of a graded tree is read as its cell's cube of its
    /// graded moments (its pieces are the body's).
    pub fn single(tree: &VoxTree, leaf: &super::Leaf, position: P) -> Self {
        let centre = tree.block_centre(leaf.key, leaf.level);
        let (mass, side) = (tree.leaf_mass(leaf), tree.side(leaf.level));
        let graded = tree
            .graded_of(leaf)
            .map(|m| {
                let at = tree.leaves.binary_search_by_key(&leaf.key, |l| l.key).ok();
                let residual = at.and_then(|n| tree.graded_residual.get(n)).copied().unwrap_or(f64::INFINITY);
                super::graded::GradedCube::of(m, centre, side, tree.graded_curved, residual)
            })
            .into_iter()
            .collect::<Vec<_>>();
        let cubes = if graded.is_empty() {
            let mut out = SoaCubes::with_capacity(1);
            out.push(centre, mass, side);
            out
        } else {
            SoaCubes::default()
        };
        Self {
            cubes,
            quads: Vec::new(),
            solids: Vec::new(),
            density: 0.0,
            graded,
            linear: Vec::new(),
            residual: Vec::new(),
            curved: tree.graded_curved,
            within: 0.0,
            octupole: false,
            position,
            turn: None,
            exists: (Time::MIN, Time::MAX),
            breaks: Vec::new(),
        }
    }

    /// What the leaves weigh in all, kilograms: the cubes, then the cut cells' points, then the
    /// solids' pieces, then any graded leaves, each summed in the order the read sums them. For a
    /// uniform or graded body this is its tree's mass up to rounding.
    #[must_use]
    pub fn leaf_mass(&self) -> f64 {
        let mut total = self.cubes.total_mass();
        for q in &self.quads {
            total += q.mass;
        }
        for (_, q) in &self.solids {
            total += q.mass;
        }
        for g in &self.graded {
            total += g.mass;
        }
        total
    }

    /// How many cubes and points are summed at each point asked about.
    #[must_use]
    pub fn cubes(&self) -> usize {
        self.cubes.len() + self.quads.len() + self.solids.len() + self.graded.len()
    }

    /// The ledger of a `Pieces` read ([`Self::with_pieces`]): a [`Source`] whose "difference" at
    /// each interferometer is the most that the cut cells read through their moments (those
    /// beyond the reach) leave out, [`moments_bound`] of each from the first order not read (4
    /// with the octupole, 3 without), kg/m and never negative. Read through the flight like the
    /// body (the quadrature's weights are positive) it bounds the read's error in radians at each
    /// interferometer; the gradiometer's is at most the two added (C3b, `docs/slices/S5.md` §7.20).
    ///
    /// Not in it: the rounding of the exact kernels (the cubes and the near pieces; C3a measures
    /// it at 3.3e-15 of the read). `None` for a body with cut cells read as `Second` (its cube
    /// near an arm is not bounded); zero for a body with no cut cells.
    #[must_use]
    pub fn ledger(&self) -> Option<PiecesLedger<'_, P>> {
        self.quads.is_empty().then_some(PiecesLedger { body: self, leave_out: None })
    }

    /// The ledger of a graded body's residual ([`GradedLedger`]): a [`Source`] whose "difference" at
    /// each interferometer is the most that the graded leaves' residuals, which the read leaves out
    /// near and in its high orders far, can change it (kg/m, never negative). Read through the
    /// flight like the body it bounds the read's error in radians at each interferometer. `None`
    /// for a body that is not graded or whose density has no curvature across a leaf.
    #[must_use]
    pub fn graded_ledger(&self) -> Option<GradedLedger<'_, P>> {
        (self.curved && (!self.graded.is_empty() || !self.linear.is_empty()))
            .then_some(GradedLedger { body: self, leave_out: None })
    }

    /// Whether a cut cell is read as its exact piece at this interferometer: its cell's centre
    /// within the reach (`within` cells) of either arm point.
    fn is_near(
        &self,
        solid: &super::cut::PieceSolid,
        q: &Quad,
        offset: Vec3,
        height: f64,
        lower: f64,
        upper: f64,
    ) -> bool {
        let at = offset + solid.centre;
        let (below, above) = (height + lower - at.z, height + upper - at.z);
        let horizontal = at.x * at.x + at.y * at.y;
        let nearer = (horizontal + below * below).min(horizontal + above * above).sqrt();
        nearer < self.within * q.side
    }

    /// A cut cell's piece by the polyhedral closed form, kg/m.
    fn piece_exact(&self, k: usize, offset: Vec3, height: f64, lower: f64, upper: f64) -> f64 {
        let solid = &self.solids[k].0;
        let at = offset + solid.centre;
        let (below, above) = (height + lower - at.z, height + upper - at.z);
        if let Some(&(a, b)) = self.linear.get(k) {
            // A graded piece: its best linear density by the linear closed form, part by part.
            return solid
                .parts
                .iter()
                .map(|(sign, part)| {
                    let at_point =
                        |h: f64| part.field_linear(sign * a, b * *sign, Vec3::new(-at.x, -at.y, h)).potential;
                    if lower == upper { 0.0 } else { at_point(above) - at_point(below) }
                })
                .sum();
        }
        solid
            .parts
            .iter()
            .map(|(sign, part)| {
                part.difference(sign * self.density, [-at.x, -at.y], below, above, lower - upper)
            })
            .sum()
    }

    /// A cut cell's piece through its moments about its centroid: `Second`, with the octupole when
    /// the body keeps it, kg/m.
    fn piece_by_moments(&self, q: &Quad, offset: Vec3, height: f64, lower: f64, upper: f64) -> f64 {
        let at = offset + q.centre;
        let (below, above) = (height + lower - at.z, height + upper - at.z);
        let mut sum = quadrupole_difference(q.mass, &q.second, [-at.x, -at.y], below, above, lower - upper);
        if self.octupole {
            sum += octupole_difference(&q.third, [-at.x, -at.y], below, above);
        }
        sum
    }

    /// [`moments_bound`] of a cut cell read through its moments, kg/m.
    fn piece_bound(&self, q: &Quad, offset: Vec3, height: f64, lower: f64, upper: f64) -> f64 {
        let at = offset + q.centre;
        let first = if self.octupole { 4 } else { 3 };
        moments_bound(q.mass, q.reach, first, [-at.x, -at.y], height + lower - at.z, height + upper - at.z)
    }

    /// Cut cell `k` of a `Pieces` body at one interferometer (arguments as [`Source::difference`]
    /// for one height): `(as the read takes it, its exact piece, its ledger term)`, the term
    /// `None` when the read takes the exact piece. For the tests of the ledger, cell by cell.
    #[cfg(test)]
    pub(crate) fn piece_terms(
        &self,
        k: usize,
        tower: Vec3,
        height: f64,
        lower: f64,
        upper: f64,
        time: Time,
    ) -> (f64, f64, Option<f64>) {
        let offset = (self.position)(time) - tower;
        let (solid, q) = &self.solids[k];
        let exact = self.piece_exact(k, offset, height, lower, upper);
        if self.is_near(solid, q, offset, height, lower, upper) {
            (exact, exact, None)
        } else {
            let bound = self.piece_bound(q, offset, height, lower, upper);
            (self.piece_by_moments(q, offset, height, lower, upper), exact, Some(bound))
        }
    }

    /// Cut cell `k`'s centre's distance from the nearer arm point of one interferometer, metres
    /// (arguments as [`Self::piece_terms`]).
    #[cfg(test)]
    pub(crate) fn piece_distance(
        &self,
        k: usize,
        tower: Vec3,
        height: f64,
        lower: f64,
        upper: f64,
        time: Time,
    ) -> f64 {
        let at = (self.position)(time) - tower + self.solids[k].0.centre;
        let horizontal = at.x.hypot(at.y);
        horizontal.hypot((height + lower - at.z).abs().min((height + upper - at.z).abs()))
    }

    /// How many cut cells a `Pieces` body reads as solids or through their moments.
    #[cfg(test)]
    pub(crate) fn pieces(&self) -> usize {
        self.solids.len()
    }
}

impl<P: Fn(Time) -> Vec3 + Sync> TreeBody<P> {
    /// The turn at `time` if there is one that is not exactly none: the case that is read in the
    /// body's frame. `None` takes the vertical code.
    fn turn_at(&self, time: Time) -> Option<Quat> {
        self.turn.as_ref().map(|f| f(time)).filter(|q| !q.is_identity())
    }

    /// The nearer of the two arm points' distances from `from`, metres: `top` and
    /// `top + direction · gap` are the points, both relative to the matter's frame.
    fn nearer_along(top: Vec3, direction: Vec3, gap: f64) -> f64 {
        top.length().min((top + direction * gap).length())
    }

    /// [`Self::is_near`] with the arm points in the body's frame.
    fn is_near_along(
        &self,
        solid: &super::cut::PieceSolid,
        q: &Quad,
        top: Vec3,
        direction: Vec3,
        gap: f64,
    ) -> bool {
        Self::nearer_along(top - solid.centre, direction, gap) < self.within * q.side
    }

    /// [`Self::piece_exact`] with the arm points in the body's frame.
    fn piece_exact_along(
        &self,
        k: usize,
        solid: &super::cut::PieceSolid,
        top: Vec3,
        direction: Vec3,
        gap: f64,
    ) -> f64 {
        let d = top - solid.centre;
        if let Some(&(a, b)) = self.linear.get(k) {
            if gap == 0.0 {
                return 0.0;
            }
            let lower = d + direction * gap;
            return solid
                .parts
                .iter()
                .map(|(sign, part)| {
                    part.field_linear(sign * a, b * *sign, d).potential
                        - part.field_linear(sign * a, b * *sign, lower).potential
                })
                .sum();
        }
        solid
            .parts
            .iter()
            .map(|(sign, part)| part.difference_along(sign * self.density, d, direction, gap))
            .sum()
    }

    /// [`Self::piece_by_moments`] with the arm points in the body's frame.
    fn piece_by_moments_along(&self, q: &Quad, top: Vec3, direction: Vec3, gap: f64) -> f64 {
        let d = top - q.centre;
        let mut sum = quadrupole_difference_along(q.mass, &q.second, d, direction, gap);
        if self.octupole {
            sum += octupole_difference_along(&q.third, d, direction, gap);
        }
        sum
    }

    /// [`Self::piece_bound`] with the arm points in the body's frame.
    fn piece_bound_along(&self, q: &Quad, top: Vec3, direction: Vec3, gap: f64) -> f64 {
        let first = if self.octupole { 4 } else { 3 };
        moments_bound_along(q.mass, q.reach, first, top - q.centre, direction, gap)
    }

    /// The read of a turned body (`turn` not the identity), as [`Source::difference`] takes its
    /// arguments: each arm point and the arm line taken into the body's frame once, then every
    /// leaf by the `_along` kernels.
    fn difference_turned(
        &self,
        turn: Quat,
        tower: Vec3,
        heights: [f64; 2],
        lower: f64,
        upper: f64,
        time: Time,
    ) -> [f64; 2] {
        let offset = (self.position)(time) - tower;
        let direction = turn.rotate_inverse(Vec3::Z);
        let gap = lower - upper;
        let tops = heights.map(|height| upper_point_in_body(turn, offset, height, upper));
        let mut sums = [0.0; 2];
        for i in 0..self.cubes.len() {
            let centre = Vec3::new(self.cubes.cx[i], self.cubes.cy[i], self.cubes.cz[i]);
            let mass = self.cubes.mass[i];
            let side = self.cubes.side[i];
            sums[0] += cube_difference_along(mass, side, tops[0] - centre, direction, gap);
            sums[1] += cube_difference_along(mass, side, tops[1] - centre, direction, gap);
        }
        for (h_idx, &top) in tops.iter().enumerate() {
            let mut sum = 0.0;
            for q in &self.quads {
                let d = top - q.centre;
                sum += if Self::nearer_along(d, direction, gap) < PRISM_WITHIN * q.side {
                    cube_difference_along(q.mass, q.side, d, direction, gap)
                } else {
                    quadrupole_difference_along(q.mass, &q.second, d, direction, gap)
                };
            }
            for (k, (solid, q)) in self.solids.iter().enumerate() {
                sum += if self.is_near_along(solid, q, top, direction, gap) {
                    self.piece_exact_along(k, solid, top, direction, gap)
                } else {
                    self.piece_by_moments_along(q, top, direction, gap)
                };
            }
            for g in &self.graded {
                sum += g.difference_along(top - g.centre, direction, gap);
            }
            sums[h_idx] += sum;
        }
        sums
    }
}

/// The ledger of a `Pieces` read ([`TreeBody::ledger`]): what the cut cells read through their
/// moments may leave out, as a [`Source`] (kg/m at each interferometer, never negative).
pub struct PiecesLedger<'a, P: Fn(Time) -> Vec3 + Sync> {
    body: &'a TreeBody<P>,
    /// A control only: one cut cell (by its index in the tree's cuts) whose term is left out of
    /// the ledger. `None` for every read.
    leave_out: Option<usize>,
}

impl<P: Fn(Time) -> Vec3 + Sync> PiecesLedger<'_, P> {
    /// The same ledger with cut cell `k`'s term left out: a control that must fail, never for a
    /// read.
    #[cfg(test)]
    pub(crate) fn leaving_out(mut self, k: usize) -> Self {
        self.leave_out = Some(k);
        self
    }
}

impl<P: Fn(Time) -> Vec3 + Sync> Source for PiecesLedger<'_, P> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let body = self.body;
        if !(time >= body.exists.0 && time < body.exists.1) {
            return [0.0; 2];
        }
        let offset = (body.position)(time) - tower;
        if let Some(turn) = body.turn_at(time) {
            let direction = turn.rotate_inverse(Vec3::Z);
            let gap = lower - upper;
            return heights.map(|height| {
                let top = upper_point_in_body(turn, offset, height, upper);
                body.solids
                    .iter()
                    .enumerate()
                    .filter(|(k, (solid, q))| {
                        Some(*k) != self.leave_out && !body.is_near_along(solid, q, top, direction, gap)
                    })
                    .map(|(_, (_, q))| body.piece_bound_along(q, top, direction, gap))
                    .sum()
            });
        }
        heights.map(|height| {
            body.solids
                .iter()
                .enumerate()
                .filter(|(k, (solid, q))| {
                    Some(*k) != self.leave_out && !body.is_near(solid, q, offset, height, lower, upper)
                })
                .map(|(_, (_, q))| body.piece_bound(q, offset, height, lower, upper))
                .sum()
        })
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        self.body.breaks(from, to, out);
    }
}

/// The ledger of a graded body's residual ([`TreeBody::graded_ledger`]): what the graded leaves
/// leave out of their density's curvature, as a [`Source`] (kg/m at each interferometer, never
/// negative). A graded cube: [`super::graded::GradedCube::residual_bound`]. A graded cut cell read
/// by its exact piece (`Pieces`, near): its best linear density is all the closed form takes, so
/// its whole residual is left out, bounded by its absolute mass over the arm points' distances
/// from its cell; far, the cell's moments are [`PiecesLedger`]'s (to the third order, the rest
/// bounded there).
pub struct GradedLedger<'a, P: Fn(Time) -> Vec3 + Sync> {
    body: &'a TreeBody<P>,
    /// A control only: one graded full leaf (by its index in `body.graded`) whose term is left out
    /// of the ledger. `None` for every read.
    leave_out: Option<usize>,
}

impl<P: Fn(Time) -> Vec3 + Sync> GradedLedger<'_, P> {
    /// The same ledger with graded leaf `k`'s term left out: a control that must fail, never for a
    /// read.
    #[cfg(test)]
    pub(crate) fn leaving_out(mut self, k: usize) -> Self {
        self.leave_out = Some(k);
        self
    }
}

impl<P: Fn(Time) -> Vec3 + Sync> Source for GradedLedger<'_, P> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        let body = self.body;
        if !(time >= body.exists.0 && time < body.exists.1) {
            return [0.0; 2];
        }
        let offset = (body.position)(time) - tower;
        if let Some(turn) = body.turn_at(time) {
            let direction = turn.rotate_inverse(Vec3::Z);
            let gap = lower - upper;
            return heights.map(|height| {
                let top = upper_point_in_body(turn, offset, height, upper);
                let mut sum = 0.0;
                for (k, g) in body.graded.iter().enumerate() {
                    if Some(k) != self.leave_out {
                        sum += g.residual_bound_along(top - g.centre, direction, gap);
                    }
                }
                for (k, (solid, q)) in body.solids.iter().enumerate() {
                    if !body.is_near_along(solid, q, top, direction, gap) {
                        continue;
                    }
                    let Some(&residual) = body.residual.get(k) else { continue };
                    sum += super::graded::whole_residual_bound_along(
                        residual,
                        q.side,
                        top - solid.centre,
                        direction,
                        gap,
                    );
                }
                sum
            });
        }
        heights.map(|height| {
            let mut sum = 0.0;
            for (k, g) in body.graded.iter().enumerate() {
                if Some(k) != self.leave_out {
                    let at = offset + g.centre;
                    sum += g.residual_bound([-at.x, -at.y], height + lower - at.z, height + upper - at.z);
                }
            }
            for (k, (solid, q)) in body.solids.iter().enumerate() {
                if !body.is_near(solid, q, offset, height, lower, upper) {
                    continue;
                }
                let Some(&residual) = body.residual.get(k) else { continue };
                let at = offset + solid.centre;
                sum += super::graded::whole_residual_bound(
                    residual,
                    q.side,
                    [-at.x, -at.y],
                    height + lower - at.z,
                    height + upper - at.z,
                );
            }
            sum
        })
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        self.body.breaks(from, to, out);
    }
}

impl<P: Fn(Time) -> Vec3 + Sync> Source for TreeBody<P> {
    fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, time: Time) -> [f64; 2] {
        if !(time >= self.exists.0 && time < self.exists.1) {
            return [0.0; 2];
        }
        let gap = lower - upper;
        if gap == 0.0 {
            return [0.0; 2];
        }
        if let Some(turn) = self.turn_at(time) {
            return self.difference_turned(turn, tower, heights, lower, upper, time);
        }
        // The local frame first: the body's frame relative to the tower's base, then each leaf
        // evaluated in SoA [f64; 4] paired interferometer blocks while preserving bit-exact order.
        let offset = (self.position)(time) - tower;
        let mut sums = [0.0; 2];
        if !self.cubes.is_empty() {
            let mut unused = KernelCounts::default();
            self.cubes.sum_adaptive_range_paired_into::<false, false>(
                0..self.cubes.len(),
                &mut sums,
                &mut unused,
                offset,
                heights,
                lower,
                upper,
            );
        }
        for (h_idx, &height) in heights.iter().enumerate() {
            let mut sum = sums[h_idx];
            for q in &self.quads {
                let at = offset + q.centre;
                let (below, above) = (height + lower - at.z, height + upper - at.z);
                let across = [-at.x, -at.y];
                let horizontal = across[0] * across[0] + across[1] * across[1];
                let nearer = (horizontal + below * below).min(horizontal + above * above).sqrt();
                sum += if nearer < PRISM_WITHIN * q.side {
                    cube_difference(q.mass, q.side, across, below, above, gap)
                } else {
                    quadrupole_difference(q.mass, &q.second, across, below, above, gap)
                };
            }
            for (k, (solid, q)) in self.solids.iter().enumerate() {
                sum += if self.is_near(solid, q, offset, height, lower, upper) {
                    self.piece_exact(k, offset, height, lower, upper)
                } else {
                    self.piece_by_moments(q, offset, height, lower, upper)
                };
            }
            for g in &self.graded {
                let at = offset + g.centre;
                let (below, above) = (height + lower - at.z, height + upper - at.z);
                sum += g.difference([-at.x, -at.y], below, above, gap);
            }
            sums[h_idx] = sum;
        }
        sums
    }

    fn breaks(&self, from: Time, to: Time, out: &mut Vec<Time>) {
        let ends = [self.exists.0, self.exists.1];
        out.extend(self.breaks.iter().chain(&ends).copied().filter(|t| *t > from && *t < to));
    }
}

/// The potential over G of a uniform cube by a Gauss–Legendre product rule of `points` per axis,
/// summed with compensation: the reference the kernel is tested against (good where the point is
/// well outside the cube).
#[must_use]
pub fn cube_by_quadrature(mass: f64, side: f64, d: Vec3, points: usize) -> f64 {
    let rule = crate::forward::gauss_legendre(points);
    let h = 0.5 * side;
    let (mut sum, mut carry) = (0.0f64, 0.0f64);
    for &(x, wx) in &rule {
        for &(y, wy) in &rule {
            for &(z, wz) in &rule {
                let p = Vec3::new(h * x, h * y, h * z);
                let term = wx * wy * wz / (d - p).length();
                // Neumaier's sum.
                let t = sum + term;
                carry += if sum.abs() >= term.abs() { (sum - t) + term } else { (term - t) + sum };
                sum = t;
            }
        }
    }
    -mass * (sum + carry) / 8.0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 64 directions spread over the sphere, with the axes and diagonals among them.
    fn directions() -> Vec<Vec3> {
        let mut out = vec![
            Vec3::X,
            Vec3::Y,
            Vec3::Z,
            Vec3::new(1.0, 1.0, 1.0).normalised(),
            Vec3::new(1.0, 1.0, 0.0).normalised(),
        ];
        let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        for k in 0..59 {
            let z = 1.0 - 2.0 * (k as f64 + 0.5) / 59.0;
            let r = (1.0 - z * z).sqrt();
            out.push(Vec3::new(r * (golden * k as f64).cos(), r * (golden * k as f64).sin(), z));
        }
        out
    }

    #[test]
    fn the_fourth_order_term_is_the_design_s() {
        for n in directions() {
            let sum4 = n.x.powi(4) + n.y.powi(4) + n.z.powi(4);
            let want = -(7.0 / 60.0) * (5.0 * sum4 - 3.0);
            assert!((q(4, n) - want).abs() < 1e-14, "{n:?}: {} against {want}", q(4, n));
        }
        // The terms a cube does not have: l = 2 (and odd l) are not in the table at all.
        assert!(table()[2].is_empty() && table()[5].is_empty());
        // Control: Q_6 is not Q_4.
        assert!((q(6, Vec3::Z) - q(4, Vec3::Z)).abs() > 1e-3);
    }

    /// A unit vector from `k`, spread over the sphere (a fixed sequence, the same every run).
    fn direction(k: u64) -> Vec3 {
        let u = |m: u64| {
            let mut z =
                k.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(m.wrapping_mul(0xD1B5_4A32_D192_ED03));
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let (z, phi) = (2.0 * u(1) - 1.0, std::f64::consts::TAU * u(2));
        let r = (1.0 - z * z).sqrt();
        Vec3::new(r * phi.cos(), r * phi.sin(), z)
    }

    /// The largest `s/(2R)` at which the kernel's series has a term of order `l`: where
    /// [`order_needed`] gives an order of at least `l`, scanned from the cube out.
    fn widest_ratio(l: usize) -> f64 {
        let mut ratio = 0.0f64;
        for k in 1..=20_000 {
            let distance = 0.5 + f64::from(k) * 1e-3;
            if order_needed(1.0, distance).is_some_and(|o| o >= l) {
                ratio = ratio.max(0.5 / distance);
            }
        }
        ratio
    }

    #[test]
    fn the_series_at_a_given_order_is_the_kernel_s_branch() {
        // TASK-S25-07: `series_difference` at the order the kernel would take is the kernel's
        // difference, bit for bit, wherever the kernel takes the series; and `order_within` at
        // `SERIES_EPSILON` is `order_needed`. Control: one order lower differs.
        let mut seed = 11u64;
        let mut unit = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut same, mut lower_differs) = (0, 0);
        for _ in 0..20_000 {
            let side = 0.05 + 2.0 * unit();
            let across = [40.0 * (unit() - 0.5), 40.0 * (unit() - 0.5)];
            let below = 30.0 * (unit() - 0.5);
            let gap = 0.5 + 5.0 * unit();
            let above = below - gap;
            let h = across[0].hypot(across[1]);
            let nearer = h.hypot(below).min(h.hypot(above));
            assert_eq!(order_within(side, nearer, SERIES_EPSILON), order_needed(side, nearer));
            let Some(order) = order_needed(side, nearer) else { continue };
            let kernel = cube_difference(2.5, side, across, below, above, gap);
            assert_eq!(
                series_difference(2.5, side, across, below, above, gap, order).to_bits(),
                kernel.to_bits()
            );
            same += 1;
            if order >= 6 {
                let lower = series_difference(2.5, side, across, below, above, gap, order - 2);
                lower_differs += usize::from(lower.to_bits() != kernel.to_bits());
            }
        }
        assert!(same > 10_000, "{same}");
        assert!(lower_differs > 100, "control: one order lower differs {lower_differs}");
    }

    #[test]
    fn the_invariant_series_is_the_kernel_s() {
        // E3a (`docs/slices/S25.md` §3, TASK-S25-05): Q_l in the cube's invariants, at every
        // order 4 … 16 and 200,000 directions, against its monomials' form (S3's): each term of
        // the series, (s/2R)^l Q_l, within 1e-15 of the monopole at the widest ratio the kernel
        // takes it at. Control: one coefficient a part in 10⁹ off is caught.
        let ratios: Vec<f64> = (4..=MAX_ORDER).step_by(2).map(widest_ratio).collect();
        assert!(ratios.iter().all(|r| *r > 0.05 && *r < 0.2), "{ratios:?}");
        let mut worst = [0.0f64; 7];
        for k in 0..200_000 {
            let n = direction(k);
            for (i, l) in (4..=MAX_ORDER).step_by(2).enumerate() {
                let d = (q(l, n) - q_monomials(l, n)).abs() * ratios[i].powi(l as i32);
                worst[i] = worst[i].max(d);
            }
        }
        eprintln!("E3a: the worst term's difference over the monopole, l = 4 to 16: {worst:?}");
        assert!(worst.iter().all(|w| *w <= 1e-15), "{worst:?}");
        // Control: Q_4's σ₂ coefficient changed by a part in 10⁹.
        let off = |n: Vec3| {
            let (x, y, z) = (n.x * n.x, n.y * n.y, n.z * n.z);
            -7.0 / 30.0 + 7.0 / 6.0 * (1.0 + 1e-9) * (x * y + y * z + z * x)
        };
        let caught = (0..1000).any(|k| {
            let n = direction(k);
            (off(n) - q_monomials(4, n)).abs() * ratios[0].powi(4) > 1e-15
        });
        assert!(caught, "a coefficient a part in 10^9 off is caught");
    }

    /// An exact rational, for re-deriving the series' coefficients (small enough for `i128`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct Rational(i128, i128);

    impl Rational {
        fn new(n: i128, d: i128) -> Self {
            fn gcd(a: i128, b: i128) -> i128 {
                if b == 0 { a.abs() } else { gcd(b, a % b) }
            }
            let g = gcd(n, d).max(1) * d.signum();
            Self(n / g, d / g)
        }
        fn add(self, o: Self) -> Self {
            // Over the least common denominator, so that nothing passes `i128` on the way.
            fn gcd(a: i128, b: i128) -> i128 {
                if b == 0 { a.abs() } else { gcd(b, a % b) }
            }
            let l = self.1 / gcd(self.1, o.1) * o.1;
            Self::new(self.0 * (l / self.1) + o.0 * (l / o.1), l)
        }
        fn mul(self, o: Self) -> Self {
            let a = Self::new(self.0, o.1);
            let b = Self::new(o.0, self.1);
            Self::new(a.0 * b.0, a.1 * b.1)
        }
        fn pow(self, e: usize) -> Self {
            (0..e).fold(Self(1, 1), |acc, _| acc.mul(self))
        }
    }

    /// `q_terms(l)` in exact rationals: the same derivation, every step exact.
    fn q_terms_exact(l: usize) -> Vec<([usize; 3], Rational)> {
        let fact = |n: usize| (1..=n as i128).product::<i128>();
        let mean = |e: usize| if e % 2 == 1 { Rational(0, 1) } else { Rational(1, e as i128 + 1) };
        let mut terms: Vec<([usize; 3], Rational)> = Vec::new();
        for j in 0..=l / 2 {
            let sign = if j % 2 == 0 { 1 } else { -1 };
            let c = Rational::new(
                sign * fact(2 * l - 2 * j),
                (1i128 << l) * fact(j) * fact(l - j) * fact(l - 2 * j),
            );
            let m = l - 2 * j;
            for a in 0..=m {
                for b in 0..=m - a {
                    let cc = m - a - b;
                    let multinomial = Rational::new(fact(m), fact(a) * fact(b) * fact(cc));
                    let mut average = Rational(0, 1);
                    for p in 0..=j {
                        for q in 0..=j - p {
                            let t = j - p - q;
                            let w = Rational::new(fact(j), fact(p) * fact(q) * fact(t));
                            average = average
                                .add(w.mul(mean(a + 2 * p)).mul(mean(b + 2 * q)).mul(mean(cc + 2 * t)));
                        }
                    }
                    let coef = c.mul(multinomial).mul(average);
                    if coef.0 == 0 {
                        continue;
                    }
                    match terms.iter_mut().find(|t| t.0 == [a, b, cc]) {
                        Some(term) => term.1 = term.1.add(coef),
                        None => terms.push(([a, b, cc], coef)),
                    }
                }
            }
        }
        terms
    }

    /// `Q_l` at `n` from exact monomials.
    fn exact_at(terms: &[([usize; 3], Rational)], n: &[Rational; 3]) -> Rational {
        terms.iter().fold(Rational(0, 1), |acc, (p, c)| {
            acc.add(c.mul(n[0].pow(p[0])).mul(n[1].pow(p[1])).mul(n[2].pow(p[2])))
        })
    }

    /// `Q_l` at `n` from invariant coefficients, exactly; and the point's `(σ₂, σ₃)`.
    fn invariant_at(terms: &[(u8, u8, i64, i64)], n: &[Rational; 3]) -> (Rational, (Rational, Rational)) {
        let [x, y, z] = n.map(|v| v.mul(v));
        let s2 = x.mul(y).add(y.mul(z)).add(z.mul(x));
        let s3 = x.mul(y).mul(z);
        let value = terms.iter().fold(Rational(0, 1), |acc, &(i, j, num, den)| {
            acc.add(
                Rational::new(i128::from(num), i128::from(den))
                    .mul(s2.pow(usize::from(i)))
                    .mul(s3.pow(usize::from(j))),
            )
        });
        (value, (s2, s3))
    }

    #[test]
    fn the_invariant_coefficients_are_q_terms_exactly() {
        // E3a's exactness: at every rational point (a, b, c)/d of the unit sphere with d ≤ 15,
        // Q_l from `q_terms`' derivation (done again in exact rationals) and from [`INVARIANT`]
        // are the same rational, at every order, at more distinct points (σ₂, σ₃) than any order
        // has coefficients. Control: one coefficient off by one in its numerator is caught.
        let mut points = Vec::new();
        for d in 1..=15i128 {
            for a in 0..=d {
                for b in a..=d {
                    for c in b..=d {
                        if a * a + b * b + c * c == d * d {
                            points.push([Rational::new(a, d), Rational::new(b, d), Rational::new(c, d)]);
                        }
                    }
                }
            }
        }
        let mut distinct = std::collections::BTreeSet::new();
        for (k, l) in (4..=MAX_ORDER).step_by(2).enumerate() {
            let exact = q_terms_exact(l);
            for n in &points {
                let (value, sigma) = invariant_at(INVARIANT[k], n);
                assert_eq!(value, exact_at(&exact, n), "l = {l} at {n:?}");
                distinct.insert(sigma);
            }
            assert!(distinct.len() > INVARIANT[k].len(), "l = {l}: {} points", distinct.len());
        }
        // Control: Q_16's last coefficient off by one in its numerator.
        let mut wrong: Vec<(u8, u8, i64, i64)> = INVARIANT[6].to_vec();
        wrong[9].2 += 1;
        let exact = q_terms_exact(16);
        assert!(points.iter().any(|n| invariant_at(&wrong, n).0 != exact_at(&exact, n)));
    }

    #[test]
    fn the_invariant_series_is_closer_to_the_exact_value() {
        // Recorded beside E3a: at the rational points of the sphere, the invariant form in `f64`
        // against the exact value and the monomials' form against it (the monomials cancel at the
        // high orders). Control: both are close (the comparison is of the same numbers).
        let points = [
            [1i128, 2, 2, 3],
            [2, 3, 6, 7],
            [1, 4, 8, 9],
            [4, 4, 7, 9],
            [2, 6, 9, 11],
            [6, 6, 7, 11],
            [3, 4, 12, 13],
        ];
        let (mut inv, mut mono) = (0.0f64, 0.0f64);
        for l in (4..=MAX_ORDER).step_by(2) {
            let exact = q_terms_exact(l);
            for p in points {
                let r = [Rational::new(p[0], p[3]), Rational::new(p[1], p[3]), Rational::new(p[2], p[3])];
                let e = exact_at(&exact, &r);
                let truth = e.0 as f64 / e.1 as f64;
                let n = Vec3::new(
                    p[0] as f64 / p[3] as f64,
                    p[1] as f64 / p[3] as f64,
                    p[2] as f64 / p[3] as f64,
                );
                inv = inv.max((q(l, n) - truth).abs());
                mono = mono.max((q_monomials(l, n) - truth).abs());
            }
        }
        eprintln!("Q_l's worst error against the exact value: invariants {inv:.2e}, monomials {mono:.2e}");
        assert!(inv <= mono && inv < 1e-11 && mono < 1e-9, "{inv} {mono}");
    }

    /// The worst error over the sweep of the series to `order` against the quadrature, over its
    /// bound (≤ 1 means within it).
    fn series_against_bound(order: usize) -> f64 {
        let mut worst = 0f64;
        for ratio in [0.02, 0.05, 0.1, 0.2, 0.3] {
            for n in directions() {
                let d = n * (1.0 / ratio);
                let exact = cube_by_quadrature(1.0, 1.0, d, 24);
                let err = (cube_series(order, 1.0, 1.0, d) - exact).abs() / exact.abs();
                // A floor of the reference's own rounding.
                let bound = series_bound(order, 1.0, d.length()) + 1e-15;
                worst = worst.max(err / bound);
            }
        }
        worst
    }

    cav_validate::case! {
        test: validation_cube_series_is_within_its_bound,
        name: "voxel.cube_series_within_bound",
        subsystem: "voxel",
        slice: "S3",
        reference: ClosedForm,
        against: "Gauss–Legendre 24³ quadrature of the cube; s/R from 0.02 to 0.3, 64 directions; orders 0, 4, 8, 12: the worst error as a fraction of the series' own bound",
        unit: Relative,
        tolerance: 1.0,
        measure: cav_validate::Measured::Error([0, 4, 8, 12].into_iter().map(series_against_bound).fold(0.0, f64::max)),
    }

    /// The worst error of the kernel relative to |V|, against the quadrature from s/R = 1e-4 to
    /// 0.8 (where 24 points still converge), on and off the axes.
    fn kernel_error() -> f64 {
        let mut worst = 0f64;
        for ratio in [1e-4, 1e-3, 0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] {
            for n in directions() {
                let d = n * (1.0 / ratio);
                let exact = cube_by_quadrature(2.5, 1.0, d, if ratio > 0.5 { 48 } else { 24 });
                worst = worst.max((cube_potential(2.5, 1.0, d) - exact).abs() / exact.abs());
            }
        }
        worst
    }

    cav_validate::case! {
        test: validation_the_cube_kernel_is_exact,
        name: "voxel.cube_kernel_exact",
        subsystem: "voxel",
        slice: "S3",
        reference: ClosedForm,
        against: "Gauss–Legendre quadrature of the cube (24³, 48³ close) from s/R = 1e-4 to 0.8 in 64 directions: series or prism, as the kernel chooses",
        unit: Relative,
        tolerance: 1e-13,
        measure: cav_validate::Measured::Error(kernel_error()),
    }

    /// `(V_cube − V_point)/V_point` on the axis at `s/R = ratio`, by the kernel.
    fn deviation(ratio: f64) -> f64 {
        let d = Vec3::Z * (1.0 / ratio);
        let point = -1.0 / d.length();
        (cube_potential(1.0, 1.0, d) - point) / point
    }

    /// The log–log slope and the coefficient of the deviation over s/R from 0.01 to 0.1.
    fn approach_to_the_point() -> (f64, f64) {
        let (a, b) = (0.01, 0.1);
        let slope = (deviation(b) / deviation(a)).ln() / (b / a).ln();
        (slope, deviation(a) / a.powi(4))
    }

    cav_validate::case! {
        test: validation_the_cube_converges_to_the_point_mass,
        name: "voxel.cube_to_point_order",
        subsystem: "voxel",
        slice: "S3",
        reference: ClosedForm,
        against: "|V_cube − V_point|/|V_point| on the axis at s/R from 0.1 to 0.01: order 4 ± 0.02, and at 0.01 within 1% above the leading term 7/480·(s/R)⁴",
        unit: Relative,
        tolerance: 1.473e-10,
        order: (4.0, 0.02),
        measure: cav_validate::Measured::Convergence(
            [0.1, 0.05, 0.02, 0.01].into_iter().map(|r| (r, deviation(r).abs())).collect()
        ),
    }

    #[test]
    fn the_cube_approaches_the_point_as_the_fourth_power() {
        let (slope, coefficient) = approach_to_the_point();
        assert!((slope - 4.0).abs() <= 0.02, "{slope}");
        // On the axis the leading coefficient is 7/480 (−Q_4(ẑ)/16 = (7/60)·2/16), and the
        // cube is deeper than the point there.
        assert!((coefficient / (-7.0 / 480.0) - 1.0).abs() <= 0.01, "{coefficient}");
        // Control: a monopole-only "cube" has no fourth-order term at all.
        let d = Vec3::Z * 10.0;
        assert_eq!(cube_series(0, 1.0, 1.0, d), -1.0 / 10.0);
    }

    #[test]
    #[ignore = "a diagnostic: the kernel's error by distance"]
    fn kernel_error_by_distance() {
        for ratio in [1e-3, 0.05, 0.1, 0.12, 0.15, 0.17, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8] {
            let (mut worst, mut reference) = (0f64, 0f64);
            for n in directions() {
                let d = n * (1.0 / ratio);
                let exact = cube_by_quadrature(2.5, 1.0, d, 48);
                let other = cube_by_quadrature(2.5, 1.0, d, 64);
                worst = worst.max((cube_potential(2.5, 1.0, d) - exact).abs() / exact.abs());
                reference = reference.max((other - exact).abs() / exact.abs());
            }
            println!(
                "{ratio}: {worst:.3e} reference {reference:.1e} order {:?}",
                order_needed(1.0, 1.0 / ratio)
            );
        }
    }

    #[test]
    fn a_shifted_cube_keeps_its_digits() {
        let (mass, side) = (3.0, 0.05);
        let mut plain_worst = 0f64;
        for n in directions().into_iter().take(16) {
            let d = n * 0.6;
            // Where the plain difference is still good (a millimetre: 1.7e-3 of the potential),
            // the two agree.
            let shift = Vec3::new(1e-3, -4e-4, 2e-4);
            let plain = cube_potential(mass, side, d - shift) - cube_potential(mass, side, d);
            let kept = cube_shift(mass, side, d, shift);
            assert!((plain - kept).abs() <= 1e-11 * kept.abs(), "{n:?}: {plain} {kept}");
            // Antisymmetry: moving back undoes it.
            assert!((cube_shift(mass, side, d - shift, -shift) + kept).abs() <= 1e-14 * kept.abs());
            // A nanometre: linear in the shift to its own second order (|shift|/R ≈ 2e-9, and a
            // factor for the field's curvature), and to rounding: within 1e-7.
            let tiny = shift * 1e-6;
            let (one, two) = (cube_shift(mass, side, d, tiny), cube_shift(mass, side, d, tiny * 2.0));
            assert!((two - 2.0 * one).abs() <= 1e-7 * one.abs(), "{n:?}: {one} {two}");
            // Control: the plain difference of a nanometre has lost its digits (rounding of a
            // potential 2e9 times the change).
            let plain = cube_potential(mass, side, d - tiny) - cube_potential(mass, side, d);
            plain_worst = plain_worst.max((two - 2.0 * plain).abs() / one.abs());
        }
        assert!(plain_worst > 1e-7, "the plain difference kept its digits everywhere: {plain_worst}");
    }

    #[test]
    fn shifts_at_one_point_are_the_single_shift_s_bits() {
        let (mass, side) = (3.0, 0.05);
        // Shifts large and small along and across: a large one first, so that the correction at
        // `d` is first worked out for a higher order than the small ones that follow need (a
        // stale one is then wrong in the small shifts' digits), and large ones that take the
        // moved point into the closed form part way through.
        let shifts = [
            Vec3::new(0.25, 0.0, 0.1),
            Vec3::new(2e-6, 0.0, 0.0),
            Vec3::new(-1e-3, 4e-4, 0.0),
            Vec3::new(0.0, -0.45, 0.0),
            Vec3::new(3e-6, -1e-6, 2e-6),
        ];
        let (mut closed, mut reused, mut changed) = (0, 0, 0);
        for n in directions().into_iter().take(16) {
            for distance in [0.03, 0.12, 0.3, 0.6, 2.0] {
                let d = n * distance;
                let together = cube_shifts(mass, side, d, &shifts);
                let mut last = None;
                for (shift, got) in shifts.iter().zip(together) {
                    let one = cube_shift(mass, side, d, *shift);
                    assert_eq!(got.to_bits(), one.to_bits(), "{d:?} {shift:?}: {got} {one}");
                    // Which way it went, so that every way is seen.
                    match (order_needed(side, d.length()), order_needed(side, (d - *shift).length())) {
                        (Some(a), Some(b)) => {
                            let order = a.max(b);
                            if last == Some(order) {
                                reused += 1
                            } else if last.is_some() {
                                changed += 1
                            }
                            last = Some(order);
                        }
                        _ => closed += 1,
                    }
                }
            }
        }
        // Control: the cases reach the closed form, reuse the correction at `d`, and change order
        // after one was kept (where a stale correction would be wrong).
        assert!(closed > 0 && reused > 0 && changed > 0, "{closed} {reused} {changed}");
    }

    /// Neumaier's compensated sum.
    #[derive(Default)]
    struct Compensated {
        sum: f64,
        carry: f64,
    }

    impl Compensated {
        fn add(&mut self, term: f64) {
            let t = self.sum + term;
            self.carry +=
                if self.sum.abs() >= term.abs() { (self.sum - t) + term } else { (term - t) + self.sum };
            self.sum = t;
        }
        fn value(&self) -> f64 {
            self.sum + self.carry
        }
    }

    /// The reference difference for K1 (S5 §7.4): the cube split exactly into octants,
    /// recursively, until every part's series converges to rounding at the nearer point, each
    /// part's difference then the series' (no cancellation in the monopole), summed with
    /// compensation. No closed form anywhere, so the points must be outside the cube.
    fn series_reference(mass: f64, side: f64, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
        fn add(
            sum: &mut Compensated,
            mass: f64,
            side: f64,
            across: [f64; 2],
            below: f64,
            above: f64,
            gap: f64,
        ) {
            let horizontal = across[0] * across[0] + across[1] * across[1];
            let nearer = (horizontal + below * below).sqrt().min((horizontal + above * above).sqrt());
            if order_needed(side, nearer).is_some() {
                // The kernel's series branch (nothing else is taken where the series converges).
                sum.add(difference_within(mass, side, across, below, above, gap, 0.0, 0));
            } else {
                assert!(side > 1e-6, "the reference needs the points outside the cube");
                for c in octants(side) {
                    let across = [across[0] - c.x, across[1] - c.y];
                    add(sum, 0.125 * mass, 0.5 * side, across, below - c.z, above - c.z, gap);
                }
            }
        }
        let mut sum = Compensated::default();
        add(&mut sum, mass, side, across, below, above, gap);
        sum.value()
    }

    /// The difference's scale `S` of §7.4 (and of [`DIFFERENCE_EPSILON`]).
    fn difference_scale(mass: f64, side: f64, across: [f64; 2], below: f64, above: f64, gap: f64) -> f64 {
        let horizontal = across[0] * across[0] + across[1] * across[1];
        let nearer = (horizontal + below * below).sqrt().min((horizontal + above * above).sqrt());
        let rho = nearer.max(side);
        mass.abs() * (gap.abs() / (rho * rho)).min(1.0 / rho)
    }

    /// K1's cases: `(mass, side, across, below, above, gap)` for blocks of side 1, 4, 16 m at
    /// 2,000 kg/m³, the line 0.1 m and 1.5 m from a face, five heights over the block's span, gaps
    /// of 1 mm to 3 m (the upper point above the lower).
    fn large_block_cases() -> Vec<(f64, f64, [f64; 2], f64, f64, f64)> {
        let mut out = Vec::new();
        for side in [1.0, 4.0, 16.0] {
            let mass = 2000.0 * side * side * side;
            for face in [0.1, 1.5] {
                // Non-dyadic offsets, so that rounding is seen.
                let across = [-(0.5 * side + face), 0.137 * side];
                for height in [-0.61, -0.27, 0.031, 0.29, 0.58] {
                    for rise in [1e-3, 1e-2, 0.1, 1.0, 3.0] {
                        let below = height * side;
                        out.push((mass, side, across, below, below + rise, -rise));
                    }
                }
            }
        }
        out
    }

    /// The worst `|difference − reference| / S` over K1's cases with the closed form's allowance
    /// `epsilon` (infinite: S3's fixed switch).
    fn large_block_error(epsilon: f64) -> f64 {
        // The reference, once a process (the control asks twice).
        static REFERENCE: std::sync::OnceLock<Vec<f64>> = std::sync::OnceLock::new();
        let reference = REFERENCE.get_or_init(|| {
            large_block_cases()
                .into_iter()
                .map(|(m, s, across, below, above, gap)| series_reference(m, s, across, below, above, gap))
                .collect()
        });
        large_block_cases()
            .into_iter()
            .zip(reference)
            .map(|((m, s, across, below, above, gap), want)| {
                let got = difference_within(m, s, across, below, above, gap, epsilon, 0);
                (got - want).abs() / difference_scale(m, s, across, below, above, gap)
            })
            .fold(0.0, f64::max)
    }

    cav_validate::case! {
        test: validation_the_difference_near_a_large_block_keeps_its_digits,
        name: "kernel.difference_near_a_large_block",
        subsystem: "voxel",
        slice: "S5",
        reference: ClosedForm,
        against: "blocks of side 1, 4, 16 m 0.1 and 1.5 m from the line, five heights, gaps 1 mm to 3 m: cube_difference against the block split into octants until every part's series converges (no closed form), relative to the difference's scale S = M·min(|gap|/ρ², 1/ρ)",
        unit: Relative,
        tolerance: 1e-12,
        measure: cav_validate::Measured::Error(large_block_error(DIFFERENCE_EPSILON)),
    }

    #[test]
    fn s3_s_fixed_switch_loses_the_difference_s_digits() {
        // Control for K1: the closed form for every cube within PRISM_WITHIN sides fails it.
        let s3 = large_block_error(f64::INFINITY);
        assert!(s3 > 1e-12, "S3's switch kept the digits: {s3:.3e}");
        // And the kernel's own allowance does better than S3's on the same cases.
        let now = large_block_error(DIFFERENCE_EPSILON);
        assert!(now < s3, "{now:.3e} {s3:.3e}");
    }

    #[test]
    #[ignore = "a diagnostic: K1's error and its cost by the closed form's allowance"]
    fn large_block_error_by_allowance() {
        for epsilon in [f64::INFINITY, 1e-11, 3e-12, 1e-12, 3e-13, 1e-13] {
            let started = std::time::Instant::now();
            let error = large_block_error(epsilon);
            let reference = std::time::Instant::now();
            for (m, s, across, below, above, gap) in large_block_cases() {
                std::hint::black_box(difference_within(m, s, across, below, above, gap, epsilon, 0));
            }
            println!(
                "allowance {epsilon:.0e}: K1 error {error:.3e} of S; the kernel's {} cases in {:.3} ms (with the reference {:.3} s)",
                large_block_cases().len(),
                reference.elapsed().as_secs_f64() * 1e3,
                (reference - started).as_secs_f64()
            );
        }
    }

    #[test]
    #[ignore = "a diagnostic: the closed form's difference error over the size of its terms"]
    fn closed_form_rounding() {
        // For cubes within PRISM_WITHIN sides (the closed form taken whole), the error of the
        // closed-form difference against the series reference over ε × (the two points' term
        // sizes): what CLOSED_FORM_ROUNDING must be at least.
        let mut worst = 0f64;
        let mut by_case = Vec::new();
        for side in [0.05, 0.4, 1.0, 4.0, 16.0, 64.0] {
            let mass = 2000.0 * side * side * side;
            for face in [0.02, 0.1, 0.5, 1.0, 1.5] {
                for lateral in [0.137, 0.41] {
                    let across = [-(0.5 * side + face * side), lateral * side];
                    for height in [-0.61, -0.27, 0.031, 0.29, 0.58] {
                        for rise in [1e-3, 1e-2, 0.1, 1.0, 3.0] {
                            let below = height * side;
                            let above = below + rise;
                            let du = Vec3::new(across[0], across[1], above);
                            let dl = Vec3::new(across[0], across[1], below);
                            if order_needed(side, du.length().min(dl.length())).is_some() {
                                continue;
                            }
                            let (u, us) = potential_and_size(mass, side, du);
                            let (l, ls) = potential_and_size(mass, side, dl);
                            let want = series_reference(mass, side, across, below, above, -rise);
                            let ratio = ((u - l) - want).abs() / (f64::EPSILON * (us + ls));
                            worst = worst.max(ratio);
                            by_case.push((ratio, side, face, rise));
                        }
                    }
                }
            }
        }
        by_case.sort_by(|a, b| b.0.total_cmp(&a.0));
        for (ratio, side, face, rise) in by_case.iter().take(12) {
            println!("ratio {ratio:.3} side {side} face {face}·s rise {rise}");
        }
        let mean = by_case.iter().map(|c| c.0).sum::<f64>() / by_case.len() as f64;
        println!("worst {worst:.3}, mean {mean:.3} over {} cases", by_case.len());
    }

    /// A block as a source of the forward model, by a difference rule.
    struct Block {
        mass: f64,
        side: f64,
        centre: Vec3,
        rule: Rule,
    }

    type Rule = fn(f64, f64, [f64; 2], f64, f64, f64) -> f64;

    impl Source for Block {
        fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _: Time) -> [f64; 2] {
            let at = self.centre - tower;
            heights.map(|height| {
                let (below, above) = (height + lower - at.z, height + upper - at.z);
                (self.rule)(self.mass, self.side, [-at.x, -at.y], below, above, lower - upper)
            })
        }
    }

    /// A voxel tree's leaves as a source, by a difference rule.
    struct Leaves {
        cubes: Vec<(Vec3, f64, f64)>,
        rule: Rule,
    }

    impl Source for Leaves {
        fn difference(&self, tower: Vec3, heights: [f64; 2], lower: f64, upper: f64, _: Time) -> [f64; 2] {
            heights.map(|height| {
                let mut sum = 0.0;
                for &(centre, mass, side) in &self.cubes {
                    let at = centre - tower;
                    let (below, above) = (height + lower - at.z, height + upper - at.z);
                    sum += (self.rule)(mass, side, [-at.x, -at.y], below, above, lower - upper);
                }
                sum
            })
        }
    }

    #[test]
    #[ignore = "a diagnostic: K3, the time of a voxel sphere's read by S3's switch and the new one (release)"]
    fn sphere_read_time() {
        use crate::forward::{Instrument, PHASE_TOLERANCE, Reader};
        use crate::voxel::shape::{Shape, Sphere};
        use crate::voxel::{Grid, voxelise};
        let reader = Reader::new(Instrument::aion10());
        let s3: Rule = |m, s, a, b, u, g| difference_within(m, s, a, b, u, g, f64::INFINITY, 0);
        for (cells, gap) in [(16.0, 0.1), (32.0, 0.1), (32.0, 1.0), (64.0, 0.1)] {
            // A 0.5 m sphere of 100 kg, its surface `gap` from the tower's line, its centre 2.2 m up.
            let sphere = Sphere { centre: Vec3::new(0.5 + gap, 0.0, 2.2), radius: 0.5 };
            let grid = Grid::around(sphere.bounds(), 0.5 / cells, 4).unwrap();
            let tree = voxelise(&sphere, &grid, 100.0, 0).unwrap();
            let cubes: Vec<_> = tree
                .leaves
                .iter()
                .map(|leaf| {
                    (tree.block_centre(leaf.key, leaf.level), tree.leaf_mass(leaf), tree.side(leaf.level))
                })
                .collect();
            let time = |rule: Rule| {
                let source = Leaves { cubes: cubes.clone(), rule };
                let started = std::time::Instant::now();
                let audited = reader.read_to(Vec3::ZERO, &source, 1.46, PHASE_TOLERANCE);
                (started.elapsed().as_secs_f64(), audited.reading)
            };
            // Interleaved, the best of three each: the PC is shared.
            let (mut old, mut new) = (f64::INFINITY, f64::INFINITY);
            let (mut a, mut b) = (None, None);
            for _ in 0..3 {
                let (t, r) = time(s3);
                old = old.min(t);
                a = Some(r);
                let (t, r) = time(cube_difference);
                new = new.min(t);
                b = Some(r);
            }
            let (a, b) = (a.unwrap(), b.unwrap());
            println!(
                "r/{cells}, surface {gap} m: {} leaves; S3 {old:.3} s, now {new:.3} s ({:+.0} %); gradiometer {:.15e} against {:.15e} rad",
                cubes.len(),
                100.0 * (new / old - 1.0),
                b.lower - b.upper,
                a.lower - a.upper
            );
        }
    }

    #[test]
    #[ignore = "a diagnostic: K2, the AION-10 read of a large block by S3's switch and the new one"]
    fn large_block_by_flight() {
        use crate::forward::{Channel, Instrument, Reader};
        let reader = Reader::new(Instrument::aion10());
        let s3: Rule = |m, s, a, b, u, g| difference_within(m, s, a, b, u, g, f64::INFINITY, 0);
        for side in [1.0, 4.0, 16.0] {
            for face in [0.1, 1.5] {
                // The block's near face `face` from the tower's line, its centre at 3.3 m.
                let centre = Vec3::new(0.5 * side + face, 0.137 * side, 3.3);
                let block = |rule: Rule| Block { mass: 2000.0 * side * side * side, side, centre, rule };
                let read = |rule: Rule| {
                    let started = std::time::Instant::now();
                    let reading = reader.read(Vec3::ZERO, &block(rule), 1.46);
                    (reading, started.elapsed().as_secs_f64())
                };
                let (reference, _) = read(series_reference);
                let (old, old_time) = read(s3);
                let (new, new_time) = read(cube_difference);
                let sign = reader.instrument().sign;
                for channel in Channel::ALL {
                    let r = reference.channel(channel, sign);
                    println!(
                        "side {side} face {face} {channel:?}: phase {r:.6e} rad; S3 {:.2e} rad, now {:.2e} rad (times {old_time:.3} s, {new_time:.3} s)",
                        (old.channel(channel, sign) - r).abs(),
                        (new.channel(channel, sign) - r).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn the_kernel_holds_inside_and_on_the_cube() {
        // The prism at points inside and on the cube against a fine quadrature by octants (each
        // octant's own Gauss rule, the point at a corner of each).
        for d in [
            Vec3::ZERO,
            Vec3::new(0.2, -0.1, 0.3),
            Vec3::new(0.5, 0.0, 0.0),
            Vec3::new(0.5, 0.5, 0.5),
            Vec3::new(0.7, 0.1, -0.2),
        ] {
            let v = cube_potential(1.0, 1.0, d);
            assert!(v.is_finite() && v < 0.0, "{d:?}: {v}");
        }
        // The centre of a unit cube of unit density: −∫ dV/r = −3·(a known constant) ≈ −2.380077 (twice the
        // potential at a corner of the cube of side 1/2 summed over 8 octants: here as a check of sign and size).
        let centre = cube_potential(1.0, 1.0, Vec3::ZERO);
        // 2·(3/2·ln(2 + √3) − π/4): the corner integral of the unit cube, eight octants of side ½.
        let want = 2.0 * (1.5 * (2.0 + 3f64.sqrt()).ln() - std::f64::consts::FRAC_PI_4);
        assert!((centre + want).abs() < 1e-14, "{centre} against {want}");
        // Control: the series is not used where it does not converge.
        assert_eq!(order_needed(1.0, 0.5), None);
    }

    #[test]
    fn turned_linear_cut_pieces_near_arm_match_rotated_closed_form() {
        // I2(b): Exercises the linear-density branch of `TreeBody::piece_exact_along` on a turned
        // body with oblique cut cells within `PIECE_WITHIN = 4` cells of the interferometer arm,
        // comparing against a world-space rotated `Faceted::field_linear` closed form. Control:
        // dropping `body.linear` (reading cut cells at uniform base density) misses by ≥ 1e-4.
        use crate::density::{DensityField, grade};
        use crate::polyhedral::Faceted;
        use crate::voxel::cut::{Weight, piece_parts, piece_solids, voxelise_cut};
        use crate::voxel::shape::{Polyhedron, Shape};
        use crate::voxel::{Budget, Grid};

        let tilt_b = Quat::from_axis_turns(Vec3::new(0.36, 0.48, 0.80), 0.11);
        let mut pts = Vec::with_capacity(8);
        for sx in [-0.20, 0.20] {
            for sy in [-0.18, 0.18] {
                for sz in [-0.22, 0.22] {
                    pts.push(tilt_b.rotate(Vec3::new(sx, sy, sz)));
                }
            }
        }
        let poly = Polyhedron::hull(&pts).unwrap();
        let grid = Grid::around(poly.bounds(), 0.32, 2).unwrap();
        let rho0 = 1800.0;
        let g_loc = Vec3::new(420.0, -310.0, 540.0);
        let field =
            DensityField::Polynomial(vec![([1, 0, 0], g_loc.x), ([0, 1, 0], g_loc.y), ([0, 0, 1], g_loc.z)]);

        let cut_tree =
            voxelise_cut(&poly, &grid, Weight::Density(rho0), 0, Budget::with_bytes(usize::MAX)).unwrap();
        assert!(!cut_tree.cuts.is_empty(), "tilted prism must produce cut boundary cells");
        let parts = piece_parts(&poly, &cut_tree).unwrap();
        let graded = grade(&cut_tree, rho0, &field, Some(&parts)).unwrap();
        let tree = cut_tree.with_graded_linear(graded.moments).unwrap();

        let heights = [0.0, 0.32];
        let (lower, upper) = (0.95, 1.15);
        let pos = Vec3::new(0.48, -0.08, 1.21); // all 12 cut cells sit inside PIECE_WITHIN = 4 cells (1.28 m) on both interferometers
        let turn = Quat::from_axis_turns(Vec3::new(0.48, -0.64, 0.60), 0.19);
        let solids = piece_solids(&poly, &tree).unwrap();
        let body = TreeBody::with_pieces(&tree, solids, move |_| pos).turned(move |_| turn);
        assert!(!body.linear.is_empty());

        // Confirm every cut cell takes `is_near_along == true` (`piece_exact_along` linear branch) on both interferometers.
        let dir_b = turn.rotate_inverse(Vec3::Z);
        let gap = lower - upper;
        for (ifo, &h0) in heights.iter().enumerate() {
            let top_b = upper_point_in_body(turn, pos, h0, upper);
            let near_cuts = body
                .solids
                .iter()
                .filter(|(solid, q)| body.is_near_along(solid, q, top_b, dir_b, gap))
                .count();
            assert_eq!(
                near_cuts,
                body.solids.len(),
                "ifo {ifo}: every cut cell must hit near-arm `piece_exact_along`"
            );
        }

        let got = body.difference(Vec3::ZERO, heights, lower, upper, Time::ZERO);

        // World-space rotated `Faceted::field_linear`: at world point `x_w = pos + turn.rotate(x_b)`,
        // `ρ(x_b) = rho0 + g_loc · x_b = rho0 + (turn.rotate(g_loc)) · (x_w − pos)`.
        let world_pts: Vec<Vec3> = pts.iter().map(|&v| pos + turn.rotate(v)).collect();
        let world_hull = Polyhedron::hull(&world_pts).unwrap();
        let world_faceted = Faceted::from_polyhedron(&world_hull).unwrap();
        let g_world = turn.rotate(g_loc);
        // `Faceted` vertices are relative to `Vec3::ZERO` (since `world_pts` are already in world coords),
        // so density at `x_w` is `(rho0 - g_world.dot(pos)) + g_world.dot(x_w)`.
        let a_world = rho0 - g_world.dot(pos);
        let want = heights.map(|h0| {
            let p_hi = Vec3::new(0.0, 0.0, h0 + upper);
            let p_lo = Vec3::new(0.0, 0.0, h0 + lower);
            world_faceted.field_linear(a_world, g_world, p_hi).potential
                - world_faceted.field_linear(a_world, g_world, p_lo).potential
        });

        for ifo in 0..2 {
            let rel_err = (got[ifo] - want[ifo]).abs() / want[ifo].abs();
            assert!(rel_err <= 1.0e-12, "ifo {ifo}: turned linear `piece_exact_along` rel_err = {rel_err:e}");
        }

        // Control: dropping `body.linear` falls back to uniform `self.density` on cut cells and misses on both interferometers.
        let solids_ctrl = piece_solids(&poly, &tree).unwrap();
        let mut flat_cuts = TreeBody::with_pieces(&tree, solids_ctrl, move |_| pos).turned(move |_| turn);
        flat_cuts.linear.clear();
        let ctrl = flat_cuts.difference(Vec3::ZERO, heights, lower, upper, Time::ZERO);
        for ifo in 0..2 {
            let ctrl_rel = (ctrl[ifo] - want[ifo]).abs() / want[ifo].abs();
            assert!(
                ctrl_rel >= 1.0e-4,
                "ifo {ifo}: uniform-cut control must miss linear field, got {ctrl_rel:e}"
            );
        }
    }

    #[test]
    fn turned_graded_ledger_bounds_true_error_and_leave_one_out_control_fails() {
        // I2(c): On a turned body of two curved graded leaves (leaf 0 in the near residual regime
        // `< 2 * reach`, leaf 1 in the far regime `≥ 2 * reach`), `GradedLedger::difference`
        // (turned branch) bounds the true error against a dense world-space quadrature
        // (`bound ≥ err > 0`, `bound ≤ 1000 × err`), while `GradedLedger::leaving_out(0)` fails
        // (`incomplete < err`).
        use crate::density::{DensityField, grade};
        use crate::voxel::{Grid, Leaf, VoxTree, morton};

        let s = 0.40;
        let grid = Grid { origin: Vec3::ZERO, pitch: s, depth: 3, cells: [5, 1, 1], supersample: 1 };
        let leaves = vec![
            Leaf { key: morton::encode([0, 0, 0]), level: 0, count: 1, material: 0 },
            Leaf { key: morton::encode([4, 0, 0]), level: 0, count: 1, material: 0 },
        ];
        let raw_tree = VoxTree::build(grid, leaves, 1.0).unwrap();
        let rho0 = 1500.0;
        let field = DensityField::Polynomial(vec![([0, 0, 2], 18_000.0), ([1, 0, 0], 200.0)]);
        let graded = grade(&raw_tree, rho0, &field, None).unwrap();
        let tree =
            raw_tree.with_graded(graded.moments).unwrap().with_graded_residual(graded.residual).unwrap();

        let turn = Quat::from_axis_angle(Vec3::new(0.48, -0.64, 0.60), 0.32);
        let heights = [0.0, 5.0];
        let (lower, upper) = (0.85, 1.03);
        let gap = lower - upper;
        let dir_b = turn.rotate_inverse(Vec3::Z);
        let c0 = tree.block_centre(tree.leaves[0].key, 0);
        let c1 = tree.block_centre(tree.leaves[1].key, 0);
        let target_top_b = c0 + Vec3::new(0.04, -0.03, 0.30) - dir_b * gap;
        let pos = Vec3::new(0.0, 0.0, heights[0] + upper) - turn.rotate(target_top_b);

        let body = TreeBody::new(&tree, move |_| pos).turned(move |_| turn);
        assert_eq!(body.graded.len(), 2);

        let got = body.difference(Vec3::ZERO, heights, lower, upper, Time::ZERO);
        let ledger = body.graded_ledger().unwrap().difference(Vec3::ZERO, heights, lower, upper, Time::ZERO);

        // Dense world-space `2 × (2³ × 6³)` Gauss–Legendre reference over both `0.40 m` leaves.
        let gl6 = crate::forward::gauss_legendre(6);
        let sub = 2usize;
        let ds = s / (sub as f64);
        let jac = 0.125 * ds * ds * ds;
        let mut want = [0.0; 2];
        for cell_c in [c0, c1] {
            for ix in 0..sub {
                let cx = cell_c.x - 0.5 * s + (ix as f64 + 0.5) * ds;
                for iy in 0..sub {
                    let cy = cell_c.y - 0.5 * s + (iy as f64 + 0.5) * ds;
                    for iz in 0..sub {
                        let cz = cell_c.z - 0.5 * s + (iz as f64 + 0.5) * ds;
                        for &(gx, wx) in &gl6 {
                            let lx = cx + 0.5 * ds * gx;
                            for &(gy, wy) in &gl6 {
                                let ly = cy + 0.5 * ds * gy;
                                for &(gz, wz) in &gl6 {
                                    let lz = cz + 0.5 * ds * gz;
                                    let loc = Vec3::new(lx, ly, lz);
                                    let rho = rho0 + 200.0 * lx + 18_000.0 * lz * lz;
                                    let dm = rho * (jac * wx * wy * wz);
                                    let xw = pos + turn.rotate(loc);
                                    for (ifo, &h0) in heights.iter().enumerate() {
                                        let p_hi = Vec3::new(0.0, 0.0, h0 + upper);
                                        let p_lo = Vec3::new(0.0, 0.0, h0 + lower);
                                        let (a, b) = ((p_hi - xw).length(), (p_lo - xw).length());
                                        want[ifo] += -dm * gap * ((p_hi.z - xw.z) + (p_lo.z - xw.z))
                                            / (a * b * (a + b));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let err0 = (got[0] - want[0]).abs();
        assert!(err0 > 0.0, "expected non-zero curvature error");
        assert!(ledger[0] >= err0, "turned GradedLedger ({:e}) < true error ({err0:e})", ledger[0]);
        assert!(ledger[0] <= 1_000.0 * err0, "turned GradedLedger/err = {:.1} > 1000", ledger[0] / err0);

        let incomplete = body.graded_ledger().unwrap().leaving_out(0).difference(
            Vec3::ZERO,
            heights,
            lower,
            upper,
            Time::ZERO,
        );
        assert!(
            incomplete[0] < err0,
            "leaving out dominant near graded leaf #0 must break bound: incomplete={:e} vs err={err0:e}",
            incomplete[0]
        );
    }

    #[test]
    fn soa_sum_series_paired_matches_scalar_series_difference() {
        let cubes = vec![
            (Vec3::new(12.3, -7.5, 4.1), 150.0, 0.8),
            (Vec3::new(-9.1, 14.2, -2.3), 230.0, 0.4),
            (Vec3::new(6.7, 8.9, 1.5), -90.0, 0.5),
            (Vec3::new(-15.0, -11.0, 9.0), 410.0, 1.2),
            (Vec3::new(22.0, -3.0, -5.0), 75.0, 0.6),
        ];
        let soa = SoaCubes::from_cubes(&cubes);
        let tower = Vec3::new(1.1, -0.7, 0.3);
        let heights = [0.0, 5.0];
        let (lower, upper) = (0.4, 2.9);
        for order in [0, 4, 6, 8, 10, 12, 14, 16] {
            let got = soa.sum_series_paired(tower, heights, lower, upper, order);
            for (h_idx, &h) in heights.iter().enumerate() {
                let mut want = 0.0;
                for &(c, mass, side) in &cubes {
                    let at = c - tower;
                    want += series_difference(
                        mass,
                        side,
                        [-at.x, -at.y],
                        h + lower - at.z,
                        h + upper - at.z,
                        lower - upper,
                        order,
                    );
                }
                assert!(
                    (got[h_idx] - want).abs() <= 1e-13 * want.abs().max(1e-30),
                    "order {order} h {h_idx}: got {} want {want}",
                    got[h_idx]
                );
            }
        }
    }
}
