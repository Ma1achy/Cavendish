//! The rod (a segment of line density) and the polygon sheet (a plane polygon of surface density).
//!
//! **Rod.** Werner & Scheeres (1997) eq. (7), `U = λ ln((s+L)/(s−L))`, `s = r₁ + r₂` (the sum of
//! the distances to the ends), is `2λ artanh(L/s)`, so it is written `U = 2λL R_C(s², (s−L)(s+L))`
//! (Carlson 1995 eq. (71)) with `s − L` formed without cancellation:
//! `s − L = (r₁ − t₁) + (r₂ − t₂)`, `t₁ = (P−A)·û`, `t₂ = (B−P)·û` the signed projections on the
//! rod, and `r − t = d²/(r + t)` when `t ≥ 0`, `d` the distance from the line taken from the cross
//! product, not as `r² − t²`. Every term is then a sum of positive numbers, so the rounding is flat
//! (relative ε at every distance from 1e-10 of the rod to 1e6 lengths); the textbook `ln` form
//! loses every digit 1e-10 from the rod.
//!
//! **Sheet.** One face of the polyhedral form, Werner & Scheeres eq. (8):
//! `U = σ [Σ_e (n_e·r_e) L_e − h ω]`, `L_e` the edge's rod potential per unit density, `n_e` the
//! outward in-plane edge normal, `r_e` from the point to the edge, `h = n·(V₀−P)` and `ω` the
//! signed solid angle (the sign of `h`), by van Oosterom–Strackee per fan triangle with its
//! arctangent through [`rc`](super::special::rc). The numerator is `h · 2A` from the triangle's own
//! corners (equal to the triple product `r₀·(r₁×r₂)`, but not formed from vectors of length `R`),
//! as `polyhedral::Faceted` does. The error grows with the distance as `ε R/s` for `U` and `g`
//! (measured on a square and a pentagon: slope 1.0 ± 0.3 from 1e2 to 1e5 sizes, 7e-11 at 1e6;
//! the triple-product numerator's slope is 2, which is the order `Rounding::Grows` still declares
//! for a sheet: an upper bound), so a sheet is readable to the spec's range without a hand-over.
//!
//! **On the sheet.** As `Faceted`: within `8ε(|p| + size)` of the plane the solid angle is 0, so the
//! normal attraction is the mean of the two one-sided limits (0), not one of them; an edge whose
//! logarithm is infinite (the point on it) is left out of the potential and the attraction, so `U` is
//! the finite continuous value on an edge or a corner (before: NaN or wrong by hundreds). Within a
//! quarter of the polygon's size of its plane the solid angle is summed from the point's foot, not
//! from the first corner: the corner fan's arctangent denominator cancels to `h/s` beside a fan
//! diagonal (error `ε s/h`, 1e-4 at 1e-12 sizes). `g` beside an edge carries the rod's `ε r/d`.
//!
//! **Rod, g and T.** `e₁ + e₂` is formed from the small parts of its components along the rod
//! (`t/r = 1 − d²/(r(r+t))`), not by adding two unit vectors whose components cancel between the
//! ends; and `P − A` (or `P − B`, the nearer) gives the part across the rod, so the rounding is
//! relative to the distance from the nearer end. `g`, `T` and `U` then keep every digit to `ε r/d`
//! (`d` the distance from the line, `r` from the nearer end), which for a rod of exact direction is
//! 16 ε at every distance from 1e-12 to 1e6 lengths (`crates/cav-core/tests/paper_elements.rs`).
//!
//! Frames: the body's own, metres. Densities per unit length or area; `U` positive, `g = ∇U`.

use super::real::Real;
use super::special::{atan2, rc};
use crate::Vec3;
use crate::voxel::tree::Moments;

/// `[T; 3]` minus a plain point.
fn sub_const<T: Real>(p: [T; 3], a: [f64; 3]) -> [T; 3] {
    [p[0] - a[0], p[1] - a[1], p[2] - a[2]]
}

fn dot<T: Real>(a: [T; 3], b: [T; 3]) -> T {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dot_const<T: Real>(a: [T; 3], c: [f64; 3]) -> T {
    a[0] * c[0] + a[1] * c[1] + a[2] * c[2]
}

fn cross_const<T: Real>(a: [T; 3], c: [f64; 3]) -> [T; 3] {
    [a[1] * c[2] - a[2] * c[1], a[2] * c[0] - a[0] * c[2], a[0] * c[1] - a[1] * c[0]]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn minus3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// What a point sees of a rod: `s = r₁ + r₂`, `L`, `s − L` (without cancellation), the distances
/// `r₁, r₂` to the ends and the unit vectors `e₁, e₂` from the ends to the point.
pub(crate) struct RodTerms<T> {
    pub s: T,
    pub length: f64,
    pub s_minus: T,
    pub r1: T,
    pub r2: T,
    pub e1: [T; 3],
    pub e2: [T; 3],
    /// `e₁ + e₂`, formed without the cancellation of their components along the rod.
    pub w: [T; 3],
}

pub(crate) fn rod_terms<T: Real>(a: [f64; 3], b: [f64; 3], p: [T; 3]) -> RodTerms<T> {
    let axis = minus3(b, a);
    let length = dot3(axis, axis).sqrt();
    let u = [axis[0] / length, axis[1] / length, axis[2] / length];
    let pa = sub_const(p, a);
    let pb = sub_const(p, b);
    let r1 = dot(pa, pa).root();
    let r2 = dot(pb, pb).root();
    let t1 = dot_const(pa, u);
    let t2 = -dot_const(pb, u);
    // The part of P across the rod, from the nearer end: `P − A` and `P − B` differ by `L u`, so
    // either gives the same `ρ`, but the rounding of a difference is relative to its size, so the
    // nearer end's has the smaller error (`ε r_near`, not `ε r_far`).
    let near = if dot(pa, pa).value() <= dot(pb, pb).value() { pa } else { pb };
    let cr = cross_const(near, u);
    let d2 = dot(cr, cr);
    let t_near = dot_const(near, u);
    let rho = [0, 1, 2].map(|k| near[k] - t_near * u[k]);
    // r − t, never as a difference of nearly equal numbers.
    let gap = |r: T, t: T| if t.value() >= 0.0 { d2 / (r + t) } else { r - t };
    let s_minus = gap(r1, t1) + gap(r2, t2);
    // w = e₁ + e₂ = u (t₁/r₁ − t₂/r₂) + ρ (1/r₁ + 1/r₂), ρ the part of P − A across the rod. Between
    // the ends the two unit vectors' components along the rod nearly cancel (to d²/r²): each
    // `t/r = ±(1 − d²/(r(r + |t|)))`, so with both `t ≥ 0` the difference is the difference of the
    // small parts, whose rounding is relative to themselves.
    let small = |r: T, t: T| d2 / (r * (r + if t.value() >= 0.0 { t } else { -t }));
    let (a1, a2) = (small(r1, t1), small(r2, t2));
    let along = if t1.value() >= 0.0 && t2.value() >= 0.0 {
        a2 - a1
    } else {
        let tau = |t: T, a: T| if t.value() >= 0.0 { T::constant(1.0) - a } else { a - 1.0 };
        tau(t1, a1) - tau(t2, a2)
    };
    let inv = T::constant(1.0) / r1 + T::constant(1.0) / r2;
    let w = [0, 1, 2].map(|k| along * u[k] + rho[k] * inv);
    RodTerms {
        s: r1 + r2,
        length,
        s_minus,
        r1,
        r2,
        e1: [pa[0] / r1, pa[1] / r1, pa[2] / r1],
        e2: [pb[0] / r2, pb[1] / r2, pb[2] / r2],
        w,
    }
}

/// `U` of the segment `a`–`b` at unit line density at `p`: `2L R_C(s², (s−L)(s+L))`.
///
/// On the segment itself the potential is infinite (`s − L = 0`); the function returns a large
/// finite number there (`R_C(x, 0)` is cut off by the duplication's step limit), not `inf`. A point
/// within rounding of the segment is indistinguishable from one on it. Use
/// [`rod_potential_or_infinite`] where the difference matters.
#[must_use]
pub fn rod_potential<T: Real>(a: [f64; 3], b: [f64; 3], p: [T; 3]) -> T {
    let t = rod_terms(a, b, p);
    let d = t.s_minus * (t.s + t.length);
    rc(t.s * t.s, d) * (2.0 * t.length)
}

/// [`rod_potential`], or `None` where `s − L` is exactly zero: the point is on the segment (to
/// rounding), where the potential is infinite. The sheet drops such an edge's term (its factor
/// `n_e·r_e` vanishes there faster than the logarithm grows).
#[must_use]
pub fn rod_potential_or_infinite<T: Real>(a: [f64; 3], b: [f64; 3], p: [T; 3]) -> Option<T> {
    let t = rod_terms(a, b, p);
    let d = t.s_minus * (t.s + t.length);
    // NaN (the point is an end: `e = 0/0`) also counts as on the segment.
    if t.s_minus.value() > 0.0 { Some(rc(t.s * t.s, d) * (2.0 * t.length)) } else { None }
}

/// The control: `ln((r₁+r₂+L)/(r₁+r₂−L))` as written, which loses every digit near the rod and
/// `ε s/L` far from it. For the test that shows [`rod_potential`] is not it.
#[must_use]
pub fn rod_potential_naive(a: [f64; 3], b: [f64; 3], p: [f64; 3]) -> f64 {
    let dist = |q: [f64; 3]| dot3(minus3(p, q), minus3(p, q)).sqrt();
    let (r1, r2) = (dist(a), dist(b));
    let length = dot3(minus3(b, a), minus3(b, a)).sqrt();
    ((r1 + r2 + length) / (r1 + r2 - length)).ln()
}

/// `g = ∇U` of the segment at unit line density: `−2L (e₁ + e₂) / ((s−L)(s+L))`.
#[must_use]
pub fn rod_attraction(a: [f64; 3], b: [f64; 3], p: [f64; 3]) -> [f64; 3] {
    let t = rod_terms(a, b, p);
    let d = t.s_minus * (t.s + t.length);
    let c = -2.0 * t.length / d;
    [c * t.w[0], c * t.w[1], c * t.w[2]]
}

/// `T = ∇∇U` of the segment at unit line density, in closed form:
/// `4Ls/D² · w wᵀ − (2L/D) Σᵢ (I − eᵢeᵢᵀ)/rᵢ`, `D = (s−L)(s+L)`, `w = e₁ + e₂`.
#[must_use]
pub fn rod_hessian(a: [f64; 3], b: [f64; 3], p: [f64; 3]) -> [[f64; 3]; 3] {
    let t = rod_terms(a, b, p);
    let d = t.s_minus * (t.s + t.length);
    let w = t.w;
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let id = if i == j { 1.0 } else { 0.0 };
            out[i][j] = 4.0 * t.length * t.s / (d * d) * w[i] * w[j]
                - 2.0 * t.length / d * ((id - t.e1[i] * t.e1[j]) / t.r1 + (id - t.e2[i] * t.e2[j]) / t.r2);
        }
    }
    out
}

/// A plane polygon's geometry: unit normal (the vertices anticlockwise about it), outward in-plane
/// edge normals, and each fan triangle's doubled signed area.
pub struct Polygon {
    pub(crate) verts: Vec<[f64; 3]>,
    pub(crate) normal: [f64; 3],
    pub(crate) edge_normals: Vec<[f64; 3]>,
    pub(crate) fan_areas: Vec<f64>,
    /// The largest distance of a corner from the first, metres.
    pub(crate) size: f64,
}

impl Polygon {
    /// The polygon through `verts` (3 or more, anticlockwise about its normal, in one plane).
    ///
    /// # Errors
    /// For fewer than 3 vertices, a repeated vertex, no area, or vertices off one plane by more
    /// than `1e-9` of the polygon's size.
    pub fn new(verts: &[Vec3]) -> Result<Self, String> {
        let m = verts.len();
        if m < 3 {
            return Err(format!("a sheet needs at least 3 corners, not {m}"));
        }
        let v: Vec<[f64; 3]> = verts.iter().map(|p| p.to_array()).collect();
        let mut raw = [0.0; 3];
        for i in 0..m {
            let c = cross3(v[i], v[(i + 1) % m]);
            raw = [raw[0] + c[0], raw[1] + c[1], raw[2] + c[2]];
        }
        let twice_area = dot3(raw, raw).sqrt();
        let size = v.iter().map(|p| dot3(minus3(*p, v[0]), minus3(*p, v[0])).sqrt()).fold(0.0, f64::max);
        if twice_area.is_nan() || twice_area <= 1e-12 * size * size || !twice_area.is_finite() {
            return Err("the corners of a sheet enclose no area".into());
        }
        let normal = [raw[0] / twice_area, raw[1] / twice_area, raw[2] / twice_area];
        if v.iter().any(|p| dot3(normal, minus3(*p, v[0])).abs() > 1e-9 * size) {
            return Err("the corners of a sheet are not in one plane".into());
        }
        let mut edge_normals = Vec::with_capacity(m);
        for i in 0..m {
            let e = minus3(v[(i + 1) % m], v[i]);
            let ne = cross3(e, normal);
            let l = dot3(ne, ne).sqrt();
            if l.is_nan() || l <= 0.0 {
                return Err("two corners of a sheet are the same".into());
            }
            edge_normals.push([ne[0] / l, ne[1] / l, ne[2] / l]);
        }
        let fan_areas =
            (1..m - 1).map(|i| dot3(normal, cross3(minus3(v[i], v[0]), minus3(v[i + 1], v[0])))).collect();
        Ok(Self { verts: v, normal, edge_normals, fan_areas, size })
    }

    /// The plane's unit normal.
    #[must_use]
    pub const fn normal(&self) -> [f64; 3] {
        self.normal
    }

    /// The polygon's area, m².
    #[must_use]
    pub fn area(&self) -> f64 {
        0.5 * self.fan_areas.iter().sum::<f64>()
    }

    /// The vertices.
    #[must_use]
    pub fn vertices(&self) -> &[[f64; 3]] {
        &self.verts
    }
}

/// A point within `PLANE_ROUNDING × (|p| + size)` of the sheet's plane is on it: its solid angle
/// is taken as 0, the mean of the two one-sided limits (`±ω`), as [`crate::polyhedral::Faceted`]
/// does for a face.
const PLANE_ROUNDING: f64 = 8.0 * f64::EPSILON;

/// Within this many polygon sizes of its plane the solid angle is summed from the point's foot
/// on the plane (the fan's apex there) instead of from the first corner: the fan's inner diagonals
/// then pass nowhere near the point, whose arctangent's denominator would otherwise cancel to
/// `h/s` of its terms (measured: relative error `ε s/h` of the normal attraction beside a
/// diagonal). Farther away the corner fan's numerator `h · 2A` has no cancellation and the foot
/// fan's would (`R/s`).
const NEAR_PLANE: f64 = 0.25;

fn cross_t<T: Real>(a: [T; 3], b: [T; 3]) -> [T; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// The signed solid angle `ω` and the solid-angle-free part of the potential, for the sheet at
/// unit surface density: `(Σ_e (n_e·r_e) L_e, h, ω)`. On the sheet's plane `ω = 0`; an edge whose
/// logarithm is infinite (the point on it) is left out.
fn sheet_parts<T: Real>(poly: &Polygon, p: [T; 3], with_edges: bool) -> (T, T, T) {
    let m = poly.verts.len();
    let h = dot_const(sub_const(p, poly.verts[0]), poly.normal) * -1.0;
    let mut edges = T::constant(0.0);
    if with_edges {
        for i in 0..m {
            let (a, b) = (poly.verts[i], poly.verts[(i + 1) % m]);
            let ne = poly.edge_normals[i];
            if let Some(lu) = rod_potential_or_infinite(a, b, p) {
                edges = edges + lu * (-dot_const(sub_const(p, a), ne));
            }
        }
    }
    let reach = dot(p, p).value().sqrt() + poly.size;
    let hv = h.value().abs();
    if hv <= PLANE_ROUNDING * reach {
        return (edges, h, T::constant(0.0));
    }
    // r = v − p = −(p − v).
    let to = |v: [f64; 3]| {
        let d = sub_const(p, v);
        [-d[0], -d[1], -d[2]]
    };
    let mut omega = T::constant(0.0);
    if hv < NEAR_PLANE * poly.size {
        // Fan from the foot of `p` on the plane: `r₀ = h n`, `r₀·(rₐ × r_b) = h n·(rₐ × r_b)`.
        let l0 = (h * h).root();
        for i in 0..m {
            let (ra, rb) = (to(poly.verts[i]), to(poly.verts[(i + 1) % m]));
            let (la, lb) = (dot(ra, ra).root(), dot(rb, rb).root());
            let num = h * dot_const(cross_t(ra, rb), poly.normal);
            let den = l0 * la * lb
                + l0 * dot(ra, rb)
                + la * (h * dot_const(rb, poly.normal))
                + lb * (h * dot_const(ra, poly.normal));
            omega = omega + atan2(num, den) * 2.0;
        }
        return (edges, h, omega);
    }
    let r0 = to(poly.verts[0]);
    let l0 = dot(r0, r0).root();
    for (k, area2) in poly.fan_areas.iter().enumerate() {
        let (ra, rb) = (to(poly.verts[k + 1]), to(poly.verts[k + 2]));
        let (la, lb) = (dot(ra, ra).root(), dot(rb, rb).root());
        let num = h * *area2;
        let den = l0 * la * lb + l0 * dot(ra, rb) + la * dot(rb, r0) + lb * dot(r0, ra);
        omega = omega + atan2(num, den) * 2.0;
    }
    (edges, h, omega)
}

/// `U` of the polygon at unit surface density at `p`.
#[must_use]
pub fn sheet_potential<T: Real>(poly: &Polygon, p: [T; 3]) -> T {
    let (edges, h, omega) = sheet_parts(poly, p, true);
    edges - h * omega
}

/// The control: the face term `h ω` left out. Its jump through the sheet is 0, not `−4π`.
#[must_use]
pub fn sheet_potential_without_face(poly: &Polygon, p: [f64; 3]) -> f64 {
    sheet_parts(poly, p, true).0
}

/// `g = ∇U` of the polygon at unit surface density: `ω n − Σ_e n_e L_e`.
#[must_use]
pub fn sheet_attraction(poly: &Polygon, p: [f64; 3]) -> [f64; 3] {
    let (_, _, omega) = sheet_parts(poly, p, false);
    let mut g = [omega * poly.normal[0], omega * poly.normal[1], omega * poly.normal[2]];
    for i in 0..poly.verts.len() {
        let (a, b) = (poly.verts[i], poly.verts[(i + 1) % poly.verts.len()]);
        // On an edge's line the log component is infinite: left out, as in the potential.
        let Some(lu) = rod_potential_or_infinite(a, b, p) else { continue };
        for k in 0..3 {
            g[k] -= poly.edge_normals[i][k] * lu;
        }
    }
    g
}

/// The mass moments of a rod of `density` kg/m: mass, centre (the middle), second and third central
/// moments, in the body's frame.
#[must_use]
pub fn rod_moments(a: [f64; 3], b: [f64; 3], density: f64) -> Moments {
    let axis = minus3(b, a);
    let length = dot3(axis, axis).sqrt();
    let u = [axis[0] / length, axis[1] / length, axis[2] / length];
    let mass = density * length;
    let k = mass * length * length / 12.0;
    Moments {
        mass,
        centre: Vec3::new(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])),
        second: [
            k * u[0] * u[0],
            k * u[1] * u[1],
            k * u[2] * u[2],
            k * u[0] * u[1],
            k * u[0] * u[2],
            k * u[1] * u[2],
        ],
        third: [0.0; 10],
    }
}

/// `∫ x_a x_b … dA` over a triangle with corners `q` of doubled area `area2`, by the Dirichlet
/// integrals `∫ λ₀^i λ₁^j λ₂^k dA = 2A · i! j! k! / (i+j+k+2)!`.
fn triangle_monomial(q: &[[f64; 3]; 3], axes: &[usize], area2: f64) -> f64 {
    let factorial = |n: usize| (1..=n).map(|v| v as f64).product::<f64>();
    let degree = axes.len();
    let mut total = 0.0;
    // Every assignment of the monomial's factors to corners.
    let count = 3_usize.pow(u32::try_from(degree).unwrap_or(0));
    for code in 0..count {
        let mut rest = code;
        let mut multiplicity = [0_usize; 3];
        let mut product = 1.0;
        for &axis in axes {
            let corner = rest % 3;
            rest /= 3;
            multiplicity[corner] += 1;
            product *= q[corner][axis];
        }
        let weight = multiplicity.iter().map(|&n| factorial(n)).product::<f64>() / factorial(degree + 2);
        total += product * weight;
    }
    total * area2
}

/// The moments of the polygon at `density` kg/m²: mass, centroid, central second and third, by
/// fan triangles in two passes (the centroid first, so nothing is moved by a parallel-axis rule).
#[must_use]
pub fn sheet_moments(poly: &Polygon, density: f64) -> Moments {
    let v = &poly.verts;
    let fan = |shift: [f64; 3], axes: &[usize]| -> f64 {
        poly.fan_areas
            .iter()
            .enumerate()
            .map(|(k, a2)| {
                let q = [minus3(v[0], shift), minus3(v[k + 1], shift), minus3(v[k + 2], shift)];
                triangle_monomial(&q, axes, *a2)
            })
            .sum()
    };
    let area = fan([0.0; 3], &[]);
    let centre = [fan([0.0; 3], &[0]) / area, fan([0.0; 3], &[1]) / area, fan([0.0; 3], &[2]) / area];
    const SECOND: [[usize; 2]; 6] = [[0, 0], [1, 1], [2, 2], [0, 1], [0, 2], [1, 2]];
    const THIRD: [[usize; 3]; 10] = [
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [0, 0, 1],
        [0, 0, 2],
        [0, 1, 1],
        [1, 1, 2],
        [0, 2, 2],
        [1, 2, 2],
        [0, 1, 2],
    ];
    let mut second = [0.0; 6];
    for (out, axes) in second.iter_mut().zip(SECOND) {
        *out = density * fan(centre, &axes);
    }
    let mut third = [0.0; 10];
    for (out, axes) in third.iter_mut().zip(THIRD) {
        *out = density * fan(centre, &axes);
    }
    Moments { mass: density * area, centre: Vec3::from_array(centre), second, third }
}
