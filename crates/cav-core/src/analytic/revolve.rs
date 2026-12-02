//! Solids of revolution (the cylinder, the cone, the torus, and any revolved profile) by one
//! integral along the profile.
//!
//! **The reduction.** For uniform density `U = ½ ∮_S n̂·(x'−x)/|x'−x| dS` (Werner & Scheeres 1997
//! eq. (1), from the divergence theorem). On a surface of revolution with profile `(s(t), z(t))`
//! traversed anticlockwise in the `(s, z)` half-plane the outward normal is `∝ (z_t, −s_t)`, the
//! azimuth integrates in closed form to the ring kernels `J₀, J₁` ([`ring_kernels`]) and, for a
//! field point at `(ρ, z₀)` with `Δz = z(t) − z₀`,
//! `U = ½ ∫ s [(z_t s − s_t Δz) J₀ − z_t ρ J₁] dt`; `g = −∮ n̂/r dS` gives
//! `g_ρ = −∫ s z_t J₁ dt`, `g_z = ∫ s s_t J₀ dt`. The axis contributes nothing (`s = 0`).
//!
//! **Quadrature.** Gauss–Legendre on panels graded toward the foot of the point, none longer than
//! a quarter of its piece ([`super::gauss`]). **Arcs in rational form**: a half circle or ellipse
//! is `((1−τ²)/(1+τ²), 2τ/(1+τ²))`, `τ ∈ [−1, 1]`, which keeps every kernel to `+ − × ÷ √` (no sine
//! or cosine at nodes that move with the point).
//!
//! **Rounding.** The sum is of terms of the size of the body, so `ΔU` over an arm grows
//! as `16 ε (R/s)^0.7 R/G` (measured, §4.7); the body hands over to its moments
//! ([`Rounding::Grows`](super::Rounding::Grows)).
//!
//! **Moments** are exact from the profile (Green's theorem in the half-plane): `V = π∮ s² dz`,
//! `∫ z^k dV = π∮ s² z^k dz`, `∫ x² z^k dV = (π/4) ∮ s⁴ z^k dz`. The named bodies have them in
//! closed form (rationals × π), and the profile integrals check those.

use super::gauss::{Quadrature, graded_panels, nodes};
use super::real::{Jet, Real, norm2};
use super::ring::{axisymmetric_field, ring_kernels};
use crate::Vec3;
use crate::voxel::tree::Moments;

const PI: f64 = std::f64::consts::PI;

/// One piece of a profile in the `(s, z)` half-plane, `s ≥ 0`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Piece {
    /// A straight piece from `from` to `to`, `t ∈ [0, 1]`.
    Line {
        /// The start `(s, z)`, metres.
        from: [f64; 2],
        /// The end `(s, z)`, metres.
        to: [f64; 2],
    },
    /// A half ellipse in rational form: `c + A u e₁ + B v e₂`, `u = (1−τ²)/(1+τ²)`,
    /// `v = 2τ/(1+τ²)`, `e₂` the unit vector `e₁` turned a quarter turn anticlockwise,
    /// `τ ∈ [−1, 1]`: from `c − B e₂` through `c + A e₁` to `c + B e₂`.
    Arc {
        /// The centre `(s, z)`, metres.
        centre: [f64; 2],
        /// The unit vector `e₁` in the `(s, z)` plane.
        e1: [f64; 2],
        /// The semi-axis along `e₁`, metres.
        a: f64,
        /// The semi-axis along `e₂`, metres.
        b: f64,
    },
}

impl Piece {
    /// The parameter's range.
    #[must_use]
    pub const fn range(&self) -> (f64, f64) {
        match self {
            Self::Line { .. } => (0.0, 1.0),
            Self::Arc { .. } => (-1.0, 1.0),
        }
    }

    /// `(s, z, ds/dt, dz/dt)` at `t`.
    #[must_use]
    pub fn at(&self, t: f64) -> (f64, f64, f64, f64) {
        match *self {
            Self::Line { from, to } => (
                from[0] + t * (to[0] - from[0]),
                from[1] + t * (to[1] - from[1]),
                to[0] - from[0],
                to[1] - from[1],
            ),
            Self::Arc { centre, e1, a, b } => {
                let e2 = [-e1[1], e1[0]];
                let w = 1.0 + t * t;
                let (u, v) = ((1.0 - t * t) / w, 2.0 * t / w);
                let (du, dv) = (-4.0 * t / (w * w), 2.0 * (1.0 - t * t) / (w * w));
                (
                    centre[0] + a * u * e1[0] + b * v * e2[0],
                    centre[1] + a * u * e1[1] + b * v * e2[1],
                    a * du * e1[0] + b * dv * e2[0],
                    a * du * e1[1] + b * dv * e2[1],
                )
            }
        }
    }

    /// The parameter of the piece nearest `(rho, z)` and the distance to it in parameter units,
    /// as [`graded_panels`] wants (conservative: an arc's is the distance over twice its larger
    /// semi-axis, the least a quarter-turn's parameter moves a unit of arc).
    #[must_use]
    pub fn foot(&self, rho: f64, z: f64) -> (f64, f64) {
        match *self {
            Self::Line { from, to } => {
                let (ds, dz) = (to[0] - from[0], to[1] - from[1]);
                let len2 = ds * ds + dz * dz;
                let t = ((rho - from[0]) * ds + (z - from[1]) * dz) / len2;
                let tc = t.clamp(0.0, 1.0);
                let d = norm2(from[0] + tc * ds - rho, from[1] + tc * dz - z);
                (t, d / len2.sqrt())
            }
            Self::Arc { centre, e1, a, b } => {
                let e2 = [-e1[1], e1[0]];
                let (px, pz) = (rho - centre[0], z - centre[1]);
                let x = (px * e1[0] + pz * e1[1]) / a;
                let y = (px * e2[0] + pz * e2[1]) / b;
                let r = norm2(x, y);
                // tan(θ/2) = y/(r + x): the foot's parameter without a trigonometric function.
                let t = if r + x > 0.0 {
                    y / (r + x)
                } else if y >= 0.0 {
                    1.0
                } else {
                    -1.0
                };
                let tc = t.clamp(-1.0, 1.0);
                let (s, zz, _, _) = self.at(tc);
                let d = norm2(s - rho, zz - z);
                (t, d / (2.0 * a.max(b)))
            }
        }
    }
}

/// `U` (density 1) of the solid whose profile is `pieces`, at `(ρ, z)`: the divergence theorem,
/// one panel-graded integral along each piece.
#[must_use]
pub fn revolve_potential<T: Real>(pieces: &[Piece], rho: T, z: T, quad: Quadrature) -> T {
    let mut total = T::constant(0.0);
    let mut panels = Vec::new();
    for piece in pieces {
        let (lo, hi) = piece.range();
        let (t_star, d) = piece.foot(rho.value(), z.value());
        graded_panels(t_star, d, lo, hi, quad.cap, &mut panels);
        for &(plo, phi) in &panels {
            for &(node, w) in nodes(quad.order) {
                let (s, zp, st, zt) = piece.at(plo + (phi - plo) * node);
                if s <= 0.0 {
                    continue; // the axis: dS = 0
                }
                let dz = z * -1.0 + zp;
                let (j0, j1) = ring_kernels(s, dz, rho);
                let f = (j0 * (zt * s) - j0 * dz * st - j1 * rho * zt) * s;
                total = total + f * (0.5 * w * (phi - plo));
            }
        }
    }
    total
}

/// `(g_ρ, g_z)` (density 1, `g = ∇U`) at `(ρ, z)`, directly: `g_ρ = −∫ s z_t J₁ dt`,
/// `g_z = ∫ s s_t J₀ dt`.
#[must_use]
pub fn revolve_attraction(pieces: &[Piece], rho: f64, z: f64, quad: Quadrature) -> (f64, f64) {
    let (mut g_rho, mut g_z) = (0.0, 0.0);
    let mut panels = Vec::new();
    for piece in pieces {
        let (lo, hi) = piece.range();
        let (t_star, d) = piece.foot(rho, z);
        graded_panels(t_star, d, lo, hi, quad.cap, &mut panels);
        for &(plo, phi) in &panels {
            for &(node, w) in nodes(quad.order) {
                let (s, zp, st, zt) = piece.at(plo + (phi - plo) * node);
                if s <= 0.0 {
                    continue;
                }
                let (j0, j1) = ring_kernels(s, zp - z, rho);
                g_rho -= s * zt * j1 * w * (phi - plo);
                g_z += s * st * j0 * w * (phi - plo);
            }
        }
    }
    (g_rho, g_z)
}

/// `U`, `g` and `T` (density 1) at `(x, y, z)` from the meridional jet.
#[must_use]
pub fn revolve_field(
    pieces: &[Piece],
    x: f64,
    y: f64,
    z: f64,
    quad: Quadrature,
) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    axisymmetric_field(|rho: Jet<2>, zz: Jet<2>| revolve_potential(pieces, rho, zz, quad), x, y, z)
}

/// The volume and the moments of the solid with profile `pieces` (anticlockwise, in the `(s, z)`
/// half-plane) at density 1, about its centroid, by Green's theorem along the profile (Gauss order
/// 16 is not tabulated: panels of the tabulated order 12, each piece in eight panels).
#[must_use]
pub fn profile_moments(pieces: &[Piece]) -> Moments {
    // Raw sums about z = 0: v, z, zz, zzz, xx, xxz  (x² integrated over the azimuth: π/4 s⁴).
    let mut raw = [0.0_f64; 6];
    for piece in pieces {
        let (lo, hi) = piece.range();
        let n = 8;
        for k in 0..n {
            let (a, b) = (
                lo + (hi - lo) * f64::from(k) / f64::from(n),
                lo + (hi - lo) * f64::from(k + 1) / f64::from(n),
            );
            for &(node, w) in nodes(12) {
                let (s, z, _, zt) = piece.at(a + (b - a) * node);
                let vol = PI * s * s * zt * w * (b - a);
                let xx = PI / 4.0 * (s * s) * (s * s) * zt * w * (b - a);
                raw[0] += vol;
                raw[1] += vol * z;
                raw[2] += vol * z * z;
                raw[3] += vol * z * z * z;
                raw[4] += xx;
                raw[5] += xx * z;
            }
        }
    }
    let v = raw[0];
    let c = raw[1] / v;
    let zz = raw[2] - v * c * c;
    let zzz = raw[3] - 3.0 * c * raw[2] + 2.0 * v * c * c * c;
    let xxz = raw[5] - c * raw[4];
    Moments {
        mass: v,
        centre: Vec3::new(0.0, 0.0, c),
        second: [raw[4], raw[4], zz, 0.0, 0.0, 0.0],
        third: [0.0, 0.0, zzz, 0.0, xxz, 0.0, xxz, 0.0, 0.0, 0.0],
    }
}

/// The profile of a cylinder of radius `a` between `z0` and `z1`: a rectangle.
#[must_use]
pub fn cylinder_profile(a: f64, z0: f64, z1: f64) -> Vec<Piece> {
    vec![
        Piece::Line { from: [0.0, z0], to: [a, z0] },
        Piece::Line { from: [a, z0], to: [a, z1] },
        Piece::Line { from: [a, z1], to: [0.0, z1] },
    ]
}

/// The profile of a cone: base radius `a` at `z0`, apex at `z0 + h`.
#[must_use]
pub fn cone_profile(a: f64, z0: f64, h: f64) -> Vec<Piece> {
    vec![Piece::Line { from: [0.0, z0], to: [a, z0] }, Piece::Line { from: [a, z0], to: [0.0, z0 + h] }]
}

/// The profile of a torus: tube radius `b` about the circle of radius `big_r` in the plane `z = 0`,
/// as two half circles.
#[must_use]
pub fn torus_profile(big_r: f64, b: f64) -> Vec<Piece> {
    vec![
        Piece::Arc { centre: [big_r, 0.0], e1: [0.0, -1.0], a: b, b },
        Piece::Arc { centre: [big_r, 0.0], e1: [0.0, 1.0], a: b, b },
    ]
}

/// The profile of a spheroid with equatorial semi-axis `a` and polar `c`: the right half of the
/// ellipse from the south pole.
#[must_use]
pub fn spheroid_profile(a: f64, c: f64) -> Vec<Piece> {
    vec![Piece::Arc { centre: [0.0, 0.0], e1: [1.0, 0.0], a, b: c }]
}

/// The moments of a cylinder of radius `a`, length `l`, density 1 and centre the origin, in closed
/// form: `M = πa²l`, `S_xx = S_yy = Ma²/4`, `S_zz = Ml²/12`.
#[must_use]
pub fn cylinder_moments(a: f64, l: f64) -> Moments {
    let m = PI * a * a * l;
    Moments {
        mass: m,
        centre: Vec3::ZERO,
        second: [m * a * a / 4.0, m * a * a / 4.0, m * l * l / 12.0, 0.0, 0.0, 0.0],
        third: [0.0; 10],
    }
}

/// The moments of a cone of base radius `a` and height `h`, base at `z = −h/2`, apex at `h/2`,
/// density 1, about its centroid (`h/4` above the base): `M = πa²h/3`, `S_xx = 3Ma²/20`,
/// `S_zz = 3Mh²/80`, `T_zzz = Mh³/160`, `T_xxz = T_yyz = −Ma²h/80`.
#[must_use]
pub fn cone_moments(a: f64, h: f64) -> Moments {
    let m = PI * a * a * h / 3.0;
    let xxz = -m * a * a * h / 80.0;
    Moments {
        mass: m,
        centre: Vec3::new(0.0, 0.0, -0.5 * h + 0.25 * h),
        second: [3.0 * m * a * a / 20.0, 3.0 * m * a * a / 20.0, 3.0 * m * h * h / 80.0, 0.0, 0.0, 0.0],
        third: [0.0, 0.0, m * h * h * h / 160.0, 0.0, xxz, 0.0, xxz, 0.0, 0.0, 0.0],
    }
}

/// The moments of a torus (circle radius `big_r`, tube radius `b`, centre the origin), density 1:
/// `M = 2π²Rb²`, `S_xx = S_yy = M(R²/2 + 3b²/8)`, `S_zz = Mb²/4`.
#[must_use]
pub fn torus_moments(big_r: f64, b: f64) -> Moments {
    let m = 2.0 * PI * PI * big_r * b * b;
    let sxx = m * (big_r * big_r / 2.0 + 3.0 * b * b / 8.0);
    Moments {
        mass: m,
        centre: Vec3::ZERO,
        second: [sxx, sxx, m * b * b / 4.0, 0.0, 0.0, 0.0],
        third: [0.0; 10],
    }
}

/// A [`Moments`] of density 1 scaled to `density`.
#[must_use]
pub fn scaled(m: &Moments, density: f64) -> Moments {
    let mut out = *m;
    out.mass *= density;
    for v in &mut out.second {
        *v *= density;
    }
    for v in &mut out.third {
        *v *= density;
    }
    out
}
