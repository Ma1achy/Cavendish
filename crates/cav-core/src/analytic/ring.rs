//! The ring, the disc and the annulus, and the ring kernels every solid of revolution is built from.
//!
//! **The kernels.** A ring of radius `s` at height offset `Δz` seen from radius `ρ` has the least
//! and greatest distances `r₁² = (s−ρ)² + Δz²`, `r₂² = (s+ρ)² + Δz²`, and
//! `J₀ = ∮ dφ/r = 4 R_F(0, r₁², r₂²)`, `J₁ = ∮ cos φ dφ/r = (4/3)[r₂² R_D(0, r₁², r₂²) − r₁² R_D(0, r₂², r₁²)]`
//! (Carlson 1995 eqs (45), (57), made homogeneous: nothing ever forms `1 − k²`, which is
//! `r₁²/r₂²`, so nothing cancels near the ring). A ring of mass `m` has `U = (m/2π) J₀ = m/M(r₁, r₂)`
//! (Gauss, by the arithmetic–geometric mean; Kellogg 1929 §III.4).
//!
//! **Axis.** The kernels are functions of `(ρ, z)`, and a [`Jet`] in those two variables has no
//! trouble at `ρ = 0` (nothing differentiates `√(x² + y²)`): `g` and `T` on the axis are defined,
//! and [`axisymmetric_field`] turns the meridional jet into Cartesian `g` and `T`.
//! (The research note proposed forming the kernels from `ρ²` and `sρ`; a jet in `(ρ, z)` does the
//! same without a square root of zero.)
//!
//! **Disc and annulus.** `U = σ ∫ s J₀(s) ds` over the radius, by Gauss panels graded toward the
//! foot of the point, `s = ρ` ([`graded_panels`]). The integrand is positive, so the sum does not
//! cancel and the rounding is flat.
//!
//! Frames: the body's own, axis along z, metres. Mass in kg, densities per length or area.

use super::gauss::{Quadrature, graded_panels, nodes};
use super::real::{Jet, Real, norm2};
use super::special::{agm, rd, rf};
use crate::Vec3;
use crate::voxel::tree::Moments;

/// `(J₀, J₁)` of a ring of radius `s` at height offset `dz` seen from radius `rho`.
#[must_use]
pub fn ring_kernels<T: Real>(s: f64, dz: T, rho: T) -> (T, T) {
    let dz2 = dz * dz;
    let q1 = (rho - s) * (rho - s) + dz2;
    let q2 = (rho + s) * (rho + s) + dz2;
    let zero = T::constant(0.0);
    let j0 = rf(zero, q1, q2) * 4.0;
    let j1 = (q2 * rd(zero, q1, q2) - q1 * rd(zero, q2, q1)) * (4.0 / 3.0);
    (j0, j1)
}

/// `U` of a ring of radius `a` and mass 1 at `(ρ, z)` (the ring in the plane `z = 0`, centred on
/// the axis): `1 / M(r₁, r₂)` by the arithmetic–geometric mean. `tolerance` is the AGM's stopping
/// ratio ([`AGM_STOP`](super::special::AGM_STOP)); a looser one is the test's control arm.
#[must_use]
pub fn ring_potential_to(a: f64, rho: f64, z: f64, tolerance: f64) -> f64 {
    let r1 = ((rho - a) * (rho - a) + z * z).sqrt();
    let r2 = ((rho + a) * (rho + a) + z * z).sqrt();
    1.0 / super::special::agm_to(r1, r2, tolerance)
}

/// [`ring_potential_to`] at Carlson's tolerance.
#[must_use]
pub fn ring_potential(a: f64, rho: f64, z: f64) -> f64 {
    let r1 = ((rho - a) * (rho - a) + z * z).sqrt();
    let r2 = ((rho + a) * (rho + a) + z * z).sqrt();
    1.0 / agm(r1, r2)
}

/// `(g_ρ, g_z)` of a ring of radius `a` and mass 1 (`g = ∇U`, pointing at the ring): by two `R_D`,
/// `−(2/3π) [D₁(ρ−a) + D₂(ρ+a), z (D₁ + D₂)]`, `D₁ = R_D(0, r₂², r₁²)`, `D₂ = R_D(0, r₁², r₂²)`
/// (the chain rule on `U = (2/π) R_F(0, r₁², r₂²)` with `∂R_F/∂z = −R_D/6`).
#[must_use]
pub fn ring_attraction(a: f64, rho: f64, z: f64) -> (f64, f64) {
    let q1 = (rho - a) * (rho - a) + z * z;
    let q2 = (rho + a) * (rho + a) + z * z;
    let (d1, d2) = (rd(0.0, q2, q1), rd(0.0, q1, q2));
    let c = -2.0 / (3.0 * std::f64::consts::PI);
    // On the axis the radial parts cancel: set to the exact zero.
    let radial = if rho == 0.0 { 0.0 } else { c * (d1 * (rho - a) + d2 * (rho + a)) };
    (radial, c * z * (d1 + d2))
}

/// `U` of a disc or annulus (inner radius `inner`, outer `outer`, surface density 1) at `(ρ, z)`,
/// in the plane `z = 0`: rings over the radius.
#[must_use]
pub fn disc_potential<T: Real>(inner: f64, outer: f64, rho: T, z: T, quad: Quadrature) -> T {
    let span = outer - inner;
    let mut panels = Vec::new();
    graded_panels((rho.value() - inner) / span, z.value().abs() / span, 0.0, 1.0, quad.cap, &mut panels);
    let mut total = T::constant(0.0);
    for (lo, hi) in panels {
        for &(t, w) in nodes(quad.order) {
            let s = inner + span * (lo + (hi - lo) * t);
            let (j0, _) = ring_kernels(s, -z, rho);
            total = total + j0 * (s * w * (hi - lo) * span);
        }
    }
    total
}

/// The potential's gradient and Hessian of an axisymmetric body from its meridional jet:
/// `u(ρ, z)` returns `U` as a jet in the two variables `(ρ, z)`. Gives `(U, g, T)` in Cartesian
/// axes at `(x, y, z)`:
/// `g = U_ρ ρ̂ + U_z ẑ`, `T = U_ρρ ρ̂ρ̂ᵀ + U_ρz (ρ̂ẑᵀ + ẑρ̂ᵀ) + U_zz ẑẑᵀ + (U_ρ/ρ)(I₂ − ρ̂ρ̂ᵀ)`,
/// and on the axis (`ρ = 0`, `U_ρ = 0`) `g = U_z ẑ`, `T = U_ρρ I₂ + U_zz ẑẑᵀ`.
pub fn axisymmetric_field(
    u: impl Fn(Jet<2>, Jet<2>) -> Jet<2>,
    x: f64,
    y: f64,
    z: f64,
) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let rho = norm2(x, y);
    let j = u(Jet::variable(rho, 0), Jet::variable(z, 1));
    let (u_r, u_z) = (j.g[0], j.g[1]);
    let (u_rr, u_rz, u_zz) = (j.h[0][0], j.h[0][1], j.h[1][1]);
    if rho == 0.0 {
        let mut t = [[0.0; 3]; 3];
        t[0][0] = u_rr;
        t[1][1] = u_rr;
        t[2][2] = u_zz;
        return (j.v, [0.0, 0.0, u_z], t);
    }
    let (c, s) = (x / rho, y / rho);
    let r_hat = [c, s, 0.0];
    let g = [u_r * c, u_r * s, u_z];
    let mut t = [[0.0; 3]; 3];
    for a in 0..3 {
        for b in 0..3 {
            let (za, zb) = (f64::from(u8::from(a == 2)), f64::from(u8::from(b == 2)));
            let in_plane =
                if a < 2 && b < 2 { f64::from(u8::from(a == b)) - r_hat[a] * r_hat[b] } else { 0.0 };
            t[a][b] = u_rr * r_hat[a] * r_hat[b]
                + u_rz * (r_hat[a] * zb + za * r_hat[b])
                + u_zz * za * zb
                + u_r / rho * in_plane;
        }
    }
    (j.v, g, t)
}

/// The moments of a ring of `mass` kg and radius `a`: centre the origin, `S_xx = S_yy = m a²/2`.
#[must_use]
pub fn ring_moments(a: f64, mass: f64) -> Moments {
    let k = 0.5 * mass * a * a;
    Moments { mass, centre: Vec3::ZERO, second: [k, k, 0.0, 0.0, 0.0, 0.0], third: [0.0; 10] }
}

/// The moments of a disc or annulus of surface density `sigma` kg/m²: `M = σπ(a₁² − a₀²)`,
/// `S_xx = S_yy = σπ(a₁⁴ − a₀⁴)/4`.
#[must_use]
pub fn disc_moments(inner: f64, outer: f64, sigma: f64) -> Moments {
    let pi = std::f64::consts::PI;
    let mass = sigma * pi * (outer * outer - inner * inner);
    let k = 0.5 * mass * 0.5 * (outer * outer + inner * inner);
    Moments { mass, centre: Vec3::ZERO, second: [k, k, 0.0, 0.0, 0.0, 0.0], third: [0.0; 10] }
}
