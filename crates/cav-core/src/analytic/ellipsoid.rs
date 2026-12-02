//! The uniform ellipsoid by Kellogg's integral in Carlson's `R_F` and `R_D`.
//!
//! Kellogg (1929, *Foundations of Potential Theory*, §VII.6 pp. 192–194): outside, with `λ` the
//! greatest root of `Σ xᵢ²/(aᵢ²+λ) = 1` and `Aᵢ = aᵢ² + λ`, `Δ = √(A₁A₂A₃)`,
//!
//! ```text
//! U  = π abc [ 2 R_F(A₁,A₂,A₃) − Σ xᵢ² Dᵢ ],   Dᵢ = (2/3) R_D(A_j, A_k, Aᵢ)
//! gᵢ = −2π abc xᵢ Dᵢ                            (λ's motion adds nothing: the integrand vanishes there)
//! Tᵢⱼ = −2π abc [δᵢⱼ Dᵢ − xᵢ ∂ⱼλ / (Aᵢ Δ)],    ∂ⱼλ = (2xⱼ/Aⱼ) / Σ_k x_k²/A_k²
//! ```
//!
//! and inside the same with `λ = 0` (the second term of `T` is then absent). Inside, `−2πabc Dᵢ(0)`
//! are DLMF's depolarisation factors (19.33.7) and their sum is `4π` (Poisson).
//!
//! **λ** by Newton from the left end of the bracket `[r² − a_max², r² − a_min²]`: `f(λ) =
//! Σ xᵢ²/(aᵢ²+λ) − 1` is convex and decreasing, so the iterates rise monotonically to the root and
//! stop when a step no longer increases `λ` (`+ − × ÷` only). Far away `λ ≈ r²` to relative ε.
//!
//! **Rounding.** Flat: `U` keeps relative ε at every distance (the one subtraction,
//! `2R_F − Σ xᵢ²Dᵢ`, is about 3 : 1 far away). Limits: the sphere (`R_F(x,x,x) = x^{-1/2}`,
//! `R_D(x,x,x) = x^{-3/2}`), the spheroids, the elliptic disc as `c → 0`.
//!
//! Frames: the body's own, semi-axes along x, y, z, metres.

use super::special::{rd, rf};
use crate::Vec3;
use crate::voxel::tree::Moments;

const PI: f64 = std::f64::consts::PI;

/// The greatest root of `Σ xᵢ²/(aᵢ²+λ) = 1`; 0 inside or on the surface.
#[must_use]
pub fn ellipsoid_lambda(ax: [f64; 3], p: [f64; 3]) -> f64 {
    if (0..3).map(|i| p[i] * p[i] / (ax[i] * ax[i])).sum::<f64>() <= 1.0 {
        return 0.0;
    }
    let r2: f64 = p.iter().map(|x| x * x).sum();
    let a_max = ax.iter().copied().fold(0.0, f64::max);
    let mut lam = (r2 - a_max * a_max).max(0.0);
    for _ in 0..200 {
        let (mut f, mut df) = (-1.0, 0.0);
        for i in 0..3 {
            let q = ax[i] * ax[i] + lam;
            f += p[i] * p[i] / q;
            df -= p[i] * p[i] / (q * q);
        }
        let next = lam - f / df;
        // The monotone sequence has stopped rising: rounding level.
        if next.is_nan() || next <= lam {
            break;
        }
        lam = next;
    }
    lam
}

/// `(U, g, T)` of the uniform ellipsoid at density 1: the potential, its gradient (pointing at the
/// mass) and its Hessian. `with_lambda_term = false` is the control (the Hessian without `∂λ`).
#[must_use]
pub fn ellipsoid_field(ax: [f64; 3], p: [f64; 3], with_lambda_term: bool) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    let lam = ellipsoid_lambda(ax, p);
    let big = [ax[0] * ax[0] + lam, ax[1] * ax[1] + lam, ax[2] * ax[2] + lam];
    let f = 2.0 * rf(big[0], big[1], big[2]);
    let di = [
        2.0 / 3.0 * rd(big[1], big[2], big[0]),
        2.0 / 3.0 * rd(big[0], big[2], big[1]),
        2.0 / 3.0 * rd(big[0], big[1], big[2]),
    ];
    let k = PI * ax[0] * ax[1] * ax[2];
    let u = k * (f - (0..3).map(|i| p[i] * p[i] * di[i]).sum::<f64>());
    let g = [-2.0 * k * p[0] * di[0], -2.0 * k * p[1] * di[1], -2.0 * k * p[2] * di[2]];
    let mut t = [[0.0; 3]; 3];
    for i in 0..3 {
        t[i][i] = -2.0 * k * di[i];
    }
    if lam > 0.0 && with_lambda_term {
        let delta = (big[0] * big[1] * big[2]).sqrt();
        let s2: f64 = (0..3).map(|i| p[i] * p[i] / (big[i] * big[i])).sum();
        for i in 0..3 {
            for j in 0..3 {
                let dl = 2.0 * p[j] / big[j] / s2;
                t[i][j] += 2.0 * k * p[i] * dl / (big[i] * delta);
            }
        }
    }
    (u, g, t)
}

/// `U` alone, the read's: the same without `g` and `T`.
#[must_use]
pub fn ellipsoid_potential(ax: [f64; 3], p: [f64; 3]) -> f64 {
    let lam = ellipsoid_lambda(ax, p);
    let big = [ax[0] * ax[0] + lam, ax[1] * ax[1] + lam, ax[2] * ax[2] + lam];
    let f = 2.0 * rf(big[0], big[1], big[2]);
    let di = [
        2.0 / 3.0 * rd(big[1], big[2], big[0]),
        2.0 / 3.0 * rd(big[0], big[2], big[1]),
        2.0 / 3.0 * rd(big[0], big[1], big[2]),
    ];
    PI * ax[0] * ax[1] * ax[2] * (f - (0..3).map(|i| p[i] * p[i] * di[i]).sum::<f64>())
}

/// The moments of an ellipsoid of `density` kg/m³, centre the origin: `M = 4πabc/3`,
/// `S_xx = M a²/5` (and so on), third moments 0.
#[must_use]
pub fn ellipsoid_moments(ax: [f64; 3], density: f64) -> Moments {
    let m = density * 4.0 * PI * ax[0] * ax[1] * ax[2] / 3.0;
    Moments {
        mass: m,
        centre: Vec3::ZERO,
        second: [m * ax[0] * ax[0] / 5.0, m * ax[1] * ax[1] / 5.0, m * ax[2] * ax[2] / 5.0, 0.0, 0.0, 0.0],
        third: [0.0; 10],
    }
}
