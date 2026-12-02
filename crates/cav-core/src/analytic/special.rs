//! Carlson's symmetric elliptic integrals by duplication, and the arithmetic–geometric mean.
//!
//! Each function is a loop of `+ − × ÷ √`, which IEEE 754 rounds correctly on every platform, so
//! native and wasm give the same bits (the order of operations is fixed and no fused multiply–add
//! is used). Nothing here is a `libm` call: the logarithm and the arctangent of the bodies go
//! through [`rc`] (Carlson 1995 eqs (69)–(71)), so no label joins `THROUGH_LIBM`.
//!
//! Carlson, B. C. (1995) "Numerical computation of real or complex elliptic integrals", *Numer.
//! Algorithms* 10, 13–26 (arXiv:math/9409227, whose equation numbers are cited): `R_F` eqs
//! (9)–(14), `R_C` eqs (16)–(20), `R_D` eqs (35)–(41), the AGM eqs (43)–(45). The relative error
//! asked of each is `r` = 1e-16, so the stopping constants below are `(3r)^(−1/6)` and so on,
//! written as numbers (a `powf` is not portable). Real, non-negative arguments only.
//!
//! The loops stop after at most 64 steps: an argument pair that never converges (a point on a
//! ring, where `R_F(0, 0, z)` is infinite) gives a large or infinite value, never a hang.

use super::real::Real;

/// The most duplication steps of any function here (a healthy call takes under 12).
const MAX_STEPS: usize = 64;

/// `(3r)^(−1/6)` for `r` = 1e-16: `R_F`'s stopping constant, eq. (9).
const Q_F: f64 = 386.497_293_934_345_75;
/// `(r/4)^(−1/6)`: `R_D`'s, eq. (35).
const Q_D: f64 = 584.803_547_642_573;
/// `(3r)^(−1/8)`: `R_C`'s, eq. (16).
const Q_C: f64 = 87.168_554_287_173_56;
/// `2.7 √r`: the AGM's stopping ratio, eq. (44).
pub const AGM_STOP: f64 = 2.7e-8;

/// The largest of three non-negative numbers.
fn max3(a: f64, b: f64, c: f64) -> f64 {
    a.max(b).max(c)
}

/// `R_F(x, y, z) = ½ ∫₀^∞ dt / √((t+x)(t+y)(t+z))`, at most one argument zero. Duplication, then a
/// degree-5 series (Carlson 1995 eqs (9)–(14)).
#[must_use]
pub fn rf<T: Real>(x: T, y: T, z: T) -> T {
    rf_with(x, y, z, Q_F)
}

/// [`rf`] with another stopping constant `(3r)^(−1/6)`: a looser relative error `r` stops sooner
/// (the test's control arm).
#[must_use]
pub fn rf_with<T: Real>(x: T, y: T, z: T, stop: f64) -> T {
    let a0 = (x + y + z) / 3.0;
    let q = stop * max3((a0 - x).value().abs(), (a0 - y).value().abs(), (a0 - z).value().abs());
    let (mut a, mut xm, mut ym, mut zm) = (a0, x, y, z);
    let mut pw = 1.0;
    for _ in 0..MAX_STEPS {
        if q / pw < a.value().abs() {
            break;
        }
        let (sx, sy, sz) = (xm.root(), ym.root(), zm.root());
        let lam = sx * sy + sx * sz + sy * sz;
        a = (a + lam) / 4.0;
        xm = (xm + lam) / 4.0;
        ym = (ym + lam) / 4.0;
        zm = (zm + lam) / 4.0;
        pw *= 4.0;
    }
    let bx = (a0 - x) / (a * pw);
    let by = (a0 - y) / (a * pw);
    let bz = -(bx + by);
    let e2 = bx * by - bz * bz;
    let e3 = bx * by * bz;
    let series = e2 * (-0.1) + e3 / 14.0 + e2 * e2 / 24.0 - e2 * e3 * (3.0 / 44.0) + 1.0;
    series / a.root()
}

/// `R_D(x, y, z) = (3/2) ∫₀^∞ dt / (√((t+x)(t+y)) (t+z)^{3/2})`, `z > 0`, at most one of `x, y`
/// zero. Duplication with a running sum (Carlson 1995 eqs (35)–(41)).
#[must_use]
pub fn rd<T: Real>(x: T, y: T, z: T) -> T {
    rd_with(x, y, z, Q_D)
}

/// [`rd`] with another stopping constant `(r/4)^(−1/6)` (the test's control arm).
#[must_use]
pub fn rd_with<T: Real>(x: T, y: T, z: T, stop: f64) -> T {
    let a0 = (x + y + z * 3.0) / 5.0;
    let q = stop * max3((a0 - x).value().abs(), (a0 - y).value().abs(), (a0 - z).value().abs());
    let (mut a, mut xm, mut ym, mut zm) = (a0, x, y, z);
    let mut pw = 1.0;
    let mut total = T::constant(0.0);
    for _ in 0..MAX_STEPS {
        if q / pw < a.value().abs() {
            break;
        }
        let (sx, sy, sz) = (xm.root(), ym.root(), zm.root());
        let lam = sx * sy + sx * sz + sy * sz;
        total = total + T::constant(1.0) / (sz * (zm + lam) * pw);
        a = (a + lam) / 4.0;
        xm = (xm + lam) / 4.0;
        ym = (ym + lam) / 4.0;
        zm = (zm + lam) / 4.0;
        pw *= 4.0;
    }
    let bx = (a0 - x) / (a * pw);
    let by = (a0 - y) / (a * pw);
    let bz = -(bx + by) / 3.0;
    let (xy, z2) = (bx * by, bz * bz);
    let e2 = xy - z2 * 6.0;
    let e3 = (xy * 3.0 - z2 * 8.0) * bz;
    let e4 = (xy - z2) * z2 * 3.0;
    let e5 = xy * z2 * bz;
    let series =
        e2 * (-3.0 / 14.0) + e3 / 6.0 + e2 * e2 * (9.0 / 88.0) - e4 * (3.0 / 22.0) - e2 * e3 * (9.0 / 52.0)
            + e5 * (3.0 / 26.0)
            + 1.0;
    series / (a * a.root() * pw) + total * 3.0
}

/// `R_C(x, y) = R_F(x, y, y)`, `y > 0`, `x ≥ 0`. Duplication, then a degree-7 series in one
/// variable (Carlson 1995 eqs (16)–(20)).
#[must_use]
pub fn rc<T: Real>(x: T, y: T) -> T {
    let a0 = (x + y * 2.0) / 3.0;
    let q = Q_C * (a0 - x).value().abs();
    let (mut a, mut xm, mut ym) = (a0, x, y);
    let mut pw = 1.0;
    for _ in 0..MAX_STEPS {
        if q / pw < a.value().abs() {
            break;
        }
        let lam = xm.root() * ym.root() * 2.0 + ym;
        a = (a + lam) / 4.0;
        xm = (xm + lam) / 4.0;
        ym = (ym + lam) / 4.0;
        pw *= 4.0;
    }
    let s = (y - a0) / (a * pw);
    let s2 = s * s;
    let s4 = s2 * s2;
    let series = s2 * (3.0 / 10.0)
        + s2 * s / 7.0
        + s4 * (3.0 / 8.0)
        + s4 * s * (9.0 / 22.0)
        + s4 * s2 * (159.0 / 208.0)
        + s4 * s2 * s * (9.0 / 8.0)
        + 1.0;
    series / a.root()
}

/// The arithmetic–geometric mean of `x, y > 0`, stopped when `|x − y| < tolerance · x`
/// (Carlson 1995 eq. (44) takes [`AGM_STOP`] for a result good to 1e-16). A looser `tolerance`
/// stops early: the test's control arm.
#[must_use]
pub fn agm_to<T: Real>(mut x: T, mut y: T, tolerance: f64) -> T {
    for _ in 0..MAX_STEPS {
        if (x - y).value().abs() < tolerance * x.value().abs() {
            break;
        }
        let next = (x + y) / 2.0;
        y = (x * y).root();
        x = next;
    }
    (x + y) / 2.0
}

/// [`agm_to`] at Carlson's tolerance: `M(x, y)` to 1e-16.
#[must_use]
pub fn agm<T: Real>(x: T, y: T) -> T {
    agm_to(x, y, AGM_STOP)
}

/// The complete `R_F(0, y, z) = π / (2 M(√y, √z))` (Carlson 1995 eq. (45)), by the AGM: one
/// square root a step instead of three, and no series.
#[must_use]
pub fn rf0<T: Real>(y: T, z: T) -> T {
    T::constant(std::f64::consts::PI) / (agm(y.root(), z.root()) * 2.0)
}

/// `atan2(y, x)`, through [`rc`] (Carlson 1995 eq. (70): `arctan(y/x) = y R_C(x², x² + y²)`), for
/// the solid angle of a sheet. In `(−π, π]`; `0` at the origin.
#[must_use]
pub fn atan2<T: Real>(y: T, x: T) -> T {
    let (xv, yv) = (x.value(), y.value());
    if xv == 0.0 && yv == 0.0 {
        return T::constant(0.0);
    }
    let direct = y * rc(x * x, x * x + y * y);
    if xv >= 0.0 {
        direct
    } else if yv >= 0.0 {
        T::constant(std::f64::consts::PI) - direct
    } else {
        -T::constant(std::f64::consts::PI) - direct
    }
}
