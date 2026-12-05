//! Portable sine and cosine of an angle in turns: the same bits on every platform.
//!
//! `f64::sin` and `f64::cos` are the platform's maths library: Rust documents them as able to
//! differ between platforms and versions, and the browser build (wasm, Rust's own `libm`) and the
//! native one (the C runtime's) do differ in their last bits (`docs/slices/S17.md` §7.8,
//! `THROUGH_LIBM`). [`sin_cos_turns`] uses only `+`, `−` and `×` of `f64` (no `mul_add`, no
//! division, no table, no maths library), each correctly rounded by IEEE 754 on every target, in
//! an order Rust does not change. So it gives the same bits natively and in wasm.
//!
//! **The angle is in turns** (one turn is 2π rad), because whole turns and quarter turns can be
//! removed from a binary number exactly. There is no Payne–Hanek or Cody–Waite reduction: no
//! constant like 2π is involved, so nothing is lost for a large argument. `sin_cos_turns(x + n)`
//! is `sin_cos_turns(x)` bit for bit whenever `x + n` is exact, at any size.
//!
//! **The method** (`docs/slices/S29.md` §3, C7; `docs/research/rigid-bodies.md` §4, B6):
//! 1. `f = x − round(x)` and then `y = 4f`, `q = round(y)`, `r = y − q`: all exact, `|r| ≤ 1/2`
//!    quarter turns (`|πr/2| ≤ π/4`), `q` the quarter turn.
//! 2. `sin(πr/2) = r (S0 + z P(z))` and `cos(πr/2) = 1 + C1 z + z² Q(z)` with `z = r²`, `P` and `Q`
//!    of degree 5 fitted at 60 digits (`scripts/trig_turns_at_40_digits.py`). The leading terms
//!    `S0 r + S1 r³` and `1 + C1 r²` are carried in double-double (Dekker's exact product), so
//!    the only rounding of size is the last addition.
//! 3. The quarter turn swaps and negates the pair, exactly.
//!
//! **Accuracy.** Within **1 ulp** of the exact value for every finite `x`, by the bound: the
//! polynomials with their coefficients rounded are within 0.09 ulp (sine) and 0.02 ulp (cosine)
//! (the script measures it), the terms after the double-double ones carry under 0.05 ulp of
//! rounding, and the last addition 0.5 ulp. Measured (C7,
//! `sin_cos_turns_is_within_an_ulp`): the worst over 10⁶ points over a turn and the hard cases
//! next to every eighth of a turn, the tiny and the huge, against a 40-digit reference, is in
//! `docs/slices/S29.md` §7. Arguments in subnormal range keep the bound (they are scaled by
//! 2⁶⁰⁰ around the leading product).
//!
//! **Special values.** A NaN or an infinity gives NaN, NaN. `sin` of a whole or half turn is a
//! zero whose sign follows the odd symmetry (`sin_turns(0.5)` is `−0.0`, `sin_turns(-0.0)` is
//! `−0.0`); compare zeros with `==`. The results never leave `[−1, 1]`.
//!
//! **What it is not for.** Angles in radians: `x / TAU` rounds and loses what the turns keep, so
//! a radian angle goes through the platform's `sin` (and a large one should not exist: carry the
//! phase in turns from where it is made). It is not the kernels' `atan2` or `ln`, which stay the
//! platform's (`docs/slices/S29.md` §6; a portable pair is in `plan/IDEAS.md`).

/// `π/2` as a double-double: the leading coefficient of `sin(πr/2)/r`.
const S0: (f64, f64) = (std::f64::consts::FRAC_PI_2, 6.123233995736766e-17);
/// `−π²/8` as a double-double: the leading coefficient of `cos(πr/2) − 1` in `r²`.
const C1: (f64, f64) = (-1.2337005501361697, -7.831619385924639e-17);
/// The rest of `S1` after `SIN[0]`: `S1` is carried as two doubles.
const S1_LOW: f64 = -3.5032785184728145e-18;
/// `S1 … S6`: `sin(πr/2)/r = S0 + z (S1 + z S2 + … + z⁵ S6)`, `z = r²`, `|r| ≤ 1/2`.
const SIN: [f64; 6] = [
    -0.6459640975062462,
    0.07969262624614423,
    -0.004681754134254207,
    0.00016044116661409423,
    -3.5987029509735105e-06,
    5.642225369163528e-08,
];
/// `C2 … C7`: `cos(πr/2) = 1 + C1 z + z² (C2 + z C3 + … + z⁵ C7)`, `z = r²`, `|r| ≤ 1/2`.
const COS: [f64; 6] = [
    0.25366950790104803,
    -0.02086348076335072,
    0.0009192602747348447,
    -2.520204058766049e-05,
    4.7107369689597817e-07,
    -6.337544035925102e-09,
];

/// `2⁵²`: from here on every `f64` is a whole number.
const TWO_52: f64 = 4_503_599_627_370_496.0;
/// `1.5 × 2⁵²`: added and taken away, it rounds a number under `2⁵¹` to the nearest whole
/// number, ties to even.
const ROUNDER: f64 = 6_755_399_441_055_744.0;
/// Below this a quarter-turn remainder is scaled up before its exact product: 2⁻⁵⁰⁰.
const TINY: f64 = f64::from_bits((1023 - 500) << 52);
/// The scale for [`TINY`] remainders, 2⁶⁰⁰.
const UP: f64 = f64::from_bits((1023 + 600) << 52);
/// The inverse of [`UP`], 2⁻⁶⁰⁰.
const DOWN: f64 = f64::from_bits((1023 - 600) << 52);

/// `sin(2πx)` and `cos(2πx)` for `x` in turns, each within 1 ulp, the same bits on every
/// platform. See the module's documentation for the method, the bound and the special values.
#[must_use]
pub fn sin_cos_turns(x: f64) -> (f64, f64) {
    sin_cos_turns_with(x, &SIN, &COS)
}

/// `sin(2πx)` for `x` in turns: the first of [`sin_cos_turns`], the same bits, half the work.
#[must_use]
pub fn sin_turns(x: f64) -> f64 {
    let (r, quarter) = reduce(x);
    match quarter {
        0 => sin_quarter(r, &SIN),
        1 => cos_quarter(r, &COS),
        2 => -sin_quarter(r, &SIN),
        _ => -cos_quarter(r, &COS),
    }
}

/// `cos(2πx)` for `x` in turns: the second of [`sin_cos_turns`], the same bits, half the work.
#[must_use]
pub fn cos_turns(x: f64) -> f64 {
    let (r, quarter) = reduce(x);
    match quarter {
        0 => cos_quarter(r, &COS),
        1 => -sin_quarter(r, &SIN),
        2 => -cos_quarter(r, &COS),
        _ => sin_quarter(r, &SIN),
    }
}

/// [`sin_cos_turns`] with the polynomials' tails given: the tests' control (one degree less).
pub(crate) fn sin_cos_turns_with(x: f64, sin: &[f64], cos: &[f64]) -> (f64, f64) {
    let (r, quarter) = reduce(x);
    let (s, c) = (sin_quarter(r, sin), cos_quarter(r, cos));
    match quarter {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// `x` in turns as `(r, q)`: `x = n + (q + r)/4` for a whole `n`, `q` in `0..4`, `|r| ≤ 1/2`, all
/// exact. A NaN or an infinity gives `r` NaN.
fn reduce(x: f64) -> (f64, u32) {
    // Whole turns off. Under 2⁵² the sum with ±2⁵² rounds `x` to a whole number (the sign keeps
    // the sum in [2⁵², 2⁵³), where the spacing is 1); from 2⁵² on `x` is whole (or an infinity,
    // which has no remainder: NaN).
    let f = if x.abs() < TWO_52 {
        let big = if x < 0.0 { -TWO_52 } else { TWO_52 };
        x - ((x + big) - big)
    } else if x.is_finite() {
        0.0
    } else {
        f64::NAN
    };
    // `|f| ≤ 1/2`: four times it is exact, and so is its nearest whole number and the rest.
    let y = 4.0 * f;
    let q = (y + ROUNDER) - ROUNDER;
    let r = y - q;
    // `q` is −2 … 2 (or NaN, which `as` makes 0); `& 3` turns −1 into 3 and −2 into 2.
    (r, (q as i32 & 3) as u32)
}

/// `sin(πr/2)` for `|r| ≤ 1/2`. `tail` is `S1 …`; the first two terms, `S0 r` and `S1 r³`, are
/// carried in double-double, as at `|r| = 1/2` the second is a ninth of the result and its
/// roundings would cost 0.25 ulp.
fn sin_quarter(r: f64, tail: &[f64]) -> f64 {
    if r == 0.0 {
        return r; // keeps the zero's sign
    }
    if r.abs() < TINY {
        // `r³` is far below the last place; scale so the exact product does not underflow.
        let s = r * UP;
        let (p, e) = two_product(S0.0, s);
        return (p + (e + S0.1 * s)) * DOWN;
    }
    let (z, z_low) = two_product(r, r);
    let (p, e) = two_product(S0.0, r);
    let (cube, cube_low) = two_product(r, z); // r³ = cube + cube_low + r z_low
    let (t, t_low) = two_product(tail[0], cube);
    // `|t| ≤ |p|/9`: Dekker's fast two-sum.
    let h = p + t;
    let h_low = (p - h) + t;
    let rest = cube * z * horner(&tail[1..], z);
    let low = (e + t_low) + (S1_LOW * cube + tail[0] * (cube_low + r * z_low)) + S0.1 * r;
    h + (h_low + (low + rest))
}

/// `cos(πr/2)` for `|r| ≤ 1/2`.
fn cos_quarter(r: f64, tail: &[f64]) -> f64 {
    let (z, z_low) = two_product(r, r);
    let (t, t_low) = two_product(C1.0, z);
    // `1 + t` with its rounding error: `|t| ≤ π²/32 < 1`, so this is Dekker's fast two-sum.
    let s = 1.0 + t;
    let s_low = (1.0 - s) + t;
    let rest = z * z * horner(tail, z);
    s + (s_low + ((t_low + (C1.0 * z_low + C1.1 * z)) + rest))
}

/// `c[0] + z c[1] + z² c[2] + …` by Horner's rule.
fn horner(c: &[f64], z: f64) -> f64 {
    c.iter().rev().fold(0.0, |acc, &k| acc * z + k)
}

/// `a` as `hi + lo` with `hi` of 26 significant bits (Veltkamp's split), exact for `|a| < 2⁹⁹⁵`.
fn split(a: f64) -> (f64, f64) {
    let t = 134_217_729.0 * a; // 2²⁷ + 1
    let hi = t - (t - a);
    (hi, a - hi)
}

/// `a × b` as `p + e` exactly, `p` the rounded product (Dekker), with no `mul_add`: exact while
/// the partial products neither overflow nor fall below 2⁻⁹⁶⁹.
pub(crate) fn two_product(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (a_hi, a_lo) = split(a);
    let (b_hi, b_lo) = split(b);
    let e = (((a_hi * b_hi - p) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo;
    (p, e)
}

#[cfg(test)]
mod tests;
