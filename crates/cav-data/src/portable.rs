//! Natural logarithm and exponential from `+`, `−`, `×` and `÷` only (TASK-S11-13).
//!
//! A dataset's drawn scene is written to JSON, hashed (`meta.scene_hash`) and compared byte for byte,
//! so the same spec and root seed must draw the same scene on every platform. `f64::ln` and
//! `f64::exp` are the platform's maths library, which Rust documents as able to differ in the last
//! bits between platforms (`cav_core::trig` says why and measures it for the sine). These two use
//! only correctly rounded IEEE 754 operations in an order Rust does not change (no `mul_add`, no
//! library call), plus exact bit manipulation of the exponent, so they give the same bits natively
//! and in wasm. They are not as accurate as a library's: [`ln`] and [`exp`] are within a few ulp
//! (`tests/portable.rs` measures it against the platform's), which a law's draw does not need.
//! `plan/IDEAS.md` has moving them to `cav-core`.

/// ln 2 as a high part with trailing zero bits (so `k * LN2_HI` is exact for `|k| < 2¹¹`) and a low part.
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

/// `2^k` for a whole `k` in the normal range, built from bits (exact).
fn pow2(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// The natural logarithm of a finite `x > 0`; NaN for anything else, `-inf` for 0.
#[must_use]
pub fn ln(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if !x.is_finite() {
        return x;
    }
    // Scale a subnormal into the normal range (exactly), then split x = m 2^e with m in [√½, √2).
    let (x, bias) = if x < f64::MIN_POSITIVE { (x * pow2(54), -54_i64) } else { (x, 0) };
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023_u64 << 52));
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    e += bias;
    // ln m = 2 atanh s, s = (m − 1)/(m + 1), |s| ≤ 0.1716; the series to s²¹ leaves under 1e-17.
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let mut sum = 0.0;
    let mut n = 21.0;
    while n >= 3.0 {
        sum = sum * z + 1.0 / n;
        n -= 2.0;
    }
    let ln_m = 2.0 * s + 2.0 * s * z * sum;
    let k = e as f64;
    k * LN2_HI + (ln_m + k * LN2_LO)
}

/// `e^x` for a finite `x`: `inf` above 709.78, `0` below −745.
#[must_use]
pub fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.78 {
        return f64::INFINITY;
    }
    if x < -745.0 {
        return 0.0;
    }
    // x = k ln 2 + r, |r| ≤ 0.35; the Taylor series to r²² leaves under 1e-26.
    let k = (x / std::f64::consts::LN_2).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut sum = 1.0;
    let mut n = 22.0;
    while n >= 1.0 {
        sum = 1.0 + sum * r / n;
        n -= 1.0;
    }
    // Two factors keep the scale in the normal range for the extreme ends.
    let k = k as i64;
    let half = k / 2;
    sum * pow2(half) * pow2(k - half)
}
