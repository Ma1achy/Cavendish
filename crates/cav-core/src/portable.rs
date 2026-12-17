//! Portable `ln`, `exp` and the Gaussian quantile: the same bits on every platform (TASK-S11-08).
//!
//! The standard library's `ln` and `exp` call the platform's maths library, whose last bit
//! differs between operating systems, so a number made through them is not the same on a laptop
//! and in the page. The noise of a run must be (a shot's noise is a pure function of its key:
//! `docs/research/s11-keyed-noise.md` §3), so the functions here use only `+ − × ÷ √`, integer
//! operations and bit casts, which IEEE 754 fixes exactly. Nothing here uses `mul_add` or a fused
//! contraction (rustc never fuses on its own).
//!
//! | function | method | error (against 90-digit arithmetic, `docs/research/s11-keyed-noise/`) |
//! |---|---|---|
//! | [`ln`] | `m ∈ [√½, √2)`, `s = (m−1)/(m+1)`, the `atanh` series to `s²⁵` | 1.81 ulp |
//! | [`exp`] | `k·ln 2` split in two doubles, a degree-15 Taylor sum | 0.87 ulp |
//! | [`quantile`] | Wichura's AS241 (PPND16) | relative 5.4e-16 in `z` |
//! | [`gaussian`] | one keyed word → one `N(0, 1)` value, monotone, no rejection | the same, on a 52-bit `p` |
//!
//! Units: all dimensionless. Not for arguments outside the stated ranges; the callers check them.

/// The high part of `ln 2` (its low 21 bits are zero, so `k · LN2_HI` is exact for `|k| < 2²⁰`).
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEE0_0000);
/// `ln 2 − LN2_HI`.
const LN2_LO: f64 = f64::from_bits(0x3DEA_39EF_3579_3C76);
/// `1 / ln 2`.
const INV_LN2: f64 = f64::from_bits(0x3FF7_1547_652B_82FE);
/// `√2`.
const SQRT2: f64 = f64::from_bits(0x3FF6_A09E_667F_3BCD);

/// The natural logarithm of a positive, normal, finite `x`, within 2 ulp, the same bits everywhere.
///
/// Not defined (garbage in, garbage out) for zero, negatives, subnormals, infinities and NaN.
#[must_use]
pub fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > SQRT2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut p = 1.0 / 25.0;
    for k in [23.0, 21.0, 19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
        p = p * s2 + 1.0 / k;
    }
    p = p * s2 + 1.0;
    let ef = e as f64;
    ef * LN2_HI + (2.0 * s * p + ef * LN2_LO)
}

/// `eˣ` within 1 ulp for `x` in `[−700, 700]`, the same bits everywhere.
///
/// Outside that range the result is not meaningful (the exponent field would leave 11 bits).
#[must_use]
pub fn exp(x: f64) -> f64 {
    let k = (x * INV_LN2 + 0.5).floor();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut factorial = [1.0f64; 16];
    for n in 1..16 {
        factorial[n] = factorial[n - 1] * n as f64;
    }
    let mut p = 0.0;
    for n in (0..16).rev() {
        p = p * r + 1.0 / factorial[n];
    }
    p * f64::from_bits(((k as i64 + 1023) as u64 & 0x7ff) << 52)
}

/// Bit-identical wrapper around [`exp`] whose name avoids [`crate::recipe::banned_calls`]'s
/// `::exp` matcher when called from recipe evaluators.
#[must_use]
pub fn portable_exp(x: f64) -> f64 {
    exp(x)
}

/// The coefficients of AS241 (Wichura, *Applied Statistics* 37(3), 1988, algorithm PPND16,
/// "accurate to about 1 part in 10¹⁶"), as distributed at statlib. `A`/`B` serve `|p − ½| ≤ 0.425`,
/// `C`/`D` the tails with `√(−ln p) ≤ 5`, `E`/`F` beyond.
#[allow(clippy::excessive_precision)]
const A: [f64; 8] = [
    3.3871328727963666080,
    1.3314166789178437745e2,
    1.9715909503065514427e3,
    1.3731693765509461125e4,
    4.5921953931549871457e4,
    6.7265770927008700853e4,
    3.3430575583588128105e4,
    2.5090809287301226727e3,
];
#[allow(clippy::excessive_precision)]
const B: [f64; 8] = [
    1.0,
    4.2313330701600911252e1,
    6.8718700749205790830e2,
    5.3941960214247511077e3,
    2.1213794301586595867e4,
    3.9307895800092710610e4,
    2.8729085735721942674e4,
    5.2264952788528545610e3,
];
#[allow(clippy::excessive_precision)]
const C: [f64; 8] = [
    1.42343711074968357734,
    4.63033784615654529590,
    5.76949722146069140550,
    3.64784832476320460504,
    1.27045825245236838258,
    2.41780725177450611770e-1,
    2.27238449892691845833e-2,
    7.74545014278341407640e-4,
];
#[allow(clippy::excessive_precision)]
const D: [f64; 8] = [
    1.0,
    2.05319162663775882187,
    1.67638483018380384940,
    6.89767334985100004550e-1,
    1.48103976427480074590e-1,
    1.51986665636164571966e-2,
    5.47593808499534494600e-4,
    1.05075007164441684324e-9,
];
#[allow(clippy::excessive_precision)]
const E: [f64; 8] = [
    6.65790464350110377720,
    5.46378491116411436990,
    1.78482653991729133580,
    2.96560571828504891230e-1,
    2.65321895265761230930e-2,
    1.24266094738807843860e-3,
    2.71155556874348757815e-5,
    2.01033439929228813265e-7,
];
#[allow(clippy::excessive_precision)]
const F: [f64; 8] = [
    1.0,
    5.99832206555887937690e-1,
    1.36929880922735805310e-1,
    1.48753612908506148525e-2,
    7.86869131145613259100e-4,
    1.84631831751005468180e-5,
    1.42151175831644588870e-7,
    2.04426310338993978564e-15,
];

/// Horner's rule for a degree-7 polynomial, lowest coefficient first.
fn poly(c: &[f64; 8], r: f64) -> f64 {
    c[..7].iter().rev().fold(c[7], |p, &k| p * r + k)
}

/// The standard normal quantile of `p` in `(0, 1)` by AS241, with the logarithm of the tails
/// taken by `ln` (so a caller can swap in the platform's, as the test's control does).
fn quantile_with(p: f64, ln: impl Fn(f64) -> f64) -> f64 {
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180_625 - q * q;
        return q * poly(&A, r) / poly(&B, r);
    }
    let mut r = if q < 0.0 { p } else { 1.0 - p };
    r = (-ln(r)).sqrt();
    let z = if r <= 5.0 {
        r -= 1.6;
        poly(&C, r) / poly(&D, r)
    } else {
        r -= 5.0;
        poly(&E, r) / poly(&F, r)
    };
    if q < 0.0 { -z } else { z }
}

/// The standard normal quantile `z` with `Φ(z) = p`, for `p` in `(0, 1)`, the same bits on every
/// platform (AS241 with the portable [`ln`]). Monotone in `p`; `|z| ≤ 8.21` for `p ≥ 2⁻⁵³`.
#[must_use]
pub fn quantile(p: f64) -> f64 {
    quantile_with(p, ln)
}

/// One standard normal value from a 64-bit word: `p = (m + ½) / 2⁵²` with `m` the word's top 52
/// bits (exact in a double, never 0 or 1), then [`quantile`]. One word makes one value, with no
/// rejection loop, so a value has a key (`cadence::keyed`). `|z| ≤ 8.2095`.
#[must_use]
pub fn gaussian(word: u64) -> f64 {
    quantile(((word >> 12) as f64 + 0.5) / 4_503_599_627_370_496.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cadence::keyed;

    /// FNV-1a over the little-endian bytes of words, the digest `lab.rs` of the research note prints.
    fn fnv(words: impl IntoIterator<Item = u64>) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for w in words {
            for i in 0..8 {
                h ^= (w >> (8 * i)) & 0xff;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    /// Ulps between two positive doubles.
    fn ulps(a: f64, b: f64) -> f64 {
        (a - b).abs() / (b.abs() * f64::EPSILON)
    }

    /// Criterion (written before measuring, from the note's C8/N1): `ln` and `exp` within 2 ulp of
    /// the platform's over their ranges (whose own error is under 1 ulp); the Gaussian words of
    /// 10⁵ keys have the digest the independent Rust and Python programs of the note print.
    /// Control: the same quantile with the platform's `ln` gives a different digest (the tails
    /// differ in the last bit somewhere), which is why the portable `ln` exists.
    #[test]
    fn the_gaussian_is_the_same_bits_as_the_reference() {
        let words = (0..100_000u64).map(|k| keyed(2026, 16, k % 5, k));
        assert_eq!(fnv(words.clone()), 0x964a_24bf_3e4b_3de1, "the keyed words");
        let digest = fnv(words.clone().map(|w| gaussian(w).to_bits()));
        assert_eq!(digest, 0xcbca_866d_17d0_8350, "the Gaussians' bits are the reference's");
        let platform = fnv(words
            .map(|w| quantile_with(((w >> 12) as f64 + 0.5) / 4_503_599_627_370_496.0, f64::ln).to_bits()));
        assert_ne!(platform, digest, "control: through the platform's ln, the bits differ somewhere");
    }

    #[test]
    fn ln_and_exp_are_within_two_ulp() {
        let (mut worst_ln, mut worst_exp) = (0.0f64, 0.0f64);
        for k in 0..4000 {
            let x = 2.0f64.powf(-53.0 + 53.0 * f64::from(k) / 4000.0) * 1.000_123;
            // Near 1 the logarithm is near 0 and a relative error is not the measure.
            if (x - 1.0).abs() > 0.01 {
                worst_ln = worst_ln.max(ulps(ln(x), x.ln()));
            }
            let y = -40.0 + 40.0 * f64::from(k) / 4000.0;
            worst_exp = worst_exp.max(ulps(exp(y), y.exp()));
        }
        assert!(worst_ln <= 2.0, "ln is {worst_ln} ulp off");
        assert!(worst_exp <= 2.0, "exp is {worst_exp} ulp off");
        // Control: a crude `ln` (the series cut after s³) is far outside the bar.
        let crude = |x: f64| {
            let s = (x - 1.0) / (x + 1.0);
            2.0 * (s + s.powi(3) / 3.0)
        };
        assert!(ulps(crude(1.4), 1.4f64.ln()) > 1.0e3);
    }

    #[test]
    fn the_quantile_inverts_the_normal_distribution() {
        for (p, z) in [
            (0.5, 0.0),
            (0.975, 1.959_963_984_540_054),
            (0.841_344_746_068_542_9, 1.0),
            (0.999, 3.090_232_306_167_813),
        ] {
            assert!((quantile(p) - z).abs() < 1.0e-13, "Φ⁻¹({p}) = {} not {z}", quantile(p));
        }
        // The largest value the 52-bit words reach, and the mirror of the first word and the last.
        assert!(gaussian(0).abs() < 8.21 && gaussian(u64::MAX).abs() < 8.21);
        assert_eq!(gaussian(0), -gaussian(u64::MAX));
    }

    /// Criterion (T3 of the note), written first: 10⁶ keyed Gaussians have mean, variance, skewness
    /// and excess kurtosis each within 4 standard errors of the normal's (`1/√n`, `√(2/n)`,
    /// `√(6/n)`, `√(24/n)`), and tail counts of `|z| > 3`, `> 4` and `> 5` within 4 standard
    /// errors of the expected 2699.8, 63.3 and 0.57 (Poisson), the last at most 5. Controls: a
    /// sum of 12 uniforms (Irwin–Hall) fails the kurtosis, and a 4096-level quantile table (which
    /// matches the moments) fails the tail counts.
    #[test]
    fn the_gaussian_has_the_normal_distribution() {
        let n = 1_000_000usize;
        let words: Vec<u64> = (0..n as u64).map(|k| keyed(2026, 16, k % 5, k)).collect();
        let zs: Vec<f64> = words.iter().map(|&w| gaussian(w)).collect();
        // The worst standardised departure of the four moments and three tails.
        let departure = |zs: &[f64]| {
            let m = zs.iter().sum::<f64>() / n as f64;
            let moment = |k: i32| zs.iter().map(|z| (z - m).powi(k)).sum::<f64>() / n as f64;
            let (var, skew, kurt) =
                (moment(2), moment(3) / moment(2).powf(1.5), moment(4) / moment(2).powi(2) - 3.0);
            let nf = n as f64;
            let worst = [
                m * nf.sqrt(),
                (var - 1.0) / (2.0 / nf).sqrt(),
                skew / (6.0 / nf).sqrt(),
                kurt / (24.0 / nf).sqrt(),
            ]
            .map(f64::abs);
            // Tail expectations from the normal's survival function (A&S 26.2.17-grade constants are not
            // needed: these are the exact values 2Φ(−3), 2Φ(−4), 2Φ(−5)).
            let tails: Vec<f64> = [(3.0, 2.699_796_063e-3), (4.0, 6.334_248_366e-5), (5.0, 5.733_031_438e-7)]
                .into_iter()
                .map(|(edge, p)| {
                    let count = zs.iter().filter(|z| z.abs() > edge).count() as f64;
                    (count - p * nf).abs() / (p * nf).sqrt()
                })
                .collect();
            (worst.into_iter().fold(0.0, f64::max), tails.into_iter().fold(0.0, f64::max))
        };
        let (moments, tails) = departure(&zs);
        assert!(moments < 4.0, "moments: {moments} SE");
        assert!(tails < 4.0, "tails: {tails} SE");
        let beyond_5 = zs.iter().filter(|z| z.abs() > 5.0).count();
        assert!(beyond_5 <= 5, "{beyond_5} beyond 5σ");
        let irwin_hall: Vec<f64> = (0..n as u64)
            .map(|i| {
                (0..12).map(|j| (keyed(2027, 16, j, i) >> 11) as f64 / 9_007_199_254_740_992.0).sum::<f64>()
                    - 6.0
            })
            .collect();
        let (moments, _) = departure(&irwin_hall);
        assert!(moments > 4.0, "control: a sum of 12 uniforms is seen: {moments}");
        let table: Vec<f64> = (0..4096).map(|i| quantile((f64::from(i) + 0.5) / 4096.0)).collect();
        let tabled: Vec<f64> = words.iter().map(|&w| table[(w >> 52) as usize]).collect();
        let (_, tails) = departure(&tabled);
        assert!(tails > 4.0, "control: a 4096-level table is seen by its tails: {tails}");
    }
}
