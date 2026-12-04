//! The few distribution functions the studies need: the χ² law, for the coverage of a Fisher
//! ellipsoid.
//!
//! Under Kay's Theorem 7.3 the set `ΔθᵀFΔθ ≤ q` holds `P(χ²ₚ ≤ q)` of the estimates, so the 68 %
//! ellipsoid has `q = χ²ₚ(0.6827)` (5.886 for p = 5). The *literal* 1σ ellipsoid `ΔθᵀFΔθ ≤ 1`
//! holds only 3.7 % for p = 5 (`docs/research/gradar-inference.md` §3.1).

/// `P(χ²ₖ ≤ x)`: the regularised lower incomplete gamma function `P(k/2, x/2)`, by its series for
/// `x < k + 2` and by its continued fraction (modified Lentz) otherwise. Accurate to ~1e-14.
#[must_use]
pub fn chi2_cdf(x: f64, k: usize) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let (a, x) = (k as f64 / 2.0, x / 2.0);
    let ln_gamma = ln_gamma(a);
    if x < a + 1.0 {
        let (mut term, mut sum, mut n) = (1.0 / a, 1.0 / a, a);
        for _ in 0..1000 {
            n += 1.0;
            term *= x / n;
            sum += term;
            if term.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        sum * (-x + a * x.ln() - ln_gamma).exp()
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..1000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        1.0 - (-x + a * x.ln() - ln_gamma).exp() * h
    }
}

/// The `q` with `P(χ²ₖ ≤ q) = p`, by bisection.
#[must_use]
pub fn chi2_quantile(p: f64, k: usize) -> f64 {
    let (mut lo, mut hi) = (0.0, (k as f64 + 10.0 * (2.0 * k as f64).sqrt()).max(50.0));
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if chi2_cdf(mid, k) < p { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// `P(|Z| ≤ 1)` for a standard normal: 0.6826894921370859, the probability a 1σ ellipsoid is
/// *meant* to hold in one dimension and the level the 68 % ellipsoid is set at in `p`.
pub const ONE_SIGMA: f64 = 0.682_689_492_137_085_9;

/// `ln Γ(a)` by Lanczos' approximation (g = 7, n = 9), accurate to ~1e-15 for a > 0.5.
fn ln_gamma(a: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = a - 1.0;
    let mut x = C[0];
    for (i, c) in C.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (std::f64::consts::TAU).ln() + (z + 0.5) * t.ln() - t + x.ln()
}
