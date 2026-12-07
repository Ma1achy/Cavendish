//! The portable `ln` and `exp` (`cav_data::portable`; review finding 3 of PR 384).
//!
//! **Criterion, written first.** Within 4 ulp of the platform's `ln` and `exp` over 10⁵ points each
//! (log-spaced over the range a law uses, and the hard ones: powers of two, 1 ± 2⁻⁵², subnormals), and
//! the bits of ten fixed inputs pinned, so that a platform whose maths differs from these (they use
//! only `+ − × ÷`) would show as a failing line on that platform. Control: the checker, given a
//! function that is wrong by 1e-12 relative, fails.

use cav_data::portable::{exp, ln};

fn ulps(a: f64, b: f64) -> f64 {
    if a == b {
        return 0.0;
    }
    (a - b).abs() / (b.abs().max(f64::MIN_POSITIVE) * f64::EPSILON)
}

fn worst(f: impl Fn(f64) -> f64, g: impl Fn(f64) -> f64, points: &[f64]) -> f64 {
    points.iter().map(|&x| ulps(f(x), g(x))).fold(0.0, f64::max)
}

#[test]
fn ln_and_exp_are_within_a_few_ulp_and_pinned() {
    let mut xs: Vec<f64> = (0..100_000).map(|n| (-700.0 + 1400.0 * n as f64 / 99_999.0).exp()).collect();
    for e in -1074..1024 {
        xs.push(2.0_f64.powi(e));
        xs.push(1.0 + 2.0_f64.powi(-52));
    }
    xs.extend([1.0 - 2.0_f64.powi(-53), 0.5, 2.0, 10.0, 1e-300, 5e-324]);
    // ln near 1 is exact in relative terms only to the platform's own ulp; measure it in absolute
    // terms there instead.
    let near_one = |x: f64| (x - 1.0).abs() < 1e-3;
    let far: Vec<f64> = xs.iter().copied().filter(|&x| !near_one(x) && x > 0.0).collect();
    let w = worst(ln, f64::ln, &far);
    println!("portable ln: worst {w:.2} ulp over {} points", far.len());
    assert!(w <= 4.0, "ln is {w} ulp from the platform's");
    for &x in xs.iter().filter(|&&x| near_one(x)) {
        assert!((ln(x) - x.ln()).abs() <= 4.0 * f64::EPSILON * (x - 1.0).abs().max(f64::EPSILON), "{x}");
    }
    let es: Vec<f64> = (0..100_000).map(|n| -700.0 + 1400.0 * n as f64 / 99_999.0).collect();
    let w = worst(exp, f64::exp, &es);
    println!("portable exp: worst {w:.2} ulp over {} points", es.len());
    assert!(w <= 4.0, "exp is {w} ulp from the platform's");
    // The edges.
    assert!(ln(0.0) == f64::NEG_INFINITY && ln(-1.0).is_nan() && ln(f64::INFINITY) == f64::INFINITY);
    assert!(exp(710.0) == f64::INFINITY && exp(-746.0) == 0.0 && exp(0.0) == 1.0);
    // Control: the checker sees a result wrong by 1e-12 relative.
    assert!(worst(|x| ln(x) * (1.0 + 1e-12), f64::ln, &far) > 4.0);
    assert!(worst(|x| exp(x) * (1.0 + 1e-12), f64::exp, &es) > 4.0);
}

/// The bits these functions give for fixed inputs, taken from the first run (they depend on no maths
/// library, so every platform must give them).
#[test]
fn the_bits_are_the_same_everywhere() {
    let got: Vec<u64> = [
        ln(10.0),
        ln(0.3),
        ln(1.0e-5),
        ln(12345.678),
        exp(1.0),
        exp(-3.7),
        exp(0.001),
        exp(40.0),
        exp(-500.0),
        exp(2.5),
    ]
    .iter()
    .map(|x| x.to_bits())
    .collect();
    let pinned: [u64; 10] = PINNED;
    assert_eq!(got, pinned);
}

const PINNED: [u64; 10] = [
    4612367379483415830,
    13831473067500349217,
    13846042855763782235,
    4621493204086758961,
    4613303445314885482,
    4582783292742766660,
    4607186924652195380,
    4866739787521422059,
    1358158949824873357,
    4623047752462491835,
];
