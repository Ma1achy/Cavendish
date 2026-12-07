//! D4: the laws draw the distributions they say (TASK-S11-13, `docs/slices/S11.md` §3 row D4).
//!
//! **Criterion, written before measuring.** 10⁵ keyed draws of each law (scene seeds 0..10⁵, one
//! path): a one-sample Kolmogorov–Smirnov test against the law's own distribution function gives
//! p > 1e-3 for `Uniform`, `LogUniform` and the truncated `Normal` (its CDF is the normal's
//! restricted to `[low, high]`); `Choice` frequencies are within 3 σ of the weights; `IntUniform`
//! reaches both ends, and every value in between, and no other. Draws stay inside their bounds.
//!
//! **Control.** A uniform with its upper bound off by one bin (a draw of `u · (high − low) · 0.99`)
//! fails the integer case's "both ends are reached" and the KS test of the same data, so the
//! detectors do detect.

use cav_data::law::{Law, Literal};
use serde_json::Value;

const N: u64 = 100_000;

fn draws(law: &Law) -> Vec<f64> {
    (0..N).map(|k| law.draw(cav_data::scene_seed(7, k), 3).unwrap().as_f64().unwrap()).collect()
}

/// The Kolmogorov distribution's tail: P(D_n √n > x), with the usual small-sample correction.
fn ks_p(sorted: &[f64], cdf: impl Fn(f64) -> f64) -> f64 {
    let n = sorted.len() as f64;
    let d = sorted
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            let f = cdf(x);
            ((i as f64 + 1.0) / n - f).abs().max((f - i as f64 / n).abs())
        })
        .fold(0.0_f64, f64::max);
    let lambda = (n.sqrt() + 0.12 + 0.11 / n.sqrt()) * d;
    (1..100)
        .map(|j| 2.0 * (-1.0_f64).powi(j - 1) * (-2.0 * f64::from(j * j) * lambda * lambda).exp())
        .sum::<f64>()
        .clamp(0.0, 1.0)
}

fn sorted(mut v: Vec<f64>) -> Vec<f64> {
    v.sort_by(f64::total_cmp);
    v
}

/// The normal distribution function, from the error function by the series and the continued
/// fraction (Numerical Recipes' `erfc` Chebyshev fit is not needed at the 1e-3 level).
fn phi(x: f64) -> f64 {
    // Abramowitz and Stegun 26.2.17's error is 7.5e-8: far below the KS resolution at N = 1e5.
    let t = 1.0 / (1.0 + 0.231_641_9 * x.abs());
    let poly = t
        * (0.319_381_530
            + t * (-0.356_563_782 + t * (1.781_477_937 + t * (-1.821_255_978 + t * 1.330_274_429))));
    let tail = (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt() * poly;
    if x >= 0.0 { 1.0 - tail } else { tail }
}

#[test]
fn laws_draw_their_distributions() {
    // Uniform [2, 5).
    let uniform = Law::Uniform { low: 2.0, high: 5.0 };
    let u = sorted(draws(&uniform));
    assert!(u.iter().all(|x| (2.0..5.0).contains(x)));
    let p = ks_p(&u, |x| (x - 2.0) / 3.0);
    assert!(p > 1e-3, "uniform: KS p = {p}");

    // Log-uniform [1e-3, 1e3].
    let log = Law::LogUniform { low: 1e-3, high: 1e3 };
    let l = sorted(draws(&log));
    assert!(l.iter().all(|x| (1e-3..=1e3).contains(x)));
    let p = ks_p(&l, |x| (x / 1e-3).ln() / (1e6_f64).ln());
    assert!(p > 1e-3, "log-uniform: KS p = {p}");

    // Normal(10, 2) truncated to [9, 15]: the bell restricted, not piled up at the ends.
    let normal = Law::Normal { mean: 10.0, sd: 2.0, low: 9.0, high: 15.0 };
    let v = draws(&normal);
    assert!(v.iter().all(|x| (9.0..=15.0).contains(x)));
    let (a, b) = (phi((9.0 - 10.0) / 2.0), phi((15.0 - 10.0) / 2.0));
    let p = ks_p(&sorted(v.clone()), |x| (phi((x - 10.0) / 2.0) - a) / (b - a));
    assert!(p > 1e-3, "truncated normal: KS p = {p}");
    let at_the_edge = v.iter().filter(|x| **x == 9.0 || **x == 15.0).count();
    assert_eq!(at_the_edge, 0, "a truncated normal has no atom at its bounds (a clipped one would)");

    // Choice, with weights 1:2:7.
    let choice = Law::Choice {
        values: vec![Literal::Text("a".into()), Literal::Int(2), Literal::Number(0.5)],
        weights: Some(vec![1.0, 2.0, 7.0]),
    };
    let mut count = [0.0_f64; 3];
    for k in 0..N {
        match choice.draw(cav_data::scene_seed(7, k), 3).unwrap() {
            Value::String(_) => count[0] += 1.0,
            Value::Number(n) if n.is_i64() => count[1] += 1.0,
            _ => count[2] += 1.0,
        }
    }
    for (c, w) in count.iter().zip([0.1, 0.2, 0.7]) {
        let sigma = (N as f64 * w * (1.0 - w)).sqrt();
        assert!((c - N as f64 * w).abs() < 3.0 * sigma, "choice: {c} of {N} for weight {w}");
    }

    // IntUniform 3..=9: every value, both ends, nothing else, and written as an integer.
    let ints = Law::IntUniform { low: 3, high: 9 };
    let mut seen = [0_u64; 7];
    for k in 0..N {
        let v = ints.draw(cav_data::scene_seed(7, k), 3).unwrap();
        let n = v.as_i64().expect("an integer law writes a JSON integer");
        assert!((3..=9).contains(&n));
        seen[(n - 3) as usize] += 1;
    }
    assert!(seen.iter().all(|c| *c > 0), "every integer is reached: {seen:?}");
    let chi: f64 = seen.iter().map(|c| (*c as f64 - N as f64 / 7.0).powi(2) / (N as f64 / 7.0)).sum();
    assert!(chi < 22.46, "χ² of 6 degrees of freedom at p = 1e-3 is 22.46; got {chi}");
}

/// Control: the detectors fire on a law that is wrong by one bin (its top 1 % never drawn).
#[test]
fn the_detectors_fire_on_a_uniform_missing_its_top_bin() {
    let short: Vec<f64> = sorted(
        (0..N)
            .map(|k| 2.0 + 3.0 * 0.99 * cav_core::cadence::unit(cav_data::scene_seed(7, k), 0x11_0002, 3, 0))
            .collect(),
    );
    let p = ks_p(&short, |x| (x - 2.0) / 3.0);
    assert!(p < 1e-3, "KS must reject a uniform that stops 1 % short: p = {p}");
    // The integer case: draws of `floor(u · 6)` never reach the top value 9.
    let reached: std::collections::BTreeSet<i64> = (0..N)
        .map(|k| 3 + (cav_core::cadence::unit(cav_data::scene_seed(7, k), 0x11_0002, 3, 0) * 6.0) as i64)
        .collect();
    assert!(!reached.contains(&9), "the off-by-one integer draw misses its upper end");
}

/// A law whose parameters are not drawable is refused in words, not drawn from.
#[test]
fn a_bad_law_is_refused() {
    assert!(Law::Uniform { low: 5.0, high: 2.0 }.draw(1, 0).is_err());
    assert!(Law::LogUniform { low: 0.0, high: 2.0 }.draw(1, 0).is_err());
    assert!(Law::Normal { mean: 0.0, sd: 0.0, low: -1.0, high: 1.0 }.draw(1, 0).is_err());
    assert!(Law::Choice { values: vec![], weights: None }.draw(1, 0).is_err());
    assert!(Law::Choice { values: vec![Literal::Int(1)], weights: Some(vec![0.0]) }.draw(1, 0).is_err());
    // A bell with its interval 40 σ out never lands: refused, not looped over.
    let far = Law::Normal { mean: 0.0, sd: 1.0, low: 40.0, high: 41.0 };
    assert!(
        matches!(far.check(), Err(cav_data::law::LawError::BadBounds(_))),
        "refused when the spec is checked"
    );
    assert!(far.draw(1, 0).is_err());
    // Control: an interval 7 sd out is within the pre-check (it is drawable, slowly), so the refusal is
    // the 8 sd bound's and not a refusal of every tail. Mutant: drop the pre-check and `far` passes it.
    assert!(Law::Normal { mean: 0.0, sd: 1.0, low: 7.0, high: 9.0 }.check().is_ok());
    // And below the mean too.
    assert!(Law::Normal { mean: 0.0, sd: 1.0, low: -41.0, high: -40.0 }.check().is_err());
}
