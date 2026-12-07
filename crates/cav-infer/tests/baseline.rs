//! Baseline (a) and the CRB table: the matched-filter bank, Gauss–Newton, χ² by tower, the
//! statistics under the coverage, and the study's determinism (quick); B4, B5 and the whitened
//! bound of B6 (slow: they run hundreds of fits, and are part of the oracle tier).
//!
//! Every pass criterion is written in the test's doc comment before the measurement; every test
//! has a control arm that fails when the property it guards is broken.

use cav_infer::baseline::{Axis, Bank, BankSpec, Options, Prior, WhitenedBank, fit, refine};
use cav_infer::likelihood::{Family, Height, Model};
use cav_infer::linalg::Matrix;
use cav_infer::normal;
use cav_infer::report::{Preset, Study, Towers, gated, markdown, walker_scene};
use cav_infer::sigma::Sigma;
use cav_infer::stats::{ONE_SIGMA, chi2_cdf, chi2_quantile};

const THETA: [f64; 5] = [75.0, 0.0, 8.0, 1.0, 0.0];

fn model(preset: Preset) -> Model {
    Model::new(
        &walker_scene(preset, Towers::Five, 60.0),
        Family::StraightTrack { z: Height::Fixed(1.0) },
        30.0,
    )
    .unwrap()
}

/// A bank of 3 points on each non-mass axis about `centre`, spaced `step`: 81 templates.
fn small_bank(model: &Model, centre: &[f64], step: [f64; 4]) -> (Bank, BankSpec) {
    let spec = BankSpec {
        axes: (0..4).map(|i| Axis::linear(centre[i + 1] - step[i], centre[i + 1] + step[i], 3)).collect(),
    };
    (Bank::build(model, &spec, 2).unwrap(), spec)
}

fn prior() -> Prior {
    Prior { low: vec![0.0, -150.0, -150.0, -5.0, -5.0], high: vec![5000.0, 150.0, 150.0, 5.0, 5.0] }
}

/// The χ² law under the coverage.
///
/// **Criterion:** `P(χ²₁ ≤ 1) = 0.6826894921` within 1e-12; `P(χ²₂ ≤ x) = 1 − e^{−x/2}` within
/// 1e-12; the 68.27 % quantile of χ²₅ is 5.887595445915 and of χ²₄ 4.71947446 (SciPy's `chi2.ppf`,
/// within 1e-9; the first draft of this criterion said 5.8864 from `gradar-inference.md` §8's 5.886,
/// which that note's toy computed at 0.68 rather than 0.6827); `P(χ²₅ ≤ 1)` is 0.037434 ± 1e-6: the literal 1σ ellipsoid holds 3.7 % for five parameters.
/// The quantile inverts the cdf to 1e-10. **Control:** with the wrong degrees of freedom (4) the
/// 68.27 % quantile is 4.72, not 5.888.
#[test]
fn the_chi_squared_law_is_right() {
    assert!((chi2_cdf(1.0, 1) - 0.682_689_492_137_085_9).abs() < 1e-12);
    for x in [0.1, 1.0, 3.0, 10.0, 30.0] {
        assert!((chi2_cdf(x, 2) - (1.0 - (-x / 2.0_f64).exp())).abs() < 1e-12, "x = {x}");
    }
    let q5 = chi2_quantile(ONE_SIGMA, 5);
    assert!((q5 - 5.887_595_445_915).abs() < 1e-9, "{q5}");
    assert!((chi2_cdf(1.0, 5) - 0.037_434).abs() < 1e-6);
    assert!((chi2_cdf(q5, 5) - ONE_SIGMA).abs() < 1e-10);
    let q4 = chi2_quantile(ONE_SIGMA, 4);
    assert!((q4 - 4.719_474_46).abs() < 1e-7 && (q4 - q5).abs() > 1.0);
}

/// The matched filter profiles the mass out.
///
/// **Criterion:** noiseless data from a template point of the bank at 123 kg: the best template
/// is that point; its profiled mass is 123 within 1e-9 relative; its score `⟨u,d⟩²/⟨u,u⟩` is the
/// data's `‖d‖²_Σ` within 1e-9; doubling the data doubles the mass and moves neither the index nor
/// the ranking. With a correlated Σ the same holds. **Control:** the negated data (a negative
/// mass) do not pick that template (a bank only returns positive masses), and the template's own
/// profiled mass for them is negative.
#[test]
fn the_bank_profiles_the_mass() {
    let m = model(Preset::Aion10);
    let (bank, _) = small_bank(&m, &THETA, [4.0, 2.0, 0.5, 0.5]);
    assert_eq!(bank.len(), 81);
    let sigma = Sigma::white(m.len(), 7e-5);
    let wb = WhitenedBank::new(&bank, &sigma).unwrap();
    let centre = 40; // the middle of a 3×3×3×3 grid in row-major order
    let mut theta = vec![123.0];
    theta.extend_from_slice(&bank.points[centre]);
    assert_eq!(&bank.points[centre][..], &THETA[1..]);
    let d = m.phase(&theta).unwrap();
    let best = wb.best(&sigma.whiten(&d));
    assert_eq!(best.index, centre);
    assert!(((best.mass - 123.0) / 123.0).abs() < 1e-9);
    assert!(((best.score - sigma.norm_sq(&d)) / sigma.norm_sq(&d)).abs() < 1e-9);
    let twice: Vec<f64> = d.iter().map(|x| 2.0 * x).collect();
    let b2 = wb.best(&sigma.whiten(&twice));
    assert_eq!(b2.index, centre);
    assert!(((b2.mass - 246.0) / 246.0).abs() < 1e-9);
    // Correlated Σ: the same template is found and the profiled mass is still the truth.
    let n = m.len();
    let mut cov = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            cov.set(
                i,
                j,
                1e-9 * (-((i as f64) - (j as f64)).abs() / 5.0).exp() + if i == j { 4e-9 } else { 0.0 },
            );
        }
    }
    let dense = Sigma::dense(&cov).unwrap();
    let wd = WhitenedBank::new(&bank, &dense).unwrap();
    let bd = wd.best(&dense.whiten(&d));
    assert_eq!(bd.index, centre);
    assert!(((bd.mass - 123.0) / 123.0).abs() < 1e-9);
    // Control: negated data.
    let negated: Vec<f64> = d.iter().map(|x| -x).collect();
    let bn = wb.best(&sigma.whiten(&negated));
    assert_ne!(bn.index, centre);
    assert!(bn.mass > 0.0, "the bank returned a negative mass");
    let own = bank.templates[centre].iter().zip(&negated).map(|(u, d)| u * d).sum::<f64>();
    assert!(own < 0.0, "the true template's overlap with negated data is {own}");
}

/// Gauss–Newton refines a bad start to the truth, inside its box.
///
/// **Criterion:** noiseless data from a track 0.4 m, 0.3 m, 0.02 m/s and 0.03 m/s off a grid
/// point, at 80 kg, fitted from that point at 60 kg: the fit converges within 100 iterations to the
/// truth within 1e-3 of the CRB in every parameter, with χ² below 1e-9; with the prior's x0 edge
/// at 0.2 m (truth 0.4 m) the fit ends with x0 on that edge, `at_bound` set for x0 alone among the
/// positions, and χ² clearly above 0. **Control:** one iteration only does not converge and is
/// more than 0.1 CRB from the truth, so the criterion is not met by the start alone.
#[test]
fn gauss_newton_reaches_the_truth_inside_its_box() {
    let m = model(Preset::Aion10);
    let sigma = Sigma::white(m.len(), 7e-5);
    let truth = [80.0, 0.4, 8.3, 1.02, 0.03];
    let d = m.phase(&truth).unwrap();
    let crb = m.fisher(&truth, &sigma).unwrap().crb;
    let start = [60.0, 0.0, 8.0, 1.0, 0.0];
    let f = refine(&m, &d, &sigma, &start, &prior(), Options::default()).unwrap();
    assert!(f.converged && f.iterations <= 100, "{} iterations", f.iterations);
    for i in 0..5 {
        assert!(
            (f.theta[i] - truth[i]).abs() < 1e-3 * crb[i],
            "parameter {i}: {} against {}",
            f.theta[i],
            truth[i]
        );
    }
    assert!(f.chi2 < 1e-9, "χ² = {:e}", f.chi2);
    assert!(f.at_bound.iter().all(|b| !b));
    // Bounded.
    let mut boxed = prior();
    boxed.high[1] = 0.2;
    let b = refine(&m, &d, &sigma, &start, &boxed, Options::default()).unwrap();
    assert!((b.theta[1] - 0.2).abs() < 1e-12 && b.at_bound[1] && !b.at_bound[2]);
    assert!(b.chi2 > 1.0, "a box that excludes the truth must leave a residual ({})", b.chi2);
    // Control: one iteration.
    let one = refine(&m, &d, &sigma, &start, &prior(), Options { max_iterations: 1, ..Options::default() })
        .unwrap();
    assert!(!one.converged);
    assert!((0..5).any(|i| (one.theta[i] - truth[i]).abs() > 0.1 * crb[i]));
}

/// χ² by tower finds the tower a transient is on.
///
/// **Criterion:** noise at the baseline σ plus a spike of 20σ on one datum of tower 3, fitted from
/// the truth: tower 3's χ² exceeds its count of data by at least 300 (a spike adds 400), while
/// every other tower's χ² is within 3.5 √(2n) of its n data. **Control:** the same data without
/// the spike has every tower, tower 3 included, within that band.
#[test]
fn chi_squared_by_tower_localises_a_transient() {
    let m = model(Preset::Aion10);
    let n = m.len();
    let sigma = Sigma::white(n, 7e-5);
    let phi = m.phase(&THETA).unwrap();
    let noise: Vec<f64> = (0..n as u64).map(|i| 7e-5 * normal(11, 5, i)).collect();
    let clean: Vec<f64> = phi.iter().zip(&noise).map(|(a, b)| a + b).collect();
    let mut spiked = clean.clone();
    spiked[2 * 30 + 7] += 20.0 * 7e-5; // tower 3's eighth shot
    let within = |chi2: f64, count: usize| (chi2 - count as f64).abs() < 3.5 * (2.0 * count as f64).sqrt();
    let f = refine(&m, &spiked, &sigma, &THETA, &prior(), Options::default()).unwrap();
    assert!(f.chi2_per_tower[2] - 30.0 > 300.0, "tower 3's χ² is {}", f.chi2_per_tower[2]);
    for (d, c) in f.chi2_per_tower.iter().enumerate() {
        if d != 2 {
            assert!(within(*c, 30), "tower {} χ² = {c}", d + 1);
        }
    }
    let g = refine(&m, &clean, &sigma, &THETA, &prior(), Options::default()).unwrap();
    assert!(g.chi2_per_tower.iter().all(|c| within(*c, 30)), "{:?}", g.chi2_per_tower);
}

/// A study is the same on any number of threads, and its σ/2 control is exactly half the bound.
///
/// **Criterion:** the same study (6 draws, an 81-template bank) on 1 and on 3 threads gives rows
/// that are equal in every number that is not a time; `crb_half_sigma` is half the `crb` to 1e-9;
/// every draw converged; the table renders a line for it. **Control:** another seed gives other
/// errors.
#[test]
fn a_study_is_the_same_on_any_thread_count() {
    let mut s = Study::walker(Preset::Aion10, 8.0);
    s.draws = 6;
    s.bank = Some(BankSpec {
        axes: vec![
            Axis::linear(-4.3, 4.7, 3),
            Axis::linear(6.1, 10.1, 3),
            Axis::linear(0.6, 1.6, 3),
            Axis::linear(-0.5, 0.5, 3),
        ],
    });
    let one = s.run().unwrap();
    s.threads = 3;
    let three = s.run().unwrap();
    assert_eq!(
        (one.rmse.clone(), one.bias.clone(), one.coverage),
        (three.rmse.clone(), three.bias.clone(), three.coverage)
    );
    assert_eq!(one.crb, three.crb);
    assert_eq!(one.converged, 6);
    for (a, b) in one.crb.iter().zip(&one.crb_half_sigma) {
        assert!((b / a - 0.5).abs() < 1e-9);
    }
    assert!(gated(&one));
    let table = markdown(std::slice::from_ref(&one));
    assert!(table.contains("AION-10") && table.contains("gated") && table.contains("| 8 |"), "{table}");
    s.seed += 1;
    let other = s.run().unwrap();
    assert_ne!(other.rmse, one.rmse);
}

/// B5: the bank finds the global optimum.
///
/// **Criterion:** 300 noise draws at SNR 40 (AION-10, B4's walker at `y0 = 8` m, σ set to make
/// the optimal SNR 40), each fitted from the truth-independent bank's best template and again from
/// the truth: the fit from the bank is never worse in χ² than the one from the truth (misses = 0).
/// **Control:** a bank at 4× the spacing (20 m in `x0`, 40 m in `y0`, 4.8 m/s in velocity, wider
/// than the 8 m pass pulse) misses in at least one draw of the same 300.
#[test]
fn slow_the_bank_finds_the_global_optimum() {
    let threads = cav_sim::read::threads();
    let mut s = Study::walker(Preset::Aion10, 8.0);
    assert_eq!(
        s.default_bank(),
        Study::walker(Preset::Aion10, 60.0).default_bank(),
        "the bank must not depend on the truth"
    );
    s.draws = 300;
    s.threads = threads;
    s.compare_truth_start = true;
    let base_snr = s.snr().unwrap();
    // Set σ so that the optimal SNR is 40.
    s.sigma *= base_snr / 40.0;
    let row = s.run().unwrap();
    assert!((row.snr - 40.0).abs() < 1e-6 * 40.0, "SNR {}", row.snr);
    assert_eq!(
        row.bank_misses,
        Some(0),
        "the bank missed the global optimum in {:?} of 300 draws",
        row.bank_misses
    );
    s.bank = Some(s.default_bank().coarser(4));
    let coarse = s.run().unwrap();
    assert!(coarse.templates < row.templates);
    eprintln!(
        "B5: full {} tpl -> {:?}/300 misses; 4x coarse {} tpl -> {:?}/300 misses",
        row.templates, row.bank_misses, coarse.templates, coarse.bank_misses
    );
    assert!(
        coarse.bank_misses.unwrap() >= 1,
        "the 4× coarser bank ({} templates) did not miss",
        coarse.templates
    );
}

/// The largest difference, radians, between the engine's audited read and the first level of its
/// Gauss rule (what the fast study reads) over every datum of the truth's window.
fn fixed_rule_error(preset: Preset, y0: f64) -> f64 {
    let mut s = Study::walker(preset, y0);
    let truth = s.truth();
    s.fast = false;
    let audited = s.model().unwrap().phase(&truth).unwrap();
    s.fast = true;
    let fixed = s.model().unwrap().phase(&truth).unwrap();
    audited.iter().zip(&fixed).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// The largest read error B4 allows its fast rule, radians: `10⁻⁴` of one shot's noise (`σ ≈ 7e-5`
/// rad for `AION-10`), so that data and model share a rule whose difference from the audited read
/// is invisible to the estimator.
const FIXED_RULE_BOUND: f64 = 1e-8;

/// B4's walker study (500 draws at `10⁻⁴ rad/√Hz`, `y₀` metres from the centre tower, on `preset`):
/// asserts every requirement and the σ/2 control, and returns the worst multiplicative excursion
/// `max(r, 1/r) − 1` of `r = RMSE/√[F⁻¹]ᵢᵢ` (which is ≤ 0.25 iff `r ∈ [0.8, 1.25]`).
///
/// Reads use the engine's Gauss rule at its first level and the fit uses forward-difference
/// Jacobians ([`Study::fast`]); the rule's difference from the audited read at the truth is
/// asserted below [`FIXED_RULE_BOUND`] first.
fn baseline_attains_crb_excursion(preset: Preset, y0: f64) -> f64 {
    let threads = cav_sim::read::threads();
    let tag = format!("{} y0 = {y0}", preset.name());
    let rule = fixed_rule_error(preset, y0);
    assert!(
        rule <= FIXED_RULE_BOUND,
        "{tag}: the first-level read differs from the audited one by {rule:e} rad"
    );
    let mut worst = 0.0_f64;
    let mut s = Study::walker(preset, y0);
    s.threads = threads;
    s.fast = true;
    let row = s.run().unwrap();
    assert!(gated(&row), "{tag}: |log r| = {} is above the gate", row.log_r);
    assert_eq!(row.draws, 500);
    let ratio = row.ratio();
    let bias = row.bias_ratio();
    eprintln!(
        "{tag}: SNR {:.0} |log r| {:.2e} ratio {ratio:.3?} bias/CRB {bias:.3?} coverage {:.3} \
         rule error {rule:.1e} rad, reads/draw {:.1}",
        row.snr, row.log_r, row.coverage, row.reads_per_draw
    );
    for (i, (name, _)) in row.parameters.iter().enumerate() {
        let r = ratio[i];
        assert!((0.8..=1.25).contains(&r), "{tag}: RMSE/CRB of {name} is {r}");
        assert!(bias[i] <= 0.1, "{tag}: |bias|/CRB of {name} is {}", bias[i]);
        worst = worst.max(r.max(1.0 / r) - 1.0);
    }
    assert!((0.63..=0.73).contains(&row.coverage), "{tag}: coverage {}", row.coverage);
    assert_eq!(row.converged, 500, "{tag}: not every fit converged");
    assert_eq!(row.on_the_box, 0, "{tag}: a fit ended on the prior box");
    // Control: the wrong Fisher matrix (σ/2) puts every parameter outside [0.8, 1.25].
    for (i, &r) in row.ratio_half_sigma().iter().enumerate() {
        assert!(
            !(0.8..=1.25).contains(&r),
            "{tag}: the σ/2 control passed for {} ({r})",
            row.parameters[i].0
        );
        assert!(r.max(1.0 / r) - 1.0 > 0.25, "{tag}: control excursion <= 0.25 for {}", row.parameters[i].0);
    }
    worst
}

/// The fast rule's bound has teeth: a window whose body passes closer to the array (`y₀ = 6` m on
/// `AICE`) reads 4e-8 rad away from the audited read, above [`FIXED_RULE_BOUND`], while B4's own
/// four scenes are all below it (by orders of magnitude).
#[test]
fn the_fixed_rule_bound_can_fail() {
    for (preset, y0) in
        [(Preset::Aion10, 8.0), (Preset::Aion10, 15.0), (Preset::Aice, 8.0), (Preset::Aice, 15.0)]
    {
        let e = fixed_rule_error(preset, y0);
        assert!(e <= FIXED_RULE_BOUND, "{} y0 = {y0}: {e:e}", preset.name());
    }
    let near = fixed_rule_error(Preset::Aice, 6.0);
    assert!(near > FIXED_RULE_BOUND, "control: {near:e}");
}

// B4 split into its four scenes, each a case of its own (500 draws each, as before: 2,000 in all,
// every requirement and tolerance as before), so that each stays well under the 300 s watchdog.
// Each is declared in full, not by a macro: the validation scan reads declarations from source.
cav_validate::case! {
    test: validation_slow_the_baseline_attains_the_crb_aion10_8,
    name: "infer.baseline_attains_crb.aion10_y8",
    subsystem: "infer",
    slice: "S11",
    reference: ClosedForm,
    against: "Kay 1993 Theorem 7.3 (asymptotic covariance F^-1 of the MLE): 75 kg walker at 1 m/s, AION-10 at y0 = 8 m (|log r| <= 0.1 checked first), 500 keyed noise draws at 1e-4 rad/sqrt(Hz), truth-independent bank + damped Gauss-Newton: max(r, 1/r) - 1 for r = RMSE/sqrt([F^-1]_ii) over the 5 parameters (<= 0.25 iff r in [0.8, 1.25]; |bias| <= 0.1 CRB, 68% chi^2_5 ellipsoid coverage in [0.63, 0.73], sigma/2 control outside the band; reads at the Gauss rule's first level, within 1e-8 rad of the audited read at the truth)",
    unit: Relative,
    tolerance: 0.25,
    measure: cav_validate::Measured::Error(baseline_attains_crb_excursion(Preset::Aion10, 8.0)),
}

cav_validate::case! {
    test: validation_slow_the_baseline_attains_the_crb_aion10_15,
    name: "infer.baseline_attains_crb.aion10_y15",
    subsystem: "infer",
    slice: "S11",
    reference: ClosedForm,
    against: "Kay 1993 Theorem 7.3 (asymptotic covariance F^-1 of the MLE): 75 kg walker at 1 m/s, AION-10 at y0 = 15 m (|log r| <= 0.1 checked first), 500 keyed noise draws at 1e-4 rad/sqrt(Hz), truth-independent bank + damped Gauss-Newton: max(r, 1/r) - 1 for r = RMSE/sqrt([F^-1]_ii) over the 5 parameters (<= 0.25 iff r in [0.8, 1.25]; |bias| <= 0.1 CRB, 68% chi^2_5 ellipsoid coverage in [0.63, 0.73], sigma/2 control outside the band; reads at the Gauss rule's first level, within 1e-8 rad of the audited read at the truth)",
    unit: Relative,
    tolerance: 0.25,
    measure: cav_validate::Measured::Error(baseline_attains_crb_excursion(Preset::Aion10, 15.0)),
}

cav_validate::case! {
    test: validation_slow_the_baseline_attains_the_crb_aice_8,
    name: "infer.baseline_attains_crb.aice_y8",
    subsystem: "infer",
    slice: "S11",
    reference: ClosedForm,
    against: "Kay 1993 Theorem 7.3 (asymptotic covariance F^-1 of the MLE): 75 kg walker at 1 m/s, AICE at y0 = 8 m (|log r| <= 0.1 checked first), 500 keyed noise draws at 1e-4 rad/sqrt(Hz), truth-independent bank + damped Gauss-Newton: max(r, 1/r) - 1 for r = RMSE/sqrt([F^-1]_ii) over the 5 parameters (<= 0.25 iff r in [0.8, 1.25]; |bias| <= 0.1 CRB, 68% chi^2_5 ellipsoid coverage in [0.63, 0.73], sigma/2 control outside the band; reads at the Gauss rule's first level, within 1e-8 rad of the audited read at the truth)",
    unit: Relative,
    tolerance: 0.25,
    measure: cav_validate::Measured::Error(baseline_attains_crb_excursion(Preset::Aice, 8.0)),
}

cav_validate::case! {
    test: validation_slow_the_baseline_attains_the_crb_aice_15,
    name: "infer.baseline_attains_crb.aice_y15",
    subsystem: "infer",
    slice: "S11",
    reference: ClosedForm,
    against: "Kay 1993 Theorem 7.3 (asymptotic covariance F^-1 of the MLE): 75 kg walker at 1 m/s, AICE at y0 = 15 m (|log r| <= 0.1 checked first), 500 keyed noise draws at 1e-4 rad/sqrt(Hz), truth-independent bank + damped Gauss-Newton: max(r, 1/r) - 1 for r = RMSE/sqrt([F^-1]_ii) over the 5 parameters (<= 0.25 iff r in [0.8, 1.25]; |bias| <= 0.1 CRB, 68% chi^2_5 ellipsoid coverage in [0.63, 0.73], sigma/2 control outside the band; reads at the Gauss rule's first level, within 1e-8 rad of the audited read at the truth)",
    unit: Relative,
    tolerance: 0.25,
    measure: cav_validate::Measured::Error(baseline_attains_crb_excursion(Preset::Aice, 15.0)),
}

/// B6's algebra: the bound with correlated noise, and a baseline that whitens by the same Σ.
///
/// The `NoiseSpec` is TASK-S11-08's; this test builds an explicit Σ and proves the path it will
/// plug into. Σ = σ² I + a² (ρ + (1 − ρ) δ_tower) e^{−|Δt|/τ}: a slow term (τ = 30 s, a = 5σ) common
/// to the towers in the fraction ρ = 0.5, standing in for N3's 1/f and N4's shared noise.
///
/// **Criterion:** on B4's 8 m walker (AION-10), 500 draws of `Σ^½ z`: the Fisher matrix and bound
/// from the full Σ; the baseline whitening by the same Σ meets B4's band (RMSE/CRB in [0.8, 1.25],
/// \|bias\| ≤ 0.1 CRB, coverage in [0.63, 0.73]). **Control:** the CRB from the *diagonal* of that Σ
/// (the same marginal variances, correlations dropped) misses the band for some parameter.
#[test]
fn slow_the_bound_with_correlated_noise() {
    let threads = cav_sim::read::threads();
    let mut s = Study::walker(Preset::Aion10, 8.0);
    s.threads = threads;
    let m = s.model().unwrap();
    let n = m.len();
    let times = m.readout_times();
    let towers: Vec<usize> =
        m.counts().iter().enumerate().flat_map(|(d, c)| std::iter::repeat_n(d, *c)).collect();
    let (w, a, rho, tau) = (s.sigma, 5.0 * s.sigma, 0.5, 30.0);
    let mut cov = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            let share = if towers[i] == towers[j] { 1.0 } else { rho };
            cov.set(
                i,
                j,
                a * a * share * (-times[i].since(times[j]).abs() / tau).exp()
                    + if i == j { w * w } else { 0.0 },
            );
        }
    }
    s.noise = Some(Sigma::dense(&cov).unwrap());
    let row = s.run().unwrap();
    let ratio = row.ratio();
    let bias = row.bias_ratio();
    eprintln!(
        "coloured: SNR {:.0} |log r| {:.2e} ratio {ratio:.3?} bias {bias:.3?} coverage {:.3}",
        row.snr, row.log_r, row.coverage
    );
    for i in 0..5 {
        assert!((0.8..=1.25).contains(&ratio[i]), "RMSE/CRB of {} is {}", row.parameters[i].0, ratio[i]);
        assert!(bias[i] <= 0.1, "|bias|/CRB of {} is {}", row.parameters[i].0, bias[i]);
    }
    assert!((0.63..=0.73).contains(&row.coverage), "coverage {}", row.coverage);
    // Control: the bound from the diagonal of Σ.
    let diagonal = Sigma::diagonal((0..n).map(|i| cov.get(i, i).sqrt()).collect());
    let wrong = m.fisher(&s.truth(), &diagonal).unwrap().crb;
    let off: Vec<f64> = row.rmse.iter().zip(&wrong).map(|(r, c)| r / c).collect();
    assert!(off.iter().any(|r| !(0.8..=1.25).contains(r)), "the diagonal Σ's bound passed too: {off:?}");
}

/// The fit goes through [`fit`], the one call of baseline (a), and a bank is the same on any
/// thread count.
///
/// **Criterion:** `Bank::build` on 1 and on 4 threads gives equal templates; `fit` on noiseless
/// data returns the truth to 1e-3 CRB. **Control:** a bank over the wrong region of the prior (no
/// template near the track) still gives a fit that is worse from its best than the right bank's.
#[test]
fn the_bank_is_the_same_on_any_thread_count() {
    let m = model(Preset::Aion10);
    let sigma = Sigma::white(m.len(), 7e-5);
    let (b1, spec) = small_bank(&m, &THETA, [2.0, 1.0, 0.25, 0.25]);
    let b4 = Bank::build(&m, &spec, 4).unwrap();
    assert_eq!(b1.templates, b4.templates);
    let d = m.phase(&THETA).unwrap();
    let crb = m.fisher(&THETA, &sigma).unwrap().crb;
    let wb = WhitenedBank::new(&b1, &sigma).unwrap();
    let (f, _) = fit(&m, &b1, &wb, &d, &sigma, &prior(), Options::default()).unwrap();
    assert!((0..5).all(|i| (f.theta[i] - THETA[i]).abs() < 1e-3 * crb[i]));
    // Control: a bank on the far side of the array.
    let far = [75.0, 40.0, -30.0, -1.0, 0.0];
    let (bad, _) = small_bank(&m, &far, [2.0, 1.0, 0.25, 0.25]);
    let wbad = WhitenedBank::new(&bad, &sigma).unwrap();
    let good_score = wb.best(&sigma.whiten(&d)).score;
    let bad_score = wbad.best(&sigma.whiten(&d)).score;
    assert!(bad_score < 0.5 * good_score, "{bad_score} against {good_score}");
}
