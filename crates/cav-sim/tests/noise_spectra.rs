//! TASK-S11-08: the spectral oracles of per-tower noise, N3 (the measured PSD is the model) and N4
//! (shared noise has its coherence); `docs/slices/S11.md` §3, the method `docs/research/s11-keyed-noise.md` §6.
//!
//! The criteria were written before the first measurement and are in each test's doc comment.
//! The model of a coloured kind is the **sampled closed form of the term list** (what a sampled
//! OU term is: `2Tσ²(1−ρ²)/(1−2ρ cos 2πfT+ρ²)` one-sided, `ρ = e^(−T/τ)`), because a spectrum
//! sampled every `T` seconds is the aliased one; that the term list is the power law asked for is
//! the ripple test in `cav_sim::noise`'s own tests.

use cav_core::spectrum::{Complex, fft};
use cav_core::time::Time;
use cav_sim::noise::{NoiseSpec, Psd, Shared, TowerNoise};

const T: f64 = 2.0;

/// A Hann-windowed Welch analysis of one series: the half-spectra of its segments, one-sided
/// power (rad²/Hz) per segment and frequency bin `j = 0 … L/2`, and the cross form for two series.
struct Segments {
    spectra: Vec<Vec<Complex>>,
    /// `Σ w²`, for the normalisation `2T/Σw²`.
    power: f64,
}

fn welch(x: &[f64], length: usize) -> Segments {
    let window: Vec<f64> =
        (0..length).map(|n| 0.5 - 0.5 * (std::f64::consts::TAU * n as f64 / length as f64).cos()).collect();
    let power = window.iter().map(|w| w * w).sum();
    let hop = length / 2;
    let spectra = (0..=(x.len() - length) / hop)
        .map(|s| {
            let segment = &x[s * hop..s * hop + length];
            let mean = segment.iter().sum::<f64>() / length as f64;
            let input: Vec<Complex> =
                segment.iter().zip(&window).map(|(v, w)| Complex { re: (v - mean) * w, im: 0.0 }).collect();
            fft(&input)[..=length / 2].to_vec()
        })
        .collect();
    Segments { spectra, power }
}

/// The log-spaced bins of frequency indices: `count` bins from index `from` to `to` inclusive,
/// each a run of at least one index, in increasing order and not overlapping.
fn log_bins(from: usize, to: usize, count: usize) -> Vec<std::ops::Range<usize>> {
    let ratio = ((to + 1) as f64 / from as f64).powf(1.0 / count as f64);
    let mut edges: Vec<usize> =
        (0..=count).map(|b| (from as f64 * ratio.powi(b as i32)).round() as usize).collect();
    edges.dedup();
    edges.windows(2).map(|w| w[0]..w[1].max(w[0] + 1)).collect()
}

/// One bin's result: the mean power, its standard error from the segments, and the model's mean.
struct Cell {
    f: f64,
    measured: f64,
    error: f64,
    model: f64,
}

fn compare(
    segments: &Segments,
    length: usize,
    bins: &[std::ops::Range<usize>],
    model: &dyn Fn(f64) -> f64,
) -> Vec<Cell> {
    let norm = 2.0 * T / segments.power;
    let count = segments.spectra.len() as f64;
    bins.iter()
        .map(|bin| {
            let per_segment: Vec<f64> = segments
                .spectra
                .iter()
                .map(|s| bin.clone().map(|j| s[j].norm_squared() * norm).sum::<f64>() / bin.len() as f64)
                .collect();
            let mean = per_segment.iter().sum::<f64>() / count;
            let sd =
                (per_segment.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (count - 1.0)).sqrt();
            let f_of = |j: usize| j as f64 / (length as f64 * T);
            Cell {
                f: f_of(bin.start + bin.len() / 2),
                measured: mean,
                // 50 % overlapped Hann segments: the mean's variance is 1 + 2·(1/6)² times independent ones'.
                error: sd / count.sqrt() * (1.0 + 2.0 / 36.0f64).sqrt(),
                model: bin.clone().map(|j| model(f_of(j))).sum::<f64>() / bin.len() as f64,
            }
        })
        .collect()
}

/// A sampled OU term's one-sided PSD, rad²/Hz.
fn ou_sampled(f: f64, tau: f64, variance: f64) -> f64 {
    let rho = (-T / tau).exp();
    2.0 * T * variance * (1.0 - rho * rho)
        / (1.0 - 2.0 * rho * (std::f64::consts::TAU * f * T).cos() + rho * rho)
}

/// The sampled one-sided PSD of a tower's spec: white `white²`, OU terms, and a random walk.
fn model_of(spec: &NoiseSpec) -> impl Fn(f64) -> f64 + '_ {
    move |f| {
        let white = spec.white.map_or(0.0, |w| w * w);
        let ou: f64 =
            spec.colour.iter().flat_map(Psd::ou_terms).map(|(tau, var)| ou_sampled(f, tau, var)).sum();
        let walk: f64 = spec
            .colour
            .iter()
            .map(|part| match part {
                Psd::Power { amplitude, exponent, .. } if *exponent == 2.0 => {
                    let q = 2.0 * std::f64::consts::PI.powi(2) * amplitude * amplitude;
                    q * T * T / (2.0 * (std::f64::consts::PI * f * T).sin().powi(2))
                }
                _ => 0.0,
            })
            .sum();
        white + ou + walk
    }
}

/// `n` shots of tower `tower` of a spec at a regular cycle, by blocks on the pool.
fn series(spec: &NoiseSpec, tower: usize, n: usize) -> Vec<f64> {
    series_at(spec, tower, n, 0.0)
}

/// [`series`] with every readout `offset` seconds off the grid of the cycle (a tower's timing
/// offset): the shots fall inside the tree's leaves, where a coarse leaf shows.
fn series_at(spec: &NoiseSpec, tower: usize, n: usize, offset: f64) -> Vec<f64> {
    let noise = TowerNoise::compile(tower, spec, T, T).unwrap();
    const BLOCK: usize = 1 << 14;
    cav_sim::pool::map(8, n.div_ceil(BLOCK), &|b| {
        let mut sweep = noise.sweep();
        (b * BLOCK..n.min((b + 1) * BLOCK))
            .map(|k| noise.phase_with(&mut sweep, k as u64, Time::from_periods(k as i64, T) + offset))
            .collect::<Vec<f64>>()
    })
    .concat()
}

/// The worst |z| over the bins, and the first bin's description if it is over `bar`.
fn worst(cells: &[Cell]) -> (f64, String) {
    cells
        .iter()
        .map(|c| {
            (
                (c.measured - c.model) / c.error,
                format!(
                    "f = {:.3e} Hz: measured {:.4e}, model {:.4e}, SE {:.2}%",
                    c.f,
                    c.measured,
                    c.model,
                    100.0 * c.error / c.model
                ),
            )
        })
        .max_by(|a, b| a.0.abs().total_cmp(&b.0.abs()))
        .map(|(z, text)| (z.abs(), text))
        .unwrap()
}

const SHOTS: usize = 1_000_000;
const LENGTH: usize = 1 << 16;
/// Bins from the finer of 10 / (run length) and 8 resolution elements of one segment, to Nyquist.
fn bins() -> Vec<std::ops::Range<usize>> {
    let from = ((10.0 / (SHOTS as f64 * T)) * LENGTH as f64 * T).ceil().max(8.0) as usize;
    log_bins(from, LENGTH / 2 - 1, 20)
}

/// Criterion N3, written first: for each kind, 10⁶ shots of a 2 s cycle, Welch (Hann, 50 %
/// overlap, segments of 2¹⁶), 20 log bins from the finer of 10/T_run and 8 resolution elements to
/// Nyquist, every bin within 3 standard errors (from the segments averaged) of the sampled model
/// of the term list. The seed is 2026 for every kind, fixed before the first run. The kinds:
/// white (and its level within 1 % over all bins), a 1/f law over 1e-4…0.2 Hz, a random walk, a
/// Lorentzian of τ = 20 s, and a line on white (the line's power within 3 % of A²/2).
///
/// Controls: the 1/f data against the model of a law of exponent 1.2 of the same amplitude at 0.01 Hz
/// fails some bin; the white data against a level 2 % off fails the 1 % bar; a Lorentzian against
/// a τ 25 % off fails some bin.
fn kind(spec: &NoiseSpec) -> (Vec<Cell>, Segments) {
    let x = series(spec, 0, SHOTS);
    let segments = welch(&x, LENGTH);
    (compare(&segments, LENGTH, &bins(), &model_of(spec)), segments)
}

fn report(name: &str, cells: &[Cell]) -> f64 {
    let (z, text) = worst(cells);
    println!("{name}: worst |z| = {z:.2}  ({text})");
    z
}

/// The white level and a line on white. Returns the worst |z| of the white bins.
fn white_and_line(seed: u64) -> f64 {
    let white = NoiseSpec { seed, white: Some(1.0e-4), ..NoiseSpec::default() };
    let x = series(&white, 0, SHOTS);
    let segments = welch(&x, LENGTH);
    let cells = compare(&segments, LENGTH, &bins(), &model_of(&white));
    let z = report("white", &cells);
    let level = cells.iter().map(|c| c.measured / c.model).sum::<f64>() / cells.len() as f64;
    assert!((level - 1.0).abs() < 0.01, "white level {level}");
    let high = compare(&segments, LENGTH, &bins(), &|_| 1.02e-8);
    let bad = high.iter().map(|c| c.measured / c.model).sum::<f64>() / high.len() as f64;
    assert!((bad - 1.0).abs() > 0.01, "control: a level 2 % off is seen: {bad}");

    // A line on white: its power within 3 % of A²/2.
    let line = NoiseSpec {
        seed,
        white: Some(1.0e-4),
        colour: vec![Psd::Line { amplitude: 5.0e-4, frequency: 0.0637 }],
        ..NoiseSpec::default()
    };
    let x = series(&line, 0, SHOTS);
    let segments = welch(&x, LENGTH);
    let near = (0.0637 * LENGTH as f64 * T).round() as usize;
    let norm = 2.0 * T / segments.power;
    let df = 1.0 / (LENGTH as f64 * T);
    let total: f64 = (near - 4..=near + 4)
        .map(|j| {
            segments.spectra.iter().map(|s| s[j].norm_squared() * norm).sum::<f64>()
                / segments.spectra.len() as f64
        })
        .sum::<f64>()
        * df;
    let power = total - 1.0e-8 * df * 9.0;
    let want = 0.5 * 5.0e-4 * 5.0e-4;
    println!("line: {power:.4e} against {want:.4e}");
    assert!((power / want - 1.0).abs() < 0.03, "line power {power} against {want}");
    assert!((power / (want * 1.1) - 1.0).abs() > 0.03, "control: a line 10 % stronger is seen");
    z
}

/// A 1/f law over 1e-4…0.2 Hz, with its exponent-1.2 control.
fn one_over_f(seed: u64) -> f64 {
    let spec = NoiseSpec {
        seed,
        colour: vec![Psd::Power { amplitude: 1.0e-4, exponent: 1.0, f_low: Some(1.0e-4), f_high: Some(0.2) }],
        ..NoiseSpec::default()
    };
    let (cells, segments) = kind(&spec);
    let z = report("1/f", &cells);
    let steeper = NoiseSpec {
        colour: vec![Psd::Power {
            amplitude: 1.0e-4 * 0.01f64.powf(-0.1),
            exponent: 1.2,
            f_low: Some(1.0e-4),
            f_high: Some(0.2),
        }],
        ..spec
    };
    let wrong = report(
        "1/f against exponent 1.2 (control)",
        &compare(&segments, LENGTH, &bins(), &model_of(&steeper)),
    );
    assert!(wrong > 3.0, "control: exponent 1.2 must be seen: {wrong}");
    z
}

/// A random walk, and a Lorentzian with its τ-25 %-off control; the worst of the two.
fn walk_and_lorentzian(seed: u64) -> f64 {
    let walk = NoiseSpec {
        seed,
        colour: vec![Psd::Power { amplitude: 1.0e-5, exponent: 2.0, f_low: None, f_high: None }],
        ..NoiseSpec::default()
    };
    let (cells, _) = kind(&walk);
    let z_walk = report("random walk", &cells);
    let lorentzian = NoiseSpec {
        seed,
        colour: vec![Psd::Lorentzian { sigma: 2.0e-4, tau: 20.0 }],
        ..NoiseSpec::default()
    };
    let (cells, segments) = kind(&lorentzian);
    let z = report("Lorentzian", &cells);
    let off = NoiseSpec { colour: vec![Psd::Lorentzian { sigma: 2.0e-4, tau: 25.0 }], ..lorentzian };
    let wrong =
        report("Lorentzian against τ 25 s (control)", &compare(&segments, LENGTH, &bins(), &model_of(&off)));
    assert!(wrong > 3.0, "control: τ 25 % off must be seen: {wrong}");
    // Review finding 1 of PR 380: a short Lorentzian (τ = 20 ms, white at this cycle) read 0.7 ms off
    // the grid of the cycle, where a leaf set by the cycle alone takes a third of its variance.
    let short = NoiseSpec {
        seed,
        colour: vec![Psd::Lorentzian { sigma: 2.0e-4, tau: 0.02 }],
        ..NoiseSpec::default()
    };
    let segments = welch(&series_at(&short, 0, SHOTS, 0.7e-3), LENGTH);
    let z_short = report(
        "Lorentzian tau 20 ms, 0.7 ms off the grid",
        &compare(&segments, LENGTH, &bins(), &model_of(&short)),
    );
    z.max(z_walk).max(z_short)
}

cav_validate::case! {
    test: validation_slow_the_measured_psd_is_the_model,
    name: "sim.noise_psd_is_the_model",
    subsystem: "sim",
    slice: "S11",
    reference: ClosedForm,
    against: "the sampled closed form of each kind's term list (2T s^2 (1 - r^2)/(1 - 2 r cos 2 pi f T + r^2) per OU term, q T^2/(2 sin^2 pi f T) for a random walk, white^2 for white): 1e6 shots at a 2 s cycle, Welch (Hann, 50 % overlap, segments of 2^16), 20 log bins up to Nyquist, worst |measured - model|/SE (SE from the segments) over white, a 1/f law, a random walk and a Lorentzian, seeds 2026 and 2027 (the second added after the first passed, to see the pass is not one seed's luck); the white level within 1 % and a line's power within 3 % of A^2/2; the control arms (exponent 1.2, tau 25 % off, a 2 % white level, a 10 % stronger line) all fail",
    unit: Count,
    tolerance: 3.0,
    measure: cav_validate::Measured::Error(
        [2026, 2027].into_iter().map(|seed| white_and_line(seed).max(one_over_f(seed)).max(walk_and_lorentzian(seed))).fold(0.0, f64::max)
    ),
}

/// Coherence of two series: per log bin, `|⟨X Y*⟩| / √(⟨|X|²⟩⟨|Y|²⟩)` over the segments and the bin's indices.
fn coherence(x: &Segments, y: &Segments, bins: &[std::ops::Range<usize>]) -> Vec<f64> {
    bins.iter()
        .map(|bin| {
            let (mut cross, mut a, mut b) = (Complex::default(), 0.0, 0.0);
            for (sx, sy) in x.spectra.iter().zip(&y.spectra) {
                for j in bin.clone() {
                    let (p, q) = (sx[j], sy[j]);
                    cross.re += p.re * q.re + p.im * q.im;
                    cross.im += p.im * q.re - p.re * q.im;
                    a += p.norm_squared();
                    b += q.norm_squared();
                }
            }
            cross.norm_squared().sqrt() / (a * b).sqrt()
        })
        .collect()
}

/// Criterion N4, written first: two towers in one group with fraction ρ (0.3 and 0.7) of a
/// Lorentzian term have coherence magnitude ρ at every frequency; 12 independent replicates (each
/// 2¹⁷ shots, Welch segments of 2⁹, 8 log bins), the mean of the replicates' coherence in every
/// bin within 3.5 standard errors (from the replicates) of ρ; towers outside the group: the
/// member-against-outsider coherence is within 3.5 SE of the outsider-against-outsider's (both
/// have only the estimator's own small bias). Controls: fraction 0 (ρ = 0) data against ρ = 0.3 is
/// outside by far, and ρ = 0.7 data against 0.3.
#[test]
fn shared_noise_has_its_coherence() {
    const REPLICATES: u64 = 12;
    const N: usize = 1 << 17;
    const LEN: usize = 512;
    let bins = log_bins(2, LEN / 2 - 1, 8);
    let run = |rho: f64, group_seed: u64| -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let (mut within, mut outside) = (Vec::new(), Vec::new());
        for r in 0..REPLICATES {
            let make = |seed: u64, share: bool| NoiseSpec {
                seed,
                colour: vec![Psd::Lorentzian { sigma: 1.0e-3, tau: 20.0 }],
                shared: if share {
                    vec![Shared { group: "laser".into(), fraction: rho, seed: group_seed + 1000 * r }]
                } else {
                    vec![]
                },
                ..NoiseSpec::default()
            };
            let towers: Vec<Segments> = [(0, true), (1, true), (2, false), (3, false)]
                .into_iter()
                .map(|(tower, share)| welch(&series(&make(5000 * r + tower as u64, share), tower, N), LEN))
                .collect();
            within.push(coherence(&towers[0], &towers[1], &bins));
            outside.push(
                coherence(&towers[2], &towers[3], &bins)
                    .iter()
                    .zip(coherence(&towers[0], &towers[2], &bins))
                    .map(|(a, b)| a - b)
                    .collect(),
            );
        }
        (within, outside)
    };
    let stats = |per: &[Vec<f64>], bin: usize| -> (f64, f64) {
        let v: Vec<f64> = per.iter().map(|r| r[bin]).collect();
        let n = v.len() as f64;
        let mean = v.iter().sum::<f64>() / n;
        (mean, (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)).sqrt() / n.sqrt())
    };
    for rho in [0.3, 0.7] {
        let (within, outside) = run(rho, 11);
        let mut worst_z = 0.0f64;
        for b in 0..bins.len() {
            let (mean, se) = stats(&within, b);
            worst_z = worst_z.max(((mean - rho) / se).abs());
            let (gap, gap_se) = stats(&outside, b);
            assert!((gap / gap_se).abs() < 3.5, "outsiders at rho {rho}, bin {b}: {gap} ± {gap_se}");
            // Controls, per bin: the wrong ρ is far off.
            let wrong = if rho == 0.3 { 0.7 } else { 0.3 };
            assert!(((mean - wrong) / se).abs() > 5.0, "control: bin {b} sees ρ = {rho} is not {wrong}");
        }
        println!("coherence at ρ = {rho}: worst |z| = {worst_z:.2}");
        assert!(worst_z < 3.5, "ρ = {rho}: worst |z| = {worst_z}");
    }
    let (none, _) = run(0.0, 11);
    for b in 0..bins.len() {
        let (mean, se) = stats(&none, b);
        assert!(((mean - 0.3) / se).abs() > 5.0, "control: no group is not ρ = 0.3 in bin {b}");
    }
}

/// How the test's data are made wrong, to see its criteria fail: the model scaled by `level`
/// (a wrong level, as a wrong one-sided or window factor would make) and the standard error
/// scaled by `error` (an understated one, as treating the overlapped segments as independent
/// and fewer of them would make). `Fault::NONE` is the data as they are.
#[derive(Clone, Copy)]
struct Fault {
    level: f64,
    error: f64,
}

impl Fault {
    const NONE: Self = Self { level: 1.0, error: 1.0 };
}

/// Every cell's signed z of every kind for one seed: `(kind, z per bin)`. The same specs as the case.
fn all_z(seed: u64, fault: Fault) -> Vec<(&'static str, Vec<f64>)> {
    let z_of = |cells: &[Cell]| {
        cells
            .iter()
            .map(|c| (c.measured - fault.level * c.model) / (fault.error * c.error))
            .collect::<Vec<f64>>()
    };
    let spec =
        |colour: Vec<Psd>, white: Option<f64>| NoiseSpec { seed, white, colour, ..NoiseSpec::default() };
    let kinds: [(&'static str, NoiseSpec, f64); 5] = [
        ("white", spec(vec![], Some(1.0e-4)), 0.0),
        (
            "1/f",
            spec(
                vec![Psd::Power { amplitude: 1.0e-4, exponent: 1.0, f_low: Some(1.0e-4), f_high: Some(0.2) }],
                None,
            ),
            0.0,
        ),
        (
            "walk",
            spec(vec![Psd::Power { amplitude: 1.0e-5, exponent: 2.0, f_low: None, f_high: None }], None),
            0.0,
        ),
        ("lorentzian", spec(vec![Psd::Lorentzian { sigma: 2.0e-4, tau: 20.0 }], None), 0.0),
        ("short", spec(vec![Psd::Lorentzian { sigma: 2.0e-4, tau: 0.02 }], None), 0.7e-3),
    ];
    kinds
        .into_iter()
        .map(|(name, spec, offset)| {
            let segments = welch(&series_at(&spec, 0, SHOTS, offset), LENGTH);
            (name, z_of(&compare(&segments, LENGTH, &bins(), &model_of(&spec))))
        })
        .collect()
}

/// The mean, the standard deviation and the share beyond 3 of a set of z.
struct Moments {
    mean: f64,
    sd: f64,
    beyond_3: f64,
}

fn moments(z: &[f64]) -> Moments {
    let mean = z.iter().sum::<f64>() / z.len() as f64;
    let sd = (z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (z.len() - 1) as f64).sqrt();
    Moments { mean, sd, beyond_3: z.iter().filter(|v| v.abs() > 3.0).count() as f64 / z.len() as f64 }
}

fn pooled(runs: &[Vec<(&'static str, Vec<f64>)>]) -> Vec<f64> {
    runs.iter().flat_map(|r| r.iter().flat_map(|(_, z)| z.clone())).collect()
}

/// The seeds of the scan that set the criteria below (`psd_z_scan`, 40 seeds from here) and
/// the first of the test's own, which lie outside it.
const SCAN_SEEDS: u64 = 10_000;
const TEST_SEEDS: u64 = 20_000;

/// The follow-up on the case's margin (its worst |z| was 2.99 against 3.0). Criteria, in force
/// from the 40-seed scan `psd_z_scan`, on 12 seeds from [`TEST_SEEDS`] that the scan did not
/// use: if the model is right a cell's z is standard normal up to the noise in its standard error
/// (30 segments: Student's t, about 29 degrees of freedom, sd 1.04, 0.55 % beyond 3), so the
/// pooled 1 200 cells have
/// * `|mean| < 0.1`: the pooled standard error is 0.03 and the studentised skewed mean of the
///   lowest bins sits near −0.03, so the bar is about 2.3 standard errors from the expected mean
///   (a fresh seed set fails it about one time in a hundred; the seeds are fixed, so the test is
///   deterministic). It is a sensitive bar: the pooled mean is dominated by the wide, high
///   frequency bins, where the standard error is about 1 % of the model, so it moves by 0.1
///   for a level error of about 0.05 % (measured below: `level_at_bar`); an earlier version of
///   this comment said "3 % moves it by 0.17", which was wrong by a factor of twenty and is
///   corrected here (the bar itself, 0.1, was not moved);
/// * a standard deviation in 0.9 … 1.25 and at most 1.5 % of cells beyond 3.
///
/// Controls, each failing exactly the criterion it is for (4 seeds each): a model 3 % too strong
/// has a mean beyond −0.1 and so gives the sensitivity above (it must be under 0.5 %); a standard
/// error understated by 30 % has a standard deviation beyond 1.25 and more than 1.5 % beyond 3.
/// All are faults of the test's data, not of `cav_sim::noise`; a fault in the noise itself
/// reaches the test the same way, as a wrong level (the case's own controls: an exponent, a τ).
#[test]
fn slow_the_psd_z_is_unbiased_over_seeds() {
    let runs: Vec<_> = (0..12).map(|s| all_z(TEST_SEEDS + s, Fault::NONE)).collect();
    for (k, (name, _)) in runs[0].iter().enumerate() {
        let kind: Vec<f64> = runs.iter().flat_map(|r| r[k].1.clone()).collect();
        let m = moments(&kind);
        println!("{name}: mean {:+.3}, sd {:.3}, beyond 3: {:.2} %", m.mean, m.sd, 100.0 * m.beyond_3);
    }
    let all = moments(&pooled(&runs));
    println!("all cells: mean {:+.3}, sd {:.3}, beyond 3: {:.2} %", all.mean, all.sd, 100.0 * all.beyond_3);
    assert!(all.mean.abs() < 0.1, "bias: mean z {}", all.mean);
    assert!((0.9..1.25).contains(&all.sd), "sd of z {}", all.sd);
    assert!(all.beyond_3 <= 0.015, "{} % beyond 3", 100.0 * all.beyond_3);

    // The same four seeds as they are, and with each fault.
    let plain = moments(&pooled(&runs[..4]));
    let level_runs: Vec<_> =
        (0..4).map(|s| all_z(TEST_SEEDS + s, Fault { level: 1.03, error: 1.0 })).collect();
    let level = moments(&pooled(&level_runs));
    println!("control, a model 3 % too strong: mean z {:+.3}", level.mean);
    assert!(level.mean < -0.1, "control: a 3 % level error must be seen: {}", level.mean);
    // The level error at which the mean is at the bar: the mean is linear in the level.
    let level_at_bar = 0.03 * (0.1 + plain.mean) / (plain.mean - level.mean);
    println!("the mean's bar is a level error of {:.2} %", 100.0 * level_at_bar);
    assert!(level_at_bar < 0.005, "the bar's sensitivity is {level_at_bar}");

    let error_runs: Vec<_> =
        (0..4).map(|s| all_z(TEST_SEEDS + s, Fault { level: 1.0, error: 0.7 })).collect();
    let error = moments(&pooled(&error_runs));
    println!(
        "control, a standard error 30 % too small: sd {:.3}, beyond 3: {:.2} %",
        error.sd,
        100.0 * error.beyond_3
    );
    assert!(!(0.9..1.25).contains(&error.sd), "control: the sd criterion must see it: {}", error.sd);
    assert!(error.beyond_3 > 0.015, "control: the tail criterion must see it: {}", error.beyond_3);
}

/// The scan behind `docs/slices/S11.md` §7 (its data: `docs/slices/S11/psd-z-scan.txt`): the z of
/// every cell over `SEEDS` seeds (default 40) from [`SCAN_SEEDS`], per kind and per bin, and the
/// case's own statistic (the worst |z| over a seed's 100 cells). A measurement, not a check:
/// `SEEDS=40 cargo test -p cav-sim --test noise_spectra -- --ignored --nocapture psd_z_scan`
/// (about four minutes; nextest's own time limit is shorter).
#[test]
#[ignore = "a measurement, not a check"]
fn psd_z_scan() {
    let seeds: u64 = std::env::var("SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    let runs: Vec<_> = (0..seeds).map(|s| all_z(SCAN_SEEDS + s, Fault::NONE)).collect();
    for (k, (name, _)) in runs[0].iter().enumerate() {
        let z: Vec<f64> = runs.iter().flat_map(|r| r[k].1.clone()).collect();
        let m = moments(&z);
        println!(
            "{name}: n {} mean {:+.3} sd {:.3} beyond 3 {:.2} %",
            z.len(),
            m.mean,
            m.sd,
            100.0 * m.beyond_3
        );
        let per_bin: Vec<String> = (0..runs[0][k].1.len())
            .map(|b| {
                let col: Vec<f64> = runs.iter().map(|r| r[k].1[b]).collect();
                let c = moments(&col);
                format!("{:+.2}/{:.2}", c.mean, c.sd)
            })
            .collect();
        println!("  per bin mean/sd: {}", per_bin.join(" "));
    }
    let all = moments(&pooled(&runs));
    println!("all: mean {:+.3} sd {:.3} beyond 3 {:.3} %", all.mean, all.sd, 100.0 * all.beyond_3);
    let mut stat: Vec<f64> = runs
        .iter()
        .map(|r| r.iter().flat_map(|(_, z)| z.iter()).fold(0.0f64, |a, v| a.max(v.abs())))
        .collect();
    let over = stat.iter().filter(|v| **v > 3.0).count() as f64 / stat.len() as f64;
    stat.sort_by(f64::total_cmp);
    println!(
        "max |z| over one seed's 100 cells: min {:.2} median {:.2} 90th {:.2} max {:.2}; share over 3.0: {:.0} %",
        stat[0],
        stat[stat.len() / 2],
        stat[stat.len() * 9 / 10],
        stat[stat.len() - 1],
        100.0 * over
    );
}
