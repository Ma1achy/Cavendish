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

/// Every cell's signed z of every kind for one seed: `(kind, z per bin)`. The same specs as the
/// case; no assertions.
fn all_z(seed: u64) -> Vec<(&'static str, Vec<f64>)> {
    let z_of = |cells: &[Cell]| cells.iter().map(|c| (c.measured - c.model) / c.error).collect::<Vec<f64>>();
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

/// Scratch measurement for the follow-up on the case's margin: the z of every cell over `SEEDS`
/// seeds (default 40), printed as tables; no assertion. `SEEDS=100 cargo nextest run ... --no-capture`.
#[test]
#[ignore = "a measurement, not a check"]
fn slow_psd_z_distribution() {
    let seeds: u64 = std::env::var("SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(40);
    let runs: Vec<Vec<(&'static str, Vec<f64>)>> = (0..seeds).map(|s| all_z(10_000 + s)).collect();
    let mut all = Vec::new();
    for (k, name) in runs[0].iter().map(|(n, _)| *n).enumerate() {
        let bins = runs[0][k].1.len();
        let z: Vec<f64> = runs.iter().flat_map(|r| r[k].1.clone()).collect();
        let mean = z.iter().sum::<f64>() / z.len() as f64;
        let var = z.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (z.len() - 1) as f64;
        let over = z.iter().filter(|v| v.abs() > 3.0).count();
        println!(
            "{name}: n {} mean {mean:+.3} sd {:.3} |z|>3 {over} ({:.2}%)",
            z.len(),
            var.sqrt(),
            100.0 * over as f64 / z.len() as f64
        );
        let per_bin: Vec<String> = (0..bins)
            .map(|b| {
                let col: Vec<f64> = runs.iter().map(|r| r[k].1[b]).collect();
                let m = col.iter().sum::<f64>() / col.len() as f64;
                let v = col.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (col.len() - 1) as f64;
                format!("{m:+.2}/{:.2}", v.sqrt())
            })
            .collect();
        println!("  per bin mean/sd: {}", per_bin.join(" "));
        all.extend(z);
    }
    let mean = all.iter().sum::<f64>() / all.len() as f64;
    let sd = (all.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (all.len() - 1) as f64).sqrt();
    let over = all.iter().filter(|v| v.abs() > 3.0).count();
    println!(
        "all: n {} mean {mean:+.3} sd {sd:.3} |z|>3 {over} ({:.3}%)",
        all.len(),
        100.0 * over as f64 / all.len() as f64
    );
    // The case's statistic per seed pair: the max |z| over both seeds' cells.
    let stat: Vec<f64> = runs
        .iter()
        .map(|r| r.iter().flat_map(|(_, z)| z.iter()).fold(0.0f64, |a, v| a.max(v.abs())))
        .collect();
    let mut sorted = stat.clone();
    sorted.sort_by(f64::total_cmp);
    println!(
        "max |z| over one seed's 100 cells: min {:.2} median {:.2} max {:.2}; share over 3.0: {:.0}%",
        sorted[0],
        sorted[sorted.len() / 2],
        sorted[sorted.len() - 1],
        100.0 * stat.iter().filter(|v| **v > 3.0).count() as f64 / stat.len() as f64
    );
}
