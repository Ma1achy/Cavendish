//! TASK-S11-08: each tower its own noise (`docs/slices/S11.md` §3 rows N1, N2, N5; the method is
//! `docs/research/s11-keyed-noise.md`). The spectral oracles N3 and N4 are in `noise_spectra.rs`.
//! Every test has a control arm that fails when the property is broken, and its criterion is
//! written in its doc comment before anything was measured.

use cav_core::time::Time;
use cav_sim::channels::Part;
use cav_sim::live::TimeFunction;
use cav_sim::noise::{Drift, NoiseModel, NoiseSpec, Psd, Shared};
use cav_sim::read::{self, Shots};
use cav_sim::spec::{GapSpec, JitterKind, JitterModel, JitterSpec, ScheduleSpec};
use cav_sim::{SceneSpec, TowerSpec, dev};

/// Every kind at once: white, a 1/f law, a Lorentzian, a random walk, a line and a drift.
fn every_kind(seed: u64) -> NoiseSpec {
    NoiseSpec {
        seed,
        white: Some(1.0e-3),
        colour: vec![
            Psd::Power { amplitude: 1.0e-4, exponent: 1.0, f_low: Some(1.0e-3), f_high: Some(0.2) },
            Psd::Lorentzian { sigma: 2.0e-4, tau: 20.0 },
            Psd::Power { amplitude: 1.0e-5, exponent: 2.0, f_low: None, f_high: None },
            Psd::Line { amplitude: 1.0e-4, frequency: 0.0137 },
        ],
        shared: vec![],
        drift: Some(Drift { scale: 1.0e-4, law: TimeFunction::Periodic { frequency: 1.0e-3, phase: 30.0 } }),
    }
}

/// Five towers (the default array), no matter, a jittered, gapped, lossy schedule: every channel
/// but the noise reads zero, and a lost shot must not move the keys of the shots after it.
fn scene(noise: NoiseSpec, duration: f64) -> SceneSpec {
    let mut scene = dev::void();
    scene.duration = duration;
    scene.array.noise = Some(noise);
    scene.array.schedule = ScheduleSpec {
        jitter: Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta: 0.25 }),
        gaps: Some(GapSpec { on: 7, period: 8 }),
        loss: 0.1,
        seed: 3,
        ..ScheduleSpec::default()
    };
    assert_eq!(scene.validate(), Ok(()));
    assert!(scene.array.towers.len() >= 4);
    scene
}

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// One tower's noise channel for the shots `[at, at + n)` of its array.
fn tower_noise(signal: &read::Signal, tower: usize, at: usize, n: usize) -> Vec<u64> {
    bits(&signal.part(Part::Noise)[signal.starts[tower] + at..][..n])
}

/// Criterion N1, written first: any shot's noise is the same bits
/// 1. whole or windowed: for every tower and every window of a 2000 s run (three windows, one
///    starting between two shots), the window's noise channel is the run's slice, bit for bit,
///    taken shots and lost ones alike (a lost shot holds 0 and does not move any key);
/// 2. on 1, 2 and 8 threads;
/// 3. reached by five routes (one shot alone, increasing, decreasing, shuffled, restarted in
///    windows of 10), up to shot 10 000 000;
/// 4. when one tower's `NoiseSpec` changes, every other tower's bits are unchanged, and that
///    tower's changed; a silent tower of its own reads 0 and leaves the others.
///
/// Controls: a noise drawn as if the window's shots were numbered from 0 differs from the run's
/// at (nearly) every shot of the window; and changing the array's default (the spec the other
/// towers use) does change every tower, so (4) is not vacuous.
#[test]
fn noise_is_keyed_by_shot() {
    let scene = scene(every_kind(7), 2000.0);
    let whole_shots = read::shots(&scene).unwrap();
    let whole = read::signal_of(&scene, &whole_shots).unwrap();
    let total = whole_shots.count(0);
    assert!(total > 700 && whole.part(Part::Noise).iter().any(|v| *v != 0.0), "{total} shots");
    // With no matter, the phase is the noise, bit for bit (the channels sum to it).
    assert_eq!(bits(&whole.gradiometer), bits(&whole.part(Part::Noise)));
    let lost = (0..total).filter(|&k| !whole_shots.taken(0, k)).count();
    assert!(lost > 100, "a run with shots lost: {lost}");

    // 1. Windows.
    for [from, to] in [[0.0, 500.0], [500.0, 1300.5], [1300.5, 2000.0]] {
        let shots = Shots::window(&scene, [Time::from_seconds(from), Time::from_seconds(to)]).unwrap();
        let signal = read::signal_of(&scene, &shots).unwrap();
        for tower in 0..5 {
            let (at, n) = (shots.first[tower] as usize, shots.count(tower));
            assert_eq!(
                tower_noise(&signal, tower, 0, n),
                tower_noise(&whole, tower, at, n),
                "tower {tower}, window {from}..{to}"
            );
        }
    }

    // 2. Threads.
    for threads in [1, 2, 8] {
        let again = cav_sim::pool::on_threads(threads, || read::signal_of(&scene, &whole_shots).unwrap());
        assert_eq!(bits(&again.part(Part::Noise)), bits(&whole.part(Part::Noise)), "{threads} threads");
    }

    // Control: the same window numbered from 0 is another noise.
    let model = NoiseModel::compile(&scene).unwrap();
    let window = Shots::window(&scene, [Time::from_seconds(500.0), Time::from_seconds(1300.5)]).unwrap();
    let n = window.count(1);
    assert!(window.first[1] > 100);
    let from_zero = (0..n)
        .filter(|&k| {
            let numbered_wrongly = model.phase(1, k as u64, window.readout(1, k)).to_bits();
            window.taken(1, k)
                && numbered_wrongly
                    != whole.part(Part::Noise)[whole.starts[1] + window.first[1] as usize + k].to_bits()
        })
        .count();
    assert!(from_zero > n / 2, "control: {from_zero} of {n} shots differ when numbered from 0");

    // 3. Five routes to any shot, to the ten-millionth.
    let tower = model.tower(2).unwrap();
    let readout = |shot: u64| Time::from_periods(shot as i64, 2.0) + 1.0;
    let shots: Vec<u64> = (0..40).chain(1_000_000..1_000_010).chain(9_999_980..10_000_020).collect();
    let alone: Vec<u64> = shots.iter().map(|&k| tower.phase(k, readout(k)).to_bits()).collect();
    let mut sweep = tower.sweep();
    let increasing: Vec<u64> =
        shots.iter().map(|&k| tower.phase_with(&mut sweep, k, readout(k)).to_bits()).collect();
    assert_eq!(increasing, alone, "increasing");
    let mut sweep = tower.sweep();
    let mut decreasing: Vec<u64> =
        shots.iter().rev().map(|&k| tower.phase_with(&mut sweep, k, readout(k)).to_bits()).collect();
    decreasing.reverse();
    assert_eq!(decreasing, alone, "decreasing");
    let mut order: Vec<usize> = (0..shots.len()).collect();
    order.sort_by_key(|&i| cav_core::cadence::keyed(1, 2, 3, i as u64));
    let mut sweep = tower.sweep();
    let mut shuffled = vec![0u64; shots.len()];
    for &i in &order {
        shuffled[i] = tower.phase_with(&mut sweep, shots[i], readout(shots[i])).to_bits();
    }
    assert_eq!(shuffled, alone, "shuffled");
    let windowed: Vec<u64> = shots
        .chunks(10)
        .flat_map(|chunk| {
            let mut sweep = tower.sweep();
            chunk.iter().map(|&k| tower.phase_with(&mut sweep, k, readout(k)).to_bits()).collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(windowed, alone, "windows of 10");
    assert!(alone.iter().collect::<std::collections::HashSet<_>>().len() > 80, "the noise is not constant");

    // 4. One tower's spec changed.
    let base = bits(&whole.part(Part::Noise));
    for (name, edit) in [
        ("seed + 1", Box::new(|noise: &mut NoiseSpec| noise.seed += 1) as Box<dyn Fn(&mut NoiseSpec)>),
        ("white level", Box::new(|noise| noise.white = Some(2.0e-3))),
        ("a term dropped", Box::new(|noise| noise.colour.truncate(1))),
    ] {
        let mut edited = scene.clone();
        let mut own = every_kind(7);
        edit(&mut own);
        edited.array.tower_noise.insert(2, own);
        let signal = read::signal_of(&edited, &whole_shots).unwrap();
        for tower in 0..5 {
            let same = bits(&signal.part(Part::Noise)[signal.starts[tower]..signal.starts[tower + 1]])
                == base[whole.starts[tower]..whole.starts[tower + 1]];
            assert_eq!(same, tower != 2, "{name}: tower {tower}");
        }
    }
    let mut silent = scene.clone();
    silent.array.tower_noise.insert(3, NoiseSpec::default());
    let signal = read::signal_of(&silent, &whole_shots).unwrap();
    assert!(signal.part(Part::Noise)[signal.starts[3]..signal.starts[4]].iter().all(|v| *v == 0.0));
    assert_eq!(tower_noise(&signal, 0, 0, total), tower_noise(&whole, 0, 0, total));
    // Control: the array's default is every tower's.
    let mut default_changed = scene.clone();
    default_changed.array.noise = Some(every_kind(8));
    let signal = read::signal_of(&default_changed, &whole_shots).unwrap();
    for tower in 0..5 {
        assert_ne!(
            tower_noise(&signal, tower, 0, total),
            tower_noise(&whole, tower, 0, total),
            "tower {tower}"
        );
    }
}

/// Criterion N2, written first: two reads of a scene with every kind of noise have every channel
/// the same bits (the four channels, the phase and both interferometers), and the second read's
/// scene round-trips through RON and JSON first; `seed + 1` on one tower changes that tower's
/// noise and no other's. Control: the same scene with every tower's seed + 1 shares no noise with
/// the first for any tower.
#[test]
fn two_runs_with_one_seed_are_identical() {
    let scene = scene(every_kind(11), 600.0);
    let a = read::signal(&scene).unwrap();
    let again = SceneSpec::from_ron(&scene.to_ron()).unwrap();
    assert_eq!(SceneSpec::from_json(&again.to_json()).unwrap(), scene, "the noise survives both formats");
    let b = read::signal(&again).unwrap();
    for part in [Part::Targets, Part::Ambient, Part::Uldm, Part::Noise] {
        assert_eq!(bits(&a.part(part)), bits(&b.part(part)), "{part:?}");
    }
    assert_eq!(
        (bits(&a.gradiometer), bits(&a.lower), bits(&a.upper)),
        (bits(&b.gradiometer), bits(&b.lower), bits(&b.upper))
    );
    assert!(a.part(Part::Noise).iter().any(|v| *v != 0.0));

    let mut one = scene.clone();
    one.array.tower_noise.insert(1, every_kind(12));
    let c = read::signal(&one).unwrap();
    for tower in 0..5 {
        let n = a.count(tower);
        assert_eq!(tower_noise(&c, tower, 0, n) == tower_noise(&a, tower, 0, n), tower != 1, "tower {tower}");
    }
    let mut every = scene.clone();
    every.array.noise = Some(every_kind(12));
    let d = read::signal(&every).unwrap();
    for tower in 0..5 {
        let n = a.count(tower);
        // Shots not taken hold 0 in both, so only the taken ones count.
        let taken = a.taken(tower).iter().filter(|t| **t).count();
        let same = tower_noise(&d, tower, 0, n)
            .iter()
            .zip(tower_noise(&a, tower, 0, n))
            .filter(|(x, y)| **x == *y && f64::from_bits(*y) != 0.0)
            .count();
        assert!(taken > 100 && same == 0, "control: tower {tower} shares {same} of {taken} taken shots");
    }
}

/// Criterion N5, written first: the noise of a window at year 29 (a jittered, gapped, lossy
/// schedule at 29·3.156e7 s) is, bit for bit, the same shots read in a window ten times longer
/// around it; and the coloured term there has the OU covariance `e^(−lag/τ)` within 4 standard
/// errors at five lags over 2000 seeds (the error bound of [N]: the tree's covariance is exact
/// but for the roots, `e⁻¹⁶`). Control: noise keyed by the window's own shot count differs from the
/// longer window's at nearly every shot; and a Lorentzian whose τ is claimed 25 % longer fails the
/// covariance bar.
#[test]
fn noise_is_the_same_at_year_twenty_nine() {
    let mut scene = scene(every_kind(5), 30.0 * 365.25 * 86_400.0);
    scene.array.schedule.loss = 0.1;
    let year = 365.25 * 86_400.0;
    let (from, to) = (29.0 * year, 29.0 * year + 120.0);
    let short = Shots::window(&scene, [Time::from_seconds(from), Time::from_seconds(to)]).unwrap();
    let long =
        Shots::window(&scene, [Time::from_seconds(from - 600.0), Time::from_seconds(to + 600.0)]).unwrap();
    let (a, b) = (read::signal_of(&scene, &short).unwrap(), read::signal_of(&scene, &long).unwrap());
    for tower in 0..5 {
        let (n, at) = (short.count(tower), (short.first[tower] - long.first[tower]) as usize);
        assert!(n > 40 && at > 200, "{n} shots at {at}");
        assert_eq!(tower_noise(&a, tower, 0, n), tower_noise(&b, tower, at, n), "tower {tower}");
    }
    assert!(short.first[0] > 400_000_000, "year 29 is shot {}", short.first[0]);
    let model = NoiseModel::compile(&scene).unwrap();
    let wrong = (0..short.count(0))
        .filter(|&k| {
            model.phase(0, k as u64, short.readout(0, k)).to_bits() != a.part(Part::Noise)[k].to_bits()
        })
        .count();
    assert!(
        wrong * 10 > short.count(0) * 9,
        "control: {wrong} of {} differ when numbered from 0",
        short.count(0)
    );

    // The covariance at year 29, through the public model.
    let tau = 20.0;
    let lorentzian = |seed: u64| NoiseSpec {
        seed,
        colour: vec![Psd::Lorentzian { sigma: 1.0, tau }],
        ..NoiseSpec::default()
    };
    let lags = [2.0, 10.0, 20.0, 40.0, 100.0];
    let start = Time::from_seconds(9.15e8);
    let worst = |claimed: f64| -> f64 {
        let n = 2000u64;
        let mut worst = 0.0f64;
        for (i, lag) in lags.iter().enumerate() {
            let rho = (-*lag / claimed).exp();
            let mean = (0..n)
                .map(|seed| {
                    let tower = cav_sim::noise::TowerNoise::compile(0, &lorentzian(seed), 2.0, 2.0).unwrap();
                    tower.phase(i as u64, start) * tower.phase(i as u64 + 1, start + *lag)
                })
                .sum::<f64>()
                / n as f64;
            worst = worst.max(((mean - rho) / ((1.0 + rho * rho) / n as f64).sqrt()).abs());
        }
        worst
    };
    let ours = worst(tau);
    assert!(ours < 4.0, "covariance at year 29: worst |z| = {ours}");
    let off = worst(tau * 1.25);
    assert!(off > 4.0, "control: τ claimed 25 % longer is caught: {off}");
}

/// Criterion (T6 of the note), written first: the white noise of a tower is
/// `white / √(2·cycle)` per shot (10⁻⁴ rad/√Hz at a 2 s cycle is 5×10⁻⁵ rad: the brief's σ of
/// [B]); over 200 000 shots the standard deviation is within 1 % of it and the mean within 4
/// standard errors of 0. Control: a σ 2 % too large fails the 1 % bar, and the √2 the brief's
/// first wording would give is far outside.
#[test]
fn white_noise_has_the_stated_level() {
    let spec = NoiseSpec { seed: 3, white: Some(1.0e-4), ..NoiseSpec::default() };
    let tower = cav_sim::noise::TowerNoise::compile(0, &spec, 2.0, 2.0).unwrap();
    let values: Vec<f64> =
        (0..200_000u64).map(|k| tower.phase(k, Time::from_periods(k as i64, 2.0))).collect();
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let sd = (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1.0)).sqrt();
    let want = 5.0e-5;
    assert!((sd / want - 1.0).abs() < 0.01, "σ = {sd}");
    assert!(mean.abs() < 4.0 * want / n.sqrt(), "mean {mean}");
    assert!((sd / (want * 1.02) - 1.0).abs() > 0.01, "control: a 2 % error is outside the bar");
    assert!((sd / (want * 2f64.sqrt()) - 1.0).abs() > 0.2, "control: the √2 is outside");
}

/// Criterion, written first: a drift is `scale · law(t)` exactly (a constant law is the same
/// number at every shot of every tower reading it; a keyframe law is its straight line), a line
/// repeats every period to 1e-13 of its amplitude even at year 29 (a frequency of 2⁻²⁰ Hz has the
/// period `SPAN`, whole spans move it by nothing) and has a phase from its tower's key alone.
/// Controls: another tower's line has another phase; a line read through `f64` seconds at year 29
/// loses its phase (it misses 1e-6).
#[test]
fn drifts_and_lines_are_as_stated() {
    let constant =
        NoiseSpec { drift: Some(Drift { scale: 0.25, law: TimeFunction::Constant }), ..NoiseSpec::default() };
    let tower = cav_sim::noise::TowerNoise::compile(0, &constant, 2.0, 2.0).unwrap();
    assert!(
        (0..50u64)
            .all(|k| tower.phase(k * 7919, Time::from_seconds(k as f64 * 1.0e6)).to_bits()
                == 0.25f64.to_bits())
    );
    let ramp = NoiseSpec {
        drift: Some(Drift {
            scale: 2.0e-3,
            law: TimeFunction::Keyframes {
                points: vec![cav_sim::live::Keyframe([0.0, 0.0]), cav_sim::live::Keyframe([1000.0, 1.0])],
            },
        }),
        ..NoiseSpec::default()
    };
    let tower = cav_sim::noise::TowerNoise::compile(0, &ramp, 2.0, 2.0).unwrap();
    assert_eq!(tower.phase(0, Time::from_seconds(250.0)), 2.0e-3 * 0.25);

    let line = |seed: u64, tower: usize| {
        let spec = NoiseSpec {
            seed,
            colour: vec![Psd::Line { amplitude: 1.0e-3, frequency: 2f64.powi(-20) }],
            ..NoiseSpec::default()
        };
        cav_sim::noise::TowerNoise::compile(tower, &spec, 2.0, 2.0).unwrap()
    };
    let a = line(4, 0);
    for spans in [1i64, 100, 872, 953_674] {
        let (t, later) = (Time::new(0, 1234.5), Time::new(spans, 1234.5));
        assert!((a.phase(0, t) - a.phase(0, later)).abs() < 1.0e-13 * 1.0e-3, "{spans} spans");
    }
    assert_ne!(
        a.phase(0, Time::ZERO),
        line(4, 1).phase(0, Time::ZERO),
        "control: another tower's line has another phase"
    );
    // Control: seconds as an f64 at year 29 are not on the grid of the exact time.
    let seconds = 872.0 * 1_048_576.0 + 1234.5 + 1.0e-3;
    let exact = a.phase(0, Time::new(872, 1234.5 + 1.0e-3));
    let rounded = a.phase(0, Time::from_seconds(seconds));
    assert!((exact - rounded).abs() < 1.0e-3 * 1.0e-6, "from_seconds is exact here");
    let through_f64 = {
        let turns = 2f64.powi(-20) * seconds;
        1.0e-3
            * (std::f64::consts::TAU
                * (turns + (a.phase(0, Time::ZERO) / 1.0e-3).asin() / std::f64::consts::TAU))
                .sin()
    };
    assert!(
        (through_f64 - exact).abs() > 1.0e-9,
        "control: the whole-seconds route loses the phase: {}",
        (through_f64 - exact).abs()
    );
}

/// Criterion, written first: a scene with no noise, or with a `NoiseSpec` that makes none, reads
/// every channel the same bits as before noise existed (the noise channel zero) and writes no
/// `noise` text; the spec is refused, naming the field, when: the white level is not positive; a
/// power law's exponent is 1.9 (or 2 with a band, or 1 without one); a band has `f_low ≥ f_high`;
/// a tower's group fractions add to more than 1; two towers of one group list other terms or
/// other seeds; the OU terms are more than 64. Controls: each of those specs, mended, is accepted.
#[test]
fn a_noise_spec_is_checked_and_a_scene_without_noise_is_unchanged() {
    let plain = dev::void();
    let plain_json = plain.to_json();
    assert!(!plain_json.contains("noise"), "no noise, no text");
    let mut silent = plain.clone();
    silent.array.noise = Some(NoiseSpec::default());
    silent.array.tower_noise.insert(0, NoiseSpec { seed: 5, ..NoiseSpec::default() });
    let (a, b) = (read::signal(&plain).unwrap(), read::signal(&silent).unwrap());
    assert_eq!(bits(&a.gradiometer), bits(&b.gradiometer));
    assert!(b.part(Part::Noise).iter().all(|v| *v == 0.0));

    let refused = |edit: &dyn Fn(&mut SceneSpec), words: &str| {
        let mut scene = dev::void();
        scene.array.noise = Some(every_kind(1));
        edit(&mut scene);
        let error = scene.validate().expect_err(words).to_string();
        assert!(error.contains(words), "{error:?} should say {words:?}");
    };
    let power = |exponent: f64, f_low: Option<f64>, f_high: Option<f64>| Psd::Power {
        amplitude: 1.0e-4,
        exponent,
        f_low,
        f_high,
    };
    let with_colour = |colour: Vec<Psd>| {
        move |scene: &mut SceneSpec| scene.array.noise.as_mut().unwrap().colour = colour.clone()
    };
    refused(&|s| s.array.noise.as_mut().unwrap().white = Some(0.0), "noise.white");
    refused(&with_colour(vec![power(1.9, Some(1e-3), Some(0.1))]), "exponent");
    refused(&with_colour(vec![power(2.0, Some(1e-3), Some(0.1))]), "random walk");
    refused(&with_colour(vec![power(1.0, None, None)]), "needs f_low and f_high");
    refused(&with_colour(vec![power(1.0, Some(0.1), Some(0.01))]), "f_low");
    refused(
        &|s| {
            s.array.noise.as_mut().unwrap().shared = vec![
                Shared { group: "a".into(), fraction: 0.7, seed: 1 },
                Shared { group: "b".into(), fraction: 0.5, seed: 2 },
            ]
        },
        "add to",
    );
    refused(
        &|s| {
            s.array.tower_noise.insert(
                0,
                NoiseSpec {
                    shared: vec![Shared { group: "g".into(), fraction: 0.5, seed: 1 }],
                    ..every_kind(2)
                },
            );
            s.array.tower_noise.insert(
                1,
                NoiseSpec {
                    colour: vec![Psd::Lorentzian { sigma: 1.0e-4, tau: 10.0 }],
                    shared: vec![Shared { group: "g".into(), fraction: 0.5, seed: 1 }],
                    ..every_kind(3)
                },
            );
        },
        "members must list the same terms",
    );
    refused(
        &|s| {
            for (n, seed) in [(0, 1), (1, 2)] {
                s.array.tower_noise.insert(
                    n,
                    NoiseSpec {
                        shared: vec![Shared { group: "g".into(), fraction: 0.5, seed }],
                        ..every_kind(2)
                    },
                );
            }
        },
        "share one seed",
    );
    refused(
        &with_colour((0..9).map(|k| power(1.0, Some(1e-3 / f64::from(k + 1)), Some(0.2))).collect()),
        "OU terms",
    );
    // The mended specs are accepted.
    let mut mended = dev::void();
    mended.array.tower_noise.insert(
        0,
        NoiseSpec { shared: vec![Shared { group: "g".into(), fraction: 0.5, seed: 1 }], ..every_kind(2) },
    );
    mended.array.tower_noise.insert(
        1,
        NoiseSpec { shared: vec![Shared { group: "g".into(), fraction: 0.5, seed: 1 }], ..every_kind(3) },
    );
    mended.array.noise = Some(NoiseSpec {
        colour: vec![power(1.0, Some(1e-3), Some(0.2)), power(1.5, Some(1e-3), Some(0.1))],
        ..every_kind(1)
    });
    assert_eq!(mended.validate(), Ok(()));
    let _: TowerSpec = mended.array.towers[0].clone();
}

/// Criterion (review finding 1 of PR 380), written before the fix was measured: a short term keeps
/// its variance wherever the shot falls in a leaf. A Lorentzian of σ = 1 and τ = 1 ms (and one of
/// τ = 10 ms) read every 2 s, 200 000 shots, on the grid of the cycle and 0.7 ms off it and with
/// a 1.46 s cycle off every grid: the mean of `phase²` is within 1.2 % of 1 (four standard errors
/// of a variance from 2×10⁵ draws, `4·√(2/n) = 1.3 %`, less a margin; the bias the leaf rule
/// allows is 3.3×10⁻⁴). Before the fix the off-grid values were 0.60, 0.92 and 0.75.
/// Mutant: `LEAF_PER_TAU` taken out (the leaf set from the cycle alone) makes the first off-grid
/// case read 0.60 and fail this bar.
#[test]
fn a_short_term_keeps_its_variance_off_the_grid() {
    for (tau, cycle, offset) in
        [(1.0e-3, 2.0, 0.0), (1.0e-3, 2.0, 0.7e-3), (1.0e-2, 2.0, 0.7e-3), (1.0e-3, 1.46, 0.0)]
    {
        let spec =
            NoiseSpec { seed: 8, colour: vec![Psd::Lorentzian { sigma: 1.0, tau }], ..NoiseSpec::default() };
        let tower = cav_sim::noise::TowerNoise::compile(0, &spec, cycle, cycle).unwrap();
        let n = 200_000u64;
        let mut sweep = tower.sweep();
        let variance = (0..n)
            .map(|k| {
                let t = Time::from_periods(k as i64, cycle) + offset;
                let v = tower.phase_with(&mut sweep, k, t);
                v * v
            })
            .sum::<f64>()
            / n as f64;
        assert!(
            (variance - 1.0).abs() < 0.012,
            "tau {tau}, cycle {cycle}, offset {offset}: variance {variance}"
        );
    }
}

/// Criterion (review finding 2 of PR 380): a periodic drift is exact at year 29. A drift of
/// scale 1 mrad and law `Periodic` at 0.5 Hz (the period 2 s divides the span, 2²⁰ s, so a time
/// a whole number of spans later has the same phase): the value at `Time::new(872, x)` equals the
/// value at `Time::new(0, x)` within 1e-15 (the drift's own rounding), for ten offsets. Mutant:
/// the law read through `readout.seconds()` (an `f64` 1.2e-7 s coarse at 9e8 s) misses by more
/// than 1e-11 at its worst of the ten offsets (it varies from 2e-13 to 6e-11 with where the `f64` rounding falls). The control's bar was first written as 1e-10 per offset from an estimate, measured lower, and changed to the worst of ten at 1e-11: the property bar, 1e-15, is unchanged.
#[test]
fn a_periodic_drift_is_exact_at_year_twenty_nine() {
    let spec = NoiseSpec {
        drift: Some(Drift { scale: 1.0e-3, law: TimeFunction::Periodic { frequency: 0.5, phase: 20.0 } }),
        ..NoiseSpec::default()
    };
    let tower = cav_sim::noise::TowerNoise::compile(0, &spec, 2.0, 2.0).unwrap();
    let mut worst_miss = 0.0f64;
    for k in 0..10 {
        let x = 100.0 + 0.1234567 * f64::from(k) + 2f64.powi(-20);
        let (early, late) = (tower.phase(0, Time::new(0, x)), tower.phase(0, Time::new(872, x)));
        assert!((early - late).abs() < 1.0e-15, "offset {x}: {early} against {late}");
        // The mutant's value, written out: the law at `f64` seconds.
        let seconds = Time::new(872, x).seconds();
        let through_f64 = 1.0e-3 * cav_core::trig::cos_turns(0.5 * seconds + 20.0 / 360.0);
        worst_miss = worst_miss.max((through_f64 - late).abs());
    }
    assert!(worst_miss > 1.0e-11, "control: the f64 route misses somewhere: {worst_miss}");
}

/// Criterion, written before measuring: a scene that sets no per-tower noise costs nothing per
/// tower (the undo history holds whole scenes, a thousand towers each, and the memory test
/// `slow_the_undo_history_is_bounded_by_bytes` has about 30 bytes a tower to spare): a tower is
/// no larger than it was before the noise work (`TOWER_BYTES`, measured on `origin/main`), and
/// noise set on some towers is held beside them and checked against the tower count. Control
/// (mutant): an `Option<NoiseSpec>` field on `TowerSpec` is hundreds of bytes and fails the size.
#[test]
fn a_scene_without_tower_noise_costs_nothing_per_tower() {
    const TOWER_BYTES: usize = 392;
    let size = std::mem::size_of::<cav_sim::TowerSpec>();
    eprintln!("TowerSpec is {size} bytes; NoiseSpec is {}", std::mem::size_of::<NoiseSpec>());
    assert!(size <= TOWER_BYTES, "a tower is {size} bytes");

    let mut scene = dev::void();
    let json = serde_json::to_value(&scene.array).unwrap();
    assert!(json.get("tower_noise").is_none(), "an empty map is not written");
    scene.array.tower_noise.insert(1, NoiseSpec { seed: 3, white: Some(1.0e-4), ..NoiseSpec::default() });
    assert_eq!(scene.validate(), Ok(()));
    let back: cav_sim::SceneSpec = serde_json::from_value(serde_json::to_value(&scene).unwrap()).unwrap();
    assert_eq!(back.array.tower_noise, scene.array.tower_noise);
    // A number that names no tower is refused, naming it.
    let n = scene.array.towers.len();
    scene.array.tower_noise.insert(n, NoiseSpec::default());
    let why = scene.validate().unwrap_err().to_string();
    assert!(why.contains(&format!("array.tower_noise.{n}")) && why.contains("no tower"), "{why}");
}
