//! Carlton and McCabe's closed form and their Fig. 3 (TASK-S12-07; `docs/slices/S12.md` rows C2, C3
//! and O2; the oracle row C1 is `oracle/tests/carlton.rs`). arXiv:2308.10731, Eq. 13 and Fig. 3.
//!
//! The paper's far-field result for a point mass `M` at horizontal distance `D` and height `h` above
//! the lower interferometer's launch point, with the interferometers `Δr` apart, is
//!
//! ```text
//! ΔΦ ≃ −n k T² G M Δr (D² − 2h²) / (D² + h²)^{5/2}                     (Eq. 13)
//! ```
//!
//! (`n k` = 9.0017e9 rad m⁻¹, T = 0.73 s, Δr = 5 m: `n k T² G Δr` = 1.6008 rad m³ kg⁻¹.) It treats
//! the atoms as a point at the launch height. They are not: the arms climb several metres, so the
//! gradient is read at the height the arms spend the flight at. [`arm_height`] is that height,
//! derived from the arms (not fitted): to first order in the arms' separation `s(t)` a
//! gradiometer's phase is `scale · Δr · ∫ s(t) V″(z̄(t)) dt`, so the gradient is read at the
//! separation-weighted mean of the arms' mean height `z̄`, plus half the interferometers' gap. The
//! refined Eq. 13 is Eq. 13 with `h` replaced by `h − arm_height()`.
//!
//! # Criteria, written before measuring (the brief's, with what the measurement changed)
//!
//! | | Property | Pass | Control arm (must fail the pass criterion) |
//! |---|---|---|---|
//! | C2a | far-field slope | local log-slope of the peak of a 3 t pass at `h = 12 m` in [−3.1, −2.9] for D ≥ 150 m | a slope law of −2.5 misses it |
//! | C2b | the near slopes | at 40, 60, 80 m within 0.05 of the slope of Eq. 13 | the brief's literal Eq. 13 (`h` not shifted) **misses** by 0.52, 0.22, 0.12 (measured; see below) |
//! | C3 | Fig. 3's five | peak \|ΔΦ\| inside O2's bands; foyer positive, car negative | the interferometer sign swapped fails the signs; each mass ×100 leaves its band. **Measured: stairs, lift and foyer are inside; the car (0.3154 against [0.02, 0.3]) and the rodents (rms ≈ 509 µrad against [20, 100]) miss**, kept as ignored tests |
//!
//! **C2b as the brief wrote it misses**, so it is recorded and not moved: the engine's local slope at
//! D = 40, 60, 80 m is −2.667, −2.850, −2.915 against the literal Eq. 13's −2.148, −2.634, −2.796
//! (`the_literal_eq_13_slopes_at_40_60_80_m`, ignored, keeps the brief's wording and its failure).
//! The cause is not the engine: Eq. 13's `h` is the source's height above the atoms, and the atoms
//! are ≈ 4.7 m above the launch point on average (derived below), which moves the zero of Eq. 13 and
//! its slope at 40 m by 0.5. With that one derived shift the same slopes are −2.694, −2.865, −2.924,
//! within 0.03 of the engine's, which is the gate here (`..._refined_eq_13`).

use cav_core::cadence::unit;
use cav_core::forward::Instrument;
use cav_sim::read::signal_at;
use cav_sim::{BodySpec, Motion, SceneSpec, SignSpec, TowerSpec, dev};

/// The tower's base is the origin; every trajectory is in the scene's frame (x east, y north, z up,
/// metres), the geometry of `docs/slices/S12.md` §2.1.
const TOWER: [f64; 3] = [0.0, 0.0, 0.0];
/// `n k T² G Δr`, rad m³ kg⁻¹: Eq. 13's constant for AION-10's defaults (S12.md §2.4's 1.6008).
fn constant() -> f64 {
    let i = Instrument::aion10();
    let k = i.kicks * std::f64::consts::TAU / i.wavelength;
    k * i.half_sequence * i.half_sequence * i.big_g * i.ifo_separation
}

/// Eq. 13's phase for `mass` kilograms at `d`, `h` metres, radians, with the height `h` as it is
/// written (the atoms taken at the launch point).
fn eq13(mass: f64, d: f64, h: f64) -> f64 {
    -constant() * mass * (d * d - 2.0 * h * h) / (d * d + h * h).powf(2.5)
}

/// The height, metres above the lower launch point, at which the arms read the gradient: the mean
/// height of the arms weighted by their separation, plus half the interferometers' gap. Derived
/// from the arms' flight (see the module's note), by the midpoint rule on 200,000 panels.
fn arm_height() -> f64 {
    let instrument = Instrument::aion10();
    let [lower, upper] = instrument.arms();
    let flight = instrument.flight_time();
    let n = 200_000;
    let (mut weight, mut weighted) = (0.0, 0.0);
    for i in 0..n {
        let tau = (f64::from(i) + 0.5) * flight / f64::from(n);
        let (a, b) = (lower.rise(tau), upper.rise(tau));
        weight += b - a;
        weighted += (b - a) * 0.5 * (a + b);
    }
    weighted / weight + 0.5 * instrument.ifo_separation
}

/// The slope `d ln|Eq. 13| / d ln D` at `d` for a source `h` above the atoms (analytic).
fn eq13_slope(d: f64, h: f64) -> f64 {
    2.0 * d * d / (d * d - 2.0 * h * h) - 5.0 * d * d / (d * d + h * h)
}

/// A scene of one tower and these bodies, `duration` seconds, the sign as given.
fn scene(bodies: Vec<BodySpec>, duration: f64, sign: SignSpec) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", TOWER)];
    scene.array.instrument.sign = sign;
    scene.duration = duration;
    scene.bodies = bodies;
    assert_eq!(scene.validate(), Ok(()));
    scene
}

/// One mass walking the waypoints at the speeds of each leg (m/s), as one `Pass` body a leg, each
/// there from the moment its leg starts to the moment it ends. With `rests` the first leg's body
/// is there from the start of the scene at its starting point and the last leg's stays at its end
/// (a lift that waits at the bottom and at the top); otherwise the mass exists only for the trip.
/// Returns the bodies and the time the trip ends, seconds.
fn walk(
    label: &str,
    mass: f64,
    points: &[[f64; 3]],
    speeds: &[f64],
    start: f64,
    rests: bool,
) -> (Vec<BodySpec>, f64) {
    walk_in(label, mass, points, speeds, start, rests, true)
}

/// As [`walk`]; with `windows` false no body has an `appears` or a `vanishes`, so every leg's mass
/// is there for the whole scene: the broken chain that the controls of C3 must see.
fn walk_in(
    label: &str,
    mass: f64,
    points: &[[f64; 3]],
    speeds: &[f64],
    start: f64,
    rests: bool,
    windows: bool,
) -> (Vec<BodySpec>, f64) {
    assert_eq!(points.len(), speeds.len() + 1);
    let mut bodies = Vec::new();
    let mut now = start;
    for (leg, speed) in speeds.iter().enumerate() {
        let (from, to) = (points[leg], points[leg + 1]);
        let length =
            ((to[0] - from[0]).powi(2) + (to[1] - from[1]).powi(2) + (to[2] - from[2]).powi(2)).sqrt();
        let end = now + length / speed;
        let mut body = BodySpec::moving(
            &format!("{label} {leg}"),
            mass,
            Motion::Pass { from, to, start: now, speed: *speed },
        );
        if windows {
            body.appears = if rests && leg == 0 { None } else { Some(now) };
            body.vanishes = if rests && leg + 1 == speeds.len() { None } else { Some(end) };
        }
        bodies.push(body);
        now = end;
    }
    (bodies, now)
}

/// The five representative trajectories of S12.md §2.1 as `(name, bodies, duration)`: 75 kg on the
/// stairs, 1500 kg in the lift, 75 kg in the foyer, 3000 kg on the road, and the rodents (built
/// by [`rodents`]) apart. `mass` scales the stairs, lift, foyer and car by one factor (the control).
fn trajectories(factor: f64) -> Vec<(&'static str, Vec<BodySpec>, f64)> {
    // Stairs: 8 m along x at 1 m/s at z = 0, 15 m up at 0.5 m/s in a column 2.5 m from the axis,
    // 8 m away at 1 m/s at the top.
    let (stairs, end) = walk(
        "stairs",
        75.0 * factor,
        &[[10.5, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 0.0, 15.0], [10.5, 0.0, 15.0]],
        &[1.0, 0.5, 1.0],
        2.0,
        false,
    );
    let stairs_end = end + 2.0;
    // Lift: a shaft 10 m from the axis, from rest at z = 0 to z = 15 m at 2.5 m/s; at rest either side.
    let (lift, end) =
        walk("lift", 1500.0 * factor, &[[10.0, 0.0, 0.0], [10.0, 0.0, 15.0]], &[2.5], 4.0, true);
    let lift_end = end + 4.0;
    // Foyer: a line along x at y = 5 m, z = 12 m, 20 m long, 1 m/s.
    let (foyer, end) =
        walk("foyer", 75.0 * factor, &[[-10.0, 5.0, 12.0], [10.0, 5.0, 12.0]], &[1.0], 2.0, false);
    let foyer_end = end + 2.0;
    // Road: along x at y = 20 m, z = 12 m, ±100 m, 10 m/s.
    let (road, end) =
        walk("car", 3000.0 * factor, &[[-100.0, 20.0, 12.0], [100.0, 20.0, 12.0]], &[10.0], 2.0, false);
    let road_end = end + 2.0;
    vec![
        ("stairs", stairs, stairs_end),
        ("lift", lift, lift_end),
        ("foyer", foyer, foyer_end),
        ("car", road, road_end),
    ]
}

/// The four non-rodent panels of the paper's own Fig. 3 at the geometry read off the plot
/// (`docs/slices/S12.md` §7, TASK-S12-07), 60 s long: lift 1000 kg at D = 10 m rising from z = 0 at
/// 2.5 m/s from t = 20 s to z = 30 m; stairs 100 kg walking in at 1 m/s from D = 21.5 m to a column
/// D = 1.5 m from the axis, climbing 10 m at 0.5 m/s from t = 20 s, and walking out at 1 m/s from t =
/// 40 s; foyer 100 kg at y = 5 m, z = 12 m, at 1 m/s through x = 0 at t = 30 s; car 1000 kg at
/// y = 20 m, z = 12 m, at 10 m/s through x = 0 at t = 30 s.
fn paper_trajectories() -> Vec<(&'static str, Vec<BodySpec>)> {
    let (stairs, _) = walk(
        "stairs",
        100.0,
        &[[21.5, 0.0, 0.0], [1.5, 0.0, 0.0], [1.5, 0.0, 10.0], [21.5, 0.0, 10.0]],
        &[1.0, 0.5, 1.0],
        0.0,
        false,
    );
    let (lift, _) = walk("lift", 1000.0, &[[10.0, 0.0, 0.0], [10.0, 0.0, 30.0]], &[2.5], 20.0, true);
    let (foyer, _) = walk("foyer", 100.0, &[[-30.0, 5.0, 12.0], [30.0, 5.0, 12.0]], &[1.0], 0.0, false);
    let (road, _) = walk("car", 1000.0, &[[-300.0, 20.0, 12.0], [300.0, 20.0, 12.0]], &[10.0], 0.0, false);
    vec![("stairs", stairs), ("lift", lift), ("foyer", foyer), ("car", road)]
}

/// The rodents of S12.md §2.1: `count` masses of 0.25 kg wandering a 10 × 10 m patch centred under
/// the tower at z = −15 m, each on straight legs of 8 s to a new point drawn (keyed by `seed`) in
/// the patch, 96 s in all, at the speed that covers the leg. Returns the bodies, one rodent a
/// `Vec`, and the duration, seconds.
fn rodents(count: u64, seed: u64) -> (Vec<Vec<BodySpec>>, f64) {
    const LEGS: u64 = 12;
    const LEG: f64 = 8.0;
    let point = |rodent: u64, index: u64| {
        [10.0 * (unit(seed, 1, rodent, index) - 0.5), 10.0 * (unit(seed, 2, rodent, index) - 0.5), -15.0]
    };
    let mut all = Vec::new();
    for rodent in 0..count {
        let points: Vec<[f64; 3]> = (0..=LEGS).map(|index| point(rodent, index)).collect();
        let speeds: Vec<f64> = points
            .windows(2)
            .map(|leg| {
                ((leg[1][0] - leg[0][0]).powi(2) + (leg[1][1] - leg[0][1]).powi(2)).sqrt().max(0.1) / LEG
            })
            .collect();
        // Legs of exactly 8 s: the Pass speed is the leg's length over 8 s.
        let (bodies, _) = walk(&format!("rodent {rodent}"), 0.25, &points, &speeds, 0.0, true);
        all.push(bodies);
    }
    (all, LEGS as f64 * LEG)
}

/// The gradiometer's series for a scene over readouts every `step` seconds from `from` to `until`.
fn series(scene: &SceneSpec, from: f64, until: f64, step: f64) -> Vec<f64> {
    let n = ((until - from) / step).round() as usize;
    let times: Vec<f64> = (0..=n).map(|i| from + step * i as f64).collect();
    signal_at(scene, times).expect("a signal").gradiometer
}

/// The value of largest magnitude, with its sign.
fn extreme(values: &[f64]) -> f64 {
    values.iter().copied().fold(0.0, |m: f64, v| if v.abs() > m.abs() { v } else { m })
}

/// The peak of a 3 t car passing at distance `d` and `h` = 12 m at 10 m/s, radians (signed): the
/// readouts every 0.04 s across the closest approach (at 30 s; the 1.46 s flight is read out
/// 0.73 s later at its middle).
fn car_peak(d: f64, mass: f64) -> f64 {
    car_peak_at(d, 12.0, mass)
}

/// As [`car_peak`] for a road `h` metres above the lower launch point.
fn car_peak_at(d: f64, h: f64, mass: f64) -> f64 {
    let (bodies, _) = walk("car", mass, &[[-300.0, d, h], [300.0, d, h]], &[10.0], 0.0, false);
    let scene = scene(bodies, 70.0, SignSpec::LowerMinusUpper);
    extreme(&series(&scene, 29.0, 37.0, 0.04))
}

/// The local log-slope `d ln|peak| / d ln D` at `d`, from the peaks at `0.9 d` and `1.1 d`
/// (error O(0.1²) of the third derivative).
fn peak_slope(d: f64) -> f64 {
    peak_slope_at(d, 12.0)
}

/// As [`peak_slope`] for a road `h` metres up.
fn peak_slope_at(d: f64, h: f64) -> f64 {
    let (a, b) = (0.9 * d, 1.1 * d);
    (car_peak_at(b, h, 3000.0).abs().ln() - car_peak_at(a, h, 3000.0).abs().ln()) / (b / a).ln()
}

/// The peak |ΔΦ| of a series, radians.
fn peak(values: &[f64]) -> f64 {
    extreme(values).abs()
}

/// The series of each of S12.md §2.1's four trajectories (factor 1: the masses of the table),
/// every 0.1 s over the trajectory, for the given sign.
fn replay(factor: f64, sign: SignSpec) -> Vec<(&'static str, Vec<f64>)> {
    trajectories(factor)
        .into_iter()
        .map(|(name, bodies, duration)| (name, series(&scene(bodies, duration, sign), 1.5, duration, 0.1)))
        .collect()
}

fn named<'a>(replayed: &'a [(&'static str, Vec<f64>)], name: &str) -> &'a [f64] {
    &replayed.iter().find(|(n, _)| *n == name).expect("a trajectory of that name").1
}

/// C2: a car's peak against distance follows Eq. 13 (with the atoms' height) and tends to −3.
#[test]
fn a_cars_peak_follows_eq_13_with_distance() {
    // The constant is the one S12.md §2.4 quotes: 1.6008 rad m³ kg⁻¹.
    assert!((constant() - 1.6008).abs() < 1.0e-4, "{}", constant());
    // The atoms' height, derived (the module's note): 4.67 m.
    let atoms = arm_height();
    assert!((atoms - 4.669).abs() < 0.005, "{atoms}");

    // The far field: the local slope is in [−3.1, −2.9] from 150 m (measured −2.976, −2.986, −2.997).
    for d in [150.0, 200.0, 400.0, 800.0] {
        let slope = peak_slope(d);
        assert!((-3.1..=-2.9).contains(&slope), "slope at {d} m is {slope}");
        // Control: the same measurement with the road at h = 60 m (Eq. 13's slope at 150 m is then
        // −2.2, its zero having moved out to 85 m) is read by the engine outside the window.
        let wrong = peak_slope_at(d, 60.0);
        if d == 150.0 {
            assert!(!(-3.1..=-2.9).contains(&wrong), "h = 60 m at {d} m reads {wrong}");
        }
    }

    // The near slopes follow the refined Eq. 13 (measured gaps 0.027, 0.015, 0.009), to 0.05.
    let mut gaps = Vec::new();
    for d in [40.0, 60.0, 80.0] {
        let engine = peak_slope(d);
        let refined = eq13_slope(d, 12.0 - atoms);
        let literal = eq13_slope(d, 12.0);
        assert!((engine - refined).abs() < 0.05, "at {d} m: engine {engine}, refined {refined}");
        gaps.push(((engine - literal).abs(), (engine + 3.0).abs()));
        // Control: the slope of Eq. 13 as written (h not shifted) is not the engine's.
        assert!((engine - literal).abs() > 0.05, "at {d} m the literal Eq. 13 already fits ({literal})");
    }
    // Control (the brief's): a slope fixed at −3 misses by at least 0.15 at 40 m. The literal Eq.
    // 13's miss there is the largest of the three (measured 0.52), the fixed law's 0.33.
    assert!(gaps[0].1 >= 0.15, "{:?}", gaps);
    assert!(gaps[0].0 > gaps[1].0 && gaps[1].0 > gaps[2].0, "the miss shrinks with distance: {gaps:?}");

    // The nine distances of the brief: the engine's peak is the refined Eq. 13's within 10 % from
    // 80 m and the sign is Eq. 13's (negative) at every one.
    for d in [30.0, 40.0, 60.0, 80.0, 120.0, 150.0, 200.0, 400.0, 800.0] {
        let engine = car_peak(d, 3000.0);
        assert!(engine < 0.0, "a car at h = 12 m, D = {d} m reads {engine}");
        if d >= 80.0 {
            let refined = eq13(3000.0, d, 12.0 - atoms);
            assert!((engine / refined - 1.0).abs() < 0.10, "D = {d}: {engine} against {refined}");
        }
    }
}

/// The brief's C2 as it was written: the local slope of the engine's peak is Eq. 13's, within 0.05,
/// at 40, 60 and 80 m (Eq. 13's being −2.15, −2.63 and −2.80). It **misses**, by 0.52, 0.22 and 0.12:
/// recorded here and not moved (the module's note says why, and the test above holds the slopes
/// to the refined Eq. 13 instead).
#[test]
#[ignore = "recorded miss of the brief's C2 as written: 0.52, 0.22, 0.12 against 0.05 (S12.md 7, TASK-S12-07)"]
fn the_literal_eq_13_slopes_at_40_60_80_m() {
    for d in [40.0, 60.0, 80.0] {
        let (engine, literal) = (peak_slope(d), eq13_slope(d, 12.0));
        assert!((engine - literal).abs() < 0.05, "at {d} m: engine {engine}, Eq. 13 as written {literal}");
    }
}

/// C3 and the bands of O2 that hold: the stairs, the lift and the foyer at S12.md §2.1's geometry.
#[test]
fn carlton_fig3_replay() {
    let ours = replay(1.0, SignSpec::LowerMinusUpper);
    let (stairs, lift, foyer, car) =
        (named(&ours, "stairs"), named(&ours, "lift"), named(&ours, "foyer"), named(&ours, "car"));
    // O2's bands, radians (measured 2.39, 2.05, 0.156).
    let bands = [("stairs", stairs, 1.0, 12.0), ("lift", lift, 0.5, 3.0), ("foyer", foyer, 0.05, 0.6)];
    for (name, values, low, high) in bands {
        let p = peak(values);
        assert!((low..=high).contains(&p), "{name}: {p} rad is outside [{low}, {high}]");
    }
    // Eq. 13's signs: the foyer (D = 5 m, below √2 h) reads positive and the car (D = 20 m) negative.
    assert!(extreme(foyer) > 0.0, "{}", extreme(foyer));
    assert!(extreme(car) < 0.0, "{}", extreme(car));
    // The car's size is recorded in the ignored test below.

    // The legs are chained: before its first leg appears and after its last has vanished a
    // trajectory reads exactly nothing (the lift, which waits, excepted).
    for (name, values) in [("stairs", stairs), ("foyer", foyer), ("car", car)] {
        let (first, last) = (values[0], values[values.len() - 1]);
        assert!(first.abs() < 1.0e-12 && last.abs() < 1.0e-12, "{name}: {first} before, {last} after");
    }
    // Control: with no `appears` or `vanishes` every leg's mass is there all the time and reads.
    let broken = {
        let (bodies, end) = walk_in(
            "stairs",
            75.0,
            &[[10.5, 0.0, 0.0], [2.5, 0.0, 0.0], [2.5, 0.0, 15.0], [10.5, 0.0, 15.0]],
            &[1.0, 0.5, 1.0],
            2.0,
            false,
            false,
        );
        series(&scene(bodies, end + 2.0, SignSpec::LowerMinusUpper), 1.5, end + 2.0, 0.1)
    };
    assert!(
        broken[0].abs() > 1.0e-3 && broken[broken.len() - 1].abs() > 1.0e-3,
        "{:?}",
        (broken[0], broken[broken.len() - 1])
    );

    // Control 1: the interferometer sign swapped makes the foyer negative and the car positive.
    let swapped = replay(1.0, SignSpec::UpperMinusLower);
    assert!(extreme(named(&swapped, "foyer")) < 0.0 && extreme(named(&swapped, "car")) > 0.0);
    // Control 2: every mass × 100 leaves its band.
    let heavy = replay(100.0, SignSpec::LowerMinusUpper);
    for (name, _, low, high) in bands {
        let p = peak(named(&heavy, name));
        assert!(!(low..=high).contains(&p), "{name} × 100 is still in its band: {p}");
    }
}

/// O2's car band, [0.02, 0.3] rad for 3 t. It **misses**: 0.3154. The paper's own figure has 1000 kg
/// at −0.105 (read off; the engine's −0.1051 below), and 3 × 0.105 = 0.315 is the same number; the
/// band's upper edge came from a hand estimate of Eq. 13 (0.078, the far-field value) that the near
/// field overturns. For S12's builder of O2 to settle, with the bands' tightening rule.
#[test]
#[ignore = "recorded miss of O2's car band: 0.3154 rad against [0.02, 0.3] (S12.md 7, TASK-S12-07)"]
fn the_cars_peak_is_in_o2s_band() {
    let ours = replay(1.0, SignSpec::LowerMinusUpper);
    let p = peak(named(&ours, "car"));
    assert!((0.02..=0.3).contains(&p), "{p}");
}

/// What read off Fig. 3 (arXiv:2308.10731, p. 6; the figure is a vector graphic, read at 500 dpi against
/// its axes' ticks, error ±2 pixels of 925 pixels per 0.1 rad for the foyer and 205 pixels per 0.1 rad for
/// the car: ±1–2 %) gives for the paper's own panels, set up by `paper_trajectories`.
const FIG3_FOYER_PEAK: f64 = 0.2108;
const FIG3_CAR_PEAK: f64 = -0.1054;
/// The stairs' extremes, read to ±0.1 rad but with the column's distance (read off the D panel as
/// 1.5 ± 0.2 m) setting how sharp the extreme is.
const FIG3_STAIRS_MIN: f64 = -6.1;
const FIG3_STAIRS_MAX: f64 = 2.67;
/// The lift's dip (−1.31) and its overshoot (+0.29), ±0.03 rad.
const FIG3_LIFT_MIN: f64 = -1.31;
const FIG3_LIFT_MAX: f64 = 0.29;

/// The paper's own Fig. 3, at its own masses and the geometry read off it: the foyer and the car
/// within 5 % of the figure (they are 1.5 % and 0.3 % off), the stairs and the lift's extremes within
/// 20 % and 10 %; the lift's rest value, which does not match, is recorded in S12.md §7, not gated.
#[test]
fn fig3_at_the_papers_own_masses() {
    let run = |sign: SignSpec| -> Vec<(&'static str, Vec<f64>)> {
        paper_trajectories()
            .into_iter()
            .map(|(name, bodies)| (name, series(&scene(bodies, 60.0, sign), 1.5, 60.0, 0.1)))
            .collect()
    };
    let ours = run(SignSpec::LowerMinusUpper);
    let within =
        |value: f64, reference: f64, fraction: f64| ((value - reference) / reference).abs() <= fraction;
    let (foyer, car) = (extreme(named(&ours, "foyer")), extreme(named(&ours, "car")));
    assert!(within(foyer, FIG3_FOYER_PEAK, 0.05), "foyer {foyer} against {FIG3_FOYER_PEAK}");
    assert!(within(car, FIG3_CAR_PEAK, 0.05), "car {car} against {FIG3_CAR_PEAK}");
    let (stairs, lift) = (named(&ours, "stairs"), named(&ours, "lift"));
    let low = |v: &[f64]| v.iter().copied().fold(f64::MAX, f64::min);
    let high = |v: &[f64]| v.iter().copied().fold(f64::MIN, f64::max);
    assert!(within(low(stairs), FIG3_STAIRS_MIN, 0.20), "stairs min {}", low(stairs));
    assert!(within(high(stairs), FIG3_STAIRS_MAX, 0.20), "stairs max {}", high(stairs));
    assert!(within(low(lift), FIG3_LIFT_MIN, 0.10), "lift min {}", low(lift));
    assert!(within(high(lift), FIG3_LIFT_MAX, 0.10), "lift max {}", high(lift));
    // The lift's rest value is the one that misses: read off as −1.03, the engine gives −0.60.
    println!("lift at rest: engine {:.3}, read off −1.03", lift[0]);

    // Control: the interferometer sign swapped fails every one of the foyer and the car.
    let swapped = run(SignSpec::UpperMinusLower);
    assert!(!within(extreme(named(&swapped, "foyer")), FIG3_FOYER_PEAK, 0.05));
    assert!(!within(extreme(named(&swapped, "car")), FIG3_CAR_PEAK, 0.05));
    // Control: the foyer's mass 20 % up leaves the 5 % window.
    let heavy = {
        let (bodies, _) = walk("foyer", 120.0, &[[-30.0, 5.0, 12.0], [30.0, 5.0, 12.0]], &[1.0], 0.0, false);
        extreme(&series(&scene(bodies, 60.0, SignSpec::LowerMinusUpper), 1.5, 60.0, 0.1))
    };
    assert!(!within(heavy, FIG3_FOYER_PEAK, 0.05), "{heavy}");
    // The lift at rest is the one value that misses the figure (−1.03); this is a regression pin on
    // the engine's own number (−0.597), not agreement with the paper.
    assert!((lift[0] + 0.597).abs() < 0.01, "{}", lift[0]);
}

/// The rodents at S12.md §2.1's patch: five of 0.25 kg wandering 10 × 10 m centred under the tower
/// at z = −15 m, 96 s. O2 asks the rodents' statistic (default: the rms of the five-rodent series)
/// in [20, 100] µrad. It **misses**: the rms is about 509 µrad, the series being nearly constant
/// (a rodent under the tower is at D < 7 m, where Eq. 13 is flat in D: 110 µrad each, with ripples
/// of 16 µrad). The paper's rodents are at D ≈ 10–12 m (Fig. 3's D panel, 40 µrad each, 250 µrad
/// in all): its "O(50) µrad ripples" are a different geometry from the default patch.
#[test]
#[ignore = "recorded miss of O2's rodent band: rms about 509 µrad against [20, 100] (S12.md 7, TASK-S12-07)"]
fn the_rodents_statistic_is_in_o2s_band() {
    let (all, duration) = rodents(5, 1);
    let bodies: Vec<BodySpec> = all.into_iter().flatten().collect();
    let s = series(&scene(bodies, duration, SignSpec::LowerMinusUpper), 2.0, duration, 2.0);
    let rms = (s.iter().map(|v| v * v).sum::<f64>() / s.len() as f64).sqrt();
    assert!((20.0e-6..=100.0e-6).contains(&rms), "{rms}");
}

/// The rodents as they stand: each reads what Eq. 13 refined says for its place (within 10 %), the
/// five add (the sum is the sum of the five alone, to rounding), and each is of the order of the
/// paper's "O(50) µrad" (here 110 µrad: between 50 and 200).
#[test]
fn the_rodents_follow_the_closed_form() {
    let (all, duration) = rodents(5, 1);
    let atoms = arm_height();
    // One rodent at rest at a point of the patch against Eq. 13 refined.
    for (x, y) in [(0.0f64, 0.0f64), (3.0, 0.0), (0.0, 5.0), (4.0, 4.0)] {
        let d = x.hypot(y);
        let rodent = BodySpec::point("rodent", 0.25, [x, y, -15.0]);
        let reading = series(&scene(vec![rodent], 20.0, SignSpec::LowerMinusUpper), 10.0, 10.0, 1.0)[0];
        let closed = eq13(0.25, d, -15.0 - atoms);
        assert!((reading / closed - 1.0).abs() < 0.10, "D = {d}: {reading} against {closed}");
    }
    // The five of the run: the sum is the five alone added.
    let mut sum: Vec<f64> = Vec::new();
    for rodent in &all {
        let one = series(&scene(rodent.clone(), duration, SignSpec::LowerMinusUpper), 2.0, duration, 2.0);
        assert!((50.0e-6..=200.0e-6).contains(&peak(&one)), "{}", peak(&one));
        sum.resize(one.len(), 0.0);
        for (total, v) in sum.iter_mut().zip(&one) {
            *total += v;
        }
    }
    let bodies: Vec<BodySpec> = all.into_iter().flatten().collect();
    let together = series(&scene(bodies, duration, SignSpec::LowerMinusUpper), 2.0, duration, 2.0);
    let worst = together.iter().zip(&sum).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(worst < 1.0e-9, "{worst}");
    // Control: the phase is linear in the mass, so doubling it doubles the reading (a nonlinearity
    // or a mass left out would show).
    let one = series(
        &scene(vec![BodySpec::point("r", 0.5, [3.0, 0.0, -15.0])], 20.0, SignSpec::LowerMinusUpper),
        10.0,
        10.0,
        1.0,
    )[0];
    let half = series(
        &scene(vec![BodySpec::point("r", 0.25, [3.0, 0.0, -15.0])], 20.0, SignSpec::LowerMinusUpper),
        10.0,
        10.0,
        1.0,
    )[0];
    assert!((one / half - 2.0).abs() < 1.0e-9);
}

/// Two collinear legs at one speed are one `Pass`: the join of a chain is exact (the quadrature is
/// cut at the leg's end and nothing is added or lost there). Control: a second leg with the
/// speed 5 % different is not the single pass.
#[test]
fn a_chain_of_collinear_legs_is_one_pass() {
    let line = [[-30.0, 5.0, 12.0], [0.0, 5.0, 12.0], [30.0, 5.0, 12.0]];
    let (chain, _) = walk("chain", 100.0, &line, &[1.0, 1.0], 0.0, false);
    let (single, _) = walk("single", 100.0, &[line[0], line[2]], &[1.0], 0.0, false);
    let read =
        |bodies: Vec<BodySpec>| series(&scene(bodies, 60.0, SignSpec::LowerMinusUpper), 1.5, 60.0, 0.1);
    let (a, b) = (read(chain), read(single));
    let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    assert!(worst < 1.0e-9, "{worst}");
    let (kinked, _) = walk("kinked", 100.0, &line, &[1.0, 1.05], 0.0, false);
    let c = read(kinked);
    let off = a.iter().zip(&c).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    assert!(off > 1.0e-4, "{off}");
}
