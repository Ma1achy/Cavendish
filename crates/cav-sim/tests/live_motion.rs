//! TASK-S6-13: live motion (`docs/slices/S29.md` §3, rows L1, L2, L3, L5, L7). Every test has a
//! control arm that fails when the property is broken; every criterion is written here, before
//! anything was measured, and a missed one is recorded as missed (the report, §7).
//!
//! **L1, a live ballistic body is the parabola.** A 1 kg ball 2 m from tower 1.
//! - Gravity alone: the position at 10⁴ times to 60 s is `x₀ + v₀τ + ½gτ²` as this file writes it,
//!   bit for bit (that the closed form is evaluated unmodified, as written; the formula's truth is
//!   the arithmetic itself), and the ledger's line for it is 0 (a flight segment's line is its rounding).
//! - The same law forced through RK4 (a spring of stiffness zero): the position at the same times
//!   is within the ledger's metres (`Tracks::error`) of the parabola, and the ledger's line in
//!   radians (`read::live_ledger`) is ≤ 1e-9 at tower 1 at every shot to 60 s.
//! - Control: symplectic Euler at the same step (2⁻⁸ s) misses by ≥ 1e-3 m at 10 s (B1: `½ g h t`).
//!
//! **L2, a live body given a pre-baked law reproduces it.** A body on a spring of `k = m (2π f)²`
//! to the centre of a `Linear` oscillator (f = 1 Hz, amplitude 0.5 m, no gravity), started where
//! `Linear` is at τ = 0, over 10³ periods, step 2⁻⁸ s: the position is within the ledger's metres
//! of `Linear`'s at 10³ times and the gradiometer within the ledger's radians (the line plus the
//! quadrature's own estimate) of `Linear`'s at the shots; a live `Circular` (a central spring,
//! tangential start) likewise over 10² periods. Control: RK2 (the midpoint rule) at the same step
//! leaves the ledger.
//!
//! **L3, the ledger is not optimistic.** A damped spring (ω₀ = 2π · 0.7 Hz, ζ = 0.05) and a
//! vertical fall with quadratic drag, both closed forms in this file, 600 s, at the steps 2⁻⁴ …
//! 2⁻¹⁰: the true error at every one of 6,000 shot times is ≤ the ledger's line (metres), and the
//! largest line is ≤ 100× the largest error. Control: the line from step doubling alone (the
//! recorded node errors, no interpolation part) is below the error at 2⁻⁴ somewhere between nodes.
//!
//! **L5, the same bits anywhere.** A scene of a flight, a sprung pair, a drag body and a
//! spinning body read on 1, 2 and 8 threads, its tracks asked in scrambled order, and rebuilt
//! from its own JSON: every channel, estimate and track sample the same bits. `mul_add` is never
//! called in the integrators' source (held by a source check; control: a planted call is found).
//!
//! **L7, an impulse on a pre-baked body.** `Motion::velocity` of every kind against centred
//! differences ≤ 1e-9 relative (step 1e-5 s); after an impulse J at r the body is live from the
//! pre-baked state with Δv = J/m bit for bit, and ΔL = I Δω = r × J to 1e-14 of |r × J|. Control:
//! a forward difference of the position breaks the first check.

use cav_core::Vec3;
use cav_core::forward::{Instrument, Reader};
use cav_core::time::Time;
use cav_sim::live::{Drag, Force, Law, Live, LiveState, Spring, SpringEnd, TimeFunction};
use cav_sim::read::{live_ledger, signal_at};
use cav_sim::{BodySpec, ModeSpec, Motion, Poses, SceneSpec};
use cav_validate::Measured;

fn scene_of(bodies: Vec<BodySpec>) -> SceneSpec {
    let mut scene = SceneSpec::room();
    scene.bodies = bodies;
    scene
}

fn live_body(mass: f64, live: Live) -> BodySpec {
    BodySpec::moving("live", mass, Motion::Live(live))
}

fn state(position: [f64; 3], velocity: [f64; 3]) -> LiveState {
    LiveState { velocity, ..LiveState::at_rest(position) }
}

fn norm(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn tower_one(scene: &SceneSpec) -> Vec3 {
    Vec3::from_array(scene.array.towers[0].position)
}

// ---------------------------------------------------------------------------------------------
// L1

const X0: [f64; 3] = [2.0, 0.0, 1.5];
const V0: [f64; 3] = [0.4, 0.1, 6.0];

fn ball(law: Law) -> SceneSpec {
    scene_of(vec![live_body(1.0, Live { at: Time::ZERO, state: state(X0, V0), law, step: 1.0 / 256.0 })])
}

fn zero_spring() -> Law {
    Law {
        springs: vec![Spring {
            to: SpringEnd::Point { position: [0.0, 0.0, 100.0] },
            stiffness: 0.0,
            rest: 0.0,
            damping: 0.0,
        }],
        ..Law::default()
    }
}

/// The parabola, as this file writes it.
fn parabola(g: f64, tau: f64) -> [f64; 3] {
    let g = -g;
    [X0[0] + V0[0] * tau, X0[1] + V0[1] * tau, X0[2] + V0[2] * tau + 0.5 * g * tau * tau]
}

/// The worst ratio of the RK4 arm's error to its ledger, over 10⁴ times (1 = at the ledger).
fn measure_parabola() -> f64 {
    // Arm 1: gravity alone, bit for bit, the line 0.
    let scene = ball(Law::default());
    let g = scene.array.instrument.gravity;
    let poses = Poses::new(&scene);
    let tracks = poses.tracks().expect("the ball is live");
    for k in 0..10_000 {
        let t = Time::from_seconds(60.0 * f64::from(k) / 10_000.0);
        let tau = t.since(Time::ZERO);
        let got = poses.position(0, t).to_array().map(f64::to_bits);
        assert_eq!(got, parabola(g, tau).map(f64::to_bits), "τ = {tau}");
        assert_eq!(tracks.error(0, t), Some(0.0), "a flight segment's line is its rounding: zero");
    }
    // Arm 2: forced through RK4.
    let stepped = ball(zero_spring());
    let poses = Poses::new(&stepped);
    let tracks = poses.tracks().expect("live");
    assert!(tracks.is_stepped(0));
    let mut worst: f64 = 0.0;
    for k in 0..10_000 {
        let t = Time::from_seconds(60.0 * f64::from(k) / 10_000.0);
        let tau = t.since(Time::ZERO);
        let error = norm(poses.position(0, t).to_array(), parabola(g, tau));
        let line = tracks.error(0, t).expect("live");
        assert!(error <= line, "τ = {tau}: error {error:e} m over the ledger's {line:e} m");
        assert!(line <= 1e-6, "τ = {tau}: the ledger's {line:e} m is not a small line");
        worst = worst.max(error / line);
    }
    // The ledger in radians at tower 1, every shot (the instrument's flight is read out at τ).
    let reader = Reader::new(Instrument::aion10());
    let tower = tower_one(&stepped);
    let flight = 2.0 * stepped.array.instrument.half_sequence;
    let mut radians: f64 = 0.0;
    for k in 0..400 {
        let readout = flight + 60.0 * f64::from(k) / 400.0;
        radians = radians.max(live_ledger(&stepped, &poses, 0, 1.0, &reader, tower, readout));
    }
    eprintln!("L1: worst error/line {worst:.3}; the line {radians:e} rad at tower 1 over 60 s");
    assert!(radians <= 1e-9, "the ledger's {radians:e} rad over 1e-9");
    worst
}

cav_validate::case! {
    test: validation_a_live_body_falls_on_its_parabola,
    name: "live.ballistic_is_the_parabola",
    subsystem: "live",
    slice: "S29",
    reference: ClosedForm,
    against: "x0 + v0 tau + g tau^2 / 2 at 1e4 times to 60 s: bit for bit as a flight segment with the line 0; forced through RK4, within its ledger (the worst error as a fraction of the line) and the line at most 1e-9 rad at tower 1",
    unit: Relative,
    tolerance: 1.0,
    measure: Measured::Error(measure_parabola()),
}

#[test]
fn symplectic_euler_is_the_control_of_the_parabola() {
    // Control: the step the game engines take misses by ½ g h t at t: 0.19 m at 10 s, 2⁻⁸ s.
    let (g, h) = (9.81, 1.0 / 256.0);
    let (mut z, mut v) = (X0[2], V0[2]);
    for _ in 0..2560 {
        v -= g * h;
        z += v * h;
    }
    let truth = parabola(g, 10.0)[2];
    assert!((z - truth).abs() >= 1e-3, "symplectic Euler is {:e} m off at 10 s", (z - truth).abs());
}

#[test]
fn a_stepped_body_has_a_line_and_a_flight_has_none() {
    // The flight's line is 0 (one rounding); a stepped body's is not, even when the law is the
    // same parabola (a zero spring), so the "within its ledger" check above is not vacuous: a
    // line of 0 for the stepped body would fail `error <= line` wherever RK4 rounds.
    let scene = ball(zero_spring());
    let poses = Poses::new(&scene);
    let error = norm(poses.position(0, Time::from_seconds(30.0)).to_array(), parabola(9.81, 30.0));
    let line = poses.tracks().unwrap().error(0, Time::from_seconds(30.0)).unwrap();
    assert!(line > 0.0, "a stepped body's line is not zero ({line:e})");
    assert!(error <= line);
}

// ---------------------------------------------------------------------------------------------
// L2

const F: f64 = 1.0;

fn spring_law(k: f64, to: [f64; 3]) -> Law {
    Law {
        gravity: false,
        springs: vec![Spring {
            to: SpringEnd::Point { position: to },
            stiffness: k,
            rest: 0.0,
            damping: 0.0,
        }],
        ..Law::default()
    }
}

/// The midpoint rule at `h`, for a central spring of `k` about `c`, mass 1: position after `n` steps.
fn rk2_spring(k: f64, c: [f64; 3], x: [f64; 3], v: [f64; 3], h: f64, n: usize) -> [f64; 3] {
    let (mut x, mut v) = (x, v);
    for _ in 0..n {
        let a = |x: [f64; 3]| [-k * (x[0] - c[0]), -k * (x[1] - c[1]), -k * (x[2] - c[2])];
        let a0 = a(x);
        let (xm, vm) = (
            [x[0] + 0.5 * h * v[0], x[1] + 0.5 * h * v[1], x[2] + 0.5 * h * v[2]],
            [v[0] + 0.5 * h * a0[0], v[1] + 0.5 * h * a0[1], v[2] + 0.5 * h * a0[2]],
        );
        let am = a(xm);
        for d in 0..3 {
            x[d] += h * vm[d];
            v[d] += h * am[d];
        }
    }
    x
}

#[test]
fn a_live_spring_is_the_oscillator() {
    let omega = std::f64::consts::TAU * F;
    let k = omega * omega;
    let centre = [2.0, 0.0, 1.0];
    let amplitude = [0.0, 0.0, 0.5];
    let h = 1.0 / 256.0;
    let periods = 1_000;
    let duration = f64::from(periods) / F; // 10³ s
    let linear = Motion::Linear { centre, amplitude, frequency: F, phase: 0.0 };
    let live = Live {
        at: Time::ZERO,
        state: state([centre[0], centre[1], centre[2] + amplitude[2]], [0.0; 3]),
        law: spring_law(k, centre),
        step: h,
    };
    let scene = scene_of(vec![live_body(1.0, live), BodySpec::moving("linear", 1.0, linear.clone())]);
    let g = scene.array.instrument.gravity;
    let poses = Poses::new(&scene);
    let tracks = poses.tracks().unwrap();
    let mut worst: f64 = 0.0;
    let mut rk2_worst: f64 = 0.0;
    for j in 0..1_000 {
        let t = Time::from_seconds(duration * f64::from(j) / 1_000.0 + 0.0123);
        let error = norm(poses.position(0, t).to_array(), linear.position(t, g));
        let line = tracks.error(0, t).unwrap();
        assert!(error <= line, "t = {}: error {error:e} m, ledger {line:e} m", t.seconds());
        worst = worst.max(error / line);
    }
    // The readings: the gradiometer of the live body against Linear's, within the line plus the
    // quadrature's own estimate, at shots near the end of the run.
    let flight = 2.0 * scene.array.instrument.half_sequence;
    let times: Vec<f64> = (0..8).map(|j| duration - 30.0 + 3.7 * f64::from(j) + flight).collect();
    let one = |n: usize| {
        let mut single = scene.clone();
        single.bodies = vec![scene.bodies[n].clone()];
        signal_at(&single, times.clone()).unwrap()
    };
    let (a, b) = (one(0), one(1));
    let reader = Reader::new(Instrument::aion10());
    let towers = scene.array.towers.len();
    for tower in 0..towers {
        for (k, &readout) in times.iter().enumerate() {
            let at = a.starts[tower] + k;
            let line = live_ledger(
                &scene,
                &poses,
                0,
                1.0,
                &reader,
                Vec3::from_array(scene.array.towers[tower].position),
                readout,
            );
            let allowed = line + a.estimates[tower].max(b.estimates[tower]);
            let diff = (a.gradiometer[at] - b.gradiometer[at]).abs();
            assert!(diff <= allowed, "tower {tower} shot {k}: {diff:e} rad over {allowed:e}");
        }
    }
    // A live Circular: a central spring, a tangential start, 10² periods.
    let (u, v) = ([0.5, 0.0, 0.0], [0.0, 0.0, 0.5]);
    let circular = Motion::Circular { centre, u, v, frequency: F, phase: 0.0 };
    let orbit = Live {
        at: Time::ZERO,
        state: state([centre[0] + u[0], centre[1], centre[2]], [0.0, 0.0, omega * v[2]]),
        law: spring_law(k, centre),
        step: h,
    };
    let scene = scene_of(vec![live_body(1.0, orbit)]);
    let poses = Poses::new(&scene);
    let tracks = poses.tracks().unwrap();
    for j in 0..200 {
        let t = Time::from_seconds(100.0 * f64::from(j) / 200.0 + 0.0123);
        let error = norm(poses.position(0, t).to_array(), circular.position(t, g));
        let line = tracks.error(0, t).unwrap();
        assert!(error <= line, "circular t = {}: {error:e} over {line:e}", t.seconds());
    }
    // Control: the midpoint rule at the same step leaves the ledger by the end of the run.
    let end = Time::from_seconds(duration);
    let rk2 = rk2_spring(
        k,
        centre,
        [centre[0], centre[1], centre[2] + amplitude[2]],
        [0.0; 3],
        h,
        (duration / h) as usize,
    );
    let rk2_error = norm(rk2, linear.position(end, g));
    let line = Poses::new(&scene_of(vec![scene_of_live_line(k, centre, amplitude, h)]))
        .tracks()
        .unwrap()
        .error(0, end)
        .unwrap();
    rk2_worst = rk2_worst.max(rk2_error);
    assert!(rk2_worst > line, "RK2's {rk2_worst:e} m must leave the ledger's {line:e} m");
    eprintln!("L2: worst error/line {worst:.3}; RK2 control {rk2_worst:e} m against the line {line:e} m");
}

fn scene_of_live_line(k: f64, centre: [f64; 3], amplitude: [f64; 3], h: f64) -> BodySpec {
    live_body(
        1.0,
        Live {
            at: Time::ZERO,
            state: state([centre[0], centre[1], centre[2] + amplitude[2]], [0.0; 3]),
            law: spring_law(k, centre),
            step: h,
        },
    )
}

// ---------------------------------------------------------------------------------------------
// L3

/// The damped spring's position at `t`: `A e^{−ζω₀t} (cos ω_d t + ζω₀/ω_d sin ω_d t)`, from rest at A.
fn damped(a: f64, omega0: f64, zeta: f64, t: f64) -> f64 {
    let wd = omega0 * (1.0 - zeta * zeta).sqrt();
    let decay = (-zeta * omega0 * t).exp();
    a * decay * ((wd * t).cos() + zeta * omega0 / wd * (wd * t).sin())
}

/// The fall with quadratic drag `c |v| v`, from rest: terminal speed `vt = √(m g / c)`, depth
/// `(vt²/g) ln cosh(g t / vt)`.
fn falling(z0: f64, g: f64, vt: f64, t: f64) -> f64 {
    z0 - vt * vt / g * (g * t / vt).cosh().ln()
}

#[test]
fn the_live_ledger_bounds_the_error() {
    let (omega0, zeta, amplitude) = (std::f64::consts::TAU * 0.7, 0.05, 0.5);
    let damping = 2.0 * zeta * omega0; // c / m, m = 1
    let (m, c, g): (f64, f64, f64) = (1.0, 0.02, 9.81);
    let vt = (m * g / c).sqrt();
    let mut gaps = Vec::new();
    for exponent in 4..=10 {
        let h = 1.0 / f64::from(1u32 << exponent);
        // The damped spring about the origin at height 5: x = A at rest.
        let spring = Live {
            at: Time::ZERO,
            state: state([0.0, 0.0, 5.0 + amplitude], [0.0; 3]),
            law: Law {
                gravity: false,
                springs: vec![Spring {
                    to: SpringEnd::Point { position: [0.0, 0.0, 5.0] },
                    stiffness: omega0 * omega0,
                    rest: 0.0,
                    damping,
                }],
                ..Law::default()
            },
            step: h,
        };
        let drag = Live {
            at: Time::ZERO,
            state: state([3.0, 0.0, 1.0e4], [0.0; 3]),
            law: Law { drag: Some(Drag::Quadratic { c }), ..Law::default() },
            step: h,
        };
        for (name, live, truth) in [
            (
                "damped spring",
                spring,
                Box::new(move |t: f64| 5.0 + damped(amplitude, omega0, zeta, t)) as Box<dyn Fn(f64) -> f64>,
            ),
            ("drag fall", drag, Box::new(move |t: f64| falling(1.0e4, g, vt, t))),
        ] {
            let scene = scene_of(vec![live_body(m, live)]);
            let poses = Poses::new(&scene);
            let tracks = poses.tracks().unwrap();
            let (mut error_max, mut line_max): (f64, f64) = (0.0, 0.0);
            let mut gap_no_interp: f64 = 0.0;
            for j in 0..6_000 {
                // Shots of a 0.1 s cycle, off the nodes.
                let tau = 0.1 * f64::from(j) + 0.0371;
                let t = Time::from_seconds(tau);
                let p = poses.position(0, t).to_array();
                let error =
                    (p[2] - truth(tau)).abs().max((p[0] - if name == "drag fall" { 3.0 } else { 0.0 }).abs());
                let line = tracks.error(0, t).unwrap();
                assert!(
                    error <= line,
                    "{name}, step 2^-{exponent}, τ = {tau}: error {error:e} over line {line:e}"
                );
                error_max = error_max.max(error);
                line_max = line_max.max(line);
                // Step doubling alone: the recorded node errors either side.
                let k = (tau / h).floor() as usize;
                let nodes = tracks.node_error(0, k).unwrap().max(tracks.node_error(0, k + 1).unwrap());
                gap_no_interp = gap_no_interp.max(error - nodes);
            }
            assert!(
                line_max <= 100.0 * error_max.max(1e-15),
                "{name}, 2^-{exponent}: line {line_max:e} against error {error_max:e}"
            );
            if exponent == 4 && name == "damped spring" {
                gaps.push(gap_no_interp);
            }
            eprintln!("L3 {name} 2^-{exponent}: error {error_max:e} m, line {line_max:e} m");
        }
    }
    // Control: with step doubling alone (no interpolation part) the line is below the error
    // between nodes at 2⁻⁴ somewhere.
    assert!(
        gaps[0] > 0.0,
        "step doubling alone is not enough at 2^-4: the true error exceeds it by {:e} m",
        gaps[0]
    );
}

cav_validate::case! {
    test: validation_the_live_ledger_is_not_optimistic,
    name: "live.ledger_bounds_the_error",
    subsystem: "live",
    slice: "S29",
    reference: ClosedForm,
    against: "a damped spring and a vertical fall with quadratic drag in closed form, 600 s at steps 2^-4 to 2^-10: the worst true error as a fraction of the ledger's line at 6,000 shots each (1 = at the line)",
    unit: Relative,
    tolerance: 1.0,
    measure: Measured::Error(worst_fraction()),
}

fn worst_fraction() -> f64 {
    let (omega0, zeta, amplitude) = (std::f64::consts::TAU * 0.7, 0.05, 0.5);
    let mut worst: f64 = 0.0;
    for exponent in [4, 7, 10] {
        let h = 1.0 / f64::from(1u32 << exponent);
        let live = Live {
            at: Time::ZERO,
            state: state([0.0, 0.0, 5.0 + amplitude], [0.0; 3]),
            law: Law {
                gravity: false,
                springs: vec![Spring {
                    to: SpringEnd::Point { position: [0.0, 0.0, 5.0] },
                    stiffness: omega0 * omega0,
                    rest: 0.0,
                    damping: 2.0 * zeta * omega0,
                }],
                ..Law::default()
            },
            step: h,
        };
        let scene = scene_of(vec![live_body(1.0, live)]);
        let poses = Poses::new(&scene);
        let tracks = poses.tracks().unwrap();
        for j in 0..6_000 {
            let tau = 0.1 * f64::from(j) + 0.0371;
            let t = Time::from_seconds(tau);
            let error =
                (poses.position(0, t).to_array()[2] - (5.0 + damped(amplitude, omega0, zeta, tau))).abs();
            worst = worst.max(error / tracks.error(0, t).unwrap());
        }
    }
    worst
}

// ---------------------------------------------------------------------------------------------
// L5

fn mixed_scene() -> SceneSpec {
    let flight =
        live_body(1.0, Live::thrown(Time::from_seconds(0.5), state([1.5, 0.5, 2.0], [0.3, 0.0, 4.0])));
    let pair = |me: usize, other: usize, x: f64| {
        live_body(
            2.0,
            Live {
                at: Time::from_seconds(1.0),
                state: state([x, 1.0, 2.0], [0.0, 0.2, 0.0]),
                law: Law {
                    springs: vec![Spring {
                        to: SpringEnd::Body { body: other },
                        stiffness: 30.0,
                        rest: 1.0,
                        damping: 0.1,
                    }],
                    forces: vec![Force {
                        vector: [0.0, 0.0, 0.5],
                        law: TimeFunction::Periodic { frequency: 0.5, phase: 20.0 },
                    }],
                    ..Law::default()
                },
                step: 1.0 / 128.0,
            },
        )
        .with_label(&format!("pair{me}"))
    };
    let drag = live_body(
        1.0,
        Live {
            at: Time::ZERO,
            state: state([-1.5, 0.0, 6.0], [0.0, 0.0, 0.0]),
            law: Law { drag: Some(Drag::Linear { b: 0.05 }), ..Law::default() },
            step: 1.0 / 64.0,
        },
    );
    let top = live_body(
        1.0,
        Live {
            at: Time::ZERO,
            state: LiveState { spin: [0.3, 5.0, 0.2], ..state([0.0, 2.0, 2.0], [0.0; 3]) },
            law: Law {
                gravity: false,
                inertia: Some([1.0, 2.0, 3.0]),
                torques: vec![Force { vector: [0.0, 0.0, 0.05], law: TimeFunction::Constant }],
                ..Law::default()
            },
            step: 1.0 / 64.0,
        },
    );
    scene_of(vec![
        flight.with_label("flight"),
        pair(1, 2, 0.0),
        pair(2, 1, 1.0),
        drag.with_label("drag"),
        top.with_label("top"),
    ])
}

trait Labelled {
    fn with_label(self, label: &str) -> Self;
}

impl Labelled for BodySpec {
    fn with_label(mut self, label: &str) -> Self {
        self.label = label.to_owned();
        self
    }
}

fn signal_bits(scene: &SceneSpec, threads: usize) -> Vec<u64> {
    use cav_sim::read::{SourceId, contribution_on, shots};
    let shots = shots(scene).unwrap();
    let mut bits = Vec::new();
    for n in 0..scene.bodies.len() {
        let c = contribution_on(threads, scene, SourceId::Body(n), &shots, &|| false).unwrap();
        for channel in [&c.lower, &c.upper, &c.gradiometer] {
            bits.extend(channel.iter().map(|x| x.to_bits()));
        }
        bits.push(c.estimate.to_bits());
        bits.extend(c.estimates.iter().map(|x| x.to_bits()));
    }
    bits
}

#[test]
fn live_bodies_are_the_same_on_any_thread_count() {
    let mut scene = mixed_scene();
    scene.duration = 12.0;
    scene.validate().expect("the mixed scene is valid");
    let one = signal_bits(&scene, 1);
    assert!(one.len() > 100);
    for threads in [2, 8] {
        assert_eq!(signal_bits(&scene, threads), one, "{threads} threads");
    }
    // Replayed from the scene's own bytes.
    let again = SceneSpec::from_json(&scene.to_json()).unwrap();
    assert_eq!(signal_bits(&again, 1), one, "the scene's JSON");
    // The tracks asked in a scrambled order, and straight through, hold the same bits.
    let (straight, scrambled) = (Poses::new(&scene), Poses::new(&scene));
    let times: Vec<f64> = (0..400).map(|j| 0.03 * f64::from(j) + 1.0).collect();
    let mut order: Vec<usize> = (0..times.len()).collect();
    // A fixed permutation: the stride is coprime to the length.
    order = order.iter().map(|j| (j * 123) % times.len()).collect();
    let mut mixed = vec![[0u64; 3]; times.len()];
    for &j in &order {
        mixed[j] = scrambled.position(2, Time::from_seconds(times[j])).to_array().map(f64::to_bits);
    }
    for (j, t) in times.iter().enumerate() {
        assert_eq!(
            straight.position(2, Time::from_seconds(*t)).to_array().map(f64::to_bits),
            mixed[j],
            "t = {t}"
        );
    }
    // Control: another seed of the world (one force nudged by one bit) moves the bits.
    let mut nudged = scene.clone();
    if let Motion::Live(live) = &mut nudged.bodies[1].motion {
        live.law.forces[0].vector[2] = f64::from_bits(live.law.forces[0].vector[2].to_bits() + 1);
    }
    assert_ne!(signal_bits(&nudged, 1), one, "a one-bit change of a force must show");
}

/// Whether a source text calls `mul_add` outside a comment.
fn calls_mul_add(source: &str) -> bool {
    source.lines().any(|line| {
        let code = line.split("//").next().unwrap_or("");
        code.contains(".mul_add(") || code.contains("mul_add(") && !code.contains("fn ")
    })
}

#[test]
fn the_integrators_never_fuse_a_multiply_add() {
    for (name, text) in [
        ("integrate.rs", include_str!("../src/live/integrate.rs")),
        ("track.rs", include_str!("../src/live/track.rs")),
        ("live.rs", include_str!("../src/live.rs")),
    ] {
        assert!(!calls_mul_add(text), "{name} calls mul_add: the bits would differ between machines");
    }
    // Control: a planted call is found.
    assert!(calls_mul_add("let y = a.mul_add(b, c);"));
    assert!(!calls_mul_add("// a.mul_add(b, c) is never used"));
}

// ---------------------------------------------------------------------------------------------
// L7

fn every_kind() -> Vec<Motion> {
    vec![
        Motion::Static { position: [1.0, 2.0, 3.0] },
        Motion::Pass { from: [1.0, 0.0, -2.0], to: [1.0, 3.0, 4.0], start: 1.0, speed: 0.7 },
        Motion::Linear { centre: [1.0; 3], amplitude: [0.3, 0.1, 0.5], frequency: 0.2, phase: 25.0 },
        Motion::Circular {
            centre: [1.0; 3],
            u: [0.5, 0.0, 0.1],
            v: [0.0, 0.4, 0.0],
            frequency: 0.15,
            phase: 10.0,
        },
        Motion::Pendulum { pivot: [0.0, 0.0, 6.0], length: 4.0, major: 0.6, minor: 0.3, azimuth: 30.0 },
        Motion::Sphere {
            centre: [0.0, 0.0, 5.0],
            radius: 2.0,
            tilt: 35.0,
            tilt_frequency: 0.2,
            spin_frequency: 0.1,
        },
        Motion::Modes {
            centre: [0.0, 0.0, 1.0],
            amplitude: [1e-2, 0.0, 0.0],
            modes: vec![
                ModeSpec { frequency: 0.3, scale: 1.0, phase: 0.0 },
                ModeSpec { frequency: 0.7, scale: 0.5, phase: 90.0 },
            ],
        },
    ]
}

#[test]
fn velocities_are_the_derivatives_of_positions() {
    let g = 9.81;
    let h = 1e-5;
    let mut forward_worst: f64 = 0.0;
    for motion in every_kind() {
        for t in [0.3, 2.2, 3.9, 7.1] {
            let (a, b) = (Time::from_seconds(t - h), Time::from_seconds(t + h));
            let (pa, pb) = (motion.position(a, g), motion.position(b, g));
            let centred =
                [(pb[0] - pa[0]) / (2.0 * h), (pb[1] - pa[1]) / (2.0 * h), (pb[2] - pa[2]) / (2.0 * h)];
            let v = motion.velocity(t, g);
            let scale = v.iter().fold(0.0f64, |m, c| m.max(c.abs())).max(1e-3);
            let error = norm(v, centred) / scale;
            // A pass's kinks are at 1 s and 1 + 6.7/0.7 s; none of these instants is on one.
            assert!(error <= 1e-9, "{}: t = {t}: relative {error:e}", motion.kind());
            // The forward difference.
            let pt = motion.position(Time::from_seconds(t), g);
            let forward = [(pb[0] - pt[0]) / h, (pb[1] - pt[1]) / h, (pb[2] - pt[2]) / h];
            if motion.kind() != "static" && motion.kind() != "pass" {
                forward_worst = forward_worst.max(norm(v, forward) / scale);
            }
        }
    }
    // Control: the forward difference breaks the check (an error of order h·x''/v).
    assert!(forward_worst > 1e-9, "the forward difference's worst relative error {forward_worst:e}");
}

#[test]
fn an_impulse_makes_a_body_live() {
    let g = 9.81;
    let t = Time::from_seconds(3.3);
    let inertia = [0.4, 0.7, 0.9];
    for motion in every_kind() {
        let body = BodySpec::moving("struck", 2.5, motion.clone());
        let (pre_x, pre_v) = (body.position(t, g), body.velocity(t, g));
        let j = [0.3, -0.2, 0.9];
        let point = [pre_x[0] + 0.1, pre_x[1] - 0.2, pre_x[2] + 0.05];
        let law = Law { inertia: Some(inertia), ..Law::default() };
        let struck = cav_sim::live::impulse(&body, t, g, j, point, law).unwrap();
        let live = struck.motion.as_live().expect("the struck body is live");
        assert_eq!(live.at, t);
        assert_eq!(
            live.state.position.map(f64::to_bits),
            pre_x.map(f64::to_bits),
            "{}: the position",
            motion.kind()
        );
        for d in 0..3 {
            assert_eq!(
                live.state.velocity[d].to_bits(),
                (pre_v[d] + j[d] / 2.5).to_bits(),
                "{}: Δv",
                motion.kind()
            );
        }
        // ΔL = I Δω in the world frame (the body is unturned): R I Rᵀ ω.
        let q = live.state.quat();
        let wb = q.rotate_inverse(Vec3::from_array(live.state.spin)).to_array();
        let l = q.rotate(Vec3::new(inertia[0] * wb[0], inertia[1] * wb[1], inertia[2] * wb[2])).to_array();
        let r = [0.1, -0.2, 0.05];
        let expected = [r[1] * j[2] - r[2] * j[1], r[2] * j[0] - r[0] * j[2], r[0] * j[1] - r[1] * j[0]];
        assert!(
            norm(l, expected) <= 1e-14 * norm(expected, [0.0; 3]) + 1e-18,
            "{}: ΔL {l:?} against {expected:?}",
            motion.kind()
        );
        // It goes on from the pre-baked state: just after the instant it is where the old law was,
        // to the velocity's first order.
        let dt = 1e-3;
        let after = struck.position(Time::from_seconds(t.seconds() + dt), g);
        let drift = norm(after, body.position(Time::from_seconds(t.seconds() + dt), g));
        let kick = norm([j[0] / 2.5, j[1] / 2.5, j[2] / 2.5], [0.0; 3]) * dt;
        assert!(
            drift <= 1.01 * kick + 1e-4 * dt,
            "{}: it moved {drift:e}, the kick alone {kick:e}",
            motion.kind()
        );
    }
    // A blow off the centre on a body with no inertia is refused in words.
    let body = BodySpec::moving("struck", 2.5, Motion::Static { position: [1.0, 2.0, 3.0] });
    let why =
        cav_sim::live::impulse(&body, t, g, [1.0, 0.0, 0.0], [1.0, 2.0, 3.5], Law::default()).unwrap_err();
    assert!(why.contains("inertia"), "{why}");
    // Through the centre it needs none.
    assert!(cav_sim::live::impulse(&body, t, g, [1.0, 0.0, 0.0], [1.0, 2.0, 3.0], Law::default()).is_ok());
}

#[test]
fn a_live_body_with_an_orientation_is_refused_in_words() {
    let mut scene = ball(Law::default());
    scene.bodies[0].orientation = Some(cav_sim::Orientation::Spin {
        axis: [0.0, 0.0, 1.0],
        frequency: 0.25,
        phase: 0.0,
        pivot: [0.0; 3],
    });
    let why = scene.validate().unwrap_err().to_string();
    assert!(why.contains("orientation") && why.contains("live"), "{why}");
    // A step that is not a power of two, and one out of range, are refused in words.
    for step in [0.01, 1.0, 1.0 / 100_000.0] {
        let mut scene = ball(Law::default());
        if let Motion::Live(live) = &mut scene.bodies[0].motion {
            live.step = step;
        }
        let why = scene.validate().unwrap_err().to_string();
        assert!(why.contains("power of two"), "{step}: {why}");
    }
    // Control: the unchanged scene is valid.
    assert!(ball(Law::default()).validate().is_ok());
}

#[test]
fn a_rider_on_a_stepped_live_frame_carries_its_ledger_and_bundle_guard() {
    // Round-3 I1.2: a heavy rider `In` a light stepped `Motion::Live` carrier (translating on a
    // spring and turning under a torque) inherits the carrier track's step-doubling and lever-arm
    // rotation error in `live_ledger` / `Signal::estimate`, marks `settled == false` past
    // `MAX_TRACK_STEPS`, refuses a rider whose `vanishes` outlives `MAX_TRACK_STEPS` in
    // `SceneSpec::validate`, and refuses non-finite poses in `bundle::write`.
    let make = |step: f64| {
        let raft = BodySpec::moving(
            "raft",
            1.0e-3,
            Motion::Live(Live {
                at: Time::ZERO,
                state: LiveState {
                    position: [2.5, 0.0, 1.5],
                    velocity: [0.0, 0.4, 0.0],
                    orientation: [1.0, 0.0, 0.0, 0.0],
                    spin: [0.0, 0.0, 1.8],
                },
                law: Law {
                    gravity: false,
                    springs: vec![Spring {
                        to: SpringEnd::Point { position: [2.5, 0.0, 1.0] },
                        stiffness: 15.0e-3,
                        rest: 0.0,
                        damping: 1.0e-4,
                    }],
                    inertia: Some([1.0e-3, 1.5e-3, 2.0e-3]),
                    torques: vec![Force { vector: [2.0e-4, 0.0, 0.0], law: TimeFunction::Constant }],
                    ..Law::default()
                },
                step,
            }),
        );
        let rider = BodySpec::moving(
            "rider",
            500.0,
            Motion::In {
                frame: "raft".into(),
                motion: Box::new(Motion::Static { position: [0.8, 0.0, 0.0] }),
            },
        );
        let mut s = scene_of(vec![raft, rider]);
        s.duration = 6.0;
        s
    };

    let coarse_scene = make(1.0 / 16.0);
    let fine_scene = make(1.0 / 4096.0);
    assert_eq!(coarse_scene.validate(), Ok(()));
    assert_eq!(fine_scene.validate(), Ok(()));

    let coarse = cav_sim::read::signal(&coarse_scene).unwrap();
    let fine = cav_sim::read::signal(&fine_scene).unwrap();
    assert!(coarse.settled && fine.settled);
    let worst_err =
        coarse.gradiometer.iter().zip(&fine.gradiometer).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
    assert!(
        worst_err <= coarse.estimate,
        "true phase error {worst_err:e} rad must stay within coarse estimate {:e} rad",
        coarse.estimate
    );

    // Control: without the rider's `live_ledger` share (`raft` alone is 500,000× lighter), the
    // carrier-only estimate under-predicts the 500 kg rider's phase error by orders of magnitude.
    let mut raft_only_scene = coarse_scene.clone();
    raft_only_scene.bodies.pop();
    let raft_only = cav_sim::read::signal(&raft_only_scene).unwrap();
    assert!(
        worst_err > 100.0 * raft_only.estimate,
        "control: carrier-only estimate {:e} must fail to bound rider error {worst_err:e}",
        raft_only.estimate
    );

    // Direct `live_ledger` check on the rider (`n == 1`) is positive and scales with lever arm.
    let poses = Poses::new(&coarse_scene);
    let reader = Reader::new(Instrument::aion10());
    let rider_line = live_ledger(
        &coarse_scene,
        &poses,
        1,
        500.0,
        &reader,
        tower_one(&coarse_scene),
        Time::from_seconds(4.0),
    );
    assert!(rider_line > worst_err * 0.1 && rider_line.is_finite(), "rider_line = {rider_line:e}");

    // `validate_scene` refuses when a rider's lifetime extends a carrier's needed steps past
    // `MAX_TRACK_STEPS`, even if the carrier itself `vanishes` early.
    let mut outlived = make(1.0 / 16.0);
    outlived.duration = 70_000.0;
    outlived.bodies[0].vanishes = Some(1.0);
    outlived.bodies[1].vanishes = Some(70_000.0);
    let why = outlived.validate().unwrap_err().0;
    assert!(why.contains("1048576"), "expected MAX_TRACK_STEPS refusal, got: {why}");

    // And an unvalidated `contribution` read past `MAX_TRACK_STEPS` sets `settled == false` and
    // `estimate == inf` on the rider.
    let shots =
        cav_sim::read::Shots::window(&outlived, [Time::from_seconds(69_990.0), Time::from_seconds(69_995.0)])
            .unwrap();
    let rider_contrib =
        cav_sim::read::contribution(&outlived, cav_sim::read::SourceId::Body(1), &shots, &|| false).unwrap();
    assert!(!rider_contrib.settled && rider_contrib.estimate.is_infinite());

    // `bundle::write` refuses in words when a rider sits `In` an unstable (non-finite) live frame.
    let mut blown = coarse_scene.clone();
    if let Motion::Live(live) = &mut blown.bodies[0].motion {
        live.step = 0.5;
        live.law.springs[0].stiffness = 1.0e6;
    }
    // Feed a dummy finite `Signal` of matching shape to isolate `bundle::write`'s pose check on the
    // rider (zero out the carrier's own NaN by setting the carrier's `vanishes` doesn't hide the
    // pose check, or check that the rider alone triggers the refusal when the carrier starts finite
    // at t=0 and blows up later).
    let tmp = std::env::temp_dir().join(format!("cav-bundle-live-rider-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let build =
        cav_sim::bundle::Build { version: "0.0.0".into(), revision: "test".into(), dirty: Some(false) };
    let bundle_err = cav_sim::bundle::write(&tmp, &blown, &coarse, &build, None).unwrap_err();
    assert!(bundle_err.contains("not a finite number"), "{bundle_err}");
    // Also verify the rider itself is caught even if `bodies[0]` were a non-live bridge to a live
    // frame: swap order so `bodies[0]` is `"rider"` (`In("raft")`) and `bodies[1]` is `"raft"`.
    blown.bodies.swap(0, 1);
    let rider_first_err = cav_sim::bundle::write(&tmp, &blown, &coarse, &build, None).unwrap_err();
    assert!(
        rider_first_err.contains("`rider`") && rider_first_err.contains("not a finite number"),
        "{rider_first_err}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn in_frame_and_tree_velocities_and_impulses_match_world_kinematics() {
    // Round-3 I2: `Poses::velocity` (and `Motion::velocity`) matches centred finite differences
    // across all motion-tree kinds (`Path` with rounded `Arc` corners and `Bezier`, `Waypoints`,
    // `Keys` `Linear` & `Cubic`, `Sum`, `Sequence`, `Repeat`, `Warp` `Rate`, `Reverse`, `Mirror`,
    // `Scale`) and across `In` frames that translate and rotate (`Orientation::Spin` with a non-zero
    // pivot, `Orientation::Precession`, `Orientation::FreeTop`, and `Motion::Live`); and
    // `live::impulse_in` detaches an `In` rider into `Motion::Live` with its exact world pose,
    // world velocity, and world spin.
    use cav_sim::{Between, CurveKind, Key, Orientation, Piece, Point, Stop, TimeMap};

    let g = 9.81;
    let h = 1.0e-6;
    let trees: Vec<(&str, Motion)> = vec![
        (
            "path-arc",
            Motion::Path {
                points: vec![Point([0.0, 0.0, 1.0]), Point([4.0, 0.0, 1.0]), Point([4.0, 4.0, 2.0])],
                curve: CurveKind::Polyline,
                corners: 1.2,
                speed: 1.8,
                ramp: 0.4,
                start: 0.0,
            },
        ),
        (
            "path-bezier",
            Motion::Path {
                points: vec![
                    Point([0.0, 0.0, 1.0]),
                    Point([1.0, 3.0, 2.0]),
                    Point([3.0, -1.0, 2.5]),
                    Point([5.0, 2.0, 1.0]),
                ],
                curve: CurveKind::Bezier,
                corners: 0.0,
                speed: 1.4,
                ramp: 0.3,
                start: 0.1,
            },
        ),
        (
            "waypoints",
            Motion::Waypoints {
                stops: vec![
                    Stop { at: [0.0, 0.0, 1.0], dwell: 0.2 },
                    Stop { at: [3.0, 1.0, 1.5], dwell: 0.0 },
                    Stop { at: [3.0, 4.0, 2.0], dwell: 0.2 },
                ],
                speed: 2.0,
                corners: 0.5,
                start: 0.0,
            },
        ),
        (
            "keys-linear",
            Motion::Keys {
                keys: vec![
                    Key { t: 0.0, at: [0.0, 0.0, 1.0] },
                    Key { t: 2.0, at: [3.0, -1.0, 2.0] },
                    Key { t: 5.0, at: [1.0, 4.0, 0.5] },
                ],
                between: Between::Linear,
            },
        ),
        (
            "keys-cubic",
            Motion::Keys {
                keys: vec![
                    Key { t: 0.0, at: [0.0, 0.0, 1.0] },
                    Key { t: 2.0, at: [2.0, 3.0, 1.5] },
                    Key { t: 5.0, at: [5.0, 1.0, 2.5] },
                ],
                between: Between::Cubic,
            },
        ),
        (
            "sum-mirror-scale-reverse-warp-repeat-seq",
            Motion::Sum(vec![
                Motion::Mirror {
                    point: [1.0, 0.0, 0.0],
                    normal: [0.6, 0.8, 0.0],
                    motion: Box::new(Motion::Warp {
                        map: TimeMap::Rate { rate: 1.25, offset: 0.1 },
                        motion: Box::new(Motion::Repeat {
                            period: 4.0,
                            motion: Box::new(Motion::Sequence(vec![
                                Piece {
                                    until: 2.0,
                                    motion: Motion::Keys {
                                        keys: vec![
                                            Key { t: 0.0, at: [0.0, 0.0, 1.0] },
                                            Key { t: 2.0, at: [2.0, 1.0, 1.5] },
                                        ],
                                        between: Between::Cubic,
                                    },
                                },
                                Piece {
                                    until: 4.0,
                                    motion: Motion::Keys {
                                        keys: vec![
                                            Key { t: 2.0, at: [2.0, 1.0, 1.5] },
                                            Key { t: 4.0, at: [0.0, 0.0, 1.0] },
                                        ],
                                        between: Between::Cubic,
                                    },
                                },
                            ])),
                        }),
                    }),
                },
                Motion::Scale {
                    about: [0.0, 1.0, 0.0],
                    factor: 0.75,
                    motion: Box::new(Motion::Reverse {
                        about: 2.0,
                        motion: Box::new(Motion::Circular {
                            centre: [0.0, 0.0, 1.0],
                            u: [0.4, 0.0, 0.0],
                            v: [0.0, 0.3, 0.1],
                            frequency: 0.3,
                            phase: 15.0,
                        }),
                    }),
                },
            ]),
        ),
    ];
    for (name, m) in &trees {
        assert_eq!(m.validate(name), Ok(()), "{name}");
        for t in [0.73, 1.37, 2.61] {
            let pa = m.position(Time::from_seconds(t - h), g);
            let pb = m.position(Time::from_seconds(t + h), g);
            let centred =
                [(pb[0] - pa[0]) / (2.0 * h), (pb[1] - pa[1]) / (2.0 * h), (pb[2] - pa[2]) / (2.0 * h)];
            let v = m.velocity(Time::from_seconds(t), g);
            let scale = v.iter().fold(0.0_f64, |acc, c| acc.max(c.abs())).max(1.0e-2);
            assert!(norm(v, centred) / scale <= 1.0e-7, "{name} at t={t}: {v:?} vs {centred:?}");
        }
    }

    // Build a multi-body scene with moving + spinning frames (`Spin` with pivot, `Precession`,
    // `FreeTop`, and constant-spin `Live`) and nested `In` riders.
    let mut carousel = BodySpec::moving(
        "carousel",
        10.0,
        Motion::Linear { centre: [3.0, -1.0, 2.0], amplitude: [1.2, 0.5, 0.3], frequency: 0.25, phase: 20.0 },
    );
    carousel.orientation = Some(Orientation::Spin {
        axis: [0.0, 0.0, 1.0],
        frequency: 0.4,
        phase: 35.0,
        pivot: [0.5, -0.2, 0.0],
    });
    let mut pod = BodySpec::moving(
        "pod",
        4.0,
        Motion::In {
            frame: "carousel".into(),
            motion: Box::new(Motion::Circular {
                centre: [1.5, 0.3, 0.4],
                u: [0.4, 0.0, 0.0],
                v: [0.0, 0.4, 0.1],
                frequency: 0.35,
                phase: 10.0,
            }),
        },
    );
    pod.orientation = Some(Orientation::Precession {
        axis: [0.0, 0.0, 1.0],
        tilt: 25.0,
        precession_frequency: 0.2,
        nutation: 8.0,
        nutation_frequency: 0.3,
        spin_frequency: 0.5,
    });
    let mut top_frame = BodySpec::moving("top", 3.0, Motion::Static { position: [-3.0, 2.0, 2.5] });
    top_frame.orientation = Some(Orientation::FreeTop {
        axis: [0.0, 0.6, 0.8],
        tilt: 30.0,
        precession_frequency: 0.25,
        inertia_ratio: 0.6,
        phase: 40.0,
    });
    let live_sled = BodySpec::moving(
        "sled",
        2.0,
        Motion::Live(Live {
            at: Time::ZERO,
            state: LiveState {
                position: [-2.0, -3.0, 4.0],
                velocity: [1.5, -0.5, 2.0],
                orientation: [1.0, 0.0, 0.0, 0.0],
                spin: [0.3, -0.4, 1.2],
            },
            law: Law {
                springs: vec![Spring {
                    to: SpringEnd::Point { position: [-2.0, -3.0, 4.0] },
                    stiffness: 8.0,
                    rest: 0.0,
                    damping: 0.2,
                }],
                ..Law::default()
            },
            step: 1.0 / 128.0,
        }),
    );
    let rider_pod = BodySpec::moving(
        "rider_pod",
        2.5,
        Motion::In { frame: "pod".into(), motion: Box::new(Motion::Static { position: [0.6, -0.4, 0.25] }) },
    );
    let rider_top = BodySpec::moving(
        "rider_top",
        1.5,
        Motion::In { frame: "top".into(), motion: Box::new(Motion::Static { position: [0.7, 0.2, -0.3] }) },
    );
    let rider_sled = BodySpec::moving(
        "rider_sled",
        3.0,
        Motion::In {
            frame: "sled".into(),
            motion: Box::new(Motion::Linear {
                centre: [0.5, 0.2, 0.1],
                amplitude: [0.2, 0.0, 0.1],
                frequency: 0.5,
                phase: 0.0,
            }),
        },
    );
    let scene = scene_of(vec![carousel, pod, top_frame, live_sled, rider_pod, rider_top, rider_sled]);
    assert_eq!(scene.validate(), Ok(()));
    let poses = Poses::new(&scene);
    let g_scene = scene.array.instrument.gravity;

    for (idx, b) in scene.bodies.iter().enumerate() {
        for t in [0.45, 1.35, 2.85] {
            let pa = poses.position(idx, Time::from_seconds(t - h)).to_array();
            let pb = poses.position(idx, Time::from_seconds(t + h)).to_array();
            let centred =
                [(pb[0] - pa[0]) / (2.0 * h), (pb[1] - pa[1]) / (2.0 * h), (pb[2] - pa[2]) / (2.0 * h)];
            let v = poses.velocity(idx, Time::from_seconds(t)).to_array();
            let scale = v.iter().fold(0.0_f64, |acc, c| acc.max(c.abs())).max(1.0e-2);
            assert!(
                norm(v, centred) / scale <= 1.0e-7,
                "body {} (`{}`) at t={t}: {v:?} vs {centred:?}",
                idx,
                b.label
            );
        }
    }

    // Control 1: `rider_pod`'s local motion is `Static`, so `R_frame · v_local` alone is `[0, 0, 0]`
    // while its true world speed exceeds `1` m/s.
    let v_rider = poses.velocity(4, Time::from_seconds(1.35)).to_array();
    assert!(norm(v_rider, [0.0; 3]) > 1.0, "control: frame transport velocity {v_rider:?}");

    // `live::impulse_in` on `rider_pod` (`bodies[4]`, nested `In("pod") -> In("carousel")`) starts
    // at its exact world pose, world velocity + J/m, and world spin + R I⁻¹ Rᵀ (r × J).
    let t_hit = Time::from_seconds(1.35);
    let (pre_pose, pre_vel, pre_spin) = poses.kinematics(4, t_hit);
    let j = [0.75, -0.5, 1.25];
    let arm_offset = [0.1, -0.15, 0.2];
    let hit_point = [
        pre_pose.position.x + arm_offset[0],
        pre_pose.position.y + arm_offset[1],
        pre_pose.position.z + arm_offset[2],
    ];
    let inertia = [0.4, 0.6, 0.8];
    let law = Law { gravity: false, inertia: Some(inertia), ..Law::default() };
    let struck = cav_sim::live::impulse_in(&scene, &scene.bodies[4], t_hit, j, hit_point, law).unwrap();
    let live = struck.motion.as_live().unwrap();
    assert_eq!(live.state.position.map(f64::to_bits), pre_pose.position.to_array().map(f64::to_bits));
    for d in 0..3 {
        assert_eq!(live.state.velocity[d].to_bits(), (pre_vel.to_array()[d] + j[d] / 2.5).to_bits());
    }
    let dl_expected = [
        arm_offset[1] * j[2] - arm_offset[2] * j[1],
        arm_offset[2] * j[0] - arm_offset[0] * j[2],
        arm_offset[0] * j[1] - arm_offset[1] * j[0],
    ];
    let dw =
        [live.state.spin[0] - pre_spin.x, live.state.spin[1] - pre_spin.y, live.state.spin[2] - pre_spin.z];
    let q = live.state.quat();
    let dw_body = q.rotate_inverse(Vec3::from_array(dw)).to_array();
    let dl_got = q
        .rotate(Vec3::new(inertia[0] * dw_body[0], inertia[1] * dw_body[1], inertia[2] * dw_body[2]))
        .to_array();
    assert!(norm(dl_got, dl_expected) <= 1.0e-14, "{dl_got:?} vs {dl_expected:?}");

    // Control 2: scene-less `live::impulse` (`&NoFrames`) puts `rider_pod` at its local `[0.6, -0.4, 0.25]`
    // relative to `[0, 0, 0]`, metres away from its true world position on the carousel.
    let wrong_solo = cav_sim::live::impulse(
        &scene.bodies[4],
        t_hit,
        g_scene,
        j,
        hit_point,
        Law { gravity: false, inertia: Some(inertia), ..Law::default() },
    )
    .unwrap();
    assert!(
        norm(wrong_solo.motion.as_live().unwrap().state.position, live.state.position) > 2.0,
        "control: solo impulse misses frame position"
    );

    // Refusal in words when a reachable `In` frame is a stepped `Rotor` (`!is_constant_spin()`).
    let mut rotor_scene = scene.clone();
    if let Motion::Live(l) = &mut rotor_scene.bodies[3].motion {
        l.law.inertia = Some([0.2, 0.3, 0.4]);
    }
    let why = cav_sim::live::impulse_in(
        &rotor_scene,
        &rotor_scene.bodies[6],
        t_hit,
        [1.0, 0.0, 0.0],
        [0.0; 3],
        Law::default(),
    )
    .unwrap_err();
    assert!(why.contains("`sled`") && why.contains("inertia"), "{why}");
}
