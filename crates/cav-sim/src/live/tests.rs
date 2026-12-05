//! Unit tests of live motion's parts. Each has a control arm that fails when the property is
//! broken, and its criterion written before it was measured.
//!
//! - **The rotor** (fourth-order Yoshida composition of the Strang splitting, Cayley rotations): |L| is held to 1e-13 relative over 2·10⁴
//!   steps (the second-order step did 10⁵: the composition makes 15 rotations a step, not 5, and the
//!   drift per rotation is the same, 3.7e-13 at 10⁵) of an asymmetric top (Cayley is orthogonal in exact arithmetic); the energy stays within
//!   1e-9 relative at h = 2⁻⁸ (B9: 2.4e-12 at 1/240 for the fourth-order form); the attitude error
//!   falls ×16 ± 25 % per halving of the step (fourth order; the second-order Strang step gives ×4). Control: explicit Euler on the same body drifts |L| by
//!   more than 1e-3.
//! - **A constant torque on a principal axis** at rest gives `ω = τ t / I` exactly (kicks only).
//! - **The quintic Hermite** reproduces any polynomial of degree ≤ 5 to rounding; the cubic does
//!   not. Its middle gap is `(h/32)(v₀ − v₁) + (h²/64)(a₀ + a₁)`.
//! - **A pair joined by springs** oscillates in its relative coordinate at `√(2k/m)`.
//! - **Time without limit**: a body thrown at 10⁹ s is the body thrown at 0, bit for bit; control:
//!   the same in `f64` seconds is not.

use super::*;
use crate::spec::SceneSpec;

fn spin_state(spin: [f64; 3]) -> LiveState {
    LiveState { spin, ..LiveState::at_rest([0.0; 3]) }
}

fn top(inertia: [f64; 3], spin: [f64; 3], torques: Vec<Force>) -> Live {
    Live {
        at: Time::ZERO,
        state: spin_state(spin),
        law: Law { gravity: false, inertia: Some(inertia), torques, ..Law::default() },
        step: 1.0 / 256.0,
    }
}

fn l_norm(rotor: &integrate::Rotor) -> f64 {
    let p = rotor.pi;
    (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt()
}

#[test]
fn the_rotor_holds_angular_momentum_and_energy() {
    // B2's case: I = 1, 2, 3, spin about the unstable intermediate axis.
    let live = top([1.0, 2.0, 3.0], [0.1, 3.0, 0.1], Vec::new());
    let mut rotor = integrate::Rotor::new(&live);
    let (l0, e0) = (l_norm(&rotor), rotor.energy());
    let mut worst_e: f64 = 0.0;
    for _ in 0..20_000 {
        rotor.step(live.step);
        worst_e = worst_e.max((rotor.energy() / e0 - 1.0).abs());
    }
    let drift = (l_norm(&rotor) / l0 - 1.0).abs();
    assert!(drift <= 1e-13, "|L| drifted {drift:e}");
    assert!(worst_e <= 1e-9, "the energy wandered {worst_e:e}");
    // The world-frame momentum is conserved too: R π is constant.
    // Control: explicit Euler on Euler's equations loses it.
    let (mut w, i) = ([0.1, 3.0, 0.1], [1.0, 2.0, 3.0]);
    let h = live.step;
    for _ in 0..20_000 {
        let dw = [
            (i[1] - i[2]) / i[0] * w[1] * w[2],
            (i[2] - i[0]) / i[1] * w[2] * w[0],
            (i[0] - i[1]) / i[2] * w[0] * w[1],
        ];
        for d in 0..3 {
            w[d] += h * dw[d];
        }
    }
    let euler = ((i[0] * w[0]).powi(2) + (i[1] * w[1]).powi(2) + (i[2] * w[2]).powi(2)).sqrt();
    assert!((euler / l0 - 1.0).abs() > 1e-3, "explicit Euler drifted only {:e}", (euler / l0 - 1.0).abs());
}

#[test]
fn the_rotor_is_fourth_order() {
    // (No separate control arm: a second-order step gives ×4, outside 12 to 20, and
    // `a_time_varying_torque_keeps_the_fourth_order` and the oracle carry the Strang control.)
    // Criterion (before measuring): the attitude error against the same method at 2⁻⁹ falls
    // ×16 ± 25 % (12 to 20) per halving from 2⁻³ to 2⁻⁶, above the rounding floor.
    let attitude_after = |step: f64| {
        let live = Live { step, ..top([1.0, 2.0, 3.0], [0.1, 3.0, 0.1], Vec::new()) };
        let mut rotor = integrate::Rotor::new(&live);
        let n = (4.0 / step) as usize;
        for _ in 0..n {
            rotor.step(step);
        }
        rotor.q
    };
    let reference = attitude_after(1.0 / 512.0);
    let error = |step: f64| {
        let q = attitude_after(step);
        let d = reference.mul(q.conjugate());
        2.0 * (d.x * d.x + d.y * d.y + d.z * d.z).sqrt()
    };
    let errors: Vec<f64> =
        [3.0, 4.0, 5.0, 6.0].iter().map(|e| error(1.0 / f64::from(1u32 << *e as u32))).collect();
    for pair in errors.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(
            (12.0..=20.0).contains(&ratio),
            "a halving should cut the error ×16 ± 25 %: ×{ratio} ({errors:?})"
        );
    }
}

#[test]
fn a_time_varying_torque_keeps_the_fourth_order() {
    // Criterion (before measuring): with a periodic world torque on an asymmetric top, the
    // attitude error against the same method at 2⁻⁹ falls ×16 ± 25 % per halving from 2⁻³ to
    // 2⁻⁵ (the kicks at the stage times are what holds the order). Control: the second-order
    // Strang step on the same torque falls ×4 ± 25 %, so a kick at the wrong time (which would
    // make the composition second order) cannot pass.
    let torque =
        vec![Force { vector: [0.3, 0.2, 0.4], law: TimeFunction::Periodic { frequency: 0.4, phase: 30.0 } }];
    let attitude_after = |step: f64, fourth: bool| {
        let live = Live { step, ..top([1.0, 2.0, 3.0], [0.1, 3.0, 0.1], torque.clone()) };
        let mut rotor = integrate::Rotor::new(&live);
        for _ in 0..(4.0 / step) as usize {
            if fourth {
                rotor.step(step);
            } else {
                rotor.step_second_order(step);
            }
        }
        rotor.q
    };
    let ratios = |fourth: bool, reference: f64| {
        let reference = attitude_after(reference, fourth);
        let error = |e: u32| {
            let d = reference.mul(attitude_after(1.0 / f64::from(1u32 << e), fourth).conjugate());
            2.0 * (d.x * d.x + d.y * d.y + d.z * d.z).sqrt()
        };
        let errors: Vec<f64> = [3, 4, 5].iter().map(|e| error(*e)).collect();
        errors.windows(2).map(|p| p[0] / p[1]).collect::<Vec<f64>>()
    };
    for ratio in ratios(true, 1.0 / 512.0) {
        assert!((12.0..=20.0).contains(&ratio), "the composition's ratio is ×{ratio}");
    }
    for ratio in ratios(false, 1.0 / 4096.0) {
        assert!((3.0..=5.0).contains(&ratio), "the control's ratio is ×{ratio}");
    }
}

#[test]
fn a_kinked_torque_is_never_worse_than_second_order() {
    // Review of PR 375, finding 2. Criterion (before measuring): the torque is the keyframes
    // (0, 0), (0.3, 1), (2, −1), a kink at 0.3 s that no step of 2⁻³ … 2⁻⁶ lands on; the track
    // steps to the kink. The attitude error at 2 s against the same track at 2⁻¹¹ falls ×3 to ×5.5
    // per halving (second order: the composition's stages would reach across the kink, and
    // measured ×2.3 to ×7.4 there), and the ledger's rotation line bounds it at every step size.
    // Control (the mutant that fails it): `smooth` always true, the composition through the kink:
    // the first ratio is ×2.62 and the test fails.
    let kinked = |step: f64| Live {
        step,
        ..top(
            [1.0, 2.0, 3.0],
            [0.1, 3.0, 0.1],
            vec![Force {
                vector: [0.3, 0.2, 0.4],
                law: TimeFunction::Keyframes {
                    points: vec![Keyframe([0.0, 0.0]), Keyframe([0.3, 1.0]), Keyframe([2.0, -1.0])],
                },
            }],
        )
    };
    let t = Time::from_seconds(2.0);
    let reference = Tracks::solo(&kinked(1.0 / 2048.0), 9.81, 1.0).unwrap().sample(0, t).unwrap().rotation;
    let mut errors = Vec::new();
    for e in 3..=6 {
        let tracks = Tracks::solo(&kinked(1.0 / f64::from(1u32 << e)), 9.81, 1.0).unwrap();
        let d = reference.mul(tracks.sample(0, t).unwrap().rotation.conjugate());
        let error = 2.0 * (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
        let line = tracks.error_parts(0, t).unwrap().rotation;
        assert!(error <= line, "the ledger's line {line:e} is under the error {error:e} at 2^-{e}");
        errors.push(error);
    }
    for pair in errors.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!((3.0..=5.5).contains(&ratio), "a halving cut the kinked error ×{ratio} ({errors:?})");
    }
}

#[test]
fn a_constant_world_torque_changes_the_world_momentum_by_exactly_torque_times_time() {
    // Review of PR 375, minor 2: an independent reference for the torque's frame. Criterion
    // (before measuring): R π(t) = R π(0) + T t, to 1e-12 relative, on an asymmetric top with a
    // torque that is not on an axis and a body that has turned. Control: the kick in the wrong
    // frame (a mutant: `rotate` for `rotate_inverse`) misses it by more than 1e-3.
    let torque = [0.3, -0.2, 0.5];
    let live = Live {
        state: LiveState { orientation: [0.9, 0.2, -0.3, 0.1], ..spin_state([0.1, 3.0, 0.1]) },
        ..top([1.0, 2.0, 3.0], [0.1, 3.0, 0.1], vec![Force { vector: torque, law: TimeFunction::Constant }])
    };
    let mut rotor = integrate::Rotor::new(&live);
    let world = |r: &integrate::Rotor| r.q.rotate(Vec3::from_array(r.pi)).to_array();
    let l0 = world(&rotor);
    let steps = 1024;
    for _ in 0..steps {
        rotor.step(live.step);
    }
    let t = f64::from(steps) * live.step;
    let l = world(&rotor);
    let scale = (l0[0] * l0[0] + l0[1] * l0[1] + l0[2] * l0[2]).sqrt();
    for d in 0..3 {
        let miss = (l[d] - (l0[d] + torque[d] * t)).abs() / scale;
        assert!(miss <= 1e-12, "axis {d}: the world momentum is off by {miss:e}");
    }
}

#[test]
fn a_constant_torque_on_a_principal_axis_spins_up_linearly() {
    let torque = vec![Force { vector: [0.0, 0.0, 0.5], law: TimeFunction::Constant }];
    let live = top([1.0, 2.0, 4.0], [0.0; 3], torque);
    let mut rotor = integrate::Rotor::new(&live);
    for _ in 0..2560 {
        rotor.step(live.step);
    }
    // 10 s at 0.5 N m about z (the body's z, which is the world's): ω = τ t / I = 1.25 rad/s.
    let w = rotor.spin();
    assert!((w[2] - 1.25).abs() <= 1e-12, "{w:?}");
    assert!(w[0].abs() <= 1e-12 && w[1].abs() <= 1e-12);
    // Control: without the torque it does not spin up.
    let mut free = integrate::Rotor::new(&top([1.0, 2.0, 4.0], [0.0; 3], Vec::new()));
    for _ in 0..2560 {
        free.step(live.step);
    }
    assert!(free.spin()[2].abs() < 1e-15);
}

#[test]
fn a_constant_spin_is_its_closed_form() {
    let state = spin_state([0.0, 0.0, std::f64::consts::TAU * 0.25]);
    // A quarter turn per second about z: after 1 s the body is turned 90°.
    let q = closed_rotation(&state, 1.0);
    let v = q.rotate(Vec3::new(1.0, 0.0, 0.0));
    assert!((v - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-14, "{v:?}");
    // At 10¹⁰ whole turns on (a dyadic rate) it is the same bits.
    let a = closed_rotation(&state, 3.0);
    let b = closed_rotation(&state, 3.0 + 4.0 * 1.0e9);
    assert_eq!([a.w, a.x, a.y, a.z].map(f64::to_bits), [b.w, b.x, b.y, b.z].map(f64::to_bits));
    // Control: the angle in f64 radians loses it.
    let rate = std::f64::consts::TAU * 0.25;
    let naive = (rate * (3.0 + 4.0 * 1.0e9) / 2.0).sin();
    let exact = (rate * 3.0 / 2.0).sin();
    assert!((naive - exact).abs() > 1e-8, "{naive} against {exact}");
}

#[test]
fn the_quintic_reproduces_quintics_and_the_cubic_does_not() {
    // p(s) = 1 + 2s − 3s² + s³ + 0.5 s⁴ − 0.25 s⁵ over a step of h: values, rates and
    // accelerations at both ends, then the interpolant at 0.37 of the step.
    let h = 0.2;
    let p = |s: f64| 1.0 + 2.0 * s - 3.0 * s * s + s.powi(3) + 0.5 * s.powi(4) - 0.25 * s.powi(5);
    let dp = |s: f64| (2.0 - 6.0 * s + 3.0 * s * s + 2.0 * s.powi(3) - 1.25 * s.powi(4)) / h;
    let ddp = |s: f64| (-6.0 + 6.0 * s + 6.0 * s * s - 5.0 * s.powi(3)) / (h * h);
    let s = 0.37;
    let w = track::basis(s);
    let got = track::hermite(&w, h, [p(0.0), p(1.0)], [dp(0.0), dp(1.0)], [ddp(0.0), ddp(1.0)]);
    assert!((got - p(s)).abs() <= 1e-15, "{got} against {}", p(s));
    // The cubic Hermite through the same ends misses it by more than 1e-4.
    let h00 = 2.0 * s.powi(3) - 3.0 * s * s + 1.0;
    let h10 = s.powi(3) - 2.0 * s * s + s;
    let h01 = -2.0 * s.powi(3) + 3.0 * s * s;
    let h11 = s.powi(3) - s * s;
    let cubic = h00 * p(0.0) + h10 * h * dp(0.0) + h01 * p(1.0) + h11 * h * dp(1.0);
    assert!((cubic - p(s)).abs() > 1e-4, "the cubic should not reproduce a quintic");
    // The gap at the middle is the formula's.
    let half =
        track::hermite(&track::basis(0.5), h, [p(0.0), p(1.0)], [dp(0.0), dp(1.0)], [ddp(0.0), ddp(1.0)]);
    let cubic_half = 0.5 * (p(0.0) + p(1.0)) + h / 8.0 * (dp(0.0) - dp(1.0));
    let gap = track::middle_gap(h, [dp(0.0), dp(1.0)], [ddp(0.0), ddp(1.0)]);
    assert!(((half - cubic_half).abs() - gap).abs() <= 1e-15, "{} against {gap}", (half - cubic_half).abs());
}

#[test]
fn springs_between_bodies_make_a_pair_oscillate() {
    let (m, k) = (2.0, 8.0);
    let other = |body: usize, x: f64| Live {
        at: Time::ZERO,
        state: LiveState::at_rest([x, 0.0, 5.0]),
        law: Law {
            gravity: false,
            springs: vec![Spring { to: SpringEnd::Body { body }, stiffness: k, rest: 0.0, damping: 0.0 }],
            ..Law::default()
        },
        step: 1.0 / 256.0,
    };
    let mut scene = SceneSpec::room();
    scene.bodies = vec![
        BodySpec::moving("a", m, Motion::Live(other(1, 0.5))),
        BodySpec::moving("b", m, Motion::Live(other(0, -0.5))),
    ];
    scene.bodies[1].label = "b".into();
    assert_eq!(scene.validate(), Ok(()));
    let poses = crate::Poses::new(&scene);
    // The relative coordinate: r̈ = −2k r / m: ω = √(2k/m) = 2.
    let omega = (2.0 * k / m).sqrt();
    for t in [0.37, 1.9, 6.3, 20.0] {
        let t = Time::from_seconds(t);
        let (a, b) = (poses.position(0, t), poses.position(1, t));
        let r = (a - b).x;
        let truth = 1.0 * (omega * t.seconds()).cos();
        assert!((r - truth).abs() <= 1e-6, "t = {}: {r} against {truth}", t.seconds());
        assert!(((a + b) * 0.5 - Vec3::new(0.0, 0.0, 5.0)).length() <= 1e-12, "the middle stays put");
    }
    // Control: alone (the partner left out) the body does not oscillate about the same middle.
    let alone = scene.bodies[0].motion.as_live().unwrap().solo(Time::from_seconds(1.9), 9.81, m);
    assert!((alone.position.x - 0.5).abs() < 1e-12, "a body whose partner is not known feels no spring");
}

#[test]
fn a_body_thrown_late_is_the_body_thrown_at_zero() {
    let law = Law {
        springs: vec![Spring {
            to: SpringEnd::Point { position: [0.0, 0.0, 3.0] },
            stiffness: 5.0,
            rest: 0.5,
            damping: 0.3,
        }],
        ..Law::default()
    };
    let make = |at: Time| Live {
        at,
        state: LiveState::at_rest([1.0, 0.0, 2.0]),
        law: law.clone(),
        step: 1.0 / 128.0,
    };
    let (early, late) = (make(Time::ZERO), make(Time::new(954, 0.0)));
    let base = Time::new(954, 0.0);
    for tau in [0.25, 1.75, 4.0, 9.5] {
        let a = early.solo(Time::from_seconds(tau), 9.81, 1.0);
        let b = late.solo(base.add_exact(tau), 9.81, 1.0);
        assert_eq!(
            a.position.to_array().map(f64::to_bits),
            b.position.to_array().map(f64::to_bits),
            "τ = {tau}"
        );
    }
    // Control: `f64` seconds at 1e9 do not hold τ.
    let seconds = base.seconds();
    assert!(((seconds + 0.1) - seconds - 0.1).abs() > 1e-9);
}

#[test]
fn a_body_waits_where_it_was_thrown_from_until_it_is() {
    let live = Live::thrown(
        Time::from_seconds(5.0),
        LiveState { velocity: [1.0, 0.0, 2.0], ..LiveState::at_rest([1.0, 2.0, 3.0]) },
    );
    let before = live.solo(Time::from_seconds(2.0), 9.81, 1.0);
    assert_eq!(before.position.to_array(), [1.0, 2.0, 3.0]);
    let after = live.solo(Time::from_seconds(6.0), 9.81, 1.0);
    assert!((after.position.x - 2.0).abs() < 1e-15);
    assert_eq!(live.breaks(), vec![Time::from_seconds(5.0)]);
}

#[test]
fn laws_that_cannot_be_are_refused_with_the_field() {
    let good = Live::thrown(Time::ZERO, LiveState::at_rest([0.0; 3]));
    assert_eq!(good.validate("m"), Ok(()));
    let bad = |edit: &dyn Fn(&mut Live)| {
        let mut live = good.clone();
        edit(&mut live);
        live.validate("m").unwrap_err()
    };
    assert!(bad(&|l| l.step = 0.3).contains("m.Live.step"));
    assert!(bad(&|l| l.state.velocity = [f64::NAN, 0.0, 0.0]).contains("m.Live.state.velocity"));
    assert!(bad(&|l| l.state.orientation = [0.0; 4]).contains("m.Live.state.orientation"));
    assert!(
        bad(&|l| l.law.torques = vec![Force { vector: [0.0; 3], law: TimeFunction::Constant }])
            .contains("inertia")
    );
    assert!(bad(&|l| l.law.inertia = Some([1.0, 1.0, 5.0])).contains("triangle"));
    assert!(bad(&|l| l.law.drag = Some(Drag::Linear { b: -1.0 })).contains("law.drag"));
    assert!(
        bad(&|l| l.law.forces =
            vec![Force { vector: [0.0; 3], law: TimeFunction::Keyframes { points: vec![] } }])
        .contains("Keyframes")
    );
    assert!(
        bad(&|l| {
            l.law.forces = vec![Force {
                vector: [0.0; 3],
                law: TimeFunction::Keyframes { points: vec![Keyframe([1.0, 0.0]), Keyframe([1.0, 1.0])] },
            }];
        })
        .contains("later than")
    );
    // A spring to a body that is not live, and a scene too long for a stepped track, name the field.
    let mut scene = SceneSpec::room();
    let mut sprung = good.clone();
    sprung.law.springs =
        vec![Spring { to: SpringEnd::Body { body: 5 }, stiffness: 1.0, rest: 0.0, damping: 0.0 }];
    scene.bodies = vec![BodySpec::moving("a", 1.0, Motion::Live(sprung))];
    assert!(scene.validate().unwrap_err().to_string().contains("not a live body"));
    let mut long = good;
    long.law.drag = Some(Drag::Linear { b: 0.1 });
    scene.bodies = vec![BodySpec::moving("a", 1.0, Motion::Live(long))];
    scene.duration = 1.0e6;
    assert!(scene.validate().unwrap_err().to_string().contains("steps from the spawn"));
    scene.duration = 100.0;
    assert_eq!(scene.validate(), Ok(()));
}

#[test]
fn keyframes_and_waves_are_what_they_say() {
    let k = TimeFunction::Keyframes {
        points: vec![Keyframe([1.0, 2.0]), Keyframe([3.0, 6.0]), Keyframe([4.0, 0.0])],
    };
    assert_eq!([k.at(0.0), k.at(1.0), k.at(2.0), k.at(3.5), k.at(9.0)], [2.0, 2.0, 4.0, 3.0, 0.0]);
    let wave = TimeFunction::Periodic { frequency: 0.25, phase: 0.0 };
    assert_eq!(wave.at(0.0), 1.0);
    assert!(wave.at(1.0).abs() < 1e-15 && (wave.at(2.0) + 1.0).abs() < 1e-15);
    // Control: a constant is not a wave.
    assert_eq!(TimeFunction::Constant.at(1.0), TimeFunction::Constant.at(7.3));
}

#[test]
fn the_solo_memo_never_changes_an_answer() {
    // A body asked in a scrambled order through the memo, and each time by a track made fresh
    // (`Tracks::solo`, no memo): the same bits. Control: another mass is another body.
    let live = Live {
        at: Time::from_seconds(0.25),
        state: LiveState::at_rest([1.0, 0.0, 2.0]),
        law: Law {
            drag: Some(Drag::Quadratic { c: 0.05 }),
            springs: vec![Spring {
                to: SpringEnd::Point { position: [0.0, 0.0, 3.0] },
                stiffness: 6.0,
                rest: 0.5,
                damping: 0.1,
            }],
            ..Law::default()
        },
        step: 1.0 / 64.0,
    };
    let times = [7.5, 0.5, 3.25, 12.0, 0.25, 9.75, 3.25];
    for t in times {
        let memoised = live.solo(Time::from_seconds(t), 9.81, 1.5);
        let fresh = Tracks::solo(&live, 9.81, 1.5).unwrap().sample(0, Time::from_seconds(t)).unwrap();
        assert_eq!(
            memoised.position.to_array().map(f64::to_bits),
            fresh.position.to_array().map(f64::to_bits),
            "t = {t}"
        );
    }
    let heavier = live.solo(Time::from_seconds(7.5), 9.81, 3.0);
    let lighter = live.solo(Time::from_seconds(7.5), 9.81, 1.5);
    assert_ne!(heavier.position.to_array(), lighter.position.to_array());
}
