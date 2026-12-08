//! TASK-S6-13, the review's findings (PR 356): every property below was unguarded, and each test
//! has a control arm that fails when the property is broken. Criteria written before measuring.
//!
//! - **A step that does not resolve its law is refused in words** (an undamped spring at ωh = 1.2,
//!   a periodic force at 256 Hz on a step of 2⁻⁴, keyframes closer than a step, a stiffness that
//!   blows up, a damping or drag too fast for the step, a spin too fast), and `Live::resolved`
//!   accepts what is resolved. Controls: the same laws put through the tracks anyway are the
//!   failures the review measured: a ledger line that is 1.29× … 10¹² × optimistic, a force
//!   aliased to a constant (50 m against 0), NaN.
//! - **A non-number is never `Ok`**: `signal_at` of a scene whose live body blew up returns `Err`.
//! - **Memory**: a scene whose live tracks together would hold more than 1 GiB is refused.
//! - **Past the end of a track** the pose holds the last node's velocity and the line is ∞.
//! - **`appears` of a late spawn is its throw's exact instant.**
//! - **The ledger's pieces**: the interpolation part is `√3 × max (h/32)(vᵢ − vᵢ₊₁) + (h²/64)(aᵢ + aᵢ₊₁)`
//!   and is at least the quintic's true distance from the truth (the estimate is a bound);
//!   the rotation part is at least the true angle from a fine-step reference, free and torqued, at
//!   steps 2⁻³ … 2⁻⁷, and it enters `error` times the body's reach; a world torque kicks the
//!   angular momentum by `T h` in the world frame on a rotated body (the wrong frame misses by
//!   more than 1e-3); `LiveBound` is `m δ (1/r_l² + 1/r_u²)` on both arms of both interferometers,
//!   and `live_ledger` is the sum of both channels and bounds each channel's difference from a
//!   fine-step reference.

use cav_core::forward::{Instrument, Mass, Reader};
use cav_core::time::Time;
use cav_core::{Quat, Vec3};
use cav_sim::live::integrate::Rotor;
use cav_sim::live::track::{basis, hermite, middle_gap};
use cav_sim::live::{Drag, Force, Law, Live, LiveBound, LiveState, Spring, SpringEnd, TimeFunction, Tracks};
use cav_sim::read::{live_ledger, signal_at};
use cav_sim::{BodySpec, Motion, Poses, SceneSpec};

fn scene_of(live: Vec<(f64, Live)>) -> SceneSpec {
    let mut scene = SceneSpec::room();
    scene.bodies = live
        .into_iter()
        .enumerate()
        .map(|(n, (mass, live))| {
            let mut body = BodySpec::moving(&format!("live {n}"), mass, Motion::Live(live));
            body.label = format!("live {n}");
            body
        })
        .collect();
    scene.duration = 60.0;
    scene
}

fn spring_live(k: f64, step: f64) -> Live {
    Live {
        at: Time::ZERO,
        state: LiveState::at_rest([1.0, 0.0, 2.5]),
        law: Law {
            gravity: false,
            springs: vec![Spring {
                to: SpringEnd::Point { position: [1.0, 0.0, 2.0] },
                stiffness: k,
                rest: 0.0,
                damping: 0.0,
            }],
            ..Law::default()
        },
        step,
    }
}

fn refusal(scene: &SceneSpec) -> String {
    scene.validate().expect_err("the scene should be refused").to_string()
}

// --------------------------------------------------------------------------------------------
// Findings 1 to 3: a step that does not resolve its law.

#[test]
fn an_under_resolved_spring_is_refused() {
    let h = 1.0 / 16.0;
    // ωh = 1.2: ω = 19.2 rad/s, k = 368.6 N/m on 1 kg.
    let omega = 1.2 / h;
    let why = refusal(&scene_of(vec![(1.0, spring_live(omega * omega, h))]));
    assert!(why.contains("springs") && why.contains("does not resolve"), "{why}");
    // The edge: ωh = 0.45 passes, 0.55 does not.
    for (rate, ok) in [(0.45, true), (0.55, false)] {
        let omega = rate / h;
        assert_eq!(
            scene_of(vec![(1.0, spring_live(omega * omega, h))]).validate().is_ok(),
            ok,
            "ωh = {rate}"
        );
    }
    // A heavier body resolves the same spring.
    assert!(scene_of(vec![(100.0, spring_live(omega * omega, h))]).validate().is_ok());
    // Control: the tracks, asked anyway, are what the review measured: at ωh = 1.96 the line is
    // orders of magnitude below the error (undamped, from rest, 0.5 m).
    let omega = 1.96 / h;
    let live = spring_live(omega * omega, h);
    let tracks = Tracks::solo(&live, 9.81, 1.0).unwrap();
    let mut worst: f64 = 0.0;
    for j in 0..2000 {
        let tau = 0.01 * f64::from(j) + 0.003;
        let truth = 2.0 + 0.5 * (omega * tau).cos();
        let at = tracks.sample(0, Time::from_seconds(tau)).unwrap().position.z;
        worst = worst.max((at - truth).abs() / tracks.error(0, Time::from_seconds(tau)).unwrap());
    }
    assert!(worst > 10.0, "an unresolved law is 10× over its line at least: {worst:e}");
}

#[test]
fn damping_drag_and_springs_between_bodies_are_held_to_the_step_too() {
    let h = 1.0 / 16.0;
    let mut damped = spring_live(1.0, h);
    damped.law.springs[0].damping = 20.0; // c/m·h = 1.25
    assert!(refusal(&scene_of(vec![(1.0, damped)])).contains("damping"));
    let mut dragged = spring_live(1.0, h);
    dragged.law.drag = Some(Drag::Linear { b: 20.0 });
    assert!(refusal(&scene_of(vec![(1.0, dragged)])).contains("drag"));
    let mut quadratic = spring_live(1.0, h);
    quadratic.law.drag = Some(Drag::Quadratic { c: 50.0 });
    assert!(refusal(&scene_of(vec![(1.0, quadratic)])).contains("drag"));
    // A pair joined by springs: each body's rate counts its partners' (twice the sum, Gershgorin).
    let pair = |k: f64| {
        let end = |other: usize| Live {
            law: Law {
                gravity: false,
                springs: vec![Spring {
                    to: SpringEnd::Body { body: other },
                    stiffness: k,
                    rest: 0.0,
                    damping: 0.0,
                }],
                ..Law::default()
            },
            ..spring_live(0.0, h)
        };
        scene_of(vec![(1.0, end(1)), (1.0, end(0))])
    };
    let omega = (0.3 / h) / 2.0_f64.sqrt(); // √(2k/m)·h = 0.3
    assert!(pair(omega * omega).validate().is_ok());
    let omega = (0.6 / h) / 2.0_f64.sqrt(); // 0.6
    assert!(refusal(&pair(omega * omega)).contains("springs"));
    // A spin too fast for the step, with an inertia.
    let mut spun = spring_live(1.0, h);
    spun.law.inertia = Some([1.0, 2.0, 2.5]);
    spun.state.spin = [0.0, 20.0, 0.0];
    assert!(refusal(&scene_of(vec![(1.0, spun.clone())])).contains("state.spin"));
    spun.state.spin = [0.0, 3.0, 0.0];
    assert!(scene_of(vec![(1.0, spun)]).validate().is_ok());
}

#[test]
fn a_periodic_force_that_the_step_aliases_is_refused() {
    let h = 1.0 / 16.0;
    let with = |frequency: f64, torque: bool| {
        let mut live = Live {
            law: Law { gravity: false, inertia: Some([1.0, 2.0, 2.5]), ..Law::default() },
            ..spring_live(0.0, h)
        };
        live.law.springs.clear();
        let force = Force { vector: [0.0, 0.0, 1.0], law: TimeFunction::Periodic { frequency, phase: 0.0 } };
        if torque {
            live.law.torques = vec![force];
        } else {
            live.law.forces = vec![force];
        }
        live
    };
    for torque in [false, true] {
        let why = refusal(&scene_of(vec![(1.0, with(256.0, torque))]));
        assert!(why.contains("Periodic.frequency") && why.contains("aliases"), "{why}");
        // Resolved: 0.5 Hz (0.2 rad a step) is accepted; the edge 2π f h = 0.5 is f = 1.27 Hz.
        assert!(scene_of(vec![(1.0, with(0.5, torque))]).validate().is_ok());
        assert!(scene_of(vec![(1.0, with(1.5, torque))]).validate().is_err());
    }
    // Control: through the tracks anyway, 256 Hz on 2⁻⁴ is sampled at phase 0 every time: the
    // body feels a constant 1 N, 50 m at 10 s against a truth of about 0, and the line says 1e-11.
    let live = with(256.0, false);
    let tracks = Tracks::solo(&live, 9.81, 1.0).unwrap();
    let t = Time::from_seconds(10.0);
    let z = tracks.sample(0, t).unwrap().position.z - 2.5;
    assert!(z > 40.0, "the aliased force pushes the body {z} m");
    assert!(tracks.error(0, t).unwrap() < 1e-9, "and the ledger line, which cannot see it, says so");
}

#[test]
fn keyframes_closer_than_the_step_are_refused() {
    let h = 1.0 / 16.0;
    let keyed = |gap: f64| {
        let mut live = spring_live(0.0, h);
        live.law.springs.clear();
        live.law.forces = vec![Force {
            vector: [0.0, 0.0, 1.0],
            law: TimeFunction::Keyframes {
                points: vec![
                    cav_sim::live::Keyframe([1.0, 0.0]),
                    cav_sim::live::Keyframe([1.0 + gap, 5.0]),
                    cav_sim::live::Keyframe([3.0, 0.0]),
                ],
            },
        }];
        scene_of(vec![(1.0, live)])
    };
    let why = refusal(&keyed(0.01));
    assert!(why.contains("Keyframes") && why.contains("closer than the step"), "{why}");
    assert!(keyed(0.5).validate().is_ok());
    assert!(keyed(h).validate().is_ok(), "a spacing of exactly the step is the narrowest allowed");
}

#[test]
fn a_law_that_blows_up_is_refused_and_never_ok_nan() {
    // 1 g on a 1e9 N/m spring at a step of 0.25 s: ωh = 7900.
    let live = Live {
        law: Law {
            gravity: false,
            springs: vec![Spring {
                to: SpringEnd::Point { position: [0.0, 0.0, 2.0] },
                stiffness: 1.0e9,
                rest: 0.0,
                damping: 0.0,
            }],
            ..Law::default()
        },
        step: 0.25,
        ..spring_live(0.0, 0.25)
    };
    let mut scene = scene_of(vec![(1.0e-3, live)]);
    scene.duration = 100.0;
    assert!(refusal(&scene).contains("does not resolve"));
    // Control: past the validator the tracks are NaN, and `signal_at` refuses rather than writing
    // NaN channels as `Ok`.
    let poses = Poses::new(&scene);
    assert!(
        poses.position(0, Time::from_seconds(60.0)).x.is_nan()
            || !poses.position(0, Time::from_seconds(60.0)).x.is_finite()
    );
    let why = signal_at(&scene, vec![50.0, 60.0]).expect_err("a non-number is refused");
    assert!(why.contains("not a number"), "{why}");
    // Control of the control: a law that holds reads Ok.
    let sane = scene_of(vec![(1.0, spring_live(4.0, 1.0 / 64.0))]);
    assert!(signal_at(&sane, vec![10.0, 12.0]).is_ok());
}

#[test]
fn the_scene_as_a_whole_has_a_memory_bound() {
    let big = |n: usize| {
        let mut live = spring_live(4.0, 1.0 / 256.0);
        live.law.drag = Some(Drag::Linear { b: 0.1 });
        let mut scene = scene_of((0..n).map(|_| (1.0, live.clone())).collect());
        scene.duration = 4096.0; // 2²⁰ steps each: 84 MB of translation a body
        scene
    };
    assert!(big(8).validate().is_ok(), "eight bodies of 84 MB are 0.67 GB");
    let why = refusal(&big(20));
    assert!(why.contains("tracks would hold") && why.contains("GB"), "{why}");
}

// --------------------------------------------------------------------------------------------
// The minor findings.

#[test]
fn a_pose_past_the_end_of_a_track_holds_its_velocity() {
    use cav_sim::live::MAX_TRACK_STEPS;
    let h = 1.0 / 16.0;
    let live = Live {
        state: LiveState { velocity: [1.0, 0.0, 0.0], ..LiveState::at_rest([0.0, 0.0, 2.0]) },
        law: Law {
            gravity: false,
            springs: vec![Spring {
                to: SpringEnd::Point { position: [0.0, 0.0, 100.0] },
                stiffness: 0.0,
                rest: 0.0,
                damping: 0.0,
            }],
            ..Law::default()
        },
        step: h,
        ..spring_live(0.0, h)
    };
    let tracks = Tracks::solo(&live, 9.81, 1.0).unwrap();
    let tau = MAX_TRACK_STEPS as f64 * h + 100.0;
    let t = Time::from_seconds(tau);
    let at = tracks.sample(0, t).unwrap();
    assert!((at.position.x - tau).abs() < 1e-6, "{} against {tau}", at.position.x);
    assert_eq!(tracks.error(0, t), Some(f64::INFINITY), "and the ledger says it is not known");
    // Control: before the end the error is finite.
    assert!(tracks.error(0, Time::from_seconds(100.0)).unwrap().is_finite());
}

#[test]
fn a_late_spawn_exists_from_its_exact_instant() {
    // `Live.at` is within ±1e6 s until TASK-S29-03 raises the limit, so the instant is built
    // here past a span, as the spawn will make it then (`appears` is its seconds, rounded).
    let late = Time::new(954, 0.123_456_789);
    let mut body =
        BodySpec::moving("late", 1.0, Motion::Live(Live::thrown(late, LiveState::at_rest([2.0, 0.0, 3.0]))));
    body.appears = Some(late.seconds());
    assert_ne!(Time::from_seconds(late.seconds()), late, "the seconds alone have lost the instant");
    assert_eq!(body.exists().0, late, "from the throw's own instant, not its seconds rounded");
    // Control: an `appears` a second off is not snapped.
    body.appears = Some(late.seconds() + 1.0);
    assert_ne!(body.exists().0, late);
    assert_eq!(body.exists().0, Time::from_seconds(late.seconds() + 1.0));
}

#[test]
fn the_integrators_and_the_read_never_fuse_a_multiply_add() {
    // `read.rs` holds `live_ledger`: held beside the integrators (the review's minor finding).
    for (name, text) in [
        ("integrate.rs", include_str!("../src/live/integrate.rs")),
        ("track.rs", include_str!("../src/live/track.rs")),
        ("live.rs", include_str!("../src/live.rs")),
        ("read.rs", include_str!("../src/read.rs")),
    ] {
        let calls = text.lines().any(|line| line.split("//").next().unwrap_or("").contains("mul_add("));
        assert!(!calls, "{name} calls mul_add: the bits would differ between machines");
    }
}

// --------------------------------------------------------------------------------------------
// Finding 4: the pieces of the ledger.

#[test]
fn the_interpolation_part_is_its_formula_and_bounds_the_quintics_own_error() {
    let h = 1.0 / 8.0;
    // ωh = 0.45 (the edge of what is resolved), undamped from rest.
    let omega = 0.45 / h;
    let live = spring_live(omega * omega, h);
    let tracks = Tracks::solo(&live, 9.81, 1.0).unwrap();
    // (a) the part is the formula of the recorded nodes, and in the total.
    for k in [3usize, 17, 40] {
        let t = Time::from_seconds((k as f64 + 0.5) * h);
        let parts = tracks.error_parts(0, t).unwrap();
        let (_, v0, a0) = tracks.node(0, k).unwrap();
        let (_, v1, a1) = tracks.node(0, k + 1).unwrap();
        let expected = (0..3).map(|d| middle_gap(h, [v0[d], v1[d]], [a0[d], a1[d]])).fold(0.0, f64::max)
            * 3.0_f64.sqrt();
        assert!(expected > 1e-9, "the interpolation part is not nothing ({expected:e})");
        assert_eq!(parts.interpolation.to_bits(), expected.to_bits(), "node {k}");
        assert_eq!(
            tracks.error(0, t).unwrap().to_bits(),
            (parts.integration + parts.interpolation + parts.rounding).to_bits(),
            "the line is its parts, and the interpolation part is in it"
        );
    }
    // (b) it bounds the quintic's true distance from the truth: the quintic through EXACT
    // (x, v, a) at two nodes, against the exact cosine, at nine fractions of the step.
    let x = |t: f64| 2.0 + 0.5 * (omega * t).cos();
    let v = |t: f64| -0.5 * omega * (omega * t).sin();
    let a = |t: f64| -0.5 * omega * omega * (omega * t).cos();
    for k in [0usize, 5, 11] {
        let (t0, t1) = (k as f64 * h, (k as f64 + 1.0) * h);
        let gap = middle_gap(h, [v(t0), v(t1)], [a(t0), a(t1)]);
        let mut worst: f64 = 0.0;
        for j in 1..10 {
            let s = f64::from(j) / 10.0;
            let got = hermite(&basis(s), h, [x(t0), x(t1)], [v(t0), v(t1)], [a(t0), a(t1)]);
            worst = worst.max((got - x(t0 + s * h)).abs());
        }
        assert!(worst <= gap, "step {k}: the quintic is {worst:e} from the truth, the estimate {gap:e}");
        assert!(worst > 0.0 && gap / worst > 3.0, "the estimate is a bound with room: {gap:e} / {worst:e}");
    }
}

fn angle_between(a: Quat, b: Quat) -> f64 {
    let d = a.mul(b.conjugate());
    2.0 * (d.x * d.x + d.y * d.y + d.z * d.z).sqrt()
}

fn top(step: f64, torqued: bool) -> Live {
    let torque = Force { vector: [0.3, -0.2, 0.5], law: TimeFunction::Constant };
    Live {
        at: Time::ZERO,
        state: LiveState {
            orientation: [0.9, 0.2, -0.3, 0.1],
            spin: [0.3, 3.0, 0.2],
            ..LiveState::at_rest([1.0, 0.0, 2.0])
        },
        law: Law {
            gravity: false,
            inertia: Some([1.0, 2.0, 3.0]),
            torques: if torqued { vec![torque] } else { Vec::new() },
            ..Law::default()
        },
        step,
    }
}

#[test]
fn the_rotation_part_bounds_the_true_angle_of_free_and_torqued_tops() {
    for torqued in [false, true] {
        let reference = Tracks::solo(&top(1.0 / 4096.0, torqued), 9.81, 1.0).unwrap();
        let mut errors = Vec::new();
        for exponent in 3..=7 {
            let h = 1.0 / f64::from(1u32 << exponent);
            let tracks = Tracks::solo(&top(h, torqued), 9.81, 1.0).unwrap();
            let (mut worst_angle, mut worst_ratio): (f64, f64) = (0.0, 0.0);
            for j in 0..2000 {
                let t = Time::from_seconds(0.005 * f64::from(j) + 0.0013);
                let truth = reference.sample(0, t).unwrap().rotation;
                let angle = angle_between(tracks.sample(0, t).unwrap().rotation, truth);
                let line = tracks.error_parts(0, t).unwrap().rotation;
                assert!(
                    angle <= line,
                    "torqued {torqued}, 2^-{exponent}, t = {}: {angle:e} over {line:e}",
                    t.seconds()
                );
                worst_angle = worst_angle.max(angle);
                worst_ratio = worst_ratio.max(angle / line);
            }
            errors.push(worst_angle);
            eprintln!(
                "rotation 2^-{exponent} torqued {torqued}: error {worst_angle:e} rad, worst error/line {worst_ratio:.2}"
            );
        }
        // Control: the error is real (a zero line could not hold it) and falls with the step.
        assert!(errors[0] > 1e-6, "{errors:?}");
        assert!(errors[0] > 8.0 * errors[2], "{errors:?}");
    }
}

#[test]
fn the_rotation_part_enters_the_error_times_the_bodys_reach() {
    // A body of radius 0.5 m on a flight (no translation error) and a torqued top: the metres of
    // its line are `reach × rotation`.
    let h = 1.0 / 16.0;
    let mut live = top(h, true);
    live.law.gravity = true;
    let mut scene = scene_of(vec![(1.0, live)]);
    scene.bodies[0].radius = 0.5;
    let poses = Poses::new(&scene);
    let tracks = poses.tracks().unwrap();
    let t = Time::from_seconds(3.3);
    let parts = tracks.error_parts(0, t).unwrap();
    let line = tracks.error(0, t).unwrap();
    assert!(parts.rotation > 1e-6 && parts.translation() == 0.0, "{parts:?}");
    assert_eq!(line.to_bits(), (0.5 * parts.rotation).to_bits(), "reach × angle, and only that");
    // Against the truth: the point on the body's rim is off by at most the line.
    let reference = Tracks::solo(&top(1.0 / 4096.0, true), 9.81, 1.0).unwrap();
    let truth = reference.sample(0, t).unwrap().rotation;
    let got = tracks.sample(0, t).unwrap().rotation;
    assert!(0.5 * angle_between(got, truth) <= line);
}

#[test]
fn a_torque_kicks_the_world_angular_momentum_by_t_h_whatever_the_body_does() {
    let live = top(1.0 / 256.0, true);
    let mut rotor = Rotor::new(&live);
    let world = |r: &Rotor| r.q.rotate(Vec3::from_array(r.pi)).to_array();
    let l0 = world(&rotor);
    let torque = [0.3, -0.2, 0.5];
    let steps = 2560; // 10 s
    for _ in 0..steps {
        rotor.step(live.step);
    }
    let l = world(&rotor);
    let t = 10.0;
    for d in 0..3 {
        let expected = l0[d] + torque[d] * t;
        assert!((l[d] - expected).abs() <= 1e-11, "axis {d}: {} against {expected}", l[d]);
    }
    // Control: the other frame (the torque taken as the body's own, `rotate` for `rotate_inverse`)
    // would kick a rotated body by something else: one step of each, from the same state.
    let fresh = Rotor::new(&live);
    let right = fresh.q.rotate_inverse(Vec3::from_array(torque)).to_array();
    let wrong = fresh.q.rotate(Vec3::from_array(torque)).to_array();
    let moved = |kick: [f64; 3]| {
        let mut pi = fresh.pi;
        for d in 0..3 {
            pi[d] += kick[d] * 0.5;
        }
        let l = fresh.q.rotate(Vec3::from_array(pi)).to_array();
        let before = fresh.q.rotate(Vec3::from_array(fresh.pi)).to_array();
        [l[0] - before[0], l[1] - before[1], l[2] - before[2]]
    };
    let good = moved(right);
    assert!((0..3).all(|d| (good[d] - 0.5 * torque[d]).abs() < 1e-14), "{good:?}");
    let bad = moved(wrong);
    assert!(
        (0..3).any(|d| (bad[d] - 0.5 * torque[d]).abs() > 1e-3),
        "{bad:?}: the wrong frame is visible here"
    );
}

#[test]
fn the_bound_is_the_point_mass_formula_on_both_arms_of_both_interferometers() {
    let place = |_: Time| Vec3::new(2.0, 0.5, 3.0);
    let error = |_: Time| 1.0e-6;
    let bound = LiveBound {
        mass: 2.0,
        reach: 0.2,
        position: &place,
        error: &error,
        exists: (Time::MIN, Time::MAX),
        breaks: Vec::new(),
    };
    let tower = Vec3::new(0.0, 0.0, 0.0);
    let (heights, lower, upper) = ([0.0, 5.0], 0.3, 1.1);
    let got =
        cav_core::forward::Source::difference(&bound, tower, heights, lower, upper, Time::from_seconds(1.0));
    let across = 2.0_f64 * 2.0 + 0.5 * 0.5;
    for (k, height) in heights.into_iter().enumerate() {
        let r = |arm: f64| ((across + (height + arm - 3.0).powi(2)).sqrt() - 0.2).max(1.0e-3);
        let expected = 2.0 * 1.0e-6 * (1.0 / (r(lower) * r(lower)) + 1.0 / (r(upper) * r(upper)));
        assert!((got[k] / expected - 1.0).abs() < 1e-14, "interferometer {k}: {} against {expected}", got[k]);
        // Each arm's term is in it: the lower arm's alone, the upper's alone, are both smaller.
        assert!(got[k] > 2.0 * 1.0e-6 / (r(lower) * r(lower)) * 1.0001);
        assert!(got[k] > 2.0 * 1.0e-6 / (r(upper) * r(upper)) * 1.0001);
    }
    // Control: no error, no bound.
    let none = |_: Time| 0.0;
    let silent = LiveBound {
        mass: 2.0,
        reach: 0.2,
        position: &place,
        error: &none,
        exists: (Time::MIN, Time::MAX),
        breaks: Vec::new(),
    };
    assert_eq!(
        cav_core::forward::Source::difference(&silent, tower, heights, lower, upper, Time::from_seconds(1.0)),
        [0.0; 2]
    );
}

fn coarse_and_fine(h: f64) -> (SceneSpec, SceneSpec) {
    let omega = 0.45 / h;
    let coarse = scene_of(vec![(1.0, spring_live(omega * omega, h))]);
    let mut fine = scene_of(vec![(1.0, spring_live(omega * omega, 1.0 / 1024.0))]);
    fine.bodies = coarse.bodies.to_vec();
    if let Motion::Live(live) = &mut fine.bodies[0].motion {
        live.step = 1.0 / 1024.0;
    }
    (coarse, fine)
}

#[test]
fn the_radians_ledger_is_both_channels_and_bounds_each_against_a_fine_reference() {
    let h = 1.0 / 16.0;
    let (coarse, fine) = coarse_and_fine(h);
    let (poses, fine_poses) = (Poses::new(&coarse), Poses::new(&fine));
    let tracks = poses.tracks().unwrap();
    let reader = Reader::new(Instrument::aion10());
    let flight = 2.0 * coarse.array.instrument.half_sequence;
    let towers: Vec<Vec3> = coarse.array.towers.iter().map(|t| Vec3::from_array(t.position)).collect();
    let mut worst_ratio: f64 = 0.0;
    for tower in &towers {
        for j in 0..40 {
            let readout = flight + 0.37 * f64::from(j);
            let ledger = live_ledger(&coarse, &poses, 0, 1.0, &reader, *tower, readout);
            // The ledger is the source of the module's formula read through the flight, both
            // channels added: the test builds it by its own code path.
            let place = |t: Time| poses.position(0, t);
            let error = |t: Time| tracks.error(0, t).unwrap();
            let source = LiveBound {
                mass: 1.0,
                reach: tracks.reach(0),
                position: &place,
                error: &error,
                exists: coarse.bodies[0].exists(),
                breaks: coarse.bodies[0].motion.breaks(),
            };
            let bound = reader.read(*tower, &source, readout);
            assert!(bound.lower > 0.0 && bound.upper > 0.0, "{bound:?}: both channels are in play");
            assert_eq!(ledger.to_bits(), (bound.lower.abs() + bound.upper.abs()).to_bits(), "both channels");
            // Against a fine-step reference (the same law at 2⁻¹⁰): each channel's true change.
            let read = |p: &Poses| {
                let place = |t: Time| p.position(0, t);
                reader.read(*tower, &Mass::point(1.0, place), readout)
            };
            let (c, f) = (read(&poses), read(&fine_poses));
            let (dl, du) = ((c.lower - f.lower).abs(), (c.upper - f.upper).abs());
            assert!(dl <= bound.lower && du <= bound.upper, "shot {j}: {dl:e} {du:e} against {bound:?}");
            assert!(dl + du <= ledger);
            if dl + du > 0.0 {
                worst_ratio = worst_ratio.max((dl + du) / ledger);
            }
        }
    }
    // Control: the true change is not zero (a zero ledger could not hold it).
    assert!(worst_ratio > 1e-4, "the ledger is read against a real difference: {worst_ratio:e}");
}

// --------------------------------------------------------------------------------------------
// Second review findings (PR 356, head 494898a4): rotational rate bounds, summed damping and
// driven quadratic drag, off-grid keyframe kinks, material-weighed live bodies, coupled pure
// flights.

#[test]
fn torqued_slender_and_tiny_inertia_rotors_are_refused_with_controls() {
    // (a) Torqued spin-up: I = [1, 2, 2.5], spin = 0, T = [0, 0, 5], h = 0.25, duration = 10 s.
    let torqued_spin_up = |step: f64| Live {
        at: Time::ZERO,
        state: LiveState::at_rest([1.0, 0.0, 2.0]),
        law: Law {
            gravity: false,
            inertia: Some([1.0, 2.0, 2.5]),
            torques: vec![Force { vector: [0.0, 0.0, 5.0], law: TimeFunction::Constant }],
            ..Law::default()
        },
        step,
    };
    let mut bad = scene_of(vec![(1.0, torqued_spin_up(0.25))]);
    bad.duration = 10.0;
    bad.bodies[0].radius = 0.5;
    let why = refusal(&bad);
    assert!(why.contains("torques"), "{why}");
    // Resolved when the step resolves |L_max| / I_min (50 rad/s at 2^-7 = 0.39 rad/step).
    let mut fine = scene_of(vec![(1.0, torqued_spin_up(1.0 / 128.0))]);
    fine.duration = 10.0;
    assert!(fine.validate().is_ok());
    // Control: unvalidated at h = 0.125 (the fourth-order rotor of TASK-S29-05 stays inside its
    // ledger at 0.25, 1.36x, so the unresolved case was made a step finer: 20 rad/s is 2.5 rad a
    // step by 10 s) and true_angle exceeds parts.rotation by > 1.5x. The 1.5 is the original's.
    let coarse_t = Tracks::solo(&torqued_spin_up(0.125), 9.81, 1.0).unwrap();
    let ref_t = Tracks::solo(&torqued_spin_up(1.0 / 4096.0), 9.81, 1.0).unwrap();
    let mut worst_torqued: f64 = 0.0;
    for j in 1..=2500 {
        let t = Time::from_seconds(0.004 * f64::from(j));
        let angle =
            angle_between(coarse_t.sample(0, t).unwrap().rotation, ref_t.sample(0, t).unwrap().rotation);
        let line = coarse_t.error_parts(0, t).unwrap().rotation;
        if line > 0.0 {
            worst_torqued = worst_torqued.max(angle / line);
        }
    }
    assert!(
        worst_torqued > 1.5,
        "control: torqued spin-up exceeds its rotation ledger ({worst_torqued:.2}x > 1.0)"
    );

    // (b) Slender torque-free top: I = [0.01, 1.0, 1.009], spin = [0.01, 1.99, 0.01], h = 0.25.
    let slender = |step: f64| Live {
        at: Time::ZERO,
        state: LiveState {
            orientation: [0.9, 0.2, -0.3, 0.1],
            spin: [0.01, 1.99, 0.01],
            ..LiveState::at_rest([1.0, 0.0, 2.0])
        },
        law: Law { gravity: false, inertia: Some([0.01, 1.0, 1.009]), ..Law::default() },
        step,
    };
    assert!(slender(0.25).validate("m").unwrap_err().contains("state.spin"));
    assert!(refusal(&scene_of(vec![(1.0, slender(0.25))])).contains("state.spin"));
    assert!(scene_of(vec![(1.0, slender(1.0 / 512.0))]).validate().is_ok());
    // Control: unvalidated at h = 0.25, |L0|/I_min * h ~ 50. With the second-order rotor the true
    // angle exceeded parts.rotation by > 2x; with TASK-S29-05's fourth-order rotor the ledger is no
    // longer exceeded at any step (worst 0.63x over 20 s at 0.25), so the claim is now the one the
    // refusal exists for: the unresolved step is wrong by radians (1.6 rad at 17 s, line 3.4 rad).
    let coarse_s = Tracks::solo(&slender(0.25), 9.81, 1.0).unwrap();
    let ref_s = Tracks::solo(&slender(1.0 / 4096.0), 9.81, 1.0).unwrap();
    let t17 = Time::from_seconds(17.0);
    let angle_s =
        angle_between(coarse_s.sample(0, t17).unwrap().rotation, ref_s.sample(0, t17).unwrap().rotation);
    let line_s = coarse_s.error_parts(0, t17).unwrap().rotation;
    assert!(angle_s > 0.1, "control: the unresolved slender top is {angle_s:e} rad off at 17 s");
    // Contrast: the step the validation accepts is within 0.1 rad, so the 0.1 separates the two.
    let ok_s = Tracks::solo(&slender(1.0 / 512.0), 9.81, 1.0).unwrap();
    let angle_ok =
        angle_between(ok_s.sample(0, t17).unwrap().rotation, ref_s.sample(0, t17).unwrap().rotation);
    assert!(angle_ok < 0.1, "the resolved step is {angle_ok:e} rad off");
    assert!(angle_s <= line_s, "the ledger still bounds it: {angle_s:e} against {line_s:e}");

    // (c) Tiny principal moments of inertia: refused in Live::validate; control: Rotor turns NaN.
    let tiny_torqued = Live {
        at: Time::ZERO,
        state: LiveState::at_rest([0.0; 3]),
        law: Law {
            gravity: false,
            inertia: Some([1.0e-200; 3]),
            torques: vec![Force { vector: [1.0, 0.0, 0.0], law: TimeFunction::Constant }],
            ..Law::default()
        },
        step: 0.25,
    };
    assert!(tiny_torqued.validate("m").unwrap_err().contains("law.inertia"));
    let mut r1 = Rotor::new(&tiny_torqued);
    r1.step(0.25);
    assert!(r1.q.w.is_nan() || r1.pi.iter().any(|x| x.is_nan()), "control: tiny torqued inertia NaNs");

    let tiny_free = Live {
        at: Time::ZERO,
        state: LiveState {
            orientation: [0.9, 0.2, -0.3, 0.1],
            spin: [0.0, 1.0, 0.0],
            ..LiveState::at_rest([0.0; 3])
        },
        law: Law { gravity: false, inertia: Some([1.0e-160, 1.0, 1.0]), ..Law::default() },
        step: 0.25,
    };
    assert!(tiny_free.validate("m").unwrap_err().contains("law.inertia"));
    let mut r2 = Rotor::new(&tiny_free);
    r2.step(0.25);
    r2.step(0.25);
    assert!(r2.q.w.is_nan() || r2.pi.iter().any(|x| x.is_nan()), "control: tiny free inertia NaNs");
}

#[test]
fn summed_damping_and_driven_quadratic_drag_are_refused_before_blow_up() {
    // (a) Eight springs each at 0.49/step (damping 1.96 on 1 kg at h = 0.25): total 3.92 > 2.785.
    let eight_damped = Live {
        at: Time::ZERO,
        state: LiveState { velocity: [1.0, 0.0, 0.0], ..LiveState::at_rest([1.0, 0.0, 2.0]) },
        law: Law {
            gravity: false,
            springs: (0..8)
                .map(|_| Spring {
                    to: SpringEnd::Point { position: [0.0, 0.0, 2.0] },
                    stiffness: 0.0,
                    rest: 0.0,
                    damping: 1.96,
                })
                .collect(),
            ..Law::default()
        },
        step: 0.25,
    };
    assert!(refusal(&scene_of(vec![(1.0, eight_damped.clone())])).contains("damping"));
    // Three reciprocal damped springs between a 1 kg pair (2 * 3 * 0.49 = 2.94 > 2.785).
    let pair_member = |other: usize| Live {
        at: Time::ZERO,
        state: LiveState::at_rest([if other == 1 { 0.5 } else { -0.5 }, 0.0, 2.0]),
        law: Law {
            gravity: false,
            springs: (0..3)
                .map(|_| Spring {
                    to: SpringEnd::Body { body: other },
                    stiffness: 0.0,
                    rest: 0.0,
                    damping: 1.96,
                })
                .collect(),
            ..Law::default()
        },
        step: 0.25,
    };
    assert!(refusal(&scene_of(vec![(1.0, pair_member(1)), (1.0, pair_member(0))])).contains("damping"));
    // Linear drag + spring damping combined (0.30 + 0.30 = 0.60 > 0.50).
    let combined = Live {
        at: Time::ZERO,
        state: LiveState::at_rest([1.0, 0.0, 2.0]),
        law: Law {
            gravity: false,
            drag: Some(Drag::Linear { b: 1.2 }),
            springs: vec![Spring {
                to: SpringEnd::Point { position: [0.0, 0.0, 2.0] },
                stiffness: 0.0,
                rest: 0.0,
                damping: 1.2,
            }],
            ..Law::default()
        },
        step: 0.25,
    };
    assert!(refusal(&scene_of(vec![(1.0, combined)])).contains("damping and drag"));
    // Control: the 8-spring law run through Tracks::solo blows up outside RK4's stability region.
    let unstable = Tracks::solo(&eight_damped, 9.81, 1.0).unwrap();
    let blown = unstable.sample(0, Time::from_seconds(30.0)).unwrap().position.x;
    assert!(!blown.is_finite() || blown.abs() > 1.0e40, "control: 8 damped springs blow up ({blown:e})");

    // (b) Force-driven and stretched-spring-driven quadratic drag.
    let force_drag = Live {
        at: Time::ZERO,
        state: LiveState::at_rest([0.0, 0.0, 2.0]),
        law: Law {
            gravity: false,
            drag: Some(Drag::Quadratic { c: 0.005 }),
            forces: vec![Force { vector: [0.0, 0.0, 1.0e6], law: TimeFunction::Constant }],
            ..Law::default()
        },
        step: 0.25,
    };
    assert!(refusal(&scene_of(vec![(1.0, force_drag.clone())])).contains("drag"));
    let ctrl_f = Tracks::solo(&force_drag, 9.81, 1.0).unwrap();
    assert!(!ctrl_f.sample(0, Time::from_seconds(0.75)).unwrap().position.z.is_finite());

    let stretch_drag = Live {
        at: Time::ZERO,
        state: LiveState::at_rest([1.0e5, 0.0, 0.0]),
        law: Law {
            gravity: false,
            drag: Some(Drag::Quadratic { c: 0.005 }),
            springs: vec![Spring {
                to: SpringEnd::Point { position: [0.0; 3] },
                stiffness: 1.0,
                rest: 0.0,
                damping: 0.0,
            }],
            ..Law::default()
        },
        step: 0.25,
    };
    assert!(refusal(&scene_of(vec![(1.0, stretch_drag.clone())])).contains("drag"));
    let ctrl_s = Tracks::solo(&stretch_drag, 9.81, 1.0).unwrap();
    assert!(!ctrl_s.sample(0, Time::from_seconds(0.75)).unwrap().position.x.is_finite());

    // (c) Non-finite channel and bundle checks across lower, upper, gradiometer and estimates.
    let mut floor_ok = cav_sim::dev::infinite_floor();
    floor_ok.duration = 5.0;
    let inf_sig = cav_sim::read::signal(&floor_ok).unwrap();
    assert!(inf_sig.lower.contains(&f64::INFINITY) && inf_sig.gradiometer.iter().all(|v| v.is_finite()));
    let sane = scene_of(vec![(1.0, spring_live(4.0, 1.0 / 64.0))]);
    let base_sig = cav_sim::read::signal(&sane).unwrap();
    let build =
        cav_sim::bundle::Build { version: "0.0.0".into(), revision: "test".into(), dirty: Some(false) };
    let tmp = std::env::temp_dir().join("cav_live_review_bundle_non_finite");
    let _ = std::fs::remove_dir_all(&tmp);
    type Mutate = fn(&mut cav_sim::read::Signal);
    let mutations: [(&str, Mutate); 4] = [
        ("lower +inf", |s| s.lower[0] = f64::INFINITY),
        ("upper -inf", |s| s.upper[0] = f64::NEG_INFINITY),
        ("gradiometer +inf", |s| s.gradiometer[0] = f64::INFINITY),
        ("estimate nan", |s| s.estimates[0] = f64::NAN),
    ];
    for (label, mutate) in mutations {
        let mut bad_sig = base_sig.clone();
        mutate(&mut bad_sig);
        assert!(
            cav_sim::bundle::write(&tmp.join(label), &sane, &bad_sig, &build, None).is_err(),
            "{label} should be refused by bundle::write"
        );
    }
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn off_grid_keyframe_kinks_are_sub_stepped_and_hold_the_ledger() {
    use cav_sim::live::Keyframe;
    use cav_sim::live::integrate::{Group, Member};
    // Exact repro: 1 kg, no gravity, step 0.25, ramp [[0.175, 0.0], [0.575, 1.0]] (and 100 N).
    for peak in [1.0, 100.0] {
        let live = Live {
            at: Time::ZERO,
            state: LiveState::at_rest([0.0; 3]),
            law: Law {
                gravity: false,
                forces: vec![Force {
                    vector: [0.0, 0.0, peak],
                    law: TimeFunction::Keyframes {
                        points: vec![Keyframe([0.175, 0.0]), Keyframe([0.575, 1.0])],
                    },
                }],
                ..Law::default()
            },
            step: 0.25,
        };
        let mut scene = scene_of(vec![(1.0, live.clone())]);
        scene.duration = 60.0;
        assert_eq!(scene.validate(), Ok(()));
        let poses = Poses::new(&scene);
        let tracks = poses.tracks().unwrap();
        let exact_z = |tau: f64| -> f64 {
            if tau <= 0.175 {
                0.0
            } else if tau <= 0.575 {
                let dt = tau - 0.175;
                peak * (dt * dt * dt) / (6.0 * 0.4)
            } else {
                let z1 = peak * (0.4_f64.powi(3)) / (6.0 * 0.4);
                let v1 = peak * (0.4_f64.powi(2)) / (2.0 * 0.4);
                let dt = tau - 0.575;
                z1 + v1 * dt + 0.5 * peak * dt * dt
            }
        };
        for j in 0..=1200 {
            let tau = if j == 1201 { 0.175 } else { 0.05 * f64::from(j) };
            let t = Time::from_seconds(tau);
            let err = (poses.position(0, t).z - exact_z(tau)).abs();
            let line = tracks.error(0, t).unwrap();
            assert!(err <= line, "peak {peak} N, τ = {tau}: error {err:e} m exceeds ledger {line:e} m");
        }
        for &tau in &[0.175, 0.21, 0.54, 0.575, 5.0, 60.0] {
            let t = Time::from_seconds(tau);
            let err = (poses.position(0, t).z - exact_z(tau)).abs();
            let line = tracks.error(0, t).unwrap();
            assert!(err <= line, "peak {peak} N, τ = {tau}: error {err:e} > {line:e}");
        }
        // Control: unsplit RK4 at h = 0.25 and h/2 = 0.125 agree to the bit at τ = 5 s while
        // missing exact_z(5.0) by 1.5625e-4 * peak (10^9x the rounding floor).
        if peak == 1.0 {
            let mut coarse = Group::new(vec![Member::new(&live, 1.0, &|_| None)], 9.81);
            let mut fine = coarse.clone();
            for _ in 0..20 {
                coarse.step(0.25);
                fine.step(0.125);
                fine.step(0.125);
            }
            assert_eq!(
                coarse.x[0][2].to_bits(),
                fine.x[0][2].to_bits(),
                "control: unsplit doubling is blind"
            );
            let miss = (coarse.x[0][2] - exact_z(5.0)).abs();
            assert!((miss - 1.5625e-4).abs() < 1e-12, "control: unsplit error is {miss:e} m");
        }
    }
    // Nonlinear damped spring + off-grid keyframe force, and torqued rotor + off-grid keyframe
    // torque: error <= ledger against a 2^-12 reference across interior and post-kink instants.
    let nonlinear = |step: f64| Live {
        at: Time::ZERO,
        state: LiveState { orientation: [0.9, 0.2, -0.3, 0.1], ..LiveState::at_rest([0.0, 0.0, 2.0]) },
        law: Law {
            gravity: false,
            drag: Some(Drag::Quadratic { c: 0.005 }),
            springs: vec![Spring {
                to: SpringEnd::Point { position: [0.0, 0.0, 2.0] },
                stiffness: 0.5,
                rest: 0.0,
                damping: 0.1,
            }],
            forces: vec![Force {
                vector: [0.0, 0.0, 2.0],
                law: TimeFunction::Keyframes { points: vec![Keyframe([0.175, 0.0]), Keyframe([0.575, 1.0])] },
            }],
            inertia: Some([1.0, 2.0, 2.5]),
            torques: vec![Force {
                vector: [0.05, -0.03, 0.08],
                law: TimeFunction::Keyframes { points: vec![Keyframe([0.175, 0.0]), Keyframe([0.575, 1.0])] },
            }],
        },
        step,
    };
    let mut scene = scene_of(vec![(1.0, nonlinear(0.25))]);
    scene.duration = 10.0;
    scene.bodies[0].radius = 0.5;
    assert_eq!(scene.validate(), Ok(()));
    let poses = Poses::new(&scene);
    let tracks = poses.tracks().unwrap();
    let ref_tracks = Tracks::solo(&nonlinear(1.0 / 4096.0), 9.81, 1.0).unwrap();
    for j in 0..400 {
        let tau = 0.025 * f64::from(j) + 0.007;
        let t = Time::from_seconds(tau);
        let got = poses.pose(0, t);
        let truth = ref_tracks.sample(0, t).unwrap();
        let pos_err = (got.position - truth.position).length();
        let rot_err = angle_between(got.rotation, truth.rotation);
        let parts = tracks.error_parts(0, t).unwrap();
        assert!(pos_err <= parts.translation(), "τ = {tau}: pos {pos_err:e} > {:e}", parts.translation());
        assert!(rot_err <= parts.rotation, "τ = {tau}: rot {rot_err:e} > {:e}", parts.rotation);
    }
}

#[test]
fn material_weighed_live_bodies_use_their_material_mass_everywhere() {
    use cav_sim::shape::{ShapeKind, ShapeSpec};
    // A 0.4 m steel cuboid (pitch 0.1, exact cell faces): mass_in = rho_steel * 0.064 = 502.4 kg.
    let rho = cav_sim::materials::find(&[], "steel").unwrap().density;
    let mut shape = ShapeSpec::new(ShapeKind::Cuboid { size: [0.4; 3] }, 0.1, 2);
    shape.material = Some("steel".into());
    let m_steel = shape.tree(0.0, &[]).unwrap().body().mass;
    assert!((m_steel - rho * 0.4 * 0.4 * 0.4).abs() <= 1e-12 * m_steel);
    let k = m_steel * 4.0; // omega = 2 rad/s
    let live = Live {
        at: Time::ZERO,
        state: LiveState::at_rest([1.0, 0.0, 2.5]),
        law: Law {
            gravity: false,
            springs: vec![Spring {
                to: SpringEnd::Point { position: [1.0, 0.0, 2.0] },
                stiffness: k,
                rest: 0.0,
                damping: 0.1 * m_steel,
            }],
            ..Law::default()
        },
        step: 1.0 / 64.0,
    };
    // Both placeholder 0.0 and non-zero placeholder 1.0 must use m_steel everywhere, never 0.0 or 1.0.
    for placeholder in [0.0, 1.0] {
        let steel_body = BodySpec::shaped("steel", placeholder, shape.clone(), Motion::Live(live.clone()));
        let twin_body = BodySpec::moving("twin", m_steel, Motion::Live(live.clone()));
        let mut scene = SceneSpec::room();
        scene.duration = 10.0;
        scene.bodies = vec![steel_body.clone(), twin_body.clone()];
        assert_eq!(scene.validate(), Ok(()), "placeholder {placeholder}");
        let poses = Poses::new(&scene);
        for tau in [0.0, 0.37, 1.5, 4.25] {
            let t = Time::from_seconds(tau);
            let p_scene = poses.position(0, t).to_array();
            let p_solo = steel_body.position(t, 9.81);
            let p_twin = twin_body.position(t, 9.81);
            let v_solo = steel_body.velocity(t, 9.81);
            let v_twin = twin_body.velocity(t, 9.81);
            assert!(p_solo.iter().all(|x| x.is_finite()), "placeholder {placeholder} solo finite");
            assert_eq!(p_scene.map(f64::to_bits), p_twin.map(f64::to_bits));
            assert_eq!(p_solo.map(f64::to_bits), p_twin.map(f64::to_bits));
            assert_eq!(v_solo.map(f64::to_bits), v_twin.map(f64::to_bits));
        }
        // Impulse uses m_steel, not placeholder (both on the live body through its centre and
        // off-centre on a pre-baked body).
        let t_imp = Time::from_seconds(1.5);
        let j = [502.4, 0.0, -251.2];
        let at_centre = steel_body.position(t_imp, 9.81);
        let struck = cav_sim::live::impulse(&steel_body, t_imp, 9.81, j, at_centre, Law::default()).unwrap();
        let struck_twin =
            cav_sim::live::impulse(&twin_body, t_imp, 9.81, j, at_centre, Law::default()).unwrap();
        assert_eq!(
            struck.motion.as_live().unwrap().state.velocity.map(f64::to_bits),
            struck_twin.motion.as_live().unwrap().state.velocity.map(f64::to_bits)
        );
        let imp_law = Law { inertia: Some([10.0, 20.0, 25.0]), ..Law::default() };
        let pre_steel = BodySpec::shaped(
            "pre_steel",
            placeholder,
            shape.clone(),
            Motion::Static { position: [1.0, 0.0, 2.0] },
        );
        let pre_twin = BodySpec::moving("pre_twin", m_steel, Motion::Static { position: [1.0, 0.0, 2.0] });
        let off_s =
            cav_sim::live::impulse(&pre_steel, t_imp, 9.81, j, [1.0, 0.2, 2.3], imp_law.clone()).unwrap();
        let off_t = cav_sim::live::impulse(&pre_twin, t_imp, 9.81, j, [1.0, 0.2, 2.3], imp_law).unwrap();
        assert_eq!(
            off_s.motion.as_live().unwrap().state.velocity.map(f64::to_bits),
            off_t.motion.as_live().unwrap().state.velocity.map(f64::to_bits)
        );
    }
    // Control 1: using placeholder mass 1.0 directly gives a completely different trajectory (and is
    // unresolved: omega = sqrt(4 * 502.4) = 44.8 rad/s -> omega * h = 0.70 > 0.5).
    let wrong_mass = BodySpec::moving("wrong", 1.0, Motion::Live(live.clone()));
    assert!(
        (wrong_mass.position(Time::from_seconds(1.5), 9.81)[2]
            - BodySpec::moving("twin", m_steel, Motion::Live(live)).position(Time::from_seconds(1.5), 9.81)
                [2])
        .abs()
            > 0.05
    );

    // Control 2: a zero-mass material body (zero-density custom material, or empty Sampled shape)
    // on a stepped law is refused in validate_scene and never produces NaN in Poses or BodySpec::pose.
    let mut zero_scene = SceneSpec::room();
    zero_scene.materials.push(cav_sim::materials::MaterialSpec {
        friction: None,
        restitution: None,
        label: "weightless".into(),
        density: 0.0,
        colour: "#888888".into(),
        young: None,
        poisson: None,
        conductivity: None,
        heat_capacity: None,
        expansion: None,
        source: None,
        field: None,
        glow: None,
            colour_rule: None,
    });
    let mut ghost_shape = ShapeSpec::new(ShapeKind::Cuboid { size: [0.4; 3] }, 0.1, 2);
    ghost_shape.material = Some("weightless".into());
    let forced = Live {
        at: Time::ZERO,
        state: LiveState::at_rest([1.0, 0.0, 2.0]),
        law: Law {
            gravity: false,
            forces: vec![Force { vector: [0.0, 0.0, 1.0], law: TimeFunction::Constant }],
            ..Law::default()
        },
        step: 0.25,
    };
    zero_scene.bodies =
        vec![BodySpec::shaped("ghost", 0.0, ghost_shape.clone(), Motion::Live(forced.clone()))];
    let why = refusal(&zero_scene);
    assert!(why.contains("weigh 0 kg"), "{why}");
    let mut exact_ghost = ghost_shape;
    exact_ghost.representation = cav_sim::Representation::Exact;
    let mut zero_exact = zero_scene.clone();
    zero_exact.bodies = vec![BodySpec::shaped("ghost", 0.0, exact_ghost, Motion::Live(forced))];
    let why_exact = refusal(&zero_exact);
    assert!(why_exact.contains("positive mass"), "{why_exact}");
    let ghost_poses = Poses::new(&zero_scene);
    assert!(ghost_poses.position(0, Time::from_seconds(1.0)).x.is_finite());
    assert_eq!(ghost_poses.tracks().unwrap().error(0, Time::from_seconds(1.0)), Some(f64::INFINITY));
    assert!(zero_scene.bodies[0].pose_in(&zero_scene, Time::from_seconds(1.0)).position.x.is_finite());
    let exact_poses = Poses::new(&zero_exact);
    assert!(exact_poses.position(0, Time::from_seconds(1.0)).x.is_finite());
    assert_eq!(exact_poses.tracks().unwrap().error(0, Time::from_seconds(1.0)), Some(f64::INFINITY));
    assert!(zero_exact.bodies[0].pose_in(&zero_exact, Time::from_seconds(1.0)).position.x.is_finite());
}

#[test]
fn coupled_pure_flight_partners_are_held_to_step_and_memory_caps() {
    // (1) B vanishes at 1 s at step 2^-16 with a spring to pure-flight A, which lives to 1000 s.
    let h = 1.0 / 65_536.0;
    let a = Live { at: Time::ZERO, state: LiveState::at_rest([0.0, 0.0, 5.0]), law: Law::default(), step: h };
    let b = Live {
        at: Time::ZERO,
        state: LiveState::at_rest([1.0, 0.0, 5.0]),
        law: Law {
            springs: vec![Spring {
                to: SpringEnd::Body { body: 0 },
                stiffness: 1.0,
                rest: 1.0,
                damping: 0.0,
            }],
            ..Law::default()
        },
        step: h,
    };
    let mut scene = scene_of(vec![(1.0, a.clone()), (1.0, b)]);
    scene.duration = 1000.0;
    scene.bodies[1].vanishes = Some(1.0);
    let why = refusal(&scene);
    assert!(why.contains("steps from the spawn"), "{why}");
    // Control: pure-flight A alone in 1000 s has no recorded steps and validates Ok.
    let mut solo_flight = scene_of(vec![(1.0, a)]);
    solo_flight.duration = 1000.0;
    assert_eq!(solo_flight.validate(), Ok(()));

    // (2) 4 spring-holding bodies coupling 252 pure-flight bodies at 2^20 steps (~21.5 GB > 1 GiB).
    let step = 1.0 / 256.0;
    let mut bodies = Vec::with_capacity(256);
    for idx in 0..4 {
        let springs = (0..63)
            .map(|k| Spring {
                to: SpringEnd::Body { body: 4 + idx * 63 + k },
                stiffness: 0.01,
                rest: 0.0,
                damping: 0.0,
            })
            .collect();
        bodies.push((
            1.0,
            Live {
                at: Time::ZERO,
                state: LiveState::at_rest([0.0, 0.0, 2.0]),
                law: Law { gravity: false, springs, ..Law::default() },
                step,
            },
        ));
    }
    for _ in 4..256 {
        bodies.push((
            1.0,
            Live { at: Time::ZERO, state: LiveState::at_rest([0.0, 0.0, 2.0]), law: Law::default(), step },
        ));
    }
    let mut huge = scene_of(bodies);
    huge.duration = 4096.0; // 2^20 steps
    let why = refusal(&huge);
    assert!(why.contains("tracks would hold") && why.contains("GB"), "{why}");
    // Control: when the 4 bodies join fixed points instead of the 252 pure-flight bodies, only 4
    // tracks exist (0.34 GB <= 1 GiB) and the scene validates Ok.
    for body in huge.bodies.iter_mut().take(4) {
        if let Motion::Live(l) = &mut body.motion {
            for s in &mut l.law.springs {
                s.to = SpringEnd::Point { position: [0.0, 0.0, 2.0] };
            }
        }
    }
    assert_eq!(huge.validate(), Ok(()));
}
