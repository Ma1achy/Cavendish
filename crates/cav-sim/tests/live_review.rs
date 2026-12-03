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
            let read = |p: &Poses<'_>| {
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
