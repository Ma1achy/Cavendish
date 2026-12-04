//! TASK-S6-10: motion trees (`docs/slices/S6.md` §3 M1 to M5). Every test has a control arm that
//! fails when the property is broken; each criterion is written in its doc comment before
//! anything was measured, and a number that misses is recorded in §7, not moved.

use cav_core::forward::{Mass, Reader};
use cav_core::time::Time;
use cav_core::{Quat, Vec3};
use cav_sim::{
    Between, BodySpec, CurveKind, Ease, Key, Motion, Orientation, Piece, SceneSpec, Stop, TimeMap, TowerSpec,
    dev,
};

const G: f64 = 9.81;

/// A scene of `bodies` with one tower at the origin and 100 s of timeline: valid or not, as given.
fn scene_of(bodies: Vec<BodySpec>) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.duration = 100.0;
    scene.bodies = bodies;
    scene
}

fn pts(points: &[[f64; 3]]) -> Vec<cav_sim::Point> {
    points.iter().map(|p| cav_sim::Point(*p)).collect()
}

fn body(label: &str, motion: Motion) -> BodySpec {
    BodySpec::moving(label, 1.0, motion)
}

/// `n` times spread over `[lo, hi]` with no pattern a periodic motion could line up with: the
/// golden-ratio sequence.
fn times(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n).map(|i| lo + (hi - lo) * ((i as f64 + 0.5) * 0.618_033_988_749_894_9).fract()).collect()
}

fn bits(p: [f64; 3]) -> [u64; 3] {
    p.map(f64::to_bits)
}

/// Times as plain seconds, for the comparisons below (they are all within a span).
fn secs(times: &[Time]) -> Vec<f64> {
    times.iter().map(|t| t.seconds()).collect()
}

fn gap(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

fn linear(centre: [f64; 3], frequency: f64) -> Motion {
    Motion::Linear { centre, amplitude: [0.3, -0.2, 0.5], frequency, phase: 17.0 }
}

fn circular(frequency: f64) -> Motion {
    Motion::Circular {
        centre: [1.0, 2.0, 3.0],
        u: [0.7, 0.1, 0.0],
        v: [0.0, 0.6, 0.3],
        frequency,
        phase: 5.0,
    }
}

/// The scene's body `n` at `t`, through its poses.
fn at(scene: &SceneSpec, n: usize, t: f64) -> [f64; 3] {
    scene.body_position(n, t)
}

// ---------------------------------------------------------------------------------------------
// M1: a composed motion is its closed form.

/// **M1.** Criterion, written before measuring. At 10⁴ times each, where the tree's arithmetic is
/// the closed form's own, the positions are the same bits: `Sum(Static(c), Linear(0, …))` is
/// `Linear(c, …)`; a `Sequence` of two `Pass` legs is each pass in its window (and where the last
/// one ended after it); `Warp` by the identity (rate 1, offset 0) is the motion; a body `In` a
/// frame at rest at the origin, unturned, is the motion. Where the arithmetic differs the
/// positions are within 1e-12 m: a `Repeat` of a `Linear` over 10³ of its periods, `Reverse` twice,
/// `Mirror` twice, `Scale` by 1. Controls: each bit-for-bit case with one ulp moved in a
/// parameter of the tree differs at some time; each of the others with 1e-9 moved differs by
/// more than 1e-12 m at some time.
#[test]
fn composed_motions_equal_their_closed_forms() {
    let ts = times(10_000, -20.0, 40.0);
    let same = |a: &dyn Fn(f64) -> [f64; 3], b: &dyn Fn(f64) -> [f64; 3]| {
        ts.iter().all(|&t| bits(a(t)) == bits(b(t)))
    };

    // Sum(Static(c), Linear(0)) = Linear(c).
    let c = [1.5, -2.25, 3.125];
    let sum = Motion::Sum(vec![Motion::Static { position: c }, linear([0.0; 3], 0.37)]);
    let closed = linear(c, 0.37);
    assert!(same(&|t| sum.position(t, G), &|t| closed.position(t, G)), "Sum with a Static");
    let off =
        Motion::Sum(vec![Motion::Static { position: [c[0].next_up(), c[1], c[2]] }, linear([0.0; 3], 0.37)]);
    assert!(!same(&|t| off.position(t, G), &|t| closed.position(t, G)), "control: one ulp of the offset");

    // Two passes, in their windows.
    let leg1 = Motion::Pass { from: [0.0; 3], to: [6.0, 0.0, 0.0], start: 1.0, speed: 2.0 };
    let leg2 = Motion::Pass { from: [6.0, 0.0, 0.0], to: [6.0, 8.0, 0.0], start: 5.0, speed: 2.0 };
    let pieces = |second: Motion| {
        Motion::Sequence(vec![
            Piece { until: 5.0, motion: leg1.clone() },
            Piece { until: 9.0, motion: second },
        ])
    };
    let by_hand = |t: f64| {
        if t <= 5.0 {
            leg1.position(t, G)
        } else if t <= 9.0 {
            leg2.position(t, G)
        } else {
            leg2.position(9.0, G)
        }
    };
    assert!(same(&|t| pieces(leg2.clone()).position(t, G), &by_hand), "a sequence of two passes");
    let slower =
        Motion::Pass { from: [6.0, 0.0, 0.0], to: [6.0, 8.0, 0.0], start: 5.0, speed: 2.0_f64.next_up() };
    assert!(!same(&|t| pieces(slower.clone()).position(t, G), &by_hand), "control: one ulp of speed");

    // A warp by the identity, on several closed forms.
    let plain = [
        linear([1.0, 2.0, 3.0], 0.37),
        circular(0.21),
        Motion::Pendulum { pivot: [0.0, 0.0, 5.0], length: 3.0, major: 0.5, minor: 0.2, azimuth: 30.0 },
        leg1.clone(),
        Motion::Modes {
            centre: [1.0, 1.0, 1.0],
            amplitude: [1e-3, 2e-3, 3e-3],
            modes: vec![cav_sim::ModeSpec { frequency: 2.3, scale: 1.0, phase: 4.0 }],
        },
    ];
    for m in &plain {
        let warp = |rate: f64| Motion::Warp {
            map: TimeMap::Rate { rate, offset: 0.0 },
            motion: Box::new(m.clone()),
        };
        assert!(
            same(&|t| warp(1.0).position(t, G), &|t| m.position(t, G)),
            "warp by the identity: {}",
            m.kind()
        );
        assert!(
            !same(&|t| warp(1.0_f64.next_up()).position(t, G), &|t| m.position(t, G)),
            "control: one ulp of rate: {}",
            m.kind()
        );
    }

    // In a frame at rest at the origin, unturned.
    let rider = |m: Motion| {
        scene_of(vec![
            body("base", Motion::Static { position: [0.0; 3] }),
            body("rider", Motion::In { frame: "base".into(), motion: Box::new(m) }),
        ])
    };
    let m = linear([1.0, 2.0, 3.0], 0.37);
    let scene = rider(m.clone());
    assert_eq!(scene.validate(), Ok(()));
    assert!(same(&|t| at(&scene, 1, t), &|t| m.position(t, G)), "In a frame at rest");
    let scene = rider(linear([1.0_f64.next_up(), 2.0, 3.0], 0.37));
    assert!(!same(&|t| at(&scene, 1, t), &|t| m.position(t, G)), "control: one ulp of the centre");

    // Within 1e-12 m: where the arithmetic differs.
    let within = |a: &dyn Fn(f64) -> [f64; 3], b: &dyn Fn(f64) -> [f64; 3], ts: &[f64]| {
        ts.iter().map(|&t| gap(a(t), b(t))).fold(0.0, f64::max)
    };
    // A repeat of a linear oscillator over 1000 of its periods (f = 1/16 Hz: the period is exact).
    let ring = Motion::Linear {
        centre: [1.0, 2.0, 3.0],
        amplitude: [0.0, 0.0, 0.5],
        frequency: 0.0625,
        phase: 30.0,
    };
    let repeat = |period: f64| Motion::Repeat { period, motion: Box::new(ring.clone()) };
    let long = times(10_000, 0.0, 16_000.0);
    let worst = within(&|t| repeat(16.0).position(t, G), &|t| ring.position(t, G), &long);
    println!("M1 Repeat over 1000 periods: {worst:e} m");
    assert!(worst <= 1e-12, "Repeat over 1000 periods: {worst:e} m");
    let worst = within(&|t| repeat(16.0 + 1e-9).position(t, G), &|t| ring.position(t, G), &long);
    assert!(worst > 1e-12, "control: a period 1e-9 s long: {worst:e} m");
    // Reverse twice.
    let m = circular(0.21);
    let twice = |outer: f64, inner: f64| Motion::Reverse {
        about: outer,
        motion: Box::new(Motion::Reverse { about: inner, motion: Box::new(m.clone()) }),
    };
    let worst = within(&|t| twice(3.7, 3.7).position(t, G), &|t| m.position(t, G), &ts);
    println!("M1 Reverse twice: {worst:e} m");
    assert!(worst <= 1e-12, "Reverse twice: {worst:e} m");
    let worst = within(&|t| twice(3.7, 3.7 + 1e-9).position(t, G), &|t| m.position(t, G), &ts);
    assert!(worst > 1e-12, "control: the second about 1e-9 s away: {worst:e} m");
    // Mirror twice, in the same plane.
    let mirror = |point_of_second: [f64; 3]| Motion::Mirror {
        point: [0.5, 0.0, -1.0],
        normal: [1.0, 2.0, 3.0],
        motion: Box::new(Motion::Mirror {
            point: point_of_second,
            normal: [1.0, 2.0, 3.0],
            motion: Box::new(m.clone()),
        }),
    };
    let worst = within(&|t| mirror([0.5, 0.0, -1.0]).position(t, G), &|t| m.position(t, G), &ts);
    println!("M1 Mirror twice: {worst:e} m");
    assert!(worst <= 1e-12, "Mirror twice: {worst:e} m");
    let worst = within(&|t| mirror([0.5 + 1e-9, 0.0, -1.0]).position(t, G), &|t| m.position(t, G), &ts);
    assert!(worst > 1e-12, "control: the second plane 1e-9 m away: {worst:e} m");
    // Scale by 1.
    let scale = |factor: f64| Motion::Scale { about: [0.5, 0.5, 0.5], factor, motion: Box::new(m.clone()) };
    let worst = within(&|t| scale(1.0).position(t, G), &|t| m.position(t, G), &ts);
    println!("M1 Scale by 1: {worst:e} m");
    assert!(worst <= 1e-12, "Scale by 1: {worst:e} m");
    let worst = within(&|t| scale(1.0 + 1e-9).position(t, G), &|t| m.position(t, G), &ts);
    assert!(worst > 1e-12, "control: a factor of 1 + 1e-9: {worst:e} m");
}

// ---------------------------------------------------------------------------------------------
// M2: every kink listed.

fn pass(from: [f64; 3], to: [f64; 3], start: f64, speed: f64) -> Motion {
    Motion::Pass { from, to, start, speed }
}

fn sorted_close(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(a, b)| (a - b).abs() <= 1e-12)
}

/// **M2, the list.** Criterion, written before measuring. For 16 trees whose kinks are worked out
/// by hand (below, each with its working), the breaks through the tree are those, in rising order,
/// each once: bit for bit where the hand working is whole numbers and sums of them, to 1e-12 s
/// where it takes a square root, π or an inverse easing (the two cases that say so). A cubic
/// through keys has a kink at every key (its acceleration jumps there). Controls, that test the
/// property and not the comparator: a list moved by 1e-6 s is not equal; and where a combinator
/// maps its child's clock or repeats it (a warp, a reverse, a repeat) the child's own list, the
/// one a combinator that dropped its mapping would give, is not equal.
#[test]
fn every_kink_of_a_composed_motion_is_listed() {
    let a = [0.0; 3];
    let boxed = Box::new;
    let pi = std::f64::consts::PI;
    /// A tree, the stretch of time looked at, and the kinks worked by hand.
    type Case = (&'static str, Motion, (f64, f64), Vec<f64>);
    let cases: Vec<Case> = vec![
        // A pass starts at 2 and ends 10 m / 2 m/s = 5 s later.
        ("a pass", pass(a, [10.0, 0.0, 0.0], 2.0, 2.0), (-100.0, 100.0), vec![2.0, 7.0]),
        // Joint at 3 (the pass starts there too); the pass ends at 3 + 4/2 = 5; the sequence ends at 8.
        (
            "a sequence",
            Motion::Sequence(vec![
                Piece { until: 3.0, motion: Motion::Static { position: a } },
                Piece { until: 8.0, motion: pass(a, [4.0, 0.0, 0.0], 3.0, 2.0) },
            ]),
            (-100.0, 100.0),
            vec![3.0, 5.0, 8.0],
        ),
        // Out 4 m in 4 s, back in 4 s: kinks at 0, 4, 8 in each copy of the 10 s period, and the seam.
        (
            "a repeat of a sequence",
            Motion::Repeat {
                period: 10.0,
                motion: boxed(Motion::Sequence(vec![
                    Piece { until: 4.0, motion: pass(a, [4.0, 0.0, 0.0], 0.0, 1.0) },
                    Piece { until: 8.0, motion: pass([4.0, 0.0, 0.0], a, 4.0, 1.0) },
                ])),
            },
            (0.0, 30.0),
            vec![0.0, 4.0, 8.0, 10.0, 14.0, 18.0, 20.0, 24.0, 28.0, 30.0],
        ),
        // The child's clock runs twice as fast: its kinks (4 and 10) are at 2 and 5.
        (
            "a warp by a rate",
            Motion::Warp {
                map: TimeMap::Rate { rate: 2.0, offset: 0.0 },
                motion: boxed(pass(a, [6.0, 0.0, 0.0], 4.0, 1.0)),
            },
            (-100.0, 100.0),
            vec![2.0, 5.0],
        ),
        // Eased over [10, 20] with u²: the window's ends, and the child's kinks at 12 and 15 (its
        // clock, from y = (τ − 10)/10 = 0.2 and 0.5) at 10 + 10·√y.
        (
            "a warp by an easing",
            Motion::Warp {
                map: TimeMap::Eased { from: 10.0, until: 20.0, ease: Ease::QuadIn },
                motion: boxed(pass(a, [3.0, 0.0, 0.0], 12.0, 1.0)),
            },
            (-100.0, 100.0),
            vec![10.0, 10.0 + 10.0 * 0.2_f64.sqrt(), 10.0 + 10.0 * 0.5_f64.sqrt(), 20.0],
        ),
        // About 10: a kink at τ is at 20 − τ (kinks of the child at 2 and 7).
        (
            "a reverse",
            Motion::Reverse { about: 10.0, motion: boxed(pass(a, [5.0, 0.0, 0.0], 2.0, 1.0)) },
            (-100.0, 100.0),
            vec![13.0, 18.0],
        ),
        (
            "a mirror of a scale of a pass",
            Motion::Mirror {
                point: a,
                normal: [0.0, 0.0, 1.0],
                motion: boxed(Motion::Scale {
                    about: a,
                    factor: 3.0,
                    motion: boxed(pass(a, [5.0, 0.0, 0.0], 2.0, 1.0)),
                }),
            },
            (-100.0, 100.0),
            vec![2.0, 7.0],
        ),
        // The union: 1, 4 from the first (3 m at 1 m/s from 1), and 2, 6 from the second.
        (
            "a sum",
            Motion::Sum(vec![pass(a, [3.0, 0.0, 0.0], 1.0, 1.0), pass(a, [0.0, 4.0, 0.0], 2.0, 1.0)]),
            (-100.0, 100.0),
            vec![1.0, 2.0, 4.0, 6.0],
        ),
        // A walk A(2 s) B C(3 s) D with sharp corners at 1 m/s: A to B is 4 m, B to C 3 m, C to D 4 m,
        // 11 m in 11 s plus 5 s of waiting: stands 0–2, walks, reaches B at s = 4 → 6 s, reaches C
        // at s = 7 → 9 s, stands to 12, arrives at 16.
        (
            "waypoints with dwells",
            Motion::Waypoints {
                stops: vec![
                    Stop { at: a, dwell: 2.0 },
                    Stop { at: [4.0, 0.0, 0.0], dwell: 0.0 },
                    Stop { at: [4.0, 3.0, 0.0], dwell: 3.0 },
                    Stop { at: [0.0, 3.0, 0.0], dwell: 0.0 },
                ],
                speed: 1.0,
                corners: 0.0,
                start: 0.0,
            },
            (-100.0, 100.0),
            vec![0.0, 2.0, 6.0, 9.0, 12.0, 16.0],
        ),
        // The same with the corner at B rounded by 1 m: the legs are 3 m, an arc of π/2, then 2 m to
        // C, then 4 m: 9 + π/2 m in all. Joints at 3 (→ 5 s after the 2 s wait), 3 + π/2 (→ 5 + π/2),
        // C at 5 + π/2 (→ 7 + π/2, where it stands for 3 s), and the end at 9 + π/2 + 5 = 14 + π/2.
        (
            "waypoints with a rounded corner",
            Motion::Waypoints {
                stops: vec![
                    Stop { at: a, dwell: 2.0 },
                    Stop { at: [4.0, 0.0, 0.0], dwell: 0.0 },
                    Stop { at: [4.0, 3.0, 0.0], dwell: 3.0 },
                    Stop { at: [0.0, 3.0, 0.0], dwell: 0.0 },
                ],
                speed: 1.0,
                corners: 1.0,
                start: 0.0,
            },
            (-100.0, 100.0),
            vec![0.0, 2.0, 5.0, 5.0 + pi / 2.0, 7.0 + pi / 2.0, 10.0 + pi / 2.0, 14.0 + pi / 2.0],
        ),
        // A right-angled path at 2 m/s with a 1 s ramp from t = 5: 10 m take 5 + 1 s; the ramp ends at
        // 6 and the slowing begins at 10, the walk ends at 11; the corner at s = 4 is after the
        // 1 m of the ramp, at 1 + (4 − 1)/2 = 2.5 s: 7.5.
        (
            "a path with a ramp",
            Motion::Path {
                points: pts(&[a, [4.0, 0.0, 0.0], [4.0, 6.0, 0.0]]),
                curve: CurveKind::Polyline,
                corners: 0.0,
                speed: 2.0,
                ramp: 1.0,
                start: 5.0,
            },
            (-100.0, 100.0),
            vec![5.0, 6.0, 7.5, 10.0, 11.0],
        ),
        (
            "keys, linear",
            Motion::Keys {
                keys: vec![
                    Key { t: 1.0, at: a },
                    Key { t: 3.0, at: [1.0, 0.0, 0.0] },
                    Key { t: 4.0, at: [1.0, 1.0, 0.0] },
                ],
                between: Between::Linear,
            },
            (-100.0, 100.0),
            vec![1.0, 3.0, 4.0],
        ),
        (
            "keys, cubic",
            Motion::Keys {
                keys: vec![
                    Key { t: 1.0, at: a },
                    Key { t: 3.0, at: [1.0, 0.0, 0.0] },
                    Key { t: 4.0, at: [1.0, 1.0, 0.0] },
                ],
                between: Between::Cubic,
            },
            (-100.0, 100.0),
            vec![1.0, 3.0, 4.0],
        ),
        (
            "keys, step",
            Motion::Keys {
                keys: vec![Key { t: 1.0, at: a }, Key { t: 3.0, at: [1.0, 0.0, 0.0] }],
                between: Between::Step,
            },
            (-100.0, 100.0),
            vec![1.0, 3.0],
        ),
        // A smooth motion has none.
        (
            "a warp of an oscillator",
            Motion::Warp { map: TimeMap::Rate { rate: 3.0, offset: 1.0 }, motion: boxed(linear(a, 0.5)) },
            (-100.0, 100.0),
            vec![],
        ),
    ];
    for (name, motion, (lo, hi), want) in &cases {
        let got = secs(&motion.breaks_within(*lo, *hi));
        let loose = name.contains("easing") || name.contains("rounded");
        let tolerance = if loose { 1e-12 } else { 0.0 };
        let equal = |a: &[f64], b: &[f64]| {
            a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tolerance)
        };
        assert!(equal(&got, want), "{name}: {got:?}, worked by hand: {want:?}");
        // Control: one of them moved by a microsecond is not the same list.
        if !want.is_empty() {
            let mut moved = want.clone();
            moved[0] += 1e-6;
            assert!(!equal(&got, &moved), "{name}: the comparison cannot fail");
        }
        // Control: the list a combinator would give if it did not map its child's clock.
        let (Motion::Warp { motion: inner, .. }
        | Motion::Reverse { motion: inner, .. }
        | Motion::Repeat { motion: inner, .. }) = motion
        else {
            continue;
        };
        if !want.is_empty() {
            let unmapped = secs(&inner.breaks_within(*lo, *hi));
            assert!(
                !equal(&unmapped, want),
                "{name}: the child's own list is the answer, so nothing is mapped"
            );
        }
    }
    // A body in a frame has its frame's kinks too: a train that sets off at 2 and stops at 12, and
    // a walker on it whose own pass runs 5 to 8.
    let scene = scene_of(vec![
        body("train", pass(a, [100.0, 0.0, 0.0], 2.0, 10.0)),
        body(
            "walker",
            Motion::In { frame: "train".into(), motion: Box::new(pass(a, [3.0, 0.0, 0.0], 5.0, 1.0)) },
        ),
    ]);
    assert_eq!(scene.validate(), Ok(()));
    let got = secs(&scene.poses().breaks(1, -100.0, 100.0));
    assert!(sorted_close(&got, &[2.0, 5.0, 8.0, 12.0]), "{got:?}");
    assert_eq!(scene.poses().breaks(0, -100.0, 100.0), [2.0, 12.0]);
}

/// A read of one body at one tower: the lower and upper phases at `readout`, with the body's
/// kinks as given (the cuts of the quadrature).
fn read_with(scene: &SceneSpec, n: usize, readout: f64, breaks: Vec<f64>) -> [f64; 2] {
    let poses = scene.poses();
    let mass = Mass {
        mass: scene.bodies[n].mass,
        radius: 0.0,
        position: |t| poses.position(n, t),
        exists: (Time::MIN, Time::MAX),
        breaks: breaks.into_iter().map(Time::from_seconds).collect(),
    };
    let reader = Reader::new(scene.array.instrument.instrument());
    let reading = reader.read(Vec3::from_array(scene.array.towers[0].position), &mass, readout);
    [reading.lower, reading.upper]
}

/// **M2, the read.** Criterion, written before measuring. A shot whose flight spans a kink of the
/// tree, read with the breaks derived through the tree, equals the read with the panels cut by
/// hand at the kinks worked out by hand to `PHASE_TOLERANCE` (1e-10 rad); the same shot read with a
/// combinator that drops its child's breaks (a `Warp` that does not map them, a `Sum` that lists
/// only its first part's) misses the hand-cut read by more than that.
#[test]
fn the_read_of_a_shot_spanning_a_kink_is_cut_at_it() {
    use cav_core::forward::PHASE_TOLERANCE;
    let readout = 10.0;
    // The flight is 2T before the readout: kinks at 9.3 and 9.6 are in it. 100 kg passing 1 m from the tower.
    let flight = readout - scene_of(vec![]).array.instrument.instrument().flight_time();
    assert!(flight < 9.0, "launched at {flight} s");
    let near = |y: f64| [1.0, y, 1.0];
    let warped = Motion::Warp {
        map: TimeMap::Rate { rate: 2.0, offset: 0.0 },
        motion: Box::new(pass(near(-4.0), near(4.0), 2.0 * 9.3, 1.5)),
    };
    let summed =
        Motion::Sum(vec![pass(near(-4.0), near(4.0), 9.3, 3.0), pass([0.0; 3], [0.0, 0.0, 0.5], 9.6, 0.1)]);
    let bodies = |m: Motion| {
        let mut b = body("mover", m);
        b.mass = 100.0;
        scene_of(vec![b])
    };
    // The warped pass: starts at 9.3 and takes 8 m at 3 m/s: ends at 9.3 + 8/3.
    let scene = bodies(warped);
    assert_eq!(scene.validate(), Ok(()));
    let by_hand = read_with(&scene, 0, readout, vec![9.3, 9.3 + 8.0 / 3.0]);
    let derived = read_with(&scene, 0, readout, secs(&scene.poses().breaks(0, -2000.0, 2000.0)));
    assert!(
        (derived[0] - by_hand[0]).abs() <= PHASE_TOLERANCE
            && (derived[1] - by_hand[1]).abs() <= PHASE_TOLERANCE,
        "derived {derived:?} against by hand {by_hand:?}"
    );
    println!(
        "M2 warp: derived against by hand {:e} rad",
        (derived[0] - by_hand[0]).abs().max((derived[1] - by_hand[1]).abs())
    );
    // Control: the warp that does not map its child's breaks lists nothing (the child's own are at 18.6).
    let dropped = read_with(
        &scene,
        0,
        readout,
        secs(&scene.bodies[0].motion.breaks_within(-2000.0, 2000.0))
            .into_iter()
            .filter(|t| *t > 18.0)
            .collect(),
    );
    println!("M2 warp control: dropped breaks miss by {:e} rad", (dropped[0] - by_hand[0]).abs());
    assert!(
        (dropped[0] - by_hand[0]).abs() > PHASE_TOLERANCE,
        "the control misses by {:e}",
        (dropped[0] - by_hand[0]).abs()
    );
    // The sum: kinks at 9.3, 9.3 + 8/3, 9.6 and 9.6 + 5.
    let scene = bodies(summed);
    assert_eq!(scene.validate(), Ok(()));
    let all = vec![9.3, 9.3 + 8.0 / 3.0, 9.6, 9.6 + 5.0];
    let by_hand = read_with(&scene, 0, readout, all.clone());
    let derived = read_with(&scene, 0, readout, secs(&scene.poses().breaks(0, -2000.0, 2000.0)));
    assert!(
        (derived[0] - by_hand[0]).abs() <= PHASE_TOLERANCE
            && (derived[1] - by_hand[1]).abs() <= PHASE_TOLERANCE,
        "derived {derived:?} against by hand {by_hand:?}"
    );
    println!(
        "M2 sum: derived against by hand {:e} rad",
        (derived[0] - by_hand[0]).abs().max((derived[1] - by_hand[1]).abs())
    );
    let first_only = read_with(&scene, 0, readout, vec![9.3, 9.3 + 8.0 / 3.0]);
    println!(
        "M2 sum control: the first part's breaks alone miss by {:e} rad",
        (first_only[0] - by_hand[0]).abs()
    );
    assert!(
        (first_only[0] - by_hand[0]).abs() > PHASE_TOLERANCE,
        "the control misses by {:e}",
        (first_only[0] - by_hand[0]).abs()
    );
}

// ---------------------------------------------------------------------------------------------
// M3: a jump refused in words.

/// **M3.** Criterion, written before measuring. A sequence whose joint is 1 mm apart is refused,
/// with the joint's path and the gap in metres in the message; one whose joint is 5e-10 m apart is
/// accepted; one 2e-9 m apart is refused (the tolerance is 1e-9 m); a repeat that does not close
/// is refused naming its seam; a cycle of `In` frames (and a body in its own frame) and an `In`
/// naming no body are refused naming them.
#[test]
fn a_discontinuous_motion_is_refused_in_words() {
    let sequence = |second_at: [f64; 3]| {
        scene_of(vec![
            body("idle", Motion::Static { position: [9.0; 3] }),
            body(
                "jumper",
                Motion::Sequence(vec![
                    Piece { until: 5.0, motion: Motion::Static { position: [1.0, 0.0, 0.0] } },
                    Piece { until: 10.0, motion: Motion::Static { position: second_at } },
                ]),
            ),
        ])
    };
    let why = sequence([1.001, 0.0, 0.0]).validate().unwrap_err().to_string();
    assert!(why.contains("bodies[1].motion.Sequence[0]"), "{why}");
    assert!(why.contains("1.000000e-3 m"), "{why}");
    assert!(why.contains("jumper"), "{why}");
    assert_eq!(sequence([1.0 + 5e-10, 0.0, 0.0]).validate(), Ok(()));
    let why = sequence([1.0 + 2e-9, 0.0, 0.0]).validate().unwrap_err().to_string();
    assert!(why.contains("Sequence[0]") && why.contains("2.0000"), "control: 2e-9 m is refused: {why}");

    // A repeat that does not close.
    let leaky = scene_of(vec![body(
        "ticker",
        Motion::Repeat { period: 10.0, motion: Box::new(pass([0.0; 3], [4.0, 0.0, 0.0], 0.0, 1.0)) },
    )]);
    let why = leaky.validate().unwrap_err().to_string();
    assert!(why.contains("bodies[0].motion.Repeat") && why.contains("seam"), "{why}");
    // Closing it validates: out and back in a sequence of two passes.
    let closed = scene_of(vec![body(
        "ticker",
        Motion::Repeat {
            period: 10.0,
            motion: Box::new(Motion::Sequence(vec![
                Piece { until: 4.0, motion: pass([0.0; 3], [4.0, 0.0, 0.0], 0.0, 1.0) },
                Piece { until: 8.0, motion: pass([4.0, 0.0, 0.0], [0.0; 3], 4.0, 1.0) },
            ])),
        },
    )]);
    assert_eq!(closed.validate(), Ok(()));

    // Frames: a missing body, a circle, a body in its own frame.
    let inside = |frame: &str| Motion::In {
        frame: frame.into(),
        motion: Box::new(Motion::Static { position: [0.0; 3] }),
    };
    let why = scene_of(vec![body("rider", inside("ghost"))]).validate().unwrap_err().to_string();
    assert!(
        why.contains("`ghost`") && why.contains("bodies[0].motion.In.frame") && why.contains("rider"),
        "{why}"
    );
    let why =
        scene_of(vec![body("a", inside("b")), body("b", inside("a"))]).validate().unwrap_err().to_string();
    assert!(why.contains("`a`") && why.contains("`b`") && why.contains("circle"), "{why}");
    let why = scene_of(vec![body("self", inside("self"))]).validate().unwrap_err().to_string();
    assert!(why.contains("`self`") && why.contains("circle"), "{why}");
    // A frame inside a sum, a mirror or a scale is refused, saying what to write instead.
    for outer in ["Sum", "Mirror", "Scale"] {
        let inner = inside("ship");
        let wrapped = match outer {
            "Sum" => Motion::Sum(vec![Motion::Static { position: [0.0; 3] }, inner]),
            "Mirror" => Motion::Mirror { point: [0.0; 3], normal: [1.0, 0.0, 0.0], motion: Box::new(inner) },
            _ => Motion::Scale { about: [0.0; 3], factor: 2.0, motion: Box::new(inner) },
        };
        let scene =
            scene_of(vec![body("ship", Motion::Static { position: [0.0; 3] }), body("rider", wrapped)]);
        let why = scene.validate().unwrap_err().to_string();
        assert!(
            why.contains("`ship`") && why.contains(outer) && why.contains("inside the `In` instead"),
            "{outer}: {why}"
        );
    }
    // Control: frames that do not go round are fine, however long the chain.
    let chain = scene_of(vec![
        body("ship", Motion::Static { position: [0.0; 3] }),
        body("train", inside("ship")),
        body("person", inside("train")),
    ]);
    assert_eq!(chain.validate(), Ok(()));
}

// ---------------------------------------------------------------------------------------------
// M4: paths go at their speed.

/// The test's own Gauss–Legendre nodes and weights on [−1, 1], found by Newton's method on the
/// Legendre polynomial (not the library's constants: this is the reference).
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    (0..n)
        .map(|i| {
            let mut x = (std::f64::consts::PI * (i as f64 + 0.75) / (n as f64 + 0.5)).cos();
            let mut derivative = 0.0;
            for _ in 0..100 {
                let (mut p0, mut p1) = (1.0, x);
                for k in 2..=n {
                    let k = k as f64;
                    let p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
                    p0 = p1;
                    p1 = p2;
                }
                derivative = n as f64 * (x * p1 - p0) / (x * x - 1.0);
                let step = p1 / derivative;
                x -= step;
                if step.abs() < 1e-16 {
                    break;
                }
            }
            (x, 2.0 / ((1.0 - x * x) * derivative * derivative))
        })
        .collect()
}

/// A cubic Bézier piece's point and derivative at `u`.
fn bezier(b: &[[f64; 3]; 4], u: f64) -> ([f64; 3], [f64; 3]) {
    let w = 1.0 - u;
    let (mut p, mut d) = ([0.0; 3], [0.0; 3]);
    for a in 0..3 {
        p[a] =
            w * w * w * b[0][a] + 3.0 * w * w * u * b[1][a] + 3.0 * w * u * u * b[2][a] + u * u * u * b[3][a];
        d[a] = 3.0
            * (w * w * (b[1][a] - b[0][a]) + 2.0 * w * u * (b[2][a] - b[1][a]) + u * u * (b[3][a] - b[2][a]));
    }
    (p, d)
}

/// The length of a cubic Bézier piece by 64-point Gauss–Legendre over each of 8 equal parts.
fn bezier_length(b: &[[f64; 3]; 4]) -> f64 {
    let rule = gauss_legendre(64);
    let mut sum = 0.0;
    for part in 0..8 {
        let (lo, hi) = (part as f64 / 8.0, (part + 1) as f64 / 8.0);
        for &(x, w) in &rule {
            let u = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x;
            let d = bezier(b, u).1;
            sum += 0.5 * (hi - lo) * w * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        }
    }
    sum
}

/// The Bézier pieces of a uniform Catmull–Rom spline through `points` (the tangent at an end is the
/// difference to its neighbour; elsewhere half the difference of the neighbours).
fn catmull_rom_pieces(points: &[[f64; 3]]) -> Vec<[[f64; 3]; 4]> {
    let n = points.len();
    let tangent = |i: usize| -> [f64; 3] {
        let (a, b) = if i == 0 {
            (0, 1)
        } else if i == n - 1 {
            (n - 2, n - 1)
        } else {
            (i - 1, i + 1)
        };
        let k = if i == 0 || i == n - 1 { 1.0 } else { 0.5 };
        [0, 1, 2].map(|c| k * (points[b][c] - points[a][c]))
    };
    (0..n - 1)
        .map(|i| {
            [
                points[i],
                [0, 1, 2].map(|c| points[i][c] + tangent(i)[c] / 3.0),
                [0, 1, 2].map(|c| points[i + 1][c] - tangent(i + 1)[c] / 3.0),
                points[i + 1],
            ]
        })
        .collect()
}

/// **M4.** Criterion, written before measuring.
///
/// - A polyline with corner arcs (points (0,0,0) (10,0,0) (10,10,0) (0,10,0), corner radius 2 m,
///   2 m/s from t = 3 s): the position at 10⁴ times is the piecewise closed form worked separately
///   (lines and quarter circles in this test), within 1e-12 m. The velocity is continuous at the
///   ends of every arc (a one-sided fourth-order estimate each side): the jump is at most 1e-9
///   m/s. Control: the same path with sharp corners jumps by 2√2 m/s at them, and the reference
///   with the radius 1e-4 m longer is not matched (> 1e-12 m).
/// - A Catmull–Rom curve through five points and a Bézier through seven, at 1 m/s: the length is
///   within 1e-12 m of the reference made here (64-point Gauss–Legendre over each of 8 parts of
///   each piece); the speed at 10⁴ times is within 1e-9 relative of 1 m/s (a chord of 5e-5 s).
///   Control: the same curve walked by its parameter at a steady rate (chord-length-free)
///   misses the speed by at least 1e-3 relative somewhere.
#[test]
fn paths_go_at_their_speed() {
    let pi = std::f64::consts::PI;
    // ---- The polyline with corners.
    let (speed, start, r) = (2.0, 3.0, 2.0);
    let path = |corners: f64| Motion::Path {
        points: pts(&[[0.0; 3], [10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [0.0, 10.0, 0.0]]),
        curve: CurveKind::Polyline,
        corners,
        speed,
        ramp: 0.0,
        start,
    };
    // By hand: 8 m of line, a quarter circle about (8, 2), 6 m of line, a quarter circle about
    // (8, 8), 8 m of line.
    let reference = |s: f64, r: f64| -> [f64; 3] {
        let cut = r;
        let (l1, arc, l2) = (10.0 - cut, 0.5 * pi * r, 10.0 - 2.0 * cut);
        if s <= l1 {
            [s, 0.0, 0.0]
        } else if s <= l1 + arc {
            let phi = (s - l1) / r;
            [10.0 - cut + r * phi.sin(), cut - r * phi.cos(), 0.0]
        } else if s <= l1 + arc + l2 {
            [10.0, cut + (s - l1 - arc), 0.0]
        } else if s <= l1 + 2.0 * arc + l2 {
            let phi = (s - l1 - arc - l2) / r;
            [10.0 - cut + r * phi.cos(), 10.0 - cut + r * phi.sin(), 0.0]
        } else {
            [10.0 - cut - (s - l1 - 2.0 * arc - l2), 10.0, 0.0]
        }
    };
    let length = 2.0 * (10.0 - r) + (10.0 - 2.0 * r) + pi * r;
    let along =
        |t: f64, r: f64| ((t - start) * speed).clamp(0.0, 2.0 * (10.0 - r) + (10.0 - 2.0 * r) + pi * r);
    let motion = path(r);
    assert!(
        (motion.path_length().unwrap().0 - length).abs() <= 1e-12,
        "{:?} against {length}",
        motion.path_length()
    );
    let ts = times(10_000, 0.0, start + length / speed + 1.0);
    let worst = ts.iter().map(|&t| gap(motion.position(t, G), reference(along(t, r), r))).fold(0.0, f64::max);
    println!("M4 polyline against the closed form: {worst:e} m");
    assert!(worst <= 1e-12, "polyline against the closed form: {worst:e} m");
    // Control: the reference with a slightly larger radius is not matched.
    let worst = ts
        .iter()
        .map(|&t| gap(motion.position(t, G), reference(along(t, r + 1e-4), r + 1e-4)))
        .fold(0.0, f64::max);
    assert!(worst > 1e-12, "control: {worst:e}");
    // The velocity at the ends of each arc, from each side.
    let velocity = |m: &Motion, tc: f64, side: f64| -> [f64; 3] {
        // A one-sided fourth-order difference at tc, h = 1e-3 s, looking to `side` (±1).
        let h = 1e-3 * side;
        let at = |k: f64| m.position(tc + k * h, G);
        let (f0, f1, f2, f3, f4) = (at(0.0), at(1.0), at(2.0), at(3.0), at(4.0));
        [0, 1, 2]
            .map(|c| (-25.0 * f0[c] + 48.0 * f1[c] - 36.0 * f2[c] + 16.0 * f3[c] - 3.0 * f4[c]) / (12.0 * h))
    };
    let arc_ends = |r: f64| {
        let (l1, arc, l2) = (10.0 - r, 0.5 * pi * r, 10.0 - 2.0 * r);
        [l1, l1 + arc, l1 + arc + l2, l1 + 2.0 * arc + l2].map(|s| start + s / speed)
    };
    let jump = |m: &Motion, tc: f64| gap(velocity(m, tc, 1.0), velocity(m, tc, -1.0));
    for tc in arc_ends(r) {
        let j = jump(&motion, tc);
        println!("M4 velocity jump at {tc} s: {j:e} m/s");
        assert!(j <= 1e-9, "velocity jumps by {j:e} m/s at {tc} s");
    }
    // Control: sharp corners (a corner at s = 10 and 20, at 8 s and 13 s): a jump of 2√2.
    let sharp = path(0.0);
    for tc in [start + 10.0 / speed, start + 20.0 / speed] {
        let j = jump(&sharp, tc);
        assert!((j - 2.0 * 2.0_f64.sqrt()).abs() < 1e-6, "control: sharp corner jumps by {j} m/s");
    }

    // ---- Catmull–Rom and Bézier curves.
    let rom_points =
        vec![[0.0, 0.0, 0.0], [3.0, 2.0, 0.0], [6.0, -1.0, 1.0], [9.0, 3.0, 2.0], [12.0, 0.0, 0.0]];
    let bezier_points = vec![
        [0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0],
        [6.0, 4.0, 0.0],
        [8.0, 4.0, 1.0],
        [10.0, 4.0, 3.0],
        [14.0, 2.0, 3.0],
        [15.0, 0.0, 2.0],
    ];
    let kinds = [
        ("Catmull–Rom", CurveKind::CatmullRom, rom_points.clone()),
        ("Bézier", CurveKind::Bezier, bezier_points.clone()),
    ];
    for (name, curve, points) in kinds {
        let pieces: Vec<[[f64; 3]; 4]> = match curve {
            CurveKind::CatmullRom => catmull_rom_pieces(&points),
            _ => points[..points.len() - 1]
                .chunks(3)
                .zip(points[3..].iter().step_by(3))
                .map(|(c, e)| [c[0], c[1], c[2], *e])
                .collect(),
        };
        let reference_length: f64 = pieces.iter().map(bezier_length).sum();
        let motion =
            Motion::Path { points: pts(&points), curve, corners: 0.0, speed: 1.0, ramp: 0.0, start: 0.0 };
        let (got, bound) = motion.path_length().unwrap();
        assert!((got - reference_length).abs() <= 1e-12, "{name}: length {got} against {reference_length}");
        println!(
            "M4 {name}: length {got}, off the reference by {:e}, bound {bound:e}",
            (got - reference_length).abs()
        );
        assert!(
            bound <= 1e-12,
            "{name}: the recorded bound on the length, {bound:e} m, is above the criterion"
        );
        // The speed along the curve at 10⁴ times.
        let h = 5e-5;
        let worst = times(10_000, 0.1, reference_length - 0.1)
            .iter()
            .map(|&t| (gap(motion.position(t + h, G), motion.position(t, G)) / h - 1.0).abs())
            .fold(0.0, f64::max);
        println!("M4 {name}: speed off by {worst:e} relative");
        assert!(worst <= 1e-9, "{name}: the speed is off by {worst:e} relative");
        // Control: walked by the parameter at a steady rate (each piece in the same time) it misses.
        let per_piece = reference_length / pieces.len() as f64;
        let naive = |t: f64| -> [f64; 3] {
            let k = ((t / per_piece).floor() as usize).min(pieces.len() - 1);
            bezier(&pieces[k], (t / per_piece - k as f64).clamp(0.0, 1.0)).0
        };
        let worst = times(10_000, 0.1, reference_length - 0.1)
            .iter()
            .map(|&t| (gap(naive(t + h), naive(t)) / h - 1.0).abs())
            .fold(0.0, f64::max);
        println!("M4 {name}: control, the parameter's speed is off by {worst:e}");
        assert!(worst >= 1e-3, "{name}: control: the parameter's speed is off by only {worst:e}");
    }
    // A path with a ramp: it covers the distance the profile says. 10 m at 2 m/s with a 1 s ramp: 6 s.
    let ramped = Motion::Path {
        points: pts(&[[0.0; 3], [10.0, 0.0, 0.0]]),
        curve: CurveKind::Polyline,
        corners: 0.0,
        speed: 2.0,
        ramp: 1.0,
        start: 0.0,
    };
    assert_eq!(ramped.position(0.0, G), [0.0; 3]);
    assert!((ramped.position(0.5, G)[0] - 0.25).abs() < 1e-12, "x = ½ a t² with a = 2");
    assert!((ramped.position(3.0, G)[0] - 5.0).abs() < 1e-12, "half way in half the time, 3 s");
    assert_eq!(ramped.position(6.0, G), [10.0, 0.0, 0.0]);
    assert!((ramped.position(5.5, G)[0] - 9.75).abs() < 1e-12);
    // Too short to reach its speed: a triangle (a 0.5 m path at 2 m/s with a 1 s ramp: a = 2 m/s²,
    // half way (0.25 m) at t = √(2·0.25/2) = 0.5 s, all of it at 1 s).
    let short = Motion::Path {
        points: pts(&[[0.0; 3], [0.5, 0.0, 0.0]]),
        curve: CurveKind::Polyline,
        corners: 0.0,
        speed: 2.0,
        ramp: 1.0,
        start: 0.0,
    };
    assert!((short.position(0.5, G)[0] - 0.25).abs() < 1e-12 && short.position(1.0, G)[0] == 0.5);
}

// ---------------------------------------------------------------------------------------------
// M5: motion in another body's frame.

/// **M5.** Criterion, written before measuring. A walker `In` a train on a `Pass`: its position is
/// the train's position added to its own local position, bit for bit, at 10⁴ times; with the train
/// turning (an orientation: a spin about z), the local position is turned by the train's turn
/// first (the same `Quat::rotate` of the train's own orientation, bit for bit) and the walker's
/// turn is the train's. Removing the train from the scene is refused, naming the walker and the
/// train. Control: a train moved one ulp in its speed changes the walker's bits; a walker whose
/// frame is the other way round (the train in the walker's frame) is a circle and is refused.
#[test]
fn a_walk_on_a_moving_train() {
    let train_motion = pass([0.0, 0.0, 1.0], [400.0, 100.0, 1.0], 2.0, 7.0);
    let local = Motion::Waypoints {
        stops: vec![
            Stop { at: [0.0, 0.0, 0.0], dwell: 3.0 },
            Stop { at: [4.0, 0.0, 0.0], dwell: 0.0 },
            Stop { at: [4.0, 1.5, 0.0], dwell: 0.0 },
        ],
        speed: 0.8,
        corners: 0.5,
        start: 1.0,
    };
    let make = |train: Motion, spin: Option<Orientation>| {
        let mut t = body("train", train);
        t.orientation = spin;
        scene_of(vec![
            t,
            body("walker", Motion::In { frame: "train".into(), motion: Box::new(local.clone()) }),
        ])
    };
    let scene = make(train_motion.clone(), None);
    assert_eq!(scene.validate(), Ok(()));
    let ts = times(10_000, -5.0, 90.0);
    let hand = |t: f64| {
        let (a, b) = (train_motion.position(t, G), local.position(t, G));
        [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
    };
    let poses = scene.poses();
    assert!(
        ts.iter().all(|&t| bits(poses.position(1, t).to_array()) == bits(hand(t))),
        "the walker is the train plus the walk"
    );
    // A faster train: the walker's bits change.
    let faster = make(pass([0.0, 0.0, 1.0], [400.0, 100.0, 1.0], 2.0, 7.0_f64.next_up()), None);
    assert!(
        ts.iter().any(|&t| bits(faster.poses().position(1, t).to_array()) != bits(hand(t))),
        "control: one ulp of speed"
    );

    // The train turns about z at 0.02 Hz: the walk is turned with it.
    let spin = Orientation::Spin { axis: [0.0, 0.0, 1.0], frequency: 0.02, phase: 10.0, pivot: [0.0; 3] };
    let turning = make(train_motion.clone(), Some(spin.clone()));
    assert_eq!(turning.validate(), Ok(()));
    let poses = turning.poses();
    let ok = ts.iter().all(|&t| {
        let q: Quat = spin.rotation(t);
        let (a, b) = (Vec3::from_array(train_motion.position(t, G)), Vec3::from_array(local.position(t, G)));
        let want = a + q.rotate(b);
        let pose = poses.pose(1, t);
        bits(pose.position.to_array()) == bits(want.to_array()) && pose.rotation == q
    });
    assert!(ok, "the walker rides the turning train");
    assert!(poses.is_turned(1) && poses.is_turned(0));
    // Control: unturned, the same walk is somewhere else.
    assert!(ts.iter().any(|&t| gap(poses.position(1, t).to_array(), hand(t)) > 1e-3));

    // Removing the train.
    let why = scene.removed("bodies[0]").unwrap_err();
    assert!(why.contains("walker") && why.contains("`train`"), "{why}");
    // The other way round is a circle.
    let circle = scene_of(vec![
        body("train", Motion::In { frame: "walker".into(), motion: Box::new(train_motion.clone()) }),
        body("walker", Motion::In { frame: "train".into(), motion: Box::new(local.clone()) }),
    ]);
    assert!(circle.validate().unwrap_err().to_string().contains("circle"));
}

/// A body in a frame is read through it: the read of a walker on a train is the read of the point
/// at the sum of their positions (a point mass placed by hand), within the read's own tolerance.
#[test]
fn a_walker_on_a_train_is_read_where_it_is() {
    let train = pass([-6.0, 3.0, 1.0], [6.0, 3.0, 1.0], 0.0, 1.0);
    let walk = pass([0.0; 3], [0.0, -2.0, 0.0], 3.0, 0.5);
    let mut walker = body("walker", Motion::In { frame: "train".into(), motion: Box::new(walk.clone()) });
    walker.mass = 200.0;
    let scene = scene_of(vec![body("train", train.clone()), walker]);
    assert_eq!(scene.validate(), Ok(()));
    let mut alone = body("walker", Motion::Static { position: [0.0; 3] });
    alone.mass = 200.0;
    let by_hand = scene_of(vec![alone]);
    let readout = 8.0;
    let poses = scene.poses();
    let breaks = poses.breaks(1, -2000.0, 2000.0);
    let through = read_with(&scene, 1, readout, secs(&breaks));
    // The same point, placed by the closure the test writes itself.
    let hand_mass = Mass {
        mass: 200.0,
        radius: 0.0,
        position: |t: Time| {
            let (a, b) = (train.position(t, G), walk.position(t, G));
            Vec3::new(a[0] + b[0], a[1] + b[1], a[2] + b[2])
        },
        exists: (Time::MIN, Time::MAX),
        breaks,
    };
    let reader = Reader::new(by_hand.array.instrument.instrument());
    let reading = reader.read(Vec3::ZERO, &hand_mass, readout);
    assert_eq!(bits([through[0], through[1], 0.0]), bits([reading.lower, reading.upper, 0.0]));
    // Control: the walker's own frame alone (a read of its local path) is another number.
    let alone = scene_of(vec![body("walker", walk)]);
    let wrong = read_with(&alone, 0, readout, vec![]);
    assert!((wrong[0] - through[0]).abs() > 1e-6 || (wrong[1] - through[1]).abs() > 1e-6);
}

// ---------------------------------------------------------------------------------------------
// The review of PR 334: what it found, each with a control that fails when it is put back.

/// **I1.** Criterion, written before measuring. 100 kg on cubic keys every 0.25 s from 6 s, read at
/// 10 s (its flight spans a dozen interior keys): the read with the breaks derived through the
/// tree equals the read cut at every key to `PHASE_TOLERANCE`; the read cut at the first and last
/// key only (what the tree listed before) misses it by more than that.
#[test]
fn a_cubic_through_keys_is_cut_at_every_key() {
    use cav_core::forward::PHASE_TOLERANCE;
    let keys: Vec<Key> = (0..40)
        .map(|i| Key {
            t: 6.0 + 0.25 * f64::from(i),
            at: [if i % 2 == 0 { 1.0 } else { 1.3 }, -2.0 + 0.1 * f64::from(i), 1.0],
        })
        .collect();
    let times: Vec<f64> = keys.iter().map(|k| k.t).collect();
    let mut mover = body("mover", Motion::Keys { keys, between: Between::Cubic });
    mover.mass = 100.0;
    let scene = scene_of(vec![mover]);
    assert_eq!(scene.validate(), Ok(()));
    let derived = scene.poses().breaks(0, -2000.0, 2100.0);
    assert_eq!(derived, times, "a kink at every key");
    let every = read_with(&scene, 0, 10.0, times.clone());
    let read = read_with(&scene, 0, 10.0, secs(&derived));
    let miss = (read[0] - every[0]).abs().max((read[1] - every[1]).abs());
    println!("I1 derived against every key: {miss:e} rad");
    assert!(miss <= PHASE_TOLERANCE, "{miss:e}");
    let ends = read_with(&scene, 0, 10.0, vec![times[0], times[times.len() - 1]]);
    let miss = (ends[0] - every[0]).abs();
    println!("I1 control, the ends only: {miss:e} rad");
    assert!(miss > PHASE_TOLERANCE, "control: {miss:e}");
}

/// A repeat of a triangle out and back in `period` seconds, in a scene of 100 s.
fn repeating(period: f64) -> SceneSpec {
    let keys = vec![
        Key { t: 0.0, at: [1.0, 0.0, 1.0] },
        Key { t: 0.5 * period, at: [1.1, 0.0, 1.0] },
        Key { t: period, at: [1.0, 0.0, 1.0] },
    ];
    let triangle = Motion::Keys { keys, between: Between::Linear };
    scene_of(vec![body("ticker", Motion::Repeat { period, motion: Box::new(triangle) })])
}

/// **I2.** Criterion, written before measuring. The read can cut at 100 000 kinks a body in its
/// window (4100 s for 100 s of timeline); a repeat whose copies would give more is refused saying
/// so, however many more: at periods of 0.075 s (about 109 000 kinks), 0.03, 0.001 s and a
/// vanishing 1e-6 s, and under a warp that speeds a 1 s repeat by 100. Control: a repeat of 0.09 s
/// (about 91 000 kinks) is accepted, and lists them.
#[test]
fn a_repeat_of_too_short_a_period_is_always_refused() {
    for period in [0.075, 0.05, 0.03, 0.001, 1e-6] {
        let why = repeating(period).validate().unwrap_err().to_string();
        assert!(why.contains("more than 100000 kinks") && why.contains("ticker"), "{period} s: {why}");
    }
    let mut warped = repeating(1.0);
    let inner = warped.bodies[0].motion.clone();
    warped.bodies[0].motion =
        Motion::Warp { map: TimeMap::Rate { rate: 100.0, offset: 0.0 }, motion: Box::new(inner) };
    let why = warped.validate().unwrap_err().to_string();
    assert!(why.contains("more than 100000 kinks"), "{why}");
    // Control: just under the bound it is accepted, with its kinks (a seam and the middle each copy).
    let fine = repeating(0.09);
    assert_eq!(fine.validate(), Ok(()));
    let listed = fine.poses().breaks(0, -2000.0, 2100.0).len();
    assert!((90_000..100_000).contains(&listed), "{listed} kinks");
}

/// A chain of `n` bodies, each in the frame of the next, and of the one after it at another time
/// (the shape in which finding a circle by walking every path takes 7× longer for every 4 bodies).
fn chain(n: usize) -> SceneSpec {
    let inside = |frame: usize| Motion::In {
        frame: format!("b{frame}"),
        motion: Box::new(Motion::Static { position: [0.0; 3] }),
    };
    let bodies = (0..n)
        .map(|i| {
            let motion = if i + 2 < n {
                Motion::Sequence(vec![
                    Piece { until: 1.0, motion: inside(i + 1) },
                    Piece { until: 2.0, motion: inside(i + 2) },
                ])
            } else {
                Motion::Static { position: [0.0; 3] }
            };
            body(&format!("b{i}"), motion)
        })
        .collect();
    scene_of(bodies)
}

/// **I3.** Criterion, written before measuring. A chain of frames of 200 bodies validates and
/// lists the kinks of its first body in under 1 s (debug build), and a chain of 1000 (the most a
/// scene may have) in under 10 s; closing the chain into a circle is refused, naming it, as quickly.
/// A walk of every path takes 7× longer for each 4 bodies (5.5 ms at 20, 246 ms at 28): hours at
/// 60, so a bound of seconds at 1000 cannot be met by it.
#[test]
fn a_long_chain_of_frames_is_checked_in_time() {
    for (n, seconds) in [(200, 1.0), (1000, 10.0)] {
        let scene = chain(n);
        let started = std::time::Instant::now();
        assert_eq!(scene.validate(), Ok(()), "{n} bodies");
        let kinks = scene.poses().breaks(0, -2000.0, 2100.0);
        let took = started.elapsed().as_secs_f64();
        println!("I3 {n} bodies: validate and breaks in {took:.3} s ({} kinks)", kinks.len());
        assert!(took < seconds, "{n} bodies took {took} s");
        assert_eq!(kinks, [1.0, 2.0], "the joints, once each, however many frames they are in");
        // Control: a circle through the chain is found, quickly, and named.
        let mut circle = chain(n);
        circle.bodies[n - 1].motion =
            Motion::In { frame: "b0".into(), motion: Box::new(Motion::Static { position: [0.0; 3] }) };
        let started = std::time::Instant::now();
        let why = circle.validate().unwrap_err().to_string();
        assert!(why.contains("circle") && why.contains("`b0`"), "{why}");
        assert!(started.elapsed().as_secs_f64() < seconds, "the circle took {:?}", started.elapsed());
    }
}

/// **Minor 4.** Criterion, written before measuring. A frame is the frame body's pose at each
/// instant of the scene's clock: a motion in a frame inside a `Warp`, a `Repeat` or a `Reverse`
/// (which would read the frame at the mapped clock) is refused saying to put the combinator inside
/// the `In`; the way that is meant, `In { Warp { … } }`, puts the walker at the train's place at
/// `t` plus the warped walk: at 10 s a train at 10 m/s is 100 m along and the walker's walk at
/// the warped 5 s is added to that. Control: the refused way would have put the train at 50 m.
#[test]
fn a_frame_is_read_at_the_scene_clock() {
    let train = body("train", pass([0.0; 3], [1000.0, 0.0, 0.0], 0.0, 10.0));
    let walk = pass([0.0; 3], [0.0, 100.0, 0.0], 0.0, 1.0);
    for outer in ["Warp", "Repeat", "Reverse"] {
        let inner = Motion::In { frame: "train".into(), motion: Box::new(walk.clone()) };
        let wrapped = match outer {
            "Warp" => Motion::Warp { map: TimeMap::Rate { rate: 0.5, offset: 0.0 }, motion: Box::new(inner) },
            "Repeat" => Motion::Repeat { period: 10.0, motion: Box::new(inner) },
            _ => Motion::Reverse { about: 0.0, motion: Box::new(inner) },
        };
        let why = scene_of(vec![train.clone(), body("walker", wrapped)]).validate().unwrap_err().to_string();
        assert!(
            why.contains("`train`") && why.contains(outer) && why.contains("inside the `In` instead"),
            "{outer}: {why}"
        );
    }
    let meant = Motion::In {
        frame: "train".into(),
        motion: Box::new(Motion::Warp {
            map: TimeMap::Rate { rate: 0.5, offset: 0.0 },
            motion: Box::new(walk.clone()),
        }),
    };
    let scene = scene_of(vec![train.clone(), body("walker", meant)]);
    assert_eq!(scene.validate(), Ok(()));
    let at = scene.poses().position(1, 10.0).to_array();
    assert!(gap(at, [100.0, 5.0, 0.0]) < 1e-12, "{at:?}");
    assert!(gap(at, [50.0, 5.0, 0.0]) > 40.0, "control: the train at the mapped clock is 50 m along");
}

/// **Minor 7 (g).** Criterion, written before measuring. In a scene with one broken frame (a body
/// in the frame of nothing) the other bodies in frames keep them: a walker on a train is where the
/// train and its walk put it, and only the broken body is placed with its frame at the origin.
#[test]
fn only_the_broken_body_loses_its_frame() {
    let train = body("train", pass([0.0; 3], [100.0, 0.0, 0.0], 0.0, 1.0));
    let local = Motion::Static { position: [0.0, 0.0, 1.0] };
    let on = |frame: &str| Motion::In { frame: frame.into(), motion: Box::new(local.clone()) };
    let scene = scene_of(vec![train, body("walker", on("train")), body("ghost", on("nothing"))]);
    assert!(scene.validate().is_err());
    let poses = cav_sim::Poses::new(&scene);
    assert!(gap(poses.position(1, 10.0).to_array(), [10.0, 0.0, 1.0]) < 1e-12, "the walker is on the train");
    assert_eq!(poses.position(2, 10.0).to_array(), [0.0, 0.0, 1.0], "the ghost is at the origin");
    // Control: the walker alone, with its train taken away, would be where the ghost is.
    let alone = scene_of(vec![body("walker", on("train"))]);
    assert_eq!(cav_sim::Poses::new(&alone).position(0, 10.0).to_array(), [0.0, 0.0, 1.0]);
}

/// **Minor 6.** One body's poses (`Poses::of`) are those of the whole scene's, bit for bit, for the
/// body and for the frames it is in, and the other bodies are at rest at the origin.
#[test]
fn the_poses_of_one_body_are_those_of_the_scene() {
    let scene = chain(30);
    let all = cav_sim::Poses::new(&scene);
    let one = cav_sim::Poses::of(&scene, 3);
    for t in [0.0, 0.5, 1.5, 2.5] {
        assert_eq!(bits(one.position(3, t).to_array()), bits(all.position(3, t).to_array()));
    }
    assert_eq!(one.breaks(3, -10.0, 10.0), all.breaks(3, -10.0, 10.0));
    let train = scene_of(vec![
        body("train", pass([0.0; 3], [100.0, 0.0, 0.0], 0.0, 1.0)),
        body(
            "walker",
            Motion::In { frame: "train".into(), motion: Box::new(pass([0.0; 3], [0.0, 5.0, 0.0], 1.0, 1.0)) },
        ),
    ]);
    let of = cav_sim::Poses::of(&train, 1);
    let all = cav_sim::Poses::new(&train);
    for t in [0.0, 2.0, 7.0] {
        assert_eq!(bits(of.position(1, t).to_array()), bits(all.position(1, t).to_array()));
    }
    // Control: the train's own place is the origin's in a poses of the walker alone only for bodies
    // outside its frames: ask for body 0 of a poses of body 1 and it is there, as its frame is.
    assert!(gap(of.position(0, 50.0).to_array(), [50.0, 0.0, 0.0]) < 1e-12);
    let lone = cav_sim::Poses::of(
        &scene_of(vec![
            body("a", pass([0.0; 3], [9.0, 0.0, 0.0], 0.0, 1.0)),
            body("b", Motion::Static { position: [1.0; 3] }),
        ]),
        1,
    );
    assert_eq!(
        lone.position(0, 5.0).to_array(),
        [0.0; 3],
        "a body that is not a frame of it is at rest at the origin"
    );
}

/// **Second review I3 (a):** nested `Repeat`s and sub-nanosecond `Repeat`s saturate promptly in
/// bounded memory and time, rather than multiplying `10⁵ × 10⁵ = 10¹⁰` `Time`s or collapsing seams
/// under 1-ns deduplication.
#[test]
fn nested_repeats_saturate_in_bounded_memory_and_time() {
    let started = std::time::Instant::now();
    // Two nested repeats that previously tried to push ~10¹⁰ `Time`s (~240 GB).
    let two_deep = Motion::Repeat {
        period: 0.04,
        motion: Box::new(Motion::Repeat {
            period: 4.0e-7,
            motion: Box::new(Motion::Sequence(vec![
                Piece { until: 2.0e-7, motion: pass([0.0; 3], [1.0e-5, 0.0, 0.0], 0.0, 50.0) },
                Piece { until: 4.0e-7, motion: pass([1.0e-5, 0.0, 0.0], [0.0; 3], 2.0e-7, 50.0) },
            ])),
        }),
    };
    let why = scene_of(vec![body("two", two_deep)]).validate().unwrap_err().to_string();
    assert!(why.contains("more than 100000 kinks"), "{why}");

    // Four nested repeats of 500 copies each (500⁴ = 6.25 × 10¹⁰).
    let mut four_deep = Motion::Static { position: [1.0, 0.0, 0.0] };
    for period in [1.6e-5, 8.0e-3, 4.0, 2000.0] {
        four_deep = Motion::Repeat { period, motion: Box::new(four_deep) };
    }
    let why = scene_of(vec![body("four", four_deep)]).validate().unwrap_err().to_string();
    assert!(why.contains("more than 100000 kinks"), "{why}");

    // A sub-nanosecond period (`4e-10` s < 1 ns dedup threshold) still saturates past `MAX_BREAKS`.
    let sub_ns = Motion::Repeat { period: 4.0e-10, motion: Box::new(Motion::Static { position: [0.0; 3] }) };
    let why = scene_of(vec![body("sub_ns", sub_ns)]).validate().unwrap_err().to_string();
    assert!(why.contains("more than 100000 kinks"), "{why}");
    assert!(started.elapsed().as_secs_f64() < 2.0, "took {:?}", started.elapsed());

    // Control: a nested repeat under the cap (~16,040 kinks over the 4010 s window) validates, and
    // the uncapped product of the first case's copy counts exceeds 10⁹.
    let under_cap = Motion::Repeat {
        period: 1.0,
        motion: Box::new(Motion::Repeat {
            period: 0.25,
            motion: Box::new(Motion::Static { position: [1.0, 0.0, 0.0] }),
        }),
    };
    assert_eq!(scene_of(vec![body("ok", under_cap)]).validate(), Ok(()));
    let (lo, hi) = cav_sim::Poses::window(10.0);
    let uncapped_product = ((hi - lo) / 0.04) * (0.04 / 4.0e-7);
    assert!(uncapped_product > 1.0e9, "control: uncapped nested copies = {uncapped_product:e}");
}

/// **Second review I3 (b, c):** a 60-body Fibonacci `In` DAG (`b_i = In(b_{i+1}, In(b_{i+2}, …))`),
/// a 200-body `Sequence` sub-window chain, and a 1,000-body chain on a 1 MB stack all validate,
/// list kinks and evaluate poses in linear time and bounded memory/stack.
#[test]
fn a_frame_dag_validates_and_evaluates_in_linear_time() {
    let started = std::time::Instant::now();
    let n = 60usize;
    let mut bodies = Vec::with_capacity(n);
    for i in 0..n {
        let motion = if i == n - 1 {
            pass([0.0; 3], [2.0, 0.0, 0.0], 1.0, 1.0)
        } else if i == n - 2 {
            Motion::In {
                frame: format!("b{}", i + 1),
                motion: Box::new(Motion::Static { position: [1.0, 0.0, 0.0] }),
            }
        } else {
            Motion::In {
                frame: format!("b{}", i + 1),
                motion: Box::new(Motion::In {
                    frame: format!("b{}", i + 2),
                    motion: Box::new(Motion::Static { position: [1.0, 0.0, 0.0] }),
                }),
            }
        };
        bodies.push(body(&format!("b{i}"), motion));
    }
    let dag = scene_of(bodies);
    assert_eq!(dag.validate(), Ok(()));
    let poses = dag.poses();
    assert_eq!(poses.breaks(0, -2000.0, 2100.0), [1.0, 3.0]);

    // Closed-form recurrence: p_{n-1}(t) = pass(t), p_{n-2}(t) = p_{n-1}(t) + 1,
    // p_i(t) = p_{i+1}(t) + p_{i+2}(t) + 1.
    let expected = |x_last: f64| -> f64 {
        let mut p = vec![0.0; n];
        p[n - 1] = x_last;
        p[n - 2] = x_last + 1.0;
        for i in (0..n - 2).rev() {
            p[i] = p[i + 1] + p[i + 2] + 1.0;
        }
        p[0]
    };
    let x0 = poses.position(0, 2.0).x;
    assert!((x0 - expected(1.0)).abs() <= 1.0e-3 * expected(1.0), "{x0} vs {}", expected(1.0));
    // Control: an unmemoised walk of the 60-body DAG visits Fib(60) > 10¹² paths, and moving `b59`
    // moves `b0` by Fib(60) times the shift.
    let mut ways = vec![1_u64; n];
    for i in (0..n - 2).rev() {
        ways[i] = ways[i + 1] + ways[i + 2];
    }
    assert!(ways[0] > 1_000_000_000_000, "control: Fib(60) = {}", ways[0]);
    let x_end = poses.position(0, 5.0).x;
    assert!(((x_end - x0) - ways[0] as f64).abs() <= 1.0e-3 * ways[0] as f64);

    // 200-body `Sequence` chain with distinct `until`s (previously 661,652 sub-window memo entries).
    let m = 200usize;
    let seq_bodies: Vec<_> = (0..m)
        .map(|i| {
            let motion = if i == m - 1 {
                pass([0.0; 3], [1.0, 0.0, 0.0], 0.0, 1.0)
            } else {
                let frame = format!("s{}", i + 1);
                Motion::Sequence(vec![
                    Piece {
                        until: 300.0 - i as f64,
                        motion: Motion::In {
                            frame: frame.clone(),
                            motion: Box::new(Motion::Static { position: [0.0; 3] }),
                        },
                    },
                    Piece {
                        until: 600.0 - i as f64,
                        motion: Motion::In { frame, motion: Box::new(Motion::Static { position: [0.0; 3] }) },
                    },
                ])
            };
            body(&format!("s{i}"), motion)
        })
        .collect();
    let seq_scene = scene_of(seq_bodies);
    assert_eq!(seq_scene.validate(), Ok(()));

    // 1,000-body linear chain evaluated on a 1 MB stack (matching WebAssembly's stack budget).
    let deep = chain(1000);
    let pos = std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(move || {
            assert_eq!(deep.validate(), Ok(()));
            let p = deep.poses();
            (p.position(0, 1.5).to_array(), p.is_turned(0), p.fastest(0), p.period(0))
        })
        .unwrap()
        .join()
        .unwrap();
    assert!(pos.0[0].is_finite());
    assert!(started.elapsed().as_secs_f64() < 3.0, "took {:?}", started.elapsed());
}

/// **Second review Minor 1:** tight polyline hairpins (`θ = π − δ` down to `δ = 10⁻⁷` rad) join
/// their arc to the outgoing line without `1 + a·b` catastrophic cancellation.
#[test]
fn hairpin_polyline_corners_join_without_cancellation() {
    for delta in [1.0e-4_f64, 1.0e-7] {
        let bx = -delta.cos();
        let by = delta.sin();
        let r = 1.0e-7;
        let path = Motion::Path {
            points: pts(&[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0 + 10.0 * bx, 10.0 * by, 0.0]]),
            curve: CurveKind::Polyline,
            corners: r,
            speed: 1.0,
            ramp: 0.0,
            start: 0.0,
        };
        assert_eq!(path.validate("motion"), Ok(()));
        let kinks = path.breaks();
        assert_eq!(kinks.len(), 4, "start, arc entry, arc exit, end: {kinks:?}");
        for &join in &kinks[1..3] {
            let before = path.position(join - 1.0e-12, G);
            let after = path.position(join + 1.0e-12, G);
            let jump = gap(before, after);
            assert!(jump <= 1.0e-11, "delta = {delta:e} at join {join}: jump {jump:e} m");
        }
        // Control: the `1.0 + dot(a, b)` formula loses digits at `δ = 10⁻⁷` rad and jumps > 0.1 mm.
        if delta == 1.0e-7 {
            let a = [1.0, 0.0, 0.0];
            let len_b = (bx * bx + by * by).sqrt();
            let b = [bx / len_b, by / len_b, 0.0];
            let c = (a[0] * b[0] + a[1] * b[1]).clamp(-1.0, 1.0);
            let old_half_cos = ((1.0 + c) * 0.5).sqrt();
            let true_half_cos = 0.5 * ((a[0] + b[0]).hypot(a[1] + b[1]));
            let centre_err = (r / old_half_cos - r / true_half_cos).abs();
            assert!(centre_err > 1.0e-4, "control: old formula centre error = {centre_err:e} m");
        }
    }
}

/// **Second review Minors 2, 3, 4:** `SceneSpec::validate` checks `Pendulum` joints at the scene's
/// own `gravity`; `Scale` checks child joints in scaled world metres; subnormal neighbour
/// separations and normals are refused without producing `NaN`.
#[test]
fn site_gravity_and_scale_govern_joint_checks_and_subnormals_are_refused() {
    // Minor 2: a plane pendulum repeating at Lunar gravity (`1.62` m/s²).
    let pendulum =
        Motion::Pendulum { pivot: [0.0, 0.0, 2.0], length: 1.0, major: 0.1, minor: 0.0, azimuth: 0.0 };
    let moon_g = 1.62;
    let p_moon = pendulum.period(moon_g).unwrap();
    let p_earth = pendulum.period(9.81).unwrap();
    let moon_repeat = Motion::Repeat { period: p_moon, motion: Box::new(pendulum.clone()) };
    let mut moon_scene = scene_of(vec![body("bob", moon_repeat.clone())]);
    moon_scene.array.instrument.gravity = moon_g;
    assert_eq!(moon_scene.validate(), Ok(()));
    // Control: at Earth's 9.81 m/s² (`Motion::validate` default), `p_moon` does not close, and on
    // the Moon scene `p_earth` is refused.
    assert!(moon_repeat.validate("motion").is_err());
    let mut wrong_period = moon_scene;
    wrong_period.bodies[0].motion = Motion::Repeat { period: p_earth, motion: Box::new(pendulum) };
    assert!(wrong_period.validate().is_err());

    // Minor 3: `Scale` checks child joints in world metres (`|factor| * unscaled_gap`).
    let seq_with_gap = |dx: f64| {
        Motion::Sequence(vec![
            Piece { until: 1.0, motion: Motion::Static { position: [0.0; 3] } },
            Piece { until: 2.0, motion: Motion::Static { position: [dx, 0.0, 0.0] } },
        ])
    };
    // Control: unscaled `9e-10` m <= 1 nm passes, while `2e-9` m > 1 nm fails.
    assert_eq!(seq_with_gap(9.0e-10).validate("m"), Ok(()));
    assert!(seq_with_gap(2.0e-9).validate("m").is_err());
    // Scaled up by `1e6`, `9e-10` m becomes a `0.9 mm` jump and is refused naming `9.000000e-4 m`.
    let blown_up = Motion::Scale { about: [0.0; 3], factor: 1.0e6, motion: Box::new(seq_with_gap(9.0e-10)) };
    let why = blown_up.validate("m").unwrap_err();
    assert!(why.contains("9.000000e-4 m"), "{why}");
    // Scaled down by `1e-6`, `2e-9` m becomes `2e-15` m in world metres and is accepted.
    let shrunk = Motion::Scale { about: [0.0; 3], factor: 1.0e-6, motion: Box::new(seq_with_gap(2.0e-9)) };
    assert_eq!(shrunk.validate("m"), Ok(()));

    // Minor 4: subnormal separations (`1e-200` m) and underflowing normals (`1e-160`) are refused
    // and never evaluate to NaN.
    let tiny_pass = Motion::Pass { from: [0.0; 3], to: [1.0e-200, 0.0, 0.0], start: 0.0, speed: 1.0 };
    assert!(tiny_pass.validate("m").unwrap_err().contains("Pass.to"));
    let tiny_path = Motion::Path {
        points: pts(&[[0.0; 3], [1.0e-200, 0.0, 0.0], [1.0, 0.0, 0.0]]),
        curve: CurveKind::Polyline,
        corners: 0.0,
        speed: 1.0,
        ramp: 0.0,
        start: 0.0,
    };
    assert!(tiny_path.validate("m").unwrap_err().contains("Path.points[1]"));
    assert!(tiny_path.position(0.5, G).iter().all(|c| c.is_finite()));
    let tiny_stops = Motion::Waypoints {
        stops: vec![
            cav_sim::Stop { at: [0.0; 3], dwell: 0.0 },
            cav_sim::Stop { at: [1.0e-200, 0.0, 0.0], dwell: 0.0 },
        ],
        speed: 1.0,
        corners: 0.0,
        start: 0.0,
    };
    assert!(tiny_stops.validate("m").unwrap_err().contains("Waypoints.stops[1]"));
    let tiny_mirror = Motion::Mirror {
        point: [0.0; 3],
        normal: [1.0e-160, 0.0, 0.0],
        motion: Box::new(Motion::Static { position: [1.0, 2.0, 3.0] }),
    };
    assert!(tiny_mirror.validate("m").unwrap_err().contains("Mirror.normal"));
    assert!(tiny_mirror.position(0.0, G).iter().all(|c| c.is_finite()));
    // Control: separations above `1e-12` m are accepted.
    let ok_pass = Motion::Pass { from: [0.0; 3], to: [1.0e-6, 0.0, 0.0], start: 0.0, speed: 1.0 };
    assert_eq!(ok_pass.validate("m"), Ok(()));
}

/// **Third review I1a:** ultra-short `Repeat.period` values (`<= 2e-28` s, subnormals down to
/// `5e-324` s) saturate `breaks` past `MAX_BREAKS` so `SceneSpec::validate` refuses them promptly,
/// and `fastest` clamps to `f64::MAX` instead of overflowing `1.0 / period` to `+∞`.
#[test]
fn tiny_repeat_periods_saturate_kinks_and_keep_fastest_finite() {
    let closed_keys = |p: f64| Motion::Keys {
        keys: vec![Key { t: 0.0, at: [0.0; 3] }, Key { t: p, at: [0.0; 3] }],
        between: Between::Linear,
    };
    let start = std::time::Instant::now();
    for period in [1.0e-12, 2.0e-28, 1.0e-30, 1.0e-310, f64::from_bits(1)] {
        for inner in [
            closed_keys(period),
            Motion::Pass { from: [0.0; 3], to: [1.0, 0.0, 0.0], start: 1.0, speed: 1.0 },
        ] {
            let motion = Motion::Repeat { period, motion: Box::new(inner) };
            assert!(motion.fastest(G).is_finite(), "period {period:e}: fastest is finite");
            assert!(motion.frequency(G).is_none_or(f64::is_finite), "period {period:e}: frequency is finite");
            let scene = scene_of(vec![body("buzz", motion)]);
            assert!(scene.poses().fastest(0).is_finite(), "period {period:e}: poses.fastest is finite");
            let why = scene.validate().expect_err(&format!("period {period:e} must saturate MAX_BREAKS")).0;
            assert!(why.contains("more than 100000 kinks"), "period {period:e}: {why}");
        }
    }
    assert!(start.elapsed().as_secs_f64() < 1.0, "tiny-period saturation took {:?}", start.elapsed());

    // Control: `f64 as i64` saturates `(2e-9 / 1e-30).ceil()` to `i64::MAX` (which exited after 1
    // kink before the fix), `1.0 / 1e-310` overflows to `+inf` without clamping, and a 1 s repeat
    // validates cleanly.
    assert_eq!((2.0e-9 / 1.0e-30_f64).ceil() as i64, i64::MAX);
    assert!((1.0 / 1.0e-310_f64).is_infinite());
    let sane = Motion::Repeat { period: 1.0, motion: Box::new(closed_keys(1.0)) };
    assert_eq!(scene_of(vec![body("sane", sane)]).validate(), Ok(()));
}

/// **Third review I1b:** warped `Repeat`s whose mapped clock exceeds `i64::MAX / 4` copies still
/// saturate `breaks` past `MAX_BREAKS` (and list their kinks on narrow windows), whether `period`
/// is sub-nanosecond or above `2` ns and whether another high-rate `Warp` sits outside.
#[test]
fn warped_repeats_past_i64_copy_indices_saturate_and_list_kinks() {
    let closed = |p: f64| Motion::Keys {
        keys: vec![
            Key { t: 0.0, at: [0.0; 3] },
            Key { t: 0.5 * p, at: [0.1, 0.0, 0.0] },
            Key { t: p, at: [0.0; 3] },
        ],
        between: Between::Linear,
    };
    // Repro A: sub-ns period (`4e-10` s) under `offset = 1e9` (`t / period ≈ 2.5e18 > i64::MAX / 4`).
    let repro_a = Motion::Warp {
        map: TimeMap::Rate { rate: 1.0, offset: 1.0e9 },
        motion: Box::new(Motion::Repeat { period: 4.0e-10, motion: Box::new(closed(4.0e-10)) }),
    };
    // Repro B1 & B2: `period = 1e-3` s (`> 2` ns) pushed to `t ≈ 1e18` s (`t / period = 1e21`).
    let repro_b1 = Motion::Warp {
        map: TimeMap::Rate { rate: 1.0e6, offset: 0.0 },
        motion: Box::new(Motion::Warp {
            map: TimeMap::Rate { rate: 1.0, offset: 1.0e12 },
            motion: Box::new(Motion::Repeat { period: 1.0e-3, motion: Box::new(closed(1.0e-3)) }),
        }),
    };
    let repro_b2 = Motion::Warp {
        map: TimeMap::Rate { rate: 1.0, offset: 1.0e12 },
        motion: Box::new(Motion::Warp {
            map: TimeMap::Rate { rate: 1.0e6, offset: 0.0 },
            motion: Box::new(Motion::Repeat { period: 1.0e-3, motion: Box::new(closed(1.0e-3)) }),
        }),
    };
    // Repro B3: `period = 1e-4` s (`> 2` ns) under `rate = 1e6` (`1e-4 / 1e6 = 0.1` ns in scene
    // time, which would collapse under 1-ns dedup if only the first 300k copies were emitted).
    let repro_b3 = Motion::Warp {
        map: TimeMap::Rate { rate: 1.0e6, offset: 0.0 },
        motion: Box::new(Motion::Repeat { period: 1.0e-4, motion: Box::new(closed(1.0e-4)) }),
    };
    for (name, motion) in [("A", repro_a), ("B1", repro_b1), ("B2", repro_b2), ("B3", repro_b3)] {
        let why = scene_of(vec![body(name, motion)]).validate().expect_err(name).0;
        assert!(why.contains("more than 100000 kinks"), "{name}: {why}");
    }

    // Narrow window at `t_m ≈ 1e18` s (`|t_m / 0.4| = 2.5e18 > i64::MAX / 4`, only 2.5 copies wide):
    // `try_copy_of` returns `None` and the `Time`-stepping fallback still lists the seams and keys.
    let late_narrow = Motion::Warp {
        map: TimeMap::Rate { rate: 1.0e6, offset: 0.0 },
        motion: Box::new(Motion::Warp {
            map: TimeMap::Rate { rate: 1.0, offset: 1.0e12 },
            motion: Box::new(Motion::Repeat { period: 0.4, motion: Box::new(closed(0.4)) }),
        }),
    };
    let kinks = late_narrow.breaks_within(0.0, 1.0e-6);
    assert!(kinks.len() >= 5, "2.5 copies of 2 kinks/copy at 1e18 s: {kinks:?}");

    // Control: clamping copy indices to `i64::MAX / 4` on Repro A's window gives `first == raw_last`
    // (`raw_last - first == 0 <= 2`), and a wide period (`100` s) under `offset = 1e9` is accepted.
    let limit = (i64::MAX / 4) as f64;
    let clamped_lo = ((1.0e9 - 2000.0) / 4.0e-10_f64).floor().min(limit) as i64;
    let clamped_hi = ((1.0e9 + 2010.0) / 4.0e-10_f64).floor().min(limit) as i64;
    assert_eq!(clamped_hi - clamped_lo, 0);
    let wide = Motion::Warp {
        map: TimeMap::Rate { rate: 1.0, offset: 1.0e9 },
        motion: Box::new(Motion::Repeat { period: 100.0, motion: Box::new(closed(100.0)) }),
    };
    assert_eq!(scene_of(vec![body("wide", wide)]).validate(), Ok(()));
}

/// **Third review M1 (plus tree velocity & `Live`-in-combinator guard):** a `1e12` s `Repeat`
/// queried on a narrow sub-window near `5e11` s subtracts `lo.minus(base)` in `Time` so child kinks
/// within `30` µs of `lo` are kept to sub-nanosecond accuracy; `Motion::velocity` differentiates
/// trees and `Motion::Live` inside a combinator is refused in words.
#[test]
fn decade_scale_repeat_subwindow_keeps_sub_nanosecond_kinks() {
    let pulse = Motion::Sequence(vec![
        Piece {
            until: 5.0e-5,
            motion: Motion::Pass { from: [0.0; 3], to: [1.0, 0.0, 0.0], start: 0.0, speed: 20_000.0 },
        },
        Piece {
            until: 1.0e-4,
            motion: Motion::Pass { from: [1.0, 0.0, 0.0], to: [0.0; 3], start: 5.0e-5, speed: 20_000.0 },
        },
    ]);
    let inner = Motion::Repeat { period: 1.0, motion: Box::new(pulse) };
    let outer = Motion::Repeat { period: 1.0e12, motion: Box::new(inner.clone()) };
    let t0 = Time::from_seconds(5.0e11);
    let lo = t0 + 4.0e-5;
    let hi = t0 + 0.5;
    let target = t0 + 5.0e-5;
    let found = outer.breaks_within(lo, hi);
    assert!(
        found.iter().any(|&k| k.since_exact(target).abs() < 1.0e-9),
        "expected kink at 5e11 + 50 µs in {found:?}"
    );
    // Control: `lo.since_exact(Time::ZERO) - 1e-7` rounds up by +21 µs (`ulp(5e11) ≈ 61 µs`) past
    // `target`, missing the kink at `5e11 + 50` µs.
    let lossy_sub_lo = Time::from_seconds((lo.since_exact(Time::ZERO) - 1.0e-7).max(0.0));
    assert!(lossy_sub_lo > target, "control: f64 sub_lo overshoots target ({lossy_sub_lo} > {target})");
    let missed = inner.breaks_within(lossy_sub_lo, hi);
    assert!(!missed.iter().any(|&k| k.since_exact(target).abs() < 1.0e-9));

    // Tree analytical velocity matches central differences, and `Live` inside a combinator is refused.
    let tree = Motion::Scale {
        about: [1.0, 0.0, 0.0],
        factor: 2.0,
        motion: Box::new(Motion::Warp {
            map: TimeMap::Eased { from: 0.0, until: 4.0, ease: Ease::Smoothstep },
            motion: Box::new(Motion::Path {
                points: pts(&[[0.0; 3], [3.0, 1.0, 0.0], [5.0, 4.0, 2.0]]),
                curve: CurveKind::CatmullRom,
                corners: 0.0,
                speed: 1.5,
                ramp: 0.5,
                start: 0.2,
            }),
        }),
    };
    let (t, h) = (1.7, 1.0e-6);
    let (pa, pb) = (tree.position(t - h, G), tree.position(t + h, G));
    let v = tree.velocity(t, G);
    let centred = [(pb[0] - pa[0]) / (2.0 * h), (pb[1] - pa[1]) / (2.0 * h), (pb[2] - pa[2]) / (2.0 * h)];
    assert!(gap(v, centred) < 1.0e-7, "{v:?} vs {centred:?}");
    let live_in_sum = Motion::Sum(vec![Motion::starter("Live", [0.0; 3]).unwrap()]);
    assert!(live_in_sum.validate("bodies[0].motion").unwrap_err().contains("Live"));
}
