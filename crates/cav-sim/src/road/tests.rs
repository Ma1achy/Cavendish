//! TASK-S6-25's tests: road kinematics (K1 to K4 of `docs/research/vehicles.md` §7, and the
//! checks under them), each with a control arm that fails when the property is broken.
//!
//! Pass criteria, written before any number was measured:
//! * **K1** over every arc of 100 random lanes the lateral acceleration `v² κ` stays within the
//!   class's limit + 1e-9 m/s² at 3,000 times of each drive; the cornering cap binds (the drive
//!   comes within 1 % of the limit on some arc of at least 90 of the 100 lanes, so the test is not
//!   vacuous). For cubic lanes the same at 4,000 dense times. The cap's curvature of a cubic is
//!   a sampled one: the dense maximum of a Catmull–Rom piece's curvature must be within the
//!   1 % margin of the sampled one. Controls: a drive with no cornering cap breaks the limit on
//!   at least 95 lanes; a 3-sample curvature misses the cubic's maximum by more than the margin
//!   on at least one lane.
//! * **K1b** the profile's acceleration is within the class's acceleration and braking, its jerk
//!   is 0 or ±the limit, and it is the position's derivative: `ds/dt = v` and `dv/dt = a` by
//!   finite differences within 1e-6; it ends on the lane's end at rest (≤ 1e-9 m). Control: a
//!   drive with no jerk limit has jerk above the limit.
//! * **K2** the stopping distance from a cruise `v` at deceleration `b` with no jerk limit is
//!   `v²/2b` within 1e-9 relative; with jerk `j`, `v²/2b + v b/2j` within 1e-9 relative. Controls:
//!   a deceleration 10 % off, and `v²/2b` for a jerk-limited stop (which is 75 % short).
//! * **K3** the centre of mass's velocity points at the heading plus `β = atan(l_r κ)` within
//!   1e-7 rad (a 4-point finite difference of its position), the heading's rate equals
//!   `v tan δ / L` within 1e-6 rad/s, `δ = atan(L κ)`. Controls: leaving `β` out misses by more
//!   than 100× the tolerance on a 15 m arc, and a 10 % wrong wheelbase breaks the rate.
//! * **K4** with the tractor's rear axle on a circle of `R₁ = 12.5 m` (the lane's arc, not the
//!   Directive's ring): off-tracking `R_front − R₂` and the hitch angle match an independent
//!   construction of the geometry (kingpin, trailer axle on its own circle, trailer axis
//!   tangent to it) within 1e-9, and a radius below `√(L₂² − a²)` is **refused** in words, one
//!   just above is not. Controls: a sign error in the hitch angle, and a point trailer
//!   (`L₂ = 0`), miss by more than 1e-3.

use super::*;
use crate::motion_tree::Point;
use crate::vehicle::classes;
use std::f64::consts::{FRAC_PI_2, PI};

/// A xorshift64* generator: the same lanes on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

/// Points of a random walk: steps of `step` metres, each turning by up to `turn` radians.
fn walk(rng: &mut Rng, n: usize, step: (f64, f64), turn: f64) -> Vec<V> {
    let (mut p, mut heading) = ([0.0, 0.0, 0.0], rng.between(0.0, 2.0 * PI));
    let mut out = vec![p];
    for _ in 1..n {
        heading += rng.between(-turn, turn);
        let len = rng.between(step.0, step.1);
        p = [p[0] + len * heading.cos(), p[1] + len * heading.sin(), p[2]];
        out.push(p);
    }
    out
}

/// A random polyline lane with arcs of radius 9 to 12 m (every class's lock allows it) and turns
/// up to 100° (the arcs then fit the 40 m legs).
fn polyline_lane(rng: &mut Rng) -> Lane {
    loop {
        let points = walk(rng, 7, (40.0, 90.0), 100.0_f64.to_radians());
        let radius = rng.between(9.0, 12.0);
        if let Ok(lane) = Lane::from_points(&points, CurveKind::Polyline, radius) {
            return lane;
        }
    }
}

/// A random Catmull–Rom lane: gentle turns (up to 35°), so the radius stays well above the lock.
fn spline_lane(rng: &mut Rng) -> Lane {
    let points = walk(rng, 8, (40.0, 80.0), 35.0_f64.to_radians());
    Lane::from_points(&points, CurveKind::CatmullRom, 0.0).expect("a gentle spline is a lane")
}

/// The largest `|v² κ|` of a drive at `n` times spread over it, and the largest at its kinks.
fn worst_lateral(drive: &Drive, n: usize) -> f64 {
    let (t0, t1) = (drive.start, drive.start + drive.duration());
    let mut worst = 0.0_f64;
    for i in 0..=n {
        worst = worst.max(drive.state(t0 + (t1 - t0) * i as f64 / n as f64).lateral.abs());
    }
    for t in drive.kinks() {
        worst = worst.max(drive.state(t).lateral.abs());
    }
    worst
}

fn drive(lane: &Lane, class: VehicleClass, cruise: f64) -> Drive {
    let chassis = Chassis::of_class(class);
    Drive::plan(lane, &chassis, &Request::cruising(cruise.min(chassis.limits.speed)))
        .unwrap_or_else(|e| panic!("{class:?}: {e}"))
}

#[test]
fn the_limits_table_is_usable_and_within_the_models_validity() {
    for class in VehicleClass::ALL {
        let l = Limits::of_class(class);
        l.check().unwrap_or_else(|e| panic!("{class:?}: {e}"));
        assert!(l.lateral <= MAX_LATERAL, "{class:?}");
        assert!(l.emergency >= l.brake && l.brake > 0.0 && l.accel > 0.0, "{class:?}");
    }
    // The sources' own numbers, the ones read: SUMO passenger accel 2.6, truck 1.3, trailer 1.0,
    // bus 1.2, motorcycle 6, bicycle 1.2; UN R13's 5.0 m/s² floor for heavy vehicles; MAN's 39°.
    assert_eq!(Limits::of_class(VehicleClass::Hatchback).accel, 2.6);
    assert_eq!(Limits::of_class(VehicleClass::RigidLorry).accel, 1.3);
    assert_eq!(Limits::of_class(VehicleClass::ArticulatedLorry).accel, 1.0);
    assert_eq!(Limits::of_class(VehicleClass::Bus).accel, 1.2);
    assert_eq!(Limits::of_class(VehicleClass::Motorbike).accel, 6.0);
    assert_eq!(Limits::of_class(VehicleClass::Bicycle).accel, 1.2);
    assert_eq!(Limits::of_class(VehicleClass::Bus).emergency, 5.0);
    assert!((Limits::of_class(VehicleClass::RigidLorry).steer.to_degrees() - 39.0).abs() < 1e-12);
    // Control: a limit beyond the model's validity, and a nonsense one, are refused in words.
    let bad = Limits { lateral: 5.0, ..Limits::of_class(VehicleClass::Hatchback) };
    assert!(bad.check().unwrap_err().0.contains("not valid"));
    let bad = Limits { brake: 0.0, ..Limits::of_class(VehicleClass::Hatchback) };
    assert!(bad.check().unwrap_err().0.contains("brake"));
    let bad = Limits { emergency: 1.0, ..Limits::of_class(VehicleClass::Hatchback) };
    assert!(bad.check().is_err());
}

#[test]
fn a_chassis_has_its_centre_where_the_layout_puts_it() {
    for class in VehicleClass::ALL {
        let c = Chassis::of_class(class);
        let spec = classes::spec(class);
        assert_eq!(c.wheelbase, spec.wheelbase);
        if class == VehicleClass::ArticulatedLorry {
            assert_eq!(c.rear_to_centre, 0.0);
        } else {
            // l_r = L × the front axle's share of the weight.
            let share = spec.properties().front_fraction(spec.wheelbase);
            assert!((c.rear_to_centre - c.wheelbase * share).abs() < 1e-12, "{class:?}");
            assert!(
                c.rear_to_centre > 0.0 && c.rear_to_centre < c.wheelbase,
                "{class:?}: {}",
                c.rear_to_centre
            );
        }
    }
}

#[test]
fn a_lane_knows_its_signed_curvature() {
    // A left turn of radius 12 then a right turn of 15, on the straight between them.
    let points = [[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [60.0, 60.0, 0.0]];
    let left = Lane::from_points(&points, CurveKind::Polyline, 12.0).unwrap();
    let arc_mid = 60.0 - 12.0 + 0.5 * FRAC_PI_2 * 12.0;
    assert!((left.curvature(arc_mid) - 1.0 / 12.0).abs() < 1e-12);
    assert!(left.curvature(10.0).abs() < 1e-15);
    let points = [[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [60.0, -60.0, 0.0]];
    let right = Lane::from_points(&points, CurveKind::Polyline, 15.0).unwrap();
    let arc_mid = 60.0 - 15.0 + 0.5 * FRAC_PI_2 * 15.0;
    assert!((right.curvature(arc_mid) + 1.0 / 15.0).abs() < 1e-12, "a right turn is negative");
    assert!((left.min_radius() - 12.0).abs() < 1e-9);
    assert!(
        Lane::from_points(&[[0.0; 3], [10.0, 0.0, 0.0]], CurveKind::Polyline, 0.0)
            .unwrap()
            .min_radius()
            .is_infinite()
    );
    // The heading follows: east, then north after the left turn.
    assert!(left.heading(10.0).abs() < 1e-12);
    assert!((left.heading(left.length() - 1.0) - FRAC_PI_2).abs() < 1e-9);
}

#[test]
fn a_splines_curvature_is_the_rate_its_heading_turns() {
    // Independent of the closed form: dψ/ds by a central difference of the heading.
    let mut rng = Rng(7);
    let mut worst = 0.0_f64;
    for _ in 0..20 {
        let lane = spline_lane(&mut rng);
        let bounds = lane.boundaries();
        for w in bounds.windows(2) {
            for i in 1..10 {
                let s = w[0] + (w[1] - w[0]) * f64::from(i) / 10.0;
                let h = 1.0e-4;
                let (a, b) = (lane.heading(s - h), lane.heading(s + h));
                let turn = (b - a + PI).rem_euclid(2.0 * PI) - PI;
                worst = worst.max((turn / (2.0 * h) - lane.curvature(s)).abs());
            }
        }
    }
    // Criterion (written before measuring): 1e-6 1/m, the difference's own error at h = 1e-4.
    assert!(worst < 1e-6, "worst curvature miss {worst:e}");
    // Control: the sign. A mirrored lane has the opposite curvature, so a test that took the
    // magnitude only would pass this one and fail the next.
    let points = [[0.0, 0.0, 0.0], [50.0, 10.0, 0.0], [100.0, 0.0, 0.0], [150.0, -10.0, 0.0]];
    let mirrored: Vec<V> = points.iter().map(|p| [p[0], -p[1], p[2]]).collect();
    let (a, b) = (
        Lane::from_points(&points, CurveKind::CatmullRom, 0.0).unwrap(),
        Lane::from_points(&mirrored, CurveKind::CatmullRom, 0.0).unwrap(),
    );
    for i in 1..20 {
        let s = a.length() * f64::from(i) / 20.0;
        assert!((a.curvature(s) + b.curvature(s)).abs() < 1e-12);
    }
    assert!(a.curvature(a.length() * 0.2).abs() > 1e-4, "the control lane does bend");
}

#[test]
fn a_motion_trees_path_is_a_lane_and_a_sharp_corner_is_refused() {
    let points = vec![Point([0.0, 0.0, 0.0]), Point([60.0, 0.0, 0.0]), Point([60.0, 60.0, 0.0])];
    let path = |corners| Motion::Path {
        points: points.clone(),
        curve: CurveKind::Polyline,
        corners,
        speed: 1.0,
        ramp: 0.0,
        start: 0.0,
    };
    let lane = Lane::from_motion(&path(12.0)).unwrap();
    let direct =
        Lane::from_points(&[[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [60.0, 60.0, 0.0]], CurveKind::Polyline, 12.0)
            .unwrap();
    assert_eq!(lane.length().to_bits(), direct.length().to_bits());
    // Control: a corner with no radius is a kink no vehicle can follow.
    let e = Lane::from_motion(&path(0.0)).unwrap_err();
    assert!(e.0.contains("sharp corner"), "{e}");
    // And a motion that is not a path is no lane.
    let e = Lane::from_motion(&Motion::Static { position: [0.0; 3] }).unwrap_err();
    assert!(e.0.contains("Path"), "{e}");
}

#[test]
fn a_lateral_never_exceeds_its_limit() {
    // K1. 100 random lanes, a class each in turn.
    let mut rng = Rng(0x00C0_FFEE);
    let (mut binds, mut broken) = (0, 0);
    for k in 0..100 {
        let lane = polyline_lane(&mut rng);
        let class = VehicleClass::ALL[k % VehicleClass::ALL.len()];
        let limit = Limits::of_class(class).lateral;
        let planned = drive(&lane, class, 40.0);
        let worst = worst_lateral(&planned, 3000);
        assert!(worst <= limit + 1e-9, "lane {k} {class:?}: {worst} > {limit}");
        if worst >= 0.99 * limit {
            binds += 1;
        }
        // Control: the same lane with no cornering cap goes through its arcs at the cruise speed.
        let chassis =
            Chassis { limits: Limits::of_class(class).without_cornering(), ..Chassis::of_class(class) };
        let free = Drive::plan(&lane, &chassis, &Request::cruising(Limits::of_class(class).speed.min(40.0)))
            .unwrap();
        if worst_lateral(&free, 3000) > limit + 1e-9 {
            broken += 1;
        }
    }
    eprintln!("K1: binds {binds}, control broken {broken}");
    assert!(binds >= 90, "the cap binds on only {binds} of 100 lanes");
    assert!(broken >= 95, "the control breaks the limit on only {broken} of 100 lanes");
}

#[test]
fn a_cubic_lane_keeps_its_lateral_limit_too() {
    let mut rng = Rng(99);
    let mut over = 0;
    for k in 0..30 {
        let lane = spline_lane(&mut rng);
        let class = VehicleClass::ALL[k % VehicleClass::ALL.len()];
        let limit = Limits::of_class(class).lateral;
        let planned = drive(&lane, class, 40.0);
        let worst = worst_lateral(&planned, 4000);
        assert!(worst <= limit + 1e-9, "spline {k} {class:?}: {worst} > {limit}");
        let chassis =
            Chassis { limits: Limits::of_class(class).without_cornering(), ..Chassis::of_class(class) };
        let free = Drive::plan(&lane, &chassis, &Request::cruising(Limits::of_class(class).speed.min(40.0)))
            .unwrap();
        over += usize::from(worst_lateral(&free, 4000) > limit + 1e-9);
    }
    assert!(over >= 25, "the control exceeds the limit on only {over} of 30 splines");
}

/// The dense maximum of `|κ|` over a piece, from `n` samples in its interior.
fn dense_curvature(lane: &Lane, lo: f64, hi: f64, n: u32) -> f64 {
    (0..n)
        .map(|i| norm(lane.route.turning(lo + (hi - lo) * (f64::from(i) + 0.5) / f64::from(n))))
        .fold(0.0, f64::max)
}

#[test]
fn the_curvature_bound_of_a_cubic_is_certified_and_tight() {
    // Criteria (written before measuring): on 40 random splines the bound is never below the dense
    // maximum of 4,000 samples a piece (ratio dense / bound ≤ 1) and within 1 % of it (the
    // tolerance is 1e-3 above the largest curvature found, so ≥ 0.99 shows it is not slack). Control: a
    // 3-sample curvature (the kind of estimate the first version made) is below the dense maximum by
    // more than 1 %, so the test tells a bound from a sample.
    let mut rng = Rng(5);
    let (mut lowest, mut highest, mut coarse_ratio) = (f64::INFINITY, 0.0_f64, 0.0_f64);
    for _ in 0..40 {
        let lane = spline_lane(&mut rng);
        for w in lane.boundaries().windows(2) {
            let dense = dense_curvature(&lane, w[0], w[1], 4000);
            let bound = lane.curvature_max(w[0], w[1]);
            lowest = lowest.min(dense / bound);
            highest = highest.max(dense / bound);
            let coarse = dense_curvature(&lane, w[0], w[1], 3);
            coarse_ratio = coarse_ratio.max(dense / coarse);
        }
    }
    eprintln!("curvature bound: dense/bound in [{lowest}, {highest}], 3-sample control {coarse_ratio}");
    assert!(highest <= 1.0, "a dense sample is above the bound: {highest}");
    assert!(lowest >= 0.99, "the bound is slack: {lowest}");
    assert!(coarse_ratio > 1.01, "the control is not tight: {coarse_ratio}");
}

/// A Catmull–Rom lane with a near-cusp: the path doubles back on itself in 12 m.
fn zig_points() -> [V; 5] {
    [[0.0, 0.0, 0.0], [20.0, 0.0, 0.0], [24.0, 12.0, 0.0], [20.0, 1.0, 0.0], [0.0, 6.0, 0.0]]
}

#[test]
fn a_lane_with_a_near_cusp_has_its_true_curvature_and_is_not_driven() {
    // The reviewer's lane: its true minimum radius is 0.018 m, and a 64-sample estimate said 2.56 m.
    // Criteria: the bound covers a 100,000-sample maximum a piece (ratio ≤ 1); the car's
    // plan is refused for its steering; the sampled control (64 samples) is more than 10× under the truth.
    let lane =
        Lane::from_points(&zig_points(), CurveKind::CatmullRom, 0.0).expect("a finite, if sharp, curve");
    let (mut dense, mut coarse) = (0.0_f64, 0.0_f64);
    for w in lane.boundaries().windows(2) {
        dense = dense.max(dense_curvature(&lane, w[0], w[1], 100_000));
        coarse = coarse.max(dense_curvature(&lane, w[0], w[1], 64));
    }
    let bound = 1.0 / lane.min_radius();
    eprintln!("zig: bound {bound}, dense {dense}, 64-sample {coarse}, min radius {} m", lane.min_radius());
    // Tightness is claimed for smooth lanes only: near a cusp the bound may stay loose at its depth limit.
    assert!(dense <= bound, "bound {bound} against dense {dense}");
    assert!(coarse < 0.1 * dense, "the 64-sample control sees {} of the truth", coarse / dense);
    assert!(lane.min_radius() < 0.1);
    let e = Drive::plan(&lane, &Chassis::of_class(VehicleClass::Hatchback), &Request::cruising(10.0))
        .unwrap_err();
    assert!(e.0.contains("steering"), "{e}");
    // A true cusp (the speed vanishes) is refused when the lane is built.
    let cusp = [[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0], [10.0, 0.0, 0.0]];
    assert!(Lane::from_points(&cusp, CurveKind::Bezier, 0.0).is_err_and(|e| e.0.contains("cusp")));
}

#[test]
fn the_curvature_bound_holds_on_hard_splines_too() {
    // 200 splines with turns up to 140° (the reviewer's failure was a sharp one): the bound still
    // covers the dense maximum.
    let mut rng = Rng(77);
    let mut worst = 0.0_f64;
    for _ in 0..200 {
        let points = walk(&mut rng, 6, (6.0, 30.0), 140.0_f64.to_radians());
        let Ok(lane) = Lane::from_points(&points, CurveKind::CatmullRom, 0.0) else { continue };
        for w in lane.boundaries().windows(2) {
            worst = worst.max(dense_curvature(&lane, w[0], w[1], 5000) / lane.curvature_max(w[0], w[1]));
        }
    }
    assert!(worst <= 1.0, "dense / bound = {worst}");
    assert!(worst > 0.5, "no spline was hard enough to test ({worst})");
}

#[test]
fn the_profile_respects_its_accelerations_and_its_jerk() {
    // K1b. Independent of the segment algebra: ds/dt and dv/dt by finite differences.
    let mut rng = Rng(11);
    for k in 0..20 {
        let lane = polyline_lane(&mut rng);
        let class =
            [VehicleClass::Hatchback, VehicleClass::Bus, VehicleClass::RigidLorry, VehicleClass::Motorbike]
                [k % 4];
        let lim = Limits::of_class(class);
        let d = drive(&lane, class, 40.0);
        let (end_t, h) = (d.duration(), 1.0e-4);
        // Ends: set off from the lane's start, rest at its end.
        assert!(d.state(0.0).distance.abs() < 1e-12 && d.state(0.0).speed == 0.0);
        let last = d.state(end_t + 1.0);
        assert!((last.distance - lane.length()).abs() < 1e-9, "ends {} of {}", last.distance, lane.length());
        assert!(last.speed.abs() < 1e-9);
        let kinks = d.kinks();
        for i in 1..2000 {
            let t = end_t * f64::from(i) / 2000.0;
            // Away from the kinks, where the central difference is exact to O(h²).
            if kinks.iter().any(|&q| (q - t).abs() < 2.0 * h) {
                continue;
            }
            let (a, b, c) = (d.state(t - h), d.state(t), d.state(t + h));
            assert!(((c.distance - a.distance) / (2.0 * h) - b.speed).abs() < 1e-6, "ds/dt at {t}");
            assert!(((c.speed - a.speed) / (2.0 * h) - b.accel).abs() < 1e-6, "dv/dt at {t}");
            assert!(b.accel <= lim.accel + 1e-12 && b.accel >= -lim.brake - 1e-12, "a = {} at {t}", b.accel);
            assert!(b.speed <= lim.speed + 1e-12 && b.speed >= -1e-12);
            let jerk = (c.accel - a.accel) / (2.0 * h);
            assert!(jerk.abs() <= lim.jerk + 1e-6, "jerk {jerk} at {t}");
        }
        // The piece list itself: jerk 0 or ±j, acceleration continuous at every joint.
        for pair in d.segs.windows(2) {
            let end = pair[0].at(pair[0].dur);
            assert!(
                (end.2 - pair[1].a0).abs() < 1e-12,
                "acceleration jumps from {} to {}",
                end.2,
                pair[1].a0
            );
        }
        for s in &d.segs {
            assert!(s.jerk == 0.0 || (s.jerk.abs() - lim.jerk).abs() < 1e-12);
        }
    }
    // Control: with no jerk limit the acceleration jumps, and the same check says so.
    let lane = Lane::from_points(&[[0.0; 3], [400.0, 0.0, 0.0]], CurveKind::Polyline, 0.0).unwrap();
    let chassis = Chassis {
        limits: Chassis::of_class(VehicleClass::Hatchback).limits.without_jerk(),
        ..Chassis::of_class(VehicleClass::Hatchback)
    };
    let d = Drive::plan(&lane, &chassis, &Request::cruising(20.0)).unwrap();
    let jumped = d.segs.windows(2).any(|p| (p[0].at(p[0].dur).2 - p[1].a0).abs() > 1.0);
    assert!(jumped, "an unlimited jerk should be a step in acceleration");
}

/// The distance before the lane's end at which the final slowing begins.
fn braking_distance(d: &Drive, cruise: f64) -> f64 {
    let cruise_seg = d
        .segs
        .iter()
        .rev()
        .find(|s| s.jerk == 0.0 && s.a0 == 0.0 && (s.v0 - cruise).abs() < 1e-9)
        .expect("a cruise piece");
    d.lane.length() - (cruise_seg.s0 + cruise_seg.v0 * cruise_seg.dur)
}

#[test]
fn a_braking_stop_is_v2_over_2b() {
    // K2. A straight 600 m lane, cruise 20 m/s, a hatchback: the final stop's distance.
    let lane = Lane::from_points(&[[0.0; 3], [600.0, 0.0, 0.0]], CurveKind::Polyline, 0.0).unwrap();
    let base = Chassis::of_class(VehicleClass::Hatchback);
    let (v, b, j) = (20.0, base.limits.brake, base.limits.jerk);
    // No jerk limit: v²/2b.
    let stiff = Chassis { limits: base.limits.without_jerk(), ..base };
    let d = Drive::plan(&lane, &stiff, &Request::cruising(v)).unwrap();
    let measured = braking_distance(&d, v);
    let closed = v * v / (2.0 * b);
    assert!(((measured - closed) / closed).abs() < 1e-9, "{measured} against {closed}");
    // The stop's duration is v/b.
    let end = d.duration();
    let last = d.segs.last().unwrap();
    assert!((last.dur - v / b).abs() < 1e-9, "{} against {}", last.dur, v / b);
    assert!(end > 0.0);
    // Jerk-limited: v²/2b + v b/2j.
    let d = Drive::plan(&lane, &base, &Request::cruising(v)).unwrap();
    let measured = braking_distance(&d, v);
    let closed = v * v / (2.0 * b) + v * b / (2.0 * j);
    eprintln!("K2 jerk-limited: {measured} against {closed}");
    assert!(((measured - closed) / closed).abs() < 1e-9, "{measured} against {closed}");
    assert!(((stopping_distance(v, b, j) - closed) / closed).abs() < 1e-12);
    assert!(
        ((stopping_distance(v, b, f64::INFINITY) - v * v / (2.0 * b)) / (v * v / (2.0 * b))).abs() < 1e-12
    );
    // An emergency stop at the class's emergency deceleration.
    let hard =
        Chassis { limits: Limits { brake: base.limits.emergency, ..base.limits }.without_jerk(), ..base };
    let measured = braking_distance(&Drive::plan(&lane, &hard, &Request::cruising(v)).unwrap(), v);
    let closed = v * v / (2.0 * base.limits.emergency);
    assert!(((measured - closed) / closed).abs() < 1e-9);
    // Controls: a deceleration 10 % off the one planned, and the no-jerk formula for a jerk-limited stop.
    let off = v * v / (2.0 * 1.1 * b);
    assert!(
        ((braking_distance(&Drive::plan(&lane, &stiff, &Request::cruising(v)).unwrap(), v) - off) / off)
            .abs()
            > 0.05
    );
    let plain = v * v / (2.0 * b);
    assert!(
        ((braking_distance(&d, v) - plain) / plain).abs() > 0.5,
        "the jerk term is {} of the stop",
        braking_distance(&d, v) / plain - 1.0
    );
}

#[test]
fn a_short_lane_peaks_lower_and_still_stops_at_its_end() {
    // 30 m is too short to reach 20 m/s and stop: the peak is lower and the stop is exact.
    let lane = Lane::from_points(&[[0.0; 3], [30.0, 0.0, 0.0]], CurveKind::Polyline, 0.0).unwrap();
    let c = Chassis::of_class(VehicleClass::Hatchback);
    let d = Drive::plan(&lane, &c, &Request::cruising(20.0)).unwrap();
    let top = (0..4000).map(|i| d.state(d.duration() * f64::from(i) / 4000.0).speed).fold(0.0, f64::max);
    assert!(top < 20.0 && top > 5.0, "peak {top}");
    let end = d.state(d.duration());
    assert!((end.distance - 30.0).abs() < 1e-9 && end.speed.abs() < 1e-9);
    // Control: with the jerk limit lifted the same lane gets a higher peak, so the peak does depend on it.
    let stiff = Chassis { limits: c.limits.without_jerk(), ..c };
    let e = Drive::plan(&lane, &stiff, &Request::cruising(20.0)).unwrap();
    let top2 = (0..4000).map(|i| e.state(e.duration() * f64::from(i) / 4000.0).speed).fold(0.0, f64::max);
    assert!(top2 > top + 0.1, "{top2} against {top}");
}

#[test]
fn a_stop_at_a_junction_is_exact_and_lasts_its_dwell() {
    let lane = Lane::from_points(&[[0.0; 3], [400.0, 0.0, 0.0]], CurveKind::Polyline, 0.0).unwrap();
    let c = Chassis::of_class(VehicleClass::Hatchback);
    let request = Request { stops: vec![(150.0, 12.0)], ..Request::cruising(15.0) };
    let d = Drive::plan(&lane, &c, &request).unwrap();
    // It reaches 150 m, stands there for 12 s, then goes on.
    let arrive = (0..200_000)
        .map(|i| f64::from(i) * 1.0e-3)
        .find(|&t| d.state(t).distance >= 150.0 - 1e-9)
        .expect("arrives");
    let (a, b) = (d.state(arrive + 0.01), d.state(arrive + 12.0 - 0.01));
    assert!((a.distance - 150.0).abs() < 1e-6 && (b.distance - 150.0).abs() < 1e-6);
    assert!(b.speed.abs() < 1e-9 && b.accel == 0.0);
    assert!(d.state(arrive + 13.5).distance > 150.1, "it sets off again");
    // The stop costs braking, the dwell and setting off: longer than the lane without it.
    let plain = Drive::plan(&lane, &c, &Request::cruising(15.0)).unwrap();
    assert!(d.duration() > plain.duration() + 12.0);
    // Control: without the stop it does not stand at 150 m.
    let t = plain.state(arrive + 6.0);
    assert!(t.speed > 5.0, "{}", t.speed);
    // A stop off the lane is refused in words.
    let e = Drive::plan(&lane, &c, &Request { stops: vec![(500.0, 1.0)], ..Request::cruising(15.0) })
        .unwrap_err();
    assert!(e.0.contains("500"), "{e}");
}

#[test]
fn a_start_speed_the_lane_cannot_brake_from_is_refused_not_replaced() {
    // Hatchback (brake 3 m/s², jerk 0.6): the stop needs v²/6 + 2.5 v metres, which is 60 m at 12.90 m/s.
    // Criterion: 12.8 m/s plans and starts at 12.8; 13.0 is refused in words. Control: the first
    // version returned Ok with `state(0).speed` 12.93 for a request of 30.
    let lane = Lane::from_points(&[[0.0; 3], [60.0, 0.0, 0.0]], CurveKind::Polyline, 0.0).unwrap();
    let c = Chassis::of_class(VehicleClass::Hatchback);
    let ask = |v: f64| Drive::plan(&lane, &c, &Request { start_speed: v, ..Request::cruising(30.0) });
    assert!(stopping_distance(12.8, 3.0, 0.6) < 60.0 && stopping_distance(13.0, 3.0, 0.6) > 60.0);
    for v in [13.0, 30.0] {
        let e = ask(v).unwrap_err();
        assert!(e.0.contains("start speed") && e.0.contains("cannot be braked"), "{e}");
    }
    // Whatever it plans, it starts at the speed asked (the property the refusal protects).
    for v in [0.0, 2.0, 7.5, 12.8] {
        assert!((ask(v).unwrap().state(1e-12).speed - v).abs() < 1e-6, "{v}");
    }
    // The end speed the lane cannot reach: 10 m from rest cannot give 20 m/s.
    let short = Lane::from_points(&[[0.0; 3], [10.0, 0.0, 0.0]], CurveKind::Polyline, 0.0).unwrap();
    let e = Drive::plan(&short, &c, &Request { end_speed: 20.0, ..Request::cruising(30.0) }).unwrap_err();
    assert!(e.0.contains("end speed") && e.0.contains("cannot be reached"), "{e}");
    assert!(Drive::plan(&short, &c, &Request { end_speed: 3.0, ..Request::cruising(30.0) }).is_ok());
}

#[test]
fn a_drive_with_a_trailer_is_refused_on_a_lane_it_cannot_follow() {
    // plan alone does not know the trailer; plan_articulated does. A 9 m arc takes the tractor's
    // steering (23°) but not the 10.81 m axle's jackknife.
    let points = [[0.0, 0.0, 0.0], [80.0, 0.0, 0.0], [80.0, 80.0, 0.0]];
    let tight = Lane::from_points(&points, CurveKind::Polyline, 9.0).unwrap();
    let wide = Lane::from_points(&points, CurveKind::Polyline, 14.0).unwrap();
    let c = Chassis::of_class(VehicleClass::ArticulatedLorry);
    let art = Articulation::lorry(10.81);
    assert!(Drive::plan(&tight, &c, &Request::cruising(6.0)).is_ok(), "the control: plain plan accepts");
    let e = Drive::plan_articulated(&tight, &c, &art, &Request::cruising(6.0)).unwrap_err();
    assert!(e.0.contains("jackknife"), "{e}");
    assert!(Drive::plan_articulated(&wide, &c, &art, &Request::cruising(6.0)).is_ok());
}

#[test]
fn a_drive_is_refused_in_words_when_it_cannot_be_driven() {
    let points = [[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [60.0, 60.0, 0.0]];
    let c = Chassis::of_class(VehicleClass::Hatchback);
    let tight = Lane::from_points(&points, CurveKind::Polyline, 3.0).unwrap();
    let e = Drive::plan(&tight, &c, &Request::cruising(10.0)).unwrap_err();
    assert!(e.0.contains("steering") && e.0.contains("3.00 m"), "{e}");
    let ok = Lane::from_points(&points, CurveKind::Polyline, 12.0).unwrap();
    assert!(Drive::plan(&ok, &c, &Request::cruising(10.0)).is_ok());
    let e = Drive::plan(&ok, &c, &Request::cruising(50.0)).unwrap_err();
    assert!(e.0.contains("ceiling"), "{e}");
    let e = Drive::plan(&ok, &c, &Request { start_speed: 35.0, ..Request::cruising(30.0) }).unwrap_err();
    assert!(e.0.contains("start speed"), "{e}");
    let e = Drive::plan(
        &ok,
        &c,
        &Request { stops: vec![(0.0, 1.0)], start_speed: 3.0, ..Request::cruising(10.0) },
    )
    .unwrap_err();
    assert!(e.0.contains("stop at the start"), "{e}");
}

/// The time at which a drive has covered `distance`, seconds (the profile is monotone).
fn time_at(d: &Drive, distance: f64) -> f64 {
    let (mut lo, mut hi) = (0.0, d.duration());
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if d.state(mid).distance < distance { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// Wraps an angle to `(−π, π]`.
fn wrap(a: f64) -> f64 {
    (a + PI).rem_euclid(2.0 * PI) - PI
}

/// The centre of mass's velocity direction by a 4-point central difference of its position,
/// radians; `None` where the lane has a joint within the stencil (the stencil needs a smooth path).
fn centre_direction(d: &Drive, t: f64, h: f64) -> Option<f64> {
    let (s_lo, s_hi) = (d.state(t - 2.0 * h).distance, d.state(t + 2.0 * h).distance);
    if d.lane.boundaries().iter().any(|&b| b > s_lo - 1e-9 && b < s_hi + 1e-9) {
        return None;
    }
    let p = |k: f64| d.state(t + k * h).centre;
    let (m2, m1, p1, p2) = (p(-2.0), p(-1.0), p(1.0), p(2.0));
    let dx = (-p2[0] + 8.0 * p1[0] - 8.0 * m1[0] + m2[0]) / (12.0 * h);
    let dy = (-p2[1] + 8.0 * p1[1] - 8.0 * m1[1] + m2[1]) / (12.0 * h);
    Some(dy.atan2(dx))
}

#[test]
fn heading_follows_the_tangent_plus_beta() {
    // K3. The lane is the rear axle's path; the centre of mass, l_r ahead, moves at heading + β.
    let mut rng = Rng(3);
    let (mut checked, mut worst, mut worst_rate) = (0, 0.0_f64, 0.0_f64);
    let mut without_beta = 0.0_f64;
    for k in 0..40 {
        let lane = if k % 2 == 0 { polyline_lane(&mut rng) } else { spline_lane(&mut rng) };
        let class =
            [VehicleClass::Hatchback, VehicleClass::Van, VehicleClass::Bus, VehicleClass::Motorbike][k % 4];
        let d = drive(&lane, class, 12.0);
        let (lr, wheelbase) = (d.chassis.rear_to_centre, d.chassis.wheelbase);
        for i in 1..400 {
            let t = d.duration() * f64::from(i) / 400.0;
            let h = 1.0e-3;
            let Some(dir) = centre_direction(&d, t, h) else { continue };
            let st = d.state(t);
            if st.speed < 0.5 {
                continue;
            }
            checked += 1;
            worst = worst.max(wrap(dir - (st.heading + st.beta)).abs());
            without_beta = without_beta.max(wrap(dir - st.heading).abs());
            // ψ̇ = v tan δ / L by a central difference of the heading (the lane's joints excluded by the same stencil).
            let rate = wrap(d.state(t + h).heading - d.state(t - h).heading) / (2.0 * h);
            worst_rate = worst_rate.max((rate - st.speed * st.steer.tan() / wheelbase).abs());
            // And β is the bicycle's: tan β = l_r tan δ / L.
            assert!((st.beta.tan() - lr * st.steer.tan() / wheelbase).abs() < 1e-12);
        }
    }
    eprintln!(
        "K3: {checked} samples, direction {worst:e}, rate {worst_rate:e}, without beta {without_beta:e}"
    );
    assert!(checked > 5000, "only {checked} samples");
    assert!(worst < 1e-7, "velocity direction against heading + β: {worst:e}");
    assert!(worst_rate < 1e-6, "yaw rate against v tan δ / L: {worst_rate:e}");
    // Control: without β the same comparison misses by far more than the tolerance (a 15 m arc
    // and l_r = 1.3 m: β = 0.086 rad against the tolerance of 1e-7).
    assert!(without_beta > 100.0 * 1e-7, "leaving β out only misses by {without_beta:e}");
    // Control: a wheelbase 10 % wrong breaks the rate.
    let lane =
        Lane::from_points(&[[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [60.0, 60.0, 0.0]], CurveKind::Polyline, 15.0)
            .unwrap();
    let d = drive(&lane, VehicleClass::Hatchback, 8.0);
    let t = time_at(&d, 45.0 + 0.5 * FRAC_PI_2 * 15.0);
    let st = d.state(t);
    let h = 1.0e-3;
    let rate = wrap(d.state(t + h).heading - d.state(t - h).heading) / (2.0 * h);
    let wrong = st.speed * st.steer.tan() / (1.1 * d.chassis.wheelbase);
    assert!((rate - wrong).abs() > 1e-3, "{rate} against {wrong}");
    assert!((rate - st.speed * st.steer.tan() / d.chassis.wheelbase).abs() < 1e-6);
}

#[test]
fn the_front_wheels_steer_by_the_curvature_and_lean_to_the_turn() {
    let lane =
        Lane::from_points(&[[0.0, 0.0, 0.0], [60.0, 0.0, 0.0], [60.0, 60.0, 0.0]], CurveKind::Polyline, 12.0)
            .unwrap();
    let d = drive(&lane, VehicleClass::Hatchback, 8.0);
    let st = d.state(time_at(&d, 48.0 + 0.5 * FRAC_PI_2 * 12.0));
    assert!((st.curvature - 1.0 / 12.0).abs() < 1e-12);
    assert!((st.steer - (d.chassis.wheelbase / 12.0).atan()).abs() < 1e-12);
    // Left turn: positive lateral acceleration v²κ, and the centre is ahead of the rear axle by l_r.
    assert!((st.lateral - st.speed * st.speed / 12.0).abs() < 1e-12 && st.lateral > 0.0);
    let ahead = norm(sub(st.centre, st.position));
    assert!((ahead - d.chassis.rear_to_centre).abs() < 1e-12);
    // On the straight the wheels are straight and nothing is sideways.
    let first = d.state(time_at(&d, 20.0));
    assert!(first.steer == 0.0 && first.lateral == 0.0 && first.beta == 0.0);
}

/// The steady turn built from first principles: the centre at the origin, the tractor's rear axle
/// at `(R₁, 0)` going anticlockwise, the kingpin `a` ahead of it, the trailer axle on the circle
/// where the trailer's axis (axle to kingpin) is tangent to the axle's own circle.
/// Returns `(hitch angle, trailer axle's radius, off-tracking)`.
fn independent_turn(art: &Articulation, r1: f64) -> (f64, f64, f64) {
    let kingpin = [r1, art.fifth_wheel];
    let r_kp = kingpin[0].hypot(kingpin[1]);
    // The axle T satisfies |K − T| = L₂ and (K − T)·T = 0: T·K = |T|², |T|² = |K|² − L₂².
    let r2 = (r_kp * r_kp - art.trailer_length * art.trailer_length).sqrt();
    let phi_k = kingpin[1].atan2(kingpin[0]);
    let phi_t = phi_k - (r2 / r_kp).acos();
    let axle = [r2 * phi_t.cos(), r2 * phi_t.sin()];
    // The trailer's heading is the direction of its axle's velocity, anticlockwise about the centre.
    let trailer_heading = phi_t + FRAC_PI_2;
    let hitch = FRAC_PI_2 - trailer_heading;
    // Cross-checks of the construction itself.
    let axis = [kingpin[0] - axle[0], kingpin[1] - axle[1]];
    assert!((axis[0].hypot(axis[1]) - art.trailer_length).abs() < 1e-9);
    assert!((axis[0] * axle[0] + axis[1] * axle[1]).abs() < 1e-9);
    let front = [r1 - 0.0, 0.0 + art.tractor_wheelbase];
    (hitch, axle[0].hypot(axle[1]), front[0].hypot(front[1]) - r2)
}

#[test]
fn trailer_off_tracking_matches_the_formula() {
    // K4, on the tractor's rear-axle circle R₁ = 12.5 m, for each axle of the trailer.
    for axle in TRAILER_AXLES {
        let art = Articulation::lorry(axle);
        let s = art.steady(12.5).unwrap();
        let (hitch, r2, off) = independent_turn(&art, 12.5);
        eprintln!("K4 axle {axle}: hitch {:.6} rad, R2 {:.4}, off {:.4}", s.hitch, s.r2, s.off_tracking);
        assert!((s.hitch - hitch).abs() < 1e-9, "axle {axle}: hitch {} against {hitch}", s.hitch);
        assert!((s.r2 - r2).abs() < 1e-9, "axle {axle}: R₂ {} against {r2}", s.r2);
        assert!(
            (s.off_tracking - off).abs() < 1e-9,
            "axle {axle}: off-tracking {} against {off}",
            s.off_tracking
        );
        // The numbers of the research note (§4.1): R₂ of 9.45, 8.13 and 6.28 m for 8.19, 9.5 and 10.81 m.
        let note = [9.45, 8.13, 628.0 / 100.0][TRAILER_AXLES.iter().position(|&a| a == axle).unwrap()];
        assert!((s.r2 - note).abs() < 0.01, "axle {axle}: R₂ {} against the note's {note}", s.r2);
        // Controls: a sign error in the hitch angle, and a point trailer, both miss by far more than 1e-3.
        let wrong_sign = (art.trailer_length / s.r2).atan() + (art.fifth_wheel / 12.5).atan();
        assert!((wrong_sign - hitch).abs() > 1e-3);
        let point = Articulation { trailer_length: 0.0, ..art }.steady(12.5).unwrap();
        assert!(
            (point.off_tracking - off).abs() > 1.0,
            "point trailer: {} against {off}",
            point.off_tracking
        );
        assert!((point.hitch - hitch).abs() > 1e-3);
    }
    // The further back the axle, the tighter its circle and the larger the off-tracking.
    let offs: Vec<f64> =
        TRAILER_AXLES.iter().map(|&a| Articulation::lorry(a).steady(12.5).unwrap().off_tracking).collect();
    assert!(offs[0] < offs[1] && offs[1] < offs[2], "{offs:?}");
}

#[test]
fn a_trailer_too_long_for_the_turn_is_refused() {
    let art = Articulation::lorry(10.81);
    let min = art.min_radius();
    assert!((min - (10.81_f64 * 10.81 - 0.09).sqrt()).abs() < 1e-12 && (min - 10.8).abs() < 0.01, "{min}");
    // R₁ = 10 m with the 10.81 m axle: a refusal in words, not a number.
    let e = art.steady(10.0).unwrap_err();
    assert!(e.0.contains("no steady turn") && e.0.contains("jackknife") && e.0.contains("10.81"), "{e}");
    // Just below the limit refuses, just above does not.
    assert!(art.steady(min - 1e-6).is_err());
    assert!(art.steady(min + 1e-6).is_ok());
    // The shorter axles can take 10 m.
    assert!(Articulation::lorry(8.19).steady(10.0).is_ok());
    // Nonsense radii.
    assert!(art.steady(0.0).is_err() && art.steady(-5.0).is_err() && art.steady(f64::NAN).is_err());
    // A lane is checked as a whole: 12 m arcs are fine, a 9 m one is refused with its radius.
    let points = [[0.0, 0.0, 0.0], [80.0, 0.0, 0.0], [80.0, 80.0, 0.0]];
    assert!(art.check_lane(&Lane::from_points(&points, CurveKind::Polyline, 12.0).unwrap()).is_ok());
    let e = art.check_lane(&Lane::from_points(&points, CurveKind::Polyline, 9.0).unwrap()).unwrap_err();
    assert!(e.0.contains("9.00 m"), "{e}");
    // Control: the point-trailer model accepts every radius, which is exactly why it cannot be the check.
    assert!(Articulation { trailer_length: 0.0, ..art }.steady(1.0).is_ok());
}

#[test]
fn the_trailer_follows_the_tractors_lane() {
    // The tractor's rear axle on a 12.5 m arc: the kingpin is at R_kp, the axle at R₂, both about
    // the arc's centre, and the trailer's axis is tangent to the axle's circle.
    let lane =
        Lane::from_points(&[[0.0, 0.0, 0.0], [80.0, 0.0, 0.0], [80.0, 80.0, 0.0]], CurveKind::Polyline, 12.5)
            .unwrap();
    let d = drive(&lane, VehicleClass::ArticulatedLorry, 6.0);
    // The corner is at (80, 0), a quarter turn: the arc starts 12.5 m before it, its centre is 12.5 m left of there.
    let centre = [67.5, 12.5, 0.0];
    for axle in TRAILER_AXLES {
        let art = Articulation::lorry(axle);
        for fraction in [0.3, 0.5, 0.7] {
            let st = d.state(time_at(&d, 67.5 + fraction * FRAC_PI_2 * 12.5));
            let tr = art.trailer(&st).unwrap();
            let radius = |p: V| (p[0] - centre[0]).hypot(p[1] - centre[1]);
            assert!((radius(st.position) - 12.5).abs() < 1e-9);
            assert!((radius(tr.kingpin) - tr.steady.r_kingpin).abs() < 1e-9, "kingpin radius");
            assert!(
                (radius(tr.axle) - tr.steady.r2).abs() < 1e-9,
                "axle radius {} against {}",
                radius(tr.axle),
                tr.steady.r2
            );
            // The axis (axle to kingpin) is along the trailer's heading and tangent to the axle's circle.
            let axis = [tr.kingpin[0] - tr.axle[0], tr.kingpin[1] - tr.axle[1]];
            assert!((axis[0].hypot(axis[1]) - axle).abs() < 1e-9);
            let radial = [tr.axle[0] - centre[0], tr.axle[1] - centre[1]];
            assert!((axis[0] * radial[0] + axis[1] * radial[1]).abs() < 1e-8, "tangent");
            // The front axle's circle against the axle's: off-tracking from the positions.
            let front =
                [st.position[0] + 3.8 * st.heading.cos(), st.position[1] + 3.8 * st.heading.sin(), 0.0];
            assert!((radius(front) - radius(tr.axle) - tr.steady.off_tracking).abs() < 1e-9);
        }
    }
    // On a straight the trailer is in line behind the kingpin.
    let st = d.state(time_at(&d, 30.0));
    let tr = Articulation::lorry(9.5).trailer(&st).unwrap();
    assert!(
        tr.steady.hitch == 0.0
            && (tr.axle[0] - (st.position[0] + 0.3 - 9.5)).abs() < 1e-9
            && (tr.axle[1] - st.position[1]).abs() < 1e-9
    );
    // Control: a tractor on the arc, asked for a trailer that cannot follow, is refused.
    let mut tight = st;
    tight.curvature = 1.0 / 10.0;
    assert!(Articulation::lorry(10.81).trailer(&tight).is_err());
}

#[test]
fn the_trailer_axles_are_the_layouts() {
    // The constants of this module against the part layout of vehicle::classes (the kingpin sits
    // `a` ahead of the drive axle, the trailer's wheels are at `kp − 9.5 ± 1.31`).
    let spec = classes::spec(VehicleClass::ArticulatedLorry);
    let art = Articulation::lorry(9.5);
    assert_eq!(art.tractor_wheelbase, spec.wheelbase);
    let kingpin = -spec.wheelbase + art.fifth_wheel;
    let mut axles: Vec<f64> = classes::articulated_lorry_parts()
        .iter()
        .filter(|p| {
            p.name.starts_with("trailer") && matches!(p.shape, crate::vehicle::PartShape::Wheel { .. })
        })
        .map(|p| kingpin - p.centre()[0])
        .collect();
    axles.sort_by(f64::total_cmp);
    axles.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    assert_eq!(axles.len(), 3, "{axles:?}");
    for (got, want) in axles.iter().zip(TRAILER_AXLES) {
        assert!((got - want).abs() < 1e-9, "{got} against {want}");
    }
}

#[test]
fn the_same_request_gives_the_same_bits_here() {
    let mut rng = Rng(21);
    let lane = polyline_lane(&mut rng);
    let a = drive(&lane, VehicleClass::Van, 20.0);
    let b = drive(&lane, VehicleClass::Van, 20.0);
    for i in 0..200 {
        let t = a.duration() * f64::from(i) / 200.0;
        let (x, y) = (a.state(t), b.state(t));
        assert_eq!(x.position.map(f64::to_bits), y.position.map(f64::to_bits));
        assert_eq!(x.speed.to_bits(), y.speed.to_bits());
    }
}
