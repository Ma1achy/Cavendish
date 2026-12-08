//! TASK-S6-26's tests: body attitude (A1 and A3 of `docs/research/vehicles.md` §7; A2, the live
//! filter, waits for TASK-S29), each with a control arm that fails when the property is broken.
//!
//! Pass criteria, written before any number was measured:
//! * **A1** `steady_attitude_is_the_gradient_times_a`: on a lane with a straight, two arcs and a
//!   stop, for every class, at every sample whose 5-point stencil (h = 0.01 s) holds no change of
//!   jerk and no change of curvature, the attitude of [`Drive::attitude`] equals the class's
//!   gradient times an acceleration **measured by differencing the drive's own positions' speed
//!   and heading** (`a_x = dv/dt`, `a_y = v·dψ/dt`), pitch and roll each within **1e-9 rad**
//!   (two-wheelers: `tan(−roll)·g = a_y` within 1e-9 m/s²). Not vacuous: the largest `|a_x|` and
//!   `|a_y|` seen are at least half the smaller of the class's acceleration and braking limits (the motorbike's 6 m/s² acceleration is not reached on a 15 m/s drive) and 0.9 of its lateral limit (the
//!   first draft said 1 m/s² for both, which the bus's 0.981 m/s² lateral limit cannot reach: the
//!   floor was a slip, changed before any attitude number passed it, and is the class's own limit). Controls: a
//!   gradient 0.1 % off, a pitch gradient used for roll and a flipped sign all exceed 1e-9.
//! * **A1b** the quaternion and the matrix are one turn and carry the stated signs: braking
//!   dips the nose (the car's +x axis points below horizontal), a left turn raises the left side
//!   of a car (the +y axis points above horizontal) and lowers a bicycle's, and an uphill lane
//!   pitches nose up by the lane's own slope (1e-12). Control: the matrix with its order swapped
//!   differs from the quaternion's by more than 1e-3 at 0.2 rad each.
//! * **A3** `tilt_conserves_mass_and_moves_the_centre_by_the_formula`: for each class's spec, at a
//!   roll alone, a pitch alone and both, the tilted mass is the level mass **to the bit**, and the
//!   centre moves by `(m_s/m)·(R − I)(c_s − pivot)` within **1e-9 m** (for a roll alone with the
//!   sprung centre on the mid-line this is `(m_s/m) h sin φ` sideways: the test reads `m_s`, `c_s` from the
//!   parts' own groups, not from the module). Controls: taking all the mass as sprung moves the
//!   centre from the formula's by at least half of `roll × M_u` (`M_u` the unsprung parts' first moment about the axis over the mass; the
//!   lorries' axles sit on the 0.5 m axis, so `M_u ≈ 0` and the control is blind there, as it must be: at most three classes); taking the
//!   axis at the road does the same; rotating the parts' centres but not their own tensors
//!   misses the tensor `R I Rᵀ` of a whole-body tilt by more than 1 % of it.

use super::*;
use crate::motion_tree::CurveKind;
use crate::road::{Chassis, Drive, Lane, Request};
use crate::vehicle::{classes, mass_properties};
use std::f64::consts::PI;

fn lane_with(points: &[[f64; 3]]) -> Lane {
    Lane::from_points(points, CurveKind::Polyline, 12.0).expect("a lane")
}

/// A straight, a left arc, a straight, a right arc, a straight: 330 m, flat.
fn s_lane() -> Lane {
    lane_with(&[
        [0.0, 0.0, 0.0],
        [120.0, 0.0, 0.0],
        [170.0, 60.0, 0.0],
        [250.0, 60.0, 0.0],
        [330.0, 0.0, 0.0],
    ])
}

fn drive_of(lane: &Lane, class: VehicleClass) -> Drive {
    let chassis = Chassis::of_class(class);
    let cruise = 15.0_f64.min(chassis.limits.speed);
    Drive::plan(lane, &chassis, &Request::cruising(cruise)).unwrap_or_else(|e| panic!("{class:?}: {e}"))
}

fn wrap(a: f64) -> f64 {
    (a + PI).rem_euclid(2.0 * PI) - PI
}

/// The five-point derivative of `f` at `t`, step `h`.
fn d5(f: &dyn Fn(f64) -> f64, t: f64, h: f64) -> f64 {
    (f(t - 2.0 * h) - 8.0 * f(t - h) + 8.0 * f(t + h) - f(t + 2.0 * h)) / (12.0 * h)
}

/// What A1 measures: the worst misses of pitch and roll against `gradient × measured
/// acceleration`, and the largest accelerations seen, `(pitch miss, roll miss, max |a_x|, max |a_y|)`.
/// `model` is what the drive's attitude is asked for; `truth` is what the expected value uses.
fn a1_misses(drive: &Drive, model: &Suspension, truth: &Suspension, flip: bool) -> (f64, f64, f64, f64) {
    let h = 0.01;
    let kinks = drive.kinks();
    let (t0, t1) = (kinks[0], *kinks.last().expect("kinks"));
    let mut out = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let n = 3000;
    for i in 0..=n {
        let t = t0 + (t1 - t0) * f64::from(i) / f64::from(n);
        if kinks.iter().any(|&k| k > t - 2.5 * h && k < t + 2.5 * h) {
            continue;
        }
        let steady = drive.state(t);
        let k0 = steady.curvature;
        if (-2..=2).any(|j| (drive.state(t + f64::from(j) * h).curvature - k0).abs() > 1e-12) {
            continue;
        }
        let a_x = d5(&|u| drive.state(u).speed, t, h);
        let psi = |u: f64| wrap(drive.state(u).heading - steady.heading);
        let a_y = steady.speed * d5(&psi, t, h);
        let got = drive.attitude(t, model).expect("a usable suspension");
        let sign = if flip { -1.0 } else { 1.0 };
        let want_pitch = sign * truth.pitch_gradient * a_x;
        let want_roll = match truth.roll {
            RollLaw::Gradient(g) => sign * g * a_y,
            RollLaw::Lean => -sign * (a_y / STANDARD_GRAVITY).atan(),
        };
        out.0 = out.0.max((got.pitch - want_pitch).abs());
        out.1 = out.1.max((got.roll - want_roll).abs());
        out.2 = out.2.max(a_x.abs());
        out.3 = out.3.max(a_y.abs());
    }
    out
}

#[test]
fn steady_attitude_is_the_gradient_times_a() {
    let lane = s_lane();
    for class in VehicleClass::ALL {
        let drive = drive_of(&lane, class);
        let s = Suspension::of_class(class);
        let (dp, dr, ax, ay) = a1_misses(&drive, &s, &s, false);
        println!(
            "A1 {class:?}: pitch miss {dp:.2e}, roll miss {dr:.2e} rad; max |a_x| {ax:.2} |a_y| {ay:.2} m/s²"
        );
        assert!(dp <= 1e-9 && dr <= 1e-9, "{class:?}: pitch miss {dp:e}, roll miss {dr:e}");
        let limits = crate::road::Limits::of_class(class);
        assert!(
            ax >= 0.5 * limits.accel.min(limits.brake) && ay >= 0.9 * limits.lateral,
            "{class:?}: the test saw only a_x {ax}, a_y {ay}: vacuous"
        );
    }
}

#[test]
fn a1_controls_break_it() {
    let lane = s_lane();
    for class in [VehicleClass::Hatchback, VehicleClass::RigidLorry, VehicleClass::Motorbike] {
        let drive = drive_of(&lane, class);
        let s = Suspension::of_class(class);
        // A gradient 0.1 % off.
        let mut off = s;
        off.pitch_gradient *= 1.001;
        if let RollLaw::Gradient(g) = s.roll {
            off.roll = RollLaw::Gradient(g * 1.001);
        }
        let (dp, dr, ..) = a1_misses(&drive, &off, &s, false);
        assert!(dp > 1e-9, "{class:?}: pitch gradient 0.1 % off must be seen ({dp:e})");
        if matches!(s.roll, RollLaw::Gradient(_)) {
            assert!(dr > 1e-9, "{class:?}: roll gradient 0.1 % off must be seen ({dr:e})");
        }
        // A flipped sign.
        let (dp, dr, ..) = a1_misses(&drive, &s, &s, true);
        assert!(dp > 1e-4 && dr > 1e-4, "{class:?}: a flipped sign must be seen ({dp:e}, {dr:e})");
        // The pitch gradient used for roll.
        if let RollLaw::Gradient(_) = s.roll {
            let mut swapped = s;
            swapped.roll = RollLaw::Gradient(s.pitch_gradient);
            let (_, dr, ..) = a1_misses(&drive, &swapped, &s, false);
            assert!(dr > 1e-9, "{class:?}: the pitch gradient used for roll must be seen ({dr:e})");
        }
    }
}

/// The angle above the horizontal of the vehicle axis `e` after the tilt turn `q`.
fn elevation(q: Quat, e: Vec3) -> f64 {
    let v = q.rotate(e);
    v.z.atan2(v.x.hypot(v.y))
}

#[test]
fn the_signs_are_the_stated_ones() {
    let car = Suspension::of_class(VehicleClass::Hatchback);
    // Braking: a_x < 0, nose down.
    let braking = Attitude::steady(&car, -4.0, 0.0, 0.0).unwrap();
    assert!(elevation(braking.tilt_quat(), Vec3::X) < 0.0);
    assert!((elevation(braking.tilt_quat(), Vec3::X) - braking.pitch).abs() < 1e-12);
    // Accelerating squats: nose up.
    assert!(elevation(Attitude::steady(&car, 2.0, 0.0, 0.0).unwrap().tilt_quat(), Vec3::X) > 0.0);
    // A left turn: left side up on a car, left side down on a bicycle.
    let left = Attitude::steady(&car, 0.0, 3.0, 0.0).unwrap();
    assert!(elevation(left.tilt_quat(), Vec3::Y) > 0.0);
    assert!((elevation(left.tilt_quat(), Vec3::Y) - left.roll).abs() < 1e-12);
    let bike = Suspension::of_class(VehicleClass::Bicycle);
    let lean = Attitude::steady(&bike, 0.0, 3.0, 0.0).unwrap();
    assert!(elevation(lean.tilt_quat(), Vec3::Y) < 0.0);
    assert!(((-lean.roll).tan() * STANDARD_GRAVITY - 3.0).abs() < 1e-12);
    // The quaternion is the matrix.
    let both = Attitude { pitch: 0.2, roll: -0.2, grade: 0.0 };
    let (m, q) = (both.tilt_matrix(), both.tilt_quat().to_matrix());
    for i in 0..3 {
        for j in 0..3 {
            assert!((m[i][j] - q[i][j]).abs() < 1e-15, "[{i}][{j}]");
        }
    }
    // Control: the other order of the two turns is a different turn.
    let swapped = matmul(
        &Attitude { pitch: 0.0, roll: both.roll, grade: 0.0 }.tilt_matrix(),
        &Attitude { pitch: both.pitch, roll: 0.0, grade: 0.0 }.tilt_matrix(),
    );
    let worst = (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| (swapped[i][j] - m[i][j]).abs())
        .fold(0.0, f64::max);
    assert!(worst > 1e-3, "the order of roll and pitch must matter ({worst:e})");
}

#[test]
fn an_uphill_lane_pitches_by_its_own_slope() {
    // A 5 % straight climb: the slope is atan(1/20).
    let lane = lane_with(&[[0.0, 0.0, 0.0], [200.0, 0.0, 10.0]]);
    let drive = drive_of(&lane, VehicleClass::Saloon);
    let a = drive.attitude(5.0, &Suspension::of_class(VehicleClass::Saloon)).unwrap();
    let want = (10.0_f64 / 200.0).atan();
    assert!((a.grade - want).abs() < 1e-12, "grade {} against {want}", a.grade);
    assert!(elevation(a.grade_quat(), Vec3::X) > 0.0);
    assert!((elevation(a.grade_quat(), Vec3::X) - want).abs() < 1e-12);
    // Control: a flat lane has none.
    assert_eq!(
        drive_of(&s_lane(), VehicleClass::Saloon)
            .attitude(5.0, &Suspension::of_class(VehicleClass::Saloon))
            .unwrap()
            .grade,
        0.0
    );
}

#[test]
fn the_gradients_sit_in_the_notes_brackets() {
    let deg_per_g = |g: f64| g * STANDARD_GRAVITY * 180.0 / PI;
    for class in VehicleClass::ALL {
        let s = Suspension::of_class(class);
        s.check().unwrap_or_else(|e| panic!("{class:?}: {e}"));
        let pitch = deg_per_g(s.pitch_gradient);
        // Nose dive 1 to 2° per 0.5 g is 2 to 4 °/g, two-wheelers at the top.
        assert!((2.0..=4.0).contains(&pitch), "{class:?}: pitch {pitch} °/g");
        match s.roll {
            RollLaw::Gradient(g) => {
                let roll = deg_per_g(g);
                let (lo, hi) = if class.is_car() { (3.0, 6.0) } else { (6.0, 9.0) };
                // The van is a light truck: it may sit at the cars' top.
                let lo = if class == VehicleClass::Van { 3.0 } else { lo };
                assert!((lo..=hi).contains(&roll), "{class:?}: roll {roll} °/g not in {lo}..{hi}");
                // The sprung centre is above the axis: `h > 0`.
                let spec = classes::spec(class);
                let (_, c) = tilting_mass(&spec.parts, &s).expect("sprung parts");
                assert!(
                    c[2] > s.axis_height,
                    "{class:?}: sprung centre {} below the axis {}",
                    c[2],
                    s.axis_height
                );
            }
            RollLaw::Lean => assert!(matches!(class, VehicleClass::Motorbike | VehicleClass::Bicycle)),
        }
    }
    // Control: refuses what cannot be used.
    let mut bad = Suspension::of_class(VehicleClass::Hatchback);
    bad.pitch_gradient = -0.01;
    assert!(bad.check().is_err());
    bad = Suspension::of_class(VehicleClass::Hatchback);
    bad.roll = RollLaw::Gradient(f64::NAN);
    assert!(bad.check().is_err());
    bad = Suspension::of_class(VehicleClass::Hatchback);
    bad.axis_height = -0.1;
    assert!(bad.check().is_err());
}

/// The sprung mass and centre, read from the parts' own groups (not from the module).
fn sprung(parts: &[Part], whole: bool) -> (f64, [f64; 3]) {
    let mut m = 0.0;
    let mut c = [0.0; 3];
    for p in parts.iter().filter(|p| whole || p.group == Group::Sprung) {
        m += p.mass;
        let pc = p.centre();
        for (v, x) in c.iter_mut().zip(pc) {
            *v += p.mass * x;
        }
    }
    (m, c.map(|v| v / m))
}

/// The closed form: `(m_s / m)(R − I)(c_s − pivot)` for the turn `R_y(−θ) R_x(φ)`, written out
/// from the sines and cosines here, with `m_s` and `c_s` given.
fn shift_by_formula(m_s: f64, m: f64, c_s: [f64; 3], pivot: [f64; 3], pitch: f64, roll: f64) -> [f64; 3] {
    let d = [c_s[0] - pivot[0], c_s[1] - pivot[1], c_s[2] - pivot[2]];
    let (sr, cr) = roll.sin_cos();
    // Roll about +x first.
    let (y1, z1) = (cr * d[1] - sr * d[2], sr * d[1] + cr * d[2]);
    // Then the turn about +y by −pitch: x' = cos(−θ) x + sin(−θ) z, z' = −sin(−θ) x + cos(−θ) z.
    let (sp, cp) = (-pitch).sin_cos();
    let (x2, z2) = (cp * d[0] + sp * z1, -sp * d[0] + cp * z1);
    [m_s / m * (x2 - d[0]), m_s / m * (y1 - d[1]), m_s / m * (z2 - z1 + (z1 - d[2]))]
}

#[test]
fn tilt_conserves_mass_and_moves_the_centre_by_the_formula() {
    let mut blind = std::collections::BTreeSet::new();
    for class in VehicleClass::ALL {
        let spec = classes::spec(class);
        let s = Suspension::of_class(class);
        let level = mass_properties(&spec.parts);
        let flat = tilted_properties(&spec.parts, &s, &Attitude::LEVEL).unwrap();
        assert_eq!(flat.mass.to_bits(), level.mass.to_bits(), "{class:?}: level mass");
        for a in 0..3 {
            assert!((flat.centre[a] - level.centre[a]).abs() < 1e-12, "{class:?}: level centre {a}");
            for b in 0..3 {
                let scale = level.inertia[a][a].max(level.inertia[b][b]);
                assert!(
                    (flat.inertia[a][b] - level.inertia[a][b]).abs() < 1e-12 * scale,
                    "{class:?}: level inertia"
                );
            }
        }
        let (m_s, c_s) = sprung(&spec.parts, s.whole_body());
        let pivot = [c_s[0], 0.0, s.axis_height];
        let mut worst = 0.0_f64;
        for (pitch, roll) in [(0.0, 0.1), (0.0, -0.05), (0.07, 0.0), (-0.03, 0.0), (0.05, -0.08)] {
            let att = Attitude { pitch, roll, grade: 0.0 };
            let t = tilted_properties(&spec.parts, &s, &att).unwrap();
            assert_eq!(t.mass.to_bits(), level.mass.to_bits(), "{class:?}: tilted mass");
            let want = shift_by_formula(m_s, level.mass, c_s, pivot, pitch, roll);
            let got = [0, 1, 2].map(|a| t.centre[a] - flat.centre[a]);
            let miss = (0..3).map(|a| (got[a] - want[a]).abs()).fold(0.0, f64::max);
            worst = worst.max(miss);
            assert!(
                miss <= 1e-9,
                "{class:?} pitch {pitch} roll {roll}: centre moved {got:?}, formula {want:?}"
            );
            // `centre_shift` is the same thing.
            let cs = centre_shift(&spec.parts, &s, &att).unwrap();
            assert!(
                (0..3).all(|a| (cs[a] - got[a]).abs() <= 1e-9),
                "{class:?}: centre_shift {cs:?} against {got:?}"
            );
            // The note's closed form for a roll alone: sideways `(m_s/m) h sin φ`, to the sprung centre's own y offset.
            if pitch == 0.0 {
                let h = c_s[2] - s.axis_height;
                let side = -(m_s / level.mass) * (h * roll.sin() + c_s[1] * (1.0 - roll.cos()));
                assert!(
                    (got[1] - side).abs() <= 1e-9,
                    "{class:?}: sideways {} against (m_s/m) h sin φ {side}",
                    got[1]
                );
            }
            // Control: all the mass taken as sprung (no unsprung) fails the centre by `roll × M_u`, with
            // `M_u` the unsprung parts' first moment about the axis over the mass. A class whose unsprung
            // parts sit on the axis (the lorries' axles are at the roll axis height, 0.5 m) has
            // `M_u ≈ 0`, and the control is blind there by physics, not by a fault: it is skipped for
            // them (counted below) and asserted for the rest.
            if !s.whole_body() && roll.abs() >= 0.05 {
                let (m_all, c_all) = sprung(&spec.parts, true);
                let wrong =
                    shift_by_formula(m_all, level.mass, c_all, [c_all[0], 0.0, s.axis_height], pitch, roll);
                let gap = (0..3).map(|a| (got[a] - wrong[a]).abs()).fold(0.0, f64::max);
                let m_u: f64 = spec
                    .parts
                    .iter()
                    .filter(|p| p.group == Group::Unsprung)
                    .map(|p| p.mass * (p.centre()[2] - s.axis_height))
                    .sum::<f64>()
                    / level.mass;
                if m_u.abs() >= 0.01 {
                    assert!(
                        gap >= 0.5 * roll.abs() * m_u.abs(),
                        "{class:?}: sprung = whole mass must be seen ({gap:e} m, M_u {m_u})"
                    );
                    assert!(gap > 1e-4, "{class:?}: sprung = whole mass must be seen ({gap:e} m)");
                } else {
                    blind.insert(format!("{class:?}"));
                }
                // Control: the axis taken at the road.
                let low = shift_by_formula(m_s, level.mass, c_s, [c_s[0], 0.0, 0.0], pitch, roll);
                let gap = (0..3).map(|a| (got[a] - low[a]).abs()).fold(0.0, f64::max);
                assert!(gap > 1e-4, "{class:?}: the axis at the road must be seen ({gap:e} m)");
            }
        }
        println!("A3 {class:?}: m_s/m = {:.4}, centre worst miss {worst:.2e} m", m_s / level.mass);
    }
    println!("A3 control blind (unsprung parts on the roll axis): {blind:?}");
    assert!(blind.len() <= 3, "the unsprung control is blind for too many classes: {blind:?}");
}

#[test]
fn a_whole_body_tilt_turns_the_tensor() {
    // Every part of a hatchback tilted: the centre is the pivot's turn and the tensor is R I Rᵀ.
    let mut parts = classes::spec(VehicleClass::Hatchback).parts;
    for p in &mut parts {
        p.group = Group::Sprung;
    }
    let s = Suspension::of_class(VehicleClass::Hatchback);
    let level = mass_properties(&parts);
    let att = Attitude { pitch: 0.3, roll: 0.4, grade: 0.0 };
    let t = tilted_properties(&parts, &s, &att).unwrap();
    let r = att.tilt_matrix();
    let rt = [[r[0][0], r[1][0], r[2][0]], [r[0][1], r[1][1], r[2][1]], [r[0][2], r[1][2], r[2][2]]];
    let want = matmul(&matmul(&r, &level.inertia), &rt);
    let scale = want[0][0].max(want[1][1]).max(want[2][2]);
    for a in 0..3 {
        for b in 0..3 {
            assert!(
                (t.inertia[a][b] - want[a][b]).abs() < 1e-9 * scale,
                "[{a}][{b}]: {} against {}",
                t.inertia[a][b],
                want[a][b]
            );
        }
    }
    let pv = pivot(&parts, &s);
    let c = apply(&r, [level.centre[0] - pv[0], level.centre[1] - pv[1], level.centre[2] - pv[2]]);
    for a in 0..3 {
        assert!((t.centre[a] - (pv[a] + c[a])).abs() < 1e-9, "centre {a}");
    }
    // Control: the unrotated tensor is far from it (the parts' own tensors were not turned).
    let off = (0..3)
        .flat_map(|a| (0..3).map(move |b| (a, b)))
        .map(|(a, b)| (level.inertia[a][b] - want[a][b]).abs())
        .fold(0.0, f64::max);
    assert!(off > 0.01 * scale, "an unturned tensor must be visibly wrong ({off:e} of {scale:e})");
}

#[test]
fn a_car_in_a_corner_tilts_by_the_amount_the_research_stated() {
    // The note's own number: 1.5 degrees at 0.4 g for a hatchback.
    let a =
        Attitude::steady(&Suspension::of_class(VehicleClass::Hatchback), 0.0, 0.4 * STANDARD_GRAVITY, 0.0)
            .unwrap();
    assert!((a.roll.to_degrees() - 1.5).abs() < 1e-12, "{}", a.roll.to_degrees());
}

#[test]
fn a_nose_up_pitch_alone_moves_the_sprung_mass_back_and_down() {
    // Written from the turn R_y(-θ) by hand: a point h above the pivot goes to x = -h sin θ,
    // z = h cos θ. So a nose-up pitch moves the sprung mass BACK (a squatting car's body goes back).
    let theta = 0.05_f64;
    for class in [VehicleClass::Hatchback, VehicleClass::Van, VehicleClass::RigidLorry] {
        let spec = classes::spec(class);
        let s = Suspension::of_class(class);
        let up = Attitude { pitch: theta, roll: 0.0, grade: 0.0 };
        let shift = centre_shift(&spec.parts, &s, &up).unwrap();
        let (m_s, c_s) = tilting_mass(&spec.parts, &s).expect("sprung parts");
        let h = c_s[2] - s.axis_height;
        let m: f64 = spec.parts.iter().map(|p| p.mass).sum();
        let hand_x = -(m_s / m) * h * theta.sin();
        let hand_z = -(m_s / m) * h * (1.0 - theta.cos());
        assert!(shift[0] < 0.0, "{class:?}: nose up must move the mass back, got dx {}", shift[0]);
        assert!(
            (shift[0] - hand_x).abs() < 1e-12 && (shift[2] - hand_z).abs() < 1e-12,
            "{class:?}: {shift:?} against ({hand_x}, {hand_z})"
        );
        assert!(shift[1].abs() < 1e-12, "{class:?}: a pitch alone moves nothing sideways");
        // Nose down is the opposite way: forward.
        let down = centre_shift(&spec.parts, &s, &Attitude { pitch: -theta, ..up }).unwrap();
        assert!(down[0] > 0.0, "{class:?}: nose down must move the mass forward");
        // Control: the old doc's sign (+h sin θ) is far from the code's value.
        assert!((shift[0] - (-hand_x)).abs() > 1e-4, "{class:?}: the flipped sign must be seen");
    }
}

#[test]
fn a_suspension_that_cannot_be_used_is_refused_on_every_working_path() {
    let spec = classes::spec(VehicleClass::Hatchback);
    let drive = drive_of(&s_lane(), VehicleClass::Hatchback);
    let good = Suspension::of_class(VehicleClass::Hatchback);
    let mut nan = good;
    nan.roll = RollLaw::Gradient(f64::NAN);
    let mut negative = good;
    negative.pitch_gradient = -0.01;
    let mut low = good;
    low.axis_height = -0.2;
    for bad in [nan, negative, low] {
        assert!(Attitude::steady(&bad, 1.0, 1.0, 0.0).is_err(), "{bad:?}");
        assert!(drive.attitude(5.0, &bad).is_err(), "{bad:?}");
        assert!(tilted_properties(&spec.parts, &bad, &Attitude::LEVEL).is_err(), "{bad:?}");
        assert!(centre_shift(&spec.parts, &bad, &Attitude::LEVEL).is_err(), "{bad:?}");
    }
    // Control: the good one is accepted on all four.
    assert!(Attitude::steady(&good, 1.0, 1.0, 0.0).is_ok());
    assert!(drive.attitude(5.0, &good).is_ok());
    assert!(tilted_properties(&spec.parts, &good, &Attitude::LEVEL).is_ok());
    assert!(centre_shift(&spec.parts, &good, &Attitude::LEVEL).is_ok());
}
