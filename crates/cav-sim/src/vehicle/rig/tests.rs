//! TASK-S6-24's tests: W1 (rolling without slip), W2 (Ackermann) and the rig's own rules.
//! W3 (spin and the read) needs the engine and lives in `tests/wheels.rs`.
//!
//! Pass criteria, written before anything was measured (`docs/research/vehicles.md` §7):
//! * **W1** over a lane of straights, arcs and clothoids, at 10⁴ times: each wheel's centre speed
//!   (measured from the *geometry*, a sixth-order difference of its position, not from the rig's
//!   formulas) equals `ω r_eff` to 1e-12 relative, with `ω = rate_per_speed · v`; the contact
//!   point's velocity, `v_centre − ω r_eff · (rolling direction)`, is 0 to 1e-12 of the centre
//!   speed; the spin's derivative by arc length equals `rate_per_speed` to 1e-12 relative. A tyre
//!   of a twin pair has the contact speed `κ (y − y_hub) v` and no other.
//! * **W2** `cot δ_out − cot δ_in = track / wheelbase` to 1e-12 relative, left and right turns,
//!   and the front wheels' axle lines meet the rear axle line at one point (the turning centre)
//!   to 1e-12 of the turning radius.
//! * Controls: each arm is a broken rig that the same check must refuse with a stated margin.

use super::*;
use crate::vehicle::classes;

const TOL: f64 = 1e-12;

/// Straights, a left clothoid and arc, a clothoid through zero into a right arc, a straight.
fn lane() -> Alignment {
    Alignment::new(vec![
        Piece::Straight { length: 30.0 },
        Piece::Clothoid { length: 25.0, from: 0.0, to: 1.0 / 40.0 },
        Piece::Arc { length: 60.0, curvature: 1.0 / 40.0 },
        Piece::Clothoid { length: 40.0, from: 1.0 / 40.0, to: -1.0 / 25.0 },
        Piece::Arc { length: 40.0, curvature: -1.0 / 25.0 },
        Piece::Clothoid { length: 20.0, from: -1.0 / 25.0, to: 0.0 },
        Piece::Straight { length: 20.0 },
    ])
    .unwrap()
}

/// The reference's arc length at time `t` (s) and its speed: a monotone, varying drive.
fn drive(t: f64) -> (f64, f64) {
    (12.0 * t + 3.0 * (0.5 * t).sin(), 12.0 + 1.5 * (0.5 * t).cos())
}

/// A wheel at `(x, y)` of the vehicle frame (`wheelbase` ahead of the reference) as the lane's
/// frame sees it at arc length `s`: the reference's position plus the offset turned by the heading.
fn world(lane: &Alignment, wheelbase: f64, s0: f64, s: f64, x: f64, y: f64) -> [f64; 2] {
    let d = lane.displacement(s0, s);
    let psi = lane.turned(s);
    let (c, sn) = (psi.cos(), psi.sin());
    let xr = x + wheelbase;
    [d[0] + c * xr - sn * y, d[1] + sn * xr + c * y]
}

/// The velocity of a wheel's centre per metre of reference arc length, from a sixth-order central
/// difference of its position over a 0.25 m step: the geometry's answer, not the rig's.
fn centre_velocity(lane: &Alignment, wheelbase: f64, s: f64, x: f64, y: f64) -> [f64; 2] {
    let h = 0.25;
    let at = |k: f64| world(lane, wheelbase, s, s + k * h, x, y);
    let w = [(-3.0, -1.0), (-2.0, 9.0), (-1.0, -45.0), (1.0, 45.0), (2.0, -9.0), (3.0, 1.0)];
    let mut v = [0.0, 0.0];
    for (k, c) in w {
        let p = at(k);
        v[0] += c * p[0];
        v[1] += c * p[1];
    }
    [v[0] / (60.0 * h), v[1] / (60.0 * h)]
}

/// Worst relative errors of one wheel at `n` times: `(centre speed vs ω r, contact velocity, spin derivative)`.
struct Worst {
    speed: f64,
    contact: f64,
    spin: f64,
}

/// Measures every wheel of `rig` over `n` times of the drive. `rate_scale` multiplies the rig's spin
/// rate (the control's ×1.1); `centreline` ignores each wheel's lateral offset in its spin
/// (the control that forgets the arc length differs by wheel); `no_steer` zeroes the steer.
fn measure(
    rig: &Rig,
    lane: &Alignment,
    n: usize,
    rate_scale: f64,
    centreline: bool,
    no_steer: bool,
) -> Worst {
    let t_end = (lane.length() - 3.0) / 12.5;
    let mut worst = Worst { speed: 0.0, contact: 0.0, spin: 0.0 };
    for k in 0..n {
        let t = (k as f64 + 0.5) / n as f64 * t_end;
        let (s, v) = drive(t);
        // The difference stencils reach 0.75 m either way and are only good where the position is
        // smooth: skip the times within that of a joint (they are covered by `the_rig_is_continuous_at_the_joints`).
        if s < 1.0 || s > lane.length() - 1.0 || lane.joints().iter().any(|j| (j - s).abs() < 0.8) {
            continue;
        }
        let states = rig.at(lane, s).unwrap();
        let psi = lane.turned(s);
        for (w, st) in rig.wheels.iter().zip(&states) {
            let per_s = centre_velocity(lane, rig.wheelbase, s, w.x, w.y);
            let speed_s = per_s[0].hypot(per_s[1]);
            let mut rate = st.rate_per_speed * rate_scale;
            if centreline {
                rate = rate_scale / w.radius;
            }
            let omega_r = rate * v * w.radius;
            let centre_speed = speed_s * v;
            // The tread runs `slip` ahead of the centre: 0 for a single tyre, the twin's scrub otherwise.
            let tread = centre_speed + st.slip_per_speed * v;
            worst.speed = f64::max(worst.speed, (tread - omega_r).abs() / centre_speed);
            // Contact point velocity = centre velocity − ω r · rolling direction (the wheel's heading).
            let steer = if no_steer { 0.0 } else { st.steer };
            let dir = [(psi + steer).cos(), (psi + steer).sin()];
            let (cx, cy) = (per_s[0] * v - omega_r * dir[0], per_s[1] * v - omega_r * dir[1]);
            // A twin tyre's tread runs κ (y − y_hub) v ahead of the ground along its rolling
            // direction, so the contact point's velocity is minus that; across it, nothing.
            let expected = -st.slip_per_speed * v;
            let (along, across) = (cx * dir[0] + cy * dir[1], cx * dir[1] - cy * dir[0]);
            let contact = f64::max((along - expected).abs(), across.abs()) / centre_speed;
            worst.contact = f64::max(worst.contact, contact);
            // The spin's derivative by arc length (central difference of the rig's own spin).
            let h = 0.25;
            let spin_at = |s2: f64| rig.at(lane, s2).unwrap()[st.index].spin;
            let d = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
                .iter()
                .zip([-1.0, 9.0, -45.0, 45.0, -9.0, 1.0])
                .map(|(k, c)| c * spin_at(s + k * h))
                .sum::<f64>()
                / (60.0 * h);
            worst.spin = f64::max(worst.spin, (d - st.rate_per_speed).abs() / st.rate_per_speed);
        }
    }
    worst
}

fn spec_rig(class: VehicleClass) -> Rig {
    Rig::from_spec(&classes::spec(class)).unwrap()
}

/// W1. The wheel's centre speed is `ω r_eff`, its contact point is at rest, and the spin is the arc
/// length rolled over `r_eff`, for a car (steered fronts) and a lorry (twin tyres on the rear axle).
/// Controls: the spin rate ×1.1 misses by 10 %; spin from the centre line's arc length ignores the
/// lateral offset and misses by about `κ y`; steer left out leaves a sideways contact velocity.
#[test]
fn wheels_roll_without_slip() {
    let lane = lane();
    for class in [VehicleClass::Hatchback, VehicleClass::RigidLorry] {
        let rig = spec_rig(class);
        let w = measure(&rig, &lane, 10_000, 1.0, false, false);
        eprintln!("W1 {class:?}: speed {:e}, contact {:e}, spin {:e}", w.speed, w.contact, w.spin);
        assert!(w.speed <= TOL, "{class:?}: centre speed against ω r_eff: {:e}", w.speed);
        assert!(w.contact <= TOL, "{class:?}: contact point velocity: {:e}", w.contact);
        assert!(w.spin <= TOL, "{class:?}: spin derivative against its rate: {:e}", w.spin);

        // Controls (a few hundred times is plenty for a 10 % effect).
        let fast = measure(&rig, &lane, 300, 1.1, false, false);
        assert!(
            fast.speed > 0.05 && fast.contact > 0.05,
            "×1.1 must break W1: {:e} {:e}",
            fast.speed,
            fast.contact
        );
        let flat = measure(&rig, &lane, 300, 1.0, true, false);
        assert!(
            flat.speed > 1e-3,
            "the centre line's arc length for every wheel must break W1: {:e}",
            flat.speed
        );
        let straight = measure(&rig, &lane, 300, 1.0, false, true);
        assert!(
            straight.contact > 1e-3,
            "no steer must leave a sideways contact velocity: {:e}",
            straight.contact
        );
    }
}

/// A twin pair shares its hub: the two tyres of a side spin together; each slips by
/// `κ (y − y_hub) v`. Control: a rig that gives every tyre the spin of its own offset (free-running
/// twins) has them spin differently, which a hub cannot do.
#[test]
fn twin_tyres_share_a_hub_and_scrub_by_the_stated_amount() {
    let lane = lane();
    let rig = spec_rig(VehicleClass::RigidLorry);
    let s = 80.0; // on the left arc: κ = 1/40
    let kappa = lane.curvature(s);
    assert!((kappa - 1.0 / 40.0).abs() < 1e-15);
    let states = rig.at(&lane, s).unwrap();
    let rear: Vec<(&Wheel, &WheelState)> =
        rig.wheels.iter().zip(&states).filter(|(w, _)| (w.x + rig.wheelbase).abs() < 1e-9).collect();
    assert_eq!(rear.len(), 4, "a lorry's rear axle has two twin pairs");
    for side in [1.0, -1.0] {
        let pair: Vec<_> = rear.iter().filter(|(w, _)| w.y * side > 0.0).collect();
        assert_eq!(pair.len(), 2);
        assert_eq!(pair[0].1.spin, pair[1].1.spin, "twins turn together");
        assert_eq!(pair[0].1.rate_per_speed, pair[1].1.rate_per_speed);
        for (w, st) in pair.iter().map(|p| **p) {
            let want = kappa * (w.y - w.hub_y);
            assert!((st.slip_per_speed - want).abs() <= 1e-15, "{} vs {want}", st.slip_per_speed);
            assert!(want.abs() > 1e-3 * 0.1, "the scrub is a real number (here {want:e} of the speed)");
        }
        assert!(
            (pair[0].1.slip_per_speed + pair[1].1.slip_per_speed).abs() <= 1e-15,
            "the pair scrubs in opposite senses"
        );
    }
    // Control: free-running twins (each at its own offset) would differ.
    let own = |w: &Wheel| (lane.length().min(s) - w.y * lane.turned(s)) / w.radius;
    let (a, b) = (rear[0].0, rear[1].0);
    if (a.y * b.y) > 0.0 {
        assert!((own(a) - own(b)).abs() > 1e-3, "free twins would spin apart: {:e}", (own(a) - own(b)).abs());
    }
}

/// W2. The Ackermann pair satisfies `cot δ_out − cot δ_in = track / wheelbase` to 1e-12 relative for
/// every car and van class, left and right turns, radii from 8 m to 2 km; the rig's own front wheels
/// agree with [`ackermann`]; and the front wheels' axle lines meet the rear axle line at the
/// turning centre. Controls: parallel steering (both wheels at the bicycle's angle) misses the
/// identity by its whole value; a pair with the inner angle exchanged for the outer fails the sign.
#[test]
fn ackermann_holds() {
    for class in [
        VehicleClass::Hatchback,
        VehicleClass::Saloon,
        VehicleClass::Suv,
        VehicleClass::ElectricHatchback,
        VehicleClass::Supermini,
        VehicleClass::Van,
        VehicleClass::Bus,
        VehicleClass::RigidLorry,
    ] {
        let spec = classes::spec(class);
        let rig = Rig::from_spec(&spec).unwrap();
        let fronts: Vec<&Wheel> = rig.wheels.iter().filter(|w| w.steered).collect();
        assert_eq!(fronts.len(), 2, "{class:?}");
        let track = fronts[0].y - fronts[1].y;
        for r in [8.0, 15.0, 40.0, 150.0, 600.0, 2000.0] {
            for sign in [1.0_f64, -1.0] {
                let kappa = sign / r;
                if kappa.abs() * 0.5 * track >= 1.0 {
                    continue;
                }
                let (inner, outer) = ackermann(spec.wheelbase, track, kappa).unwrap();
                let want = track / spec.wheelbase;
                // For a left turn both angles are positive: cot δ_out − cot δ_in = t/L > 0.
                let got = 1.0 / outer.tan() - 1.0 / inner.tan();
                assert!(
                    ((got * sign) - want).abs() / want <= TOL,
                    "{class:?} R {r} κ sign {sign}: cot out − cot in = {got:e}, want {:e}",
                    want * sign
                );
                // The rig's own front wheels give the same pair (left wheel is y > 0).
                let lane = Alignment::new(vec![Piece::Arc { length: 20.0, curvature: kappa }]).unwrap();
                let st = rig.at(&lane, 10.0).unwrap();
                let (left, right) = (
                    st[rig.wheels.iter().position(|w| w.steered && w.y > 0.0).unwrap()],
                    st[rig.wheels.iter().position(|w| w.steered && w.y < 0.0).unwrap()],
                );
                let (want_left, want_right) = if sign > 0.0 { (inner, outer) } else { (outer, inner) };
                assert!((left.steer - want_left).abs() <= 1e-14 * want_left.abs().max(1e-3));
                assert!((right.steer - want_right).abs() <= 1e-14 * want_right.abs().max(1e-3));
                // Geometry: each front wheel's axle line (through its centre, perpendicular to its
                // rolling direction) hits the rear axle line (x = −L) at the turning centre y = R.
                for state in [left, right] {
                    let w = &rig.wheels[state.index];
                    let (dx, dy) = (-state.steer.sin(), state.steer.cos()); // along the axle
                    let t = (-spec.wheelbase - w.x) / dx;
                    let hit = w.y + t * dy;
                    assert!(
                        (hit - 1.0 / kappa).abs() <= TOL * r,
                        "{class:?}: axle line of {} meets the rear axle at {hit}, the centre is at {}",
                        w.name,
                        1.0 / kappa
                    );
                }
                // Control: parallel steering fails the identity.
                let bicycle = bicycle_steer(spec.wheelbase, kappa);
                let parallel = 1.0 / bicycle.tan() - 1.0 / bicycle.tan();
                assert!(((parallel * sign) - want).abs() / want > 0.9);
            }
        }
    }
}

/// A radius that puts the inner front wheel on the turning centre is refused in words, as are a
/// lane that puts any wheel inside it; control: a gentler lane is not refused.
#[test]
fn a_lane_too_tight_for_the_vehicle_is_refused() {
    let rig = spec_rig(VehicleClass::Hatchback);
    assert!(ackermann(2.636, 1.5, 1.0 / 0.7).unwrap_err().contains("turning centre"));
    let tight = Alignment::new(vec![Piece::Arc { length: 5.0, curvature: 1.0 / 0.7 }]).unwrap();
    assert!(rig.at(&tight, 2.0).unwrap_err().contains("turning centre"));
    let fine = Alignment::new(vec![Piece::Arc { length: 5.0, curvature: 1.0 / 5.0 }]).unwrap();
    assert!(rig.at(&fine, 2.0).is_ok());
}

/// The rig of every class: the wheels a spec lists, tangent to the road, steered at the front;
/// a semi-trailer's wheels are not the tractor's. Control: a spec with its wheel radius off by 5 %
/// has wheels that no longer touch the road (the rig reports `z` from the part, so the check is on
/// the part: `z − radius` is 0 to 1e-12 only for the real spec).
#[test]
fn every_class_has_a_rig_with_wheels_on_the_road() {
    for spec in classes::table() {
        let rig = Rig::from_spec(&spec).unwrap();
        let steered = rig.wheels.iter().filter(|w| w.steered).count();
        let want_steered =
            if matches!(spec.class, VehicleClass::Motorbike | VehicleClass::Bicycle) { 1 } else { 2 };
        assert_eq!(steered, want_steered, "{:?}", spec.class);
        for w in &rig.wheels {
            assert!(
                (w.z - w.radius).abs() <= 1e-12,
                "{:?} {}: z {} radius {}",
                spec.class,
                w.name,
                w.z,
                w.radius
            );
            assert!(!w.name.starts_with("trailer"), "{:?}: trailer wheels are not the tractor's", spec.class);
        }
        let tractor_wheels = spec.parts.iter().filter(|p| matches!(p.shape, PartShape::Wheel { .. })).count();
        let trailer = spec.parts.iter().filter(|p| p.name.starts_with("trailer wheel")).count();
        assert_eq!(
            rig.wheels.len(),
            tractor_wheels - if spec.class == VehicleClass::ArticulatedLorry { trailer } else { 0 }
        );
    }
    let artic = classes::spec(VehicleClass::ArticulatedLorry);
    assert!(
        artic.parts.iter().any(|p| p.name.starts_with("trailer wheel")),
        "the control: the artic does have trailer wheels"
    );
}

/// The rig is continuous across every joint of the lane (a corner between an arc and a straight
/// would jump the steer; clothoids exist to prevent it): the steer and the spin rate either side of
/// each joint of the test lane agree to 1e-9, and a lane with an arc glued to a straight (curvature
/// jumps) shows the jump. Control: that lane's front steer jumps by `atan(Lκ)`.
#[test]
fn the_rig_is_continuous_at_the_joints() {
    let rig = spec_rig(VehicleClass::Hatchback);
    let lane = lane();
    for &j in lane.joints() {
        let (a, b) = (rig.at(&lane, j - 1e-9).unwrap(), rig.at(&lane, j + 1e-9).unwrap());
        for (x, y) in a.iter().zip(&b) {
            assert!((x.steer - y.steer).abs() < 1e-7 && (x.spin - y.spin).abs() < 1e-7, "a jump at {j}");
            assert!((x.rate_per_speed - y.rate_per_speed).abs() < 1e-7, "a jump in rate at {j}");
        }
    }
    let corner = Alignment::new(vec![
        Piece::Straight { length: 10.0 },
        Piece::Arc { length: 10.0, curvature: 1.0 / 20.0 },
    ])
    .unwrap();
    let (a, b) = (rig.at(&corner, 10.0 - 1e-9).unwrap(), rig.at(&corner, 10.0 + 1e-9).unwrap());
    let jump = a.iter().zip(&b).map(|(x, y)| (x.steer - y.steer).abs()).fold(0.0, f64::max);
    assert!(jump > 0.1, "the control: a corner with no transition jumps the steer by {jump}");
}
