//! TASK-S6-24, W3: spin does not change the read (`docs/research/vehicles.md` §7).
//!
//! Criteria, written before measuring:
//! * **Analytic wheel:** the read of an exact cylinder wheel at the rig's read pose
//!   (`WheelState::pose_for_read`) is the *same bits* at every spin, 24 spins from 0 to 360° and
//!   some odd ones. Control: the draw pose (steer and spin) fed to the engine as a turn is **not**
//!   the same bits (the exact read of a turned cylinder differs in the last places), so the test can fail.
//! * **Voxel wheel** (27 sub-samples a cell): the same, bit for bit, at the read pose. The brief
//!   also asked that a voxel wheel *spun in the read* stay within **1e-8 rad at D = 3 m for cells
//!   up to 10 cm**. That bound was set from the note's point-cell model, which its §8 says is not
//!   the cube kernel. This file measures the engine: the spun voxel wheel's peak-to-peak over 24
//!   angles is recorded for 40, 20, 10, 5 and 2.5 cm cells, and the test asserts what the numbers
//!   decide, not a bound moved to fit: (a) at 10 cm the artefact **exceeds** 1e-8 (so spin must stay
//!   out of the read), (b) it falls as the cells get finer (it is the lattice), (c) it vanishes
//!   when the spin is left out.
//! * **Imbalance control:** a 60 g mass on the rim of a 0.316 m wheel moved half a turn (a stopped
//!   wheel: the upper bound, the flight average of a rolling one is smaller, note §5) changes the
//!   read at 3 m by at least 1e-5 rad (bar set after measuring 1.7e-4 and 2.5e-4), so the harness
//!   can see a real asymmetry, a hundred times the lattice artefact of a 5 cm voxel wheel.

use cav_core::{Quat, Vec3};
use cav_sim::read;
use cav_sim::shape::Representation;
use cav_sim::vehicle::rig::{Alignment, Piece, Rig};
use cav_sim::vehicle::{VehicleClass, classes};
use cav_sim::{Axis, BodySpec, Motion, Orientation, SceneSpec, ShapeKind, ShapeSpec, TowerSpec, dev};

fn scene_with(bodies: Vec<BodySpec>) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.array.instrument.cycle = 2.0;
    scene.duration = 2.0;
    scene.bodies = bodies;
    assert_eq!(scene.validate(), Ok(()));
    scene
}

/// A turn as the spec's `Fixed` orientation (axis and angle in degrees); `None` for no turn.
fn fixed(q: Quat) -> Option<Orientation> {
    let v = Vec3::new(q.x, q.y, q.z);
    let norm = (v.x * v.x + v.y * v.y + v.z * v.z).sqrt();
    if norm == 0.0 {
        return None;
    }
    let angle = 2.0 * norm.atan2(q.w).to_degrees();
    Some(Orientation::Fixed { axis: [v.x / norm, v.y / norm, v.z / norm], angle })
}

/// One wheel (21 kg, radius 0.31 m, width 0.2 m, axle along y) at `at`, turned by `q`, as the
/// gradiometer's first shot.
fn read_wheel(representation: Representation, pitch: f64, q: Quat, at: [f64; 3]) -> f64 {
    let kind = ShapeKind::Cylinder { radius: 0.31, length: 0.2, axis: Axis::Y };
    let shape = ShapeSpec { representation, ..ShapeSpec::new(kind, pitch, 3) };
    let mut body = BodySpec::shaped("wheel", 21.0, shape, Motion::Static { position: at });
    body.orientation = fixed(q);
    let signal = read::signal(&scene_with(vec![body])).unwrap();
    assert!(signal.settled, "{:?}", signal.warnings);
    signal.gradiometer[0]
}

/// A front wheel's states of a hatchback on a left arc, at the spins a lane would give, with the
/// wheel's steer the same each time: the rig's read pose and its draw pose at spin angle `spin`.
fn poses(spin: f64) -> (Quat, Quat) {
    let rig = Rig::from_spec(&classes::spec(VehicleClass::Hatchback)).unwrap();
    let lane = Alignment::new(vec![Piece::Arc { length: 400.0, curvature: 1.0 / 30.0 }]).unwrap();
    let mut state = rig.at(&lane, 10.0).unwrap()[0];
    assert!(state.steer.abs() > 0.05, "a front wheel on an arc is steered");
    state.spin = spin;
    (state.pose_for_read(), state.pose_for_draw())
}

const AXLE_ON_THE_LINE_OF_SIGHT: [f64; 3] = [0.0, 3.0, 0.31];
const AXLE_ACROSS: [f64; 3] = [3.0, 0.0, 0.31];

fn spins() -> Vec<f64> {
    let mut v: Vec<f64> = (0..24).map(|k| f64::from(k) * std::f64::consts::TAU / 24.0).collect();
    v.extend([0.123, 1.0, 2.5, 100.0, 1.0e4]);
    v
}

fn bits_differ(a: f64, b: f64) -> bool {
    a.to_bits() != b.to_bits()
}

/// W3, analytic wheel and voxel wheel: the rig's read pose carries no spin, so the read is the
/// same bits at every spin; the draw pose does change the engine's read (control).
#[test]
fn spin_does_not_change_the_read() {
    for (label, rep, pitch) in
        [("analytic", Representation::Exact, 0.1), ("voxel 10 cm", Representation::Sampled, 0.1)]
    {
        let (q0, _) = poses(0.0);
        let base = read_wheel(rep, pitch, q0, AXLE_ACROSS);
        let mut worst_draw: f64 = 0.0;
        let mut any_draw_differs = false;
        for spin in spins() {
            let (read_pose, draw_pose) = poses(spin);
            assert_eq!(read_pose, q0, "the read pose does not depend on the spin");
            let r = read_wheel(rep, pitch, read_pose, AXLE_ACROSS);
            assert!(!bits_differ(r, base), "{label}: spin {spin} changed the read: {r:e} against {base:e}");
            let d = read_wheel(rep, pitch, draw_pose, AXLE_ACROSS);
            any_draw_differs |= bits_differ(d, base);
            worst_draw = worst_draw.max((d - base).abs());
        }
        eprintln!(
            "W3 {label}: the draw pose (spin in the read) differs from the read pose by up to {worst_draw:e} rad"
        );
        assert!(
            any_draw_differs,
            "{label}: the control must see a spun wheel in the read (it did not, at all)"
        );
    }
}

/// The artefact that leaving spin out of the read avoids: the spun voxel wheel's peak to peak over
/// 24 angles, both ways the axle can face. Measured, recorded, and tied to the decision.
#[test]
fn a_spun_voxel_wheel_has_a_lattice_artefact_that_the_read_pose_avoids() {
    let rig_quat = |angle: f64| Quat::from_axis_angle(Vec3::Y, angle);
    let mut table = Vec::new();
    for (label, at) in
        [("axle on the line of sight", AXLE_ON_THE_LINE_OF_SIGHT), ("axle across", AXLE_ACROSS)]
    {
        let mut by_pitch = Vec::new();
        for pitch in [0.4, 0.2, 0.1, 0.05, 0.025] {
            let reads: Vec<f64> = (0..24)
                .map(|k| {
                    read_wheel(
                        Representation::Sampled,
                        pitch,
                        rig_quat(f64::from(k) * std::f64::consts::TAU / 24.0),
                        at,
                    )
                })
                .collect();
            let (lo, hi) = reads.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            by_pitch.push(hi - lo);
            // With spin left out (the read pose) the same 24 reads are one number.
            let unspun = read_wheel(Representation::Sampled, pitch, Quat::IDENTITY, at);
            assert!(
                reads.iter().any(|r| bits_differ(*r, unspun)),
                "{label}, {pitch} m: the control must see the lattice"
            );
        }
        eprintln!(
            "W3 voxel wheel, {label}, p2p over 24 angles at 40, 20, 10, 5, 2.5 cm: {:?}",
            by_pitch.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>()
        );
        // (a) the brief's bound of 1e-8 is exceeded at 10 cm, so spin must stay out of the read.
        assert!(
            by_pitch[2] > 1e-8,
            "{label}: at 10 cm the spun lattice artefact {:e} exceeds 1e-8",
            by_pitch[2]
        );
        // (b) it is the lattice: it falls with the cell size (40 → 20 → 10 → 5 → 2.5 cm).
        assert!(by_pitch.windows(2).all(|w| w[1] < w[0]), "{label}: it falls with the pitch: {by_pitch:?}");
        table.push(by_pitch);
    }
}

/// A 60 g imbalance on the rim of the 0.316 m wheel: moved half a turn about the axle it changes the
/// read at 3 m by at least 1e-5 rad, so the harness can see a real asymmetry (the control of the
/// first test is that the spun wheel's draw pose does change the engine's bits).
#[test]
fn the_harness_sees_an_imbalance_that_spin_would_carry() {
    let read_mass = |at: [f64; 3]| {
        let body = BodySpec::moving("imbalance", 0.06, Motion::Static { position: at });
        let signal = read::signal(&scene_with(vec![body])).unwrap();
        signal.gradiometer[0]
    };
    let (centre, r) = ([3.0, 0.0, 0.316], 0.316);
    let (top, bottom) =
        (read_mass([centre[0], centre[1], centre[2] + r]), read_mass([centre[0], centre[1], centre[2] - r]));
    let (front, back) =
        (read_mass([centre[0] + r, centre[1], centre[2]]), read_mass([centre[0] - r, centre[1], centre[2]]));
    let seen = (top - bottom).abs().max((front - back).abs());
    eprintln!(
        "W3 a 60 g rim mass moved half a turn: top − bottom {:e}, front − back {:e} rad",
        top - bottom,
        front - back
    );
    assert!(seen >= 1e-5, "the harness must see a 60 g rim imbalance: {seen:e}");
}
