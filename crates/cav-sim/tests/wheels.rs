//! TASK-S6-24 W3 probe.
use cav_sim::read;
use cav_sim::{BodySpec, Motion, Orientation, SceneSpec, ShapeKind, ShapeSpec, TowerSpec, dev};

fn scene_with(bodies: Vec<BodySpec>) -> SceneSpec {
    let mut scene = dev::void();
    scene.array.towers = vec![TowerSpec::at("tower 1", [0.0, 0.0, 0.0])];
    scene.array.instrument.cycle = 2.0;
    scene.duration = 2.0;
    scene.bodies = bodies;
    assert_eq!(scene.validate(), Ok(()));
    scene
}

fn read_wheel(pitch: f64, sub: u8, spin: f64, at: [f64; 3], axis: cav_sim::Axis) -> f64 {
    let kind = ShapeKind::Cylinder { radius: 0.31, length: 0.2, axis };
    let shape = ShapeSpec::new(kind, pitch, sub);
    let mut body = BodySpec::shaped("wheel", 21.0, shape, Motion::Static { position: at });
    let ax = match axis { cav_sim::Axis::Y => [0.0, 1.0, 0.0], cav_sim::Axis::X => [1.0, 0.0, 0.0], _ => [0.0, 0.0, 1.0] };
    body.orientation = Some(Orientation::Fixed { axis: ax, angle: spin });
    let signal = read::signal(&scene_with(vec![body])).unwrap();
    assert!(signal.settled);
    signal.gradiometer[0]
}

#[test]
fn probe() {
    for (label, at, axis) in [("axle on the line of sight, D=3", [0.0, 3.0, 0.31], cav_sim::Axis::Y), ("axle across, D=3", [3.0, 0.0, 0.31], cav_sim::Axis::Y)] {
        for pitch in [0.4, 0.2, 0.1, 0.05, 0.025] {
            let vals: Vec<f64> = (0..24).map(|k| read_wheel(pitch, 3, 15.0 * f64::from(k), at, axis)).collect();
            let (lo, hi) = vals.iter().fold((f64::MAX, f64::MIN), |(a, b), v| (a.min(*v), b.max(*v)));
            eprintln!("{label} pitch {pitch}: p2p {:e} (signal {:e})", hi - lo, vals[0]);
        }
    }
}
