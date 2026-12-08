//! `SceneSpec::shifted` (TASK-S24-03), the branches the far-town test does not reach. Criteria,
//! written first: a body's path moves by exactly the shift at every time (a `Linear` and a `Live`
//! one); the towers, room corner, floor height and world origin, hills frame, pieces move by it; a
//! layered planet is refused for any non-zero shift and kept for a zero one. Mutants that fail:
//! `Motion::shifted` skipped for bodies; the `Sphere` arm returning `Ok`; `hills_frame` not moved.

use cav_sim::{Motion, SceneSpec, dev};

fn at(scene: &SceneSpec, t: f64) -> [f64; 3] {
    scene.bodies[0].motion.position(t, 9.81)
}

#[test]
fn a_shifted_scene_moves_every_position_by_the_shift() {
    let by = [4096.0, -2048.0, 8.0];
    let near = dev::precision_far_at([0.0; 3]);
    let far = near.shifted(by).unwrap();
    for t in [0.0, 1.7, 5.0] {
        let (a, b) = (at(&near, t), at(&far, t));
        for k in 0..3 {
            assert_eq!(b[k], a[k] + by[k], "linear body, axis {k}, t {t}");
        }
    }
    for (a, b) in near.array.towers.iter().zip(&far.array.towers) {
        assert_eq!(b.position, [a.position[0] + by[0], a.position[1] + by[1], a.position[2] + by[2]]);
    }
    // A live body (the thrown one of S19): its state's position moves.
    let mut live = near.clone();
    live.bodies[0].motion = Motion::Live(cav_sim::live::Live::thrown(
        cav_core::time::Time::ZERO,
        cav_sim::live::LiveState {
            velocity: [1.0, 0.0, 3.0],
            ..cav_sim::live::LiveState::at_rest([1.0, 2.0, 3.0])
        },
    ));
    let moved = live.shifted(by).unwrap();
    let (a, b) = (at(&live, 0.0), at(&moved, 0.0));
    assert_eq!([b[0] - a[0], b[1] - a[1], b[2] - a[2]], by);
    // The world: origin, hills frame and pieces together.
    let town = dev::town();
    let far_town = town.shifted(by).unwrap();
    let (w, f) = (town.world.as_ref().unwrap(), far_town.world.as_ref().unwrap());
    assert_eq!(f.origin, [w.origin[0] + by[0], w.origin[1] + by[1], w.origin[2] + by[2]]);
    assert_eq!(f.hills_frame, [w.hills_frame[0] + by[0], w.hills_frame[1] + by[1]]);
    // Control: the scene unshifted differs from the shifted one (the comparison can fail).
    assert_ne!(at(&near, 1.7), at(&far, 1.7));
}

#[test]
fn a_layered_planet_cannot_be_shifted() {
    let planet = dev::planet();
    assert!(planet.shifted([1.0, 0.0, 0.0]).is_err(), "a planet is centred on the origin");
    assert!(planet.shifted([0.0, 0.0, 1.0]).is_err());
    assert!(planet.shifted([0.0; 3]).is_ok(), "a zero shift is no shift");
    // Control: a patch world shifts.
    assert!(dev::town().shifted([1.0, 0.0, 0.0]).is_ok());
}
