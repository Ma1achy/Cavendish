//! TASK-S6-09, P8 (the CPU half): a body that turns is drawn turned. The GPU half, which looks at
//! the picture, is `gpu_turned.rs`.

use std::sync::Arc;

use cav_core::{Quat, Vec3};
use cav_render::scene::{Drawables, Part, drawables_with};
use cav_sim::voxel_view::{VoxelFrame, voxel_frame};
use cav_sim::{BodySpec, DrawStyle, Motion, Orientation, SceneSpec, ShapeKind, ShapeSpec, dev};

const AT: [f64; 3] = [1.0, 2.0, 3.0];

fn scene(orientation: Option<Orientation>) -> SceneSpec {
    let mut scene = dev::void();
    let shape = ShapeSpec::new(ShapeKind::Cuboid { size: [0.6, 0.3, 0.2] }, 0.1, 2);
    let mut body = BodySpec::shaped("box", 10.0, shape, Motion::Static { position: AT });
    body.orientation = orientation;
    scene.bodies = vec![body];
    scene
}

fn drawn(scene: &SceneSpec) -> Drawables {
    let trees = vec![Some(Arc::new(scene.bodies[0].shape.as_ref().unwrap().tree(10.0, &[]).unwrap()))];
    let frame: VoxelFrame = voxel_frame(
        scene,
        &trees,
        cav_sim::voxel_view::Colouring::default(),
        cav_sim::voxel_view::Overlay::default(),
        0.0,
    );
    drawables_with(scene, DrawStyle::Flat, None, Vec3::ZERO, 0.0, Some(&frame))
}

/// The triangle corners of body 0's part, with their normals.
fn body_triangles(d: &Drawables) -> Vec<([f32; 3], [f32; 3])> {
    let at = d.parts.iter().position(|(p, ..)| *p == Part::Body(0)).expect("the body is a part");
    let from = if at == 0 { 0 } else { d.parts[at - 1].2 };
    d.triangles[from..d.parts[at].2].iter().map(|v| (v.position, v.normal)).collect()
}

fn near(a: [f32; 3], b: Vec3, tolerance: f64) -> bool {
    (Vec3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2])) - b).length() <= tolerance
}

/// Criterion, written first: a turned box's drawn corners and normals are the unturned box's
/// turned about its position (to the rounding of the `f32` they are drawn in, 1e-5 m of a body
/// 3 m from the origin); the body is drawn at all (a few hundred triangles); controls: the
/// unturned drawing is not the turned one, and a turn the other way (`Rᵀ` for `R`) is not it
/// either. The GPU test looks at the picture.
#[test]
fn a_turned_body_is_drawn_as_its_unturned_self_turned() {
    let orientation = Orientation::Fixed { axis: [0.3, -0.5, 0.812_403_840_463_596_1], angle: 40.0 };
    let turn = orientation.rotation(0.0);
    let plain = body_triangles(&drawn(&scene(None)));
    let turned = body_triangles(&drawn(&scene(Some(orientation))));
    assert!(plain.len() >= 36, "{} corners", plain.len());
    assert_eq!(plain.len(), turned.len());
    let about = Vec3::from_array(AT);
    let by = |q: Quat, p: [f32; 3]| {
        about + q.rotate(Vec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])) - about)
    };
    let (mut worst, mut moved, mut wrong_way) = (0.0f64, 0.0f64, 0.0f64);
    for ((p, pn), (t, tn)) in plain.iter().zip(&turned) {
        let want = by(turn, *p);
        worst = worst.max((Vec3::new(f64::from(t[0]), f64::from(t[1]), f64::from(t[2])) - want).length());
        let normal = turn.rotate(Vec3::new(f64::from(pn[0]), f64::from(pn[1]), f64::from(pn[2])));
        assert!(near(*tn, normal, 1e-6), "a normal {tn:?} against {normal:?}");
        moved = moved.max(
            (Vec3::new(f64::from(t[0]), f64::from(t[1]), f64::from(t[2]))
                - Vec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
            .length(),
        );
        wrong_way = wrong_way.max(
            (Vec3::new(f64::from(t[0]), f64::from(t[1]), f64::from(t[2])) - by(turn.conjugate(), *p))
                .length(),
        );
    }
    eprintln!(
        "P8 (CPU): the worst corner {worst:.2e} m from the unturned box turned; the turn moved a corner {moved:.3} m"
    );
    assert!(worst <= 1e-5, "{worst}");
    assert!(moved > 0.1, "the control: turning must move the drawing: {moved}");
    assert!(wrong_way > 0.1, "the control: Rᵀ for R draws elsewhere: {wrong_way}");
}

/// A body with an orientation carries its axes: three more lines where it stands (one with none
/// carries none, and its drawing is as it was), the first along the body's own x turned.
#[test]
fn a_turning_body_carries_its_axes() {
    let lines = |scene: &SceneSpec| drawn(scene).lines;
    let plain = lines(&scene(None));
    let quarter = Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 90.0 };
    let turned = lines(&scene(Some(quarter)));
    // The axes come before the body's own geometry in its part: three extra lines in all.
    assert_eq!(turned.len(), plain.len() + 3, "three lines for the axes");
    // The x axis (the red line), turned a quarter about z, points north (+y) from the position.
    let at = Vec3::from_array(AT).to_f32();
    let red = |lines: &[cav_render::scene::Line]| {
        let l =
            lines.iter().find(|l| l.a == at && l.colour[0] > 0.5 && l.colour[1] < 0.2).expect("the x axis");
        [l.b[0] - at[0], l.b[1] - at[1], l.b[2] - at[2]]
    };
    let [x, y, z] = red(&turned);
    assert!(x.abs() < 1e-6 && (y - 0.3).abs() < 1e-6 && z.abs() < 1e-6, "{x} {y} {z}");
    // Control: with no turn the same line points east.
    let none = lines(&scene(Some(Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 0.0 })));
    let [x, y, z] = red(&none);
    assert!((x - 0.3).abs() < 1e-6 && y.abs() < 1e-6 && z.abs() < 1e-6, "{x} {y} {z}");
}

/// An offset rotor's centre goes round its pivot, and its drawn path is that circle (one turn,
/// every vertex where the pose puts the centre), though its motion is at rest; a body spinning
/// about its own centre has no path. Control: the circle is the pivot's radius, not another.
#[test]
fn an_offset_rotor_is_drawn_going_round_its_pivot() {
    use cav_render::path;
    let spin = |pivot| Orientation::Spin { axis: [0.0, 0.0, 1.0], frequency: 0.25, phase: 0.0, pivot };
    let mut scene = scene(Some(spin([0.5, 0.0, 0.0])));
    scene.duration = 20.0;
    let gravity = scene.array.instrument.gravity;
    let body = &scene.bodies[0];
    assert!(path::has_path(body, gravity));
    let drawn = path::path(body, gravity, scene.duration, path::allowance(&scene));
    assert!(drawn.pieces() >= 8 && !drawn.capped, "{} pieces", drawn.pieces());
    let anchor = Vec3::from_array(AT);
    for knot in &drawn.knots {
        assert_eq!(knot.at, Vec3::from_array(body.position(knot.t, gravity)), "a vertex off the path");
        assert!(((knot.at - anchor).length() - 0.5).abs() < 1e-12, "on the circle of the pivot's radius");
    }
    // One turn: from 0 to the period, 4 s.
    let (first, last) = (drawn.knots[0].t, drawn.knots[drawn.pieces()].t);
    assert!((last - first - 4.0).abs() < 1e-12, "{first}..{last}");
    // Control: about its own centre it goes nowhere.
    let centred = self::scene(Some(spin([0.0; 3])));
    assert!(!path::has_path(&centred.bodies[0], gravity));
}
