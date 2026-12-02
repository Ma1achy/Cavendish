//! GPU tier: a body that is turned is drawn turned (TASK-S6-09, P8). Every test here has `gpu_` in
//! its name, which is how `cargo xtask gpu` finds it. The CPU half (the drawn corners are the
//! unturned corners turned) is `turned_bodies.rs`.

use std::sync::Arc;

use cav_core::{Quat, Vec3};
use cav_gpu::Gpu;
use cav_render::{BACKGROUND_SRGB, Camera, Frame, Renderer};
use cav_sim::voxel_view::{Colouring, Overlay, voxel_frame};
use cav_sim::{
    BodySpec, DrawStyle, Motion, NamedView, Orientation, Projection, SceneSpec, ShapeKind, ShapeSpec,
    ViewSpec, dev,
};

const SIZE: [u32; 2] = [800, 600];
const AT: [f64; 3] = [3.0, 0.0, 1.0];
const HALF: Vec3 = Vec3::new(0.8, 0.3, 0.2);

fn scene(orientation: Option<Orientation>) -> SceneSpec {
    let mut scene = dev::void();
    let shape =
        ShapeSpec::new(ShapeKind::Cuboid { size: [2.0 * HALF.x, 2.0 * HALF.y, 2.0 * HALF.z] }, 0.05, 2);
    let mut body = BodySpec::shaped("box", 50.0, shape, Motion::Static { position: AT });
    body.orientation = orientation;
    scene.bodies = vec![body];
    scene
}

fn picture(gpu: &Gpu, renderer: &Renderer, scene: &SceneSpec, view: &ViewSpec) -> Vec<u8> {
    let trees = vec![Some(Arc::new(scene.bodies[0].shape.as_ref().unwrap().tree(50.0, &[]).unwrap()))];
    let voxels = voxel_frame(scene, &trees, Colouring::default(), Overlay::default(), 0.0);
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: 0.0,
        content: cav_sim::PaneContent::Scene,
        span: None,
        voxels: Some(&voxels),
        world: None,
        lod: None,
    };
    renderer.render_rgba(gpu, frame, SIZE).expect("render")
}

/// The distance in pixels from `at` to the nearest pixel that is not the background, looking no
/// further than `reach` pixels; infinite if there is none.
fn distance_to_body(rgba: &[u8], at: [f64; 2], reach: i64) -> f64 {
    let (cx, cy) = (at[0].round() as i64, at[1].round() as i64);
    let mut nearest = f64::INFINITY;
    for y in (cy - reach).max(0)..=(cy + reach).min(i64::from(SIZE[1]) - 1) {
        for x in (cx - reach).max(0)..=(cx + reach).min(i64::from(SIZE[0]) - 1) {
            let i = ((y as u32 * SIZE[0] + x as u32) * 4) as usize;
            let pixel = [rgba[i], rgba[i + 1], rgba[i + 2]];
            if (0..3).any(|c| pixel[c].abs_diff(BACKGROUND_SRGB[c]) > 2) {
                nearest = nearest.min((x as f64 + 0.5 - at[0]).hypot(y as f64 + 0.5 - at[1]));
            }
        }
    }
    nearest
}

/// Criterion, written first: a box 1.6 × 0.6 × 0.4 m turned 60° about the vertical, seen from
/// above (orthographic): every one of its four top corners, projected by the CPU camera, is within
/// 1 px of a drawn pixel (the nearest pixel centre is at most 1.0 px away), and a point 4 px
/// outside each corner, along the diagonal away from the centre, has none within 2 px; control:
/// the corners of the same box unturned are at least 4 px from any drawn pixel (so a renderer that
/// ignored the turn fails). The golden image at tolerance 0 is recorded by the coordinator on the
/// GPU PC (`docs/slices/S6.md` §7, TASK-S6-09).
#[test]
fn gpu_a_turned_body_draws_turned() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let turn = Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 60.0 };
    let turned = scene(Some(turn.clone()));
    let view = ViewSpec::framing(&turned, NamedView::Top, Projection::Orthographic, DrawStyle::Flat);
    let camera = Camera::new(&view, f64::from(SIZE[0]) / f64::from(SIZE[1]));
    let q: Quat = turn.rotation(0.0);
    let centre = Vec3::from_array(AT);
    let corners = |q: Quat| {
        [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
            .map(|(sx, sy)| centre + q.rotate(Vec3::new(sx * HALF.x, sy * HALF.y, HALF.z)))
    };
    let drawn = picture(&gpu, &renderer, &turned, &view);
    let middle = camera.pixel(centre + Vec3::new(0.0, 0.0, HALF.z), SIZE).expect("in front of the camera");
    for corner in corners(q) {
        let pixel = camera.pixel(corner, SIZE).expect("in front of the camera");
        let off = distance_to_body(&drawn, pixel, 6);
        assert!(off <= 1.0, "a corner is {off:.2} px from a drawn pixel");
        // Four pixels outside, along the diagonal from the middle: empty.
        let away = [pixel[0] - middle[0], pixel[1] - middle[1]];
        let length = away[0].hypot(away[1]);
        let outside = [pixel[0] + 4.0 * away[0] / length, pixel[1] + 4.0 * away[1] / length];
        let beyond = distance_to_body(&drawn, outside, 2);
        assert!(beyond > 2.0, "a pixel is drawn {beyond:.2} px from a point 4 px outside a corner");
    }
    // Control: the unturned box's corners (60° from the turned) are not drawn in the turned picture.
    let mut worst = f64::INFINITY;
    for corner in corners(Quat::IDENTITY) {
        let pixel = camera.pixel(corner, SIZE).expect("in front of the camera");
        worst = worst.min(distance_to_body(&drawn, pixel, 30));
    }
    assert!(worst >= 4.0, "the unturned box's corner is {worst:.2} px from the turned drawing");
    // And the unturned scene's picture differs from the turned one in many pixels.
    let plain = picture(&gpu, &renderer, &scene(None), &view);
    let differing = drawn.chunks(4).zip(plain.chunks(4)).filter(|(a, b)| a != b).count();
    assert!(differing > 1000, "{differing} pixels differ");
}
