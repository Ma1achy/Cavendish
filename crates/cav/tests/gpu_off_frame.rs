//! E5b's correctness (`docs/slices/S25.md` §3, TASK-S25-10): chunk meshes made off the frame
//! draw the same picture as meshes made in it.
//!
//! The streaming is made whole first (in its own steps, the same on every machine); then a
//! renderer meshing on its background threads draws frame after frame until nothing is waiting,
//! and its picture is compared with one drawn whole by a renderer meshing in the frame.

use cav_engine::world::Streaming;
use cav_gpu::Gpu;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, ViewSpec};

#[test]
fn gpu_meshes_made_off_the_frame_draw_the_same() {
    let gpu = Gpu::new().expect("a GPU");
    let mut spec = cav_sim::load("town").expect("town");
    spec.array.towers.clear();
    let mut view = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    view.target = [20.0, 10.0, 0.0];
    view.yaw = 210.0;
    view.pitch = 30.0;
    view.distance = 40.0;
    let mut streaming = Streaming::default();
    streaming.refresh(&spec, std::slice::from_ref(&view), &[PaneContent::Scene]);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    let world = streaming.frame().expect("town has a world");
    let size = [480u32, 270];
    let frame = || Frame {
        scene: &spec,
        view: &view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(world),
        lod: None,
    };
    // In the frame, whole. (Neither renderer lets the band go at rest: the same still view is drawn
    // many frames here, and what is compared is the meshes, band and all.)
    let inline_renderer = Renderer::new(&gpu);
    inline_renderer.world_parts().1.lock().unwrap().never_at_rest = true;
    let inline = inline_renderer.render_rgba(&gpu, frame(), size).unwrap();
    // Off the frame: frames drawn until no mesh is waiting.
    let renderer = Renderer::new(&gpu);
    renderer.world_parts().1.lock().unwrap().never_at_rest = true;
    renderer.set_background_meshing(true);
    let target = PaneTarget::new(&gpu, size);
    renderer.draw(&gpu, &target, frame()).unwrap();
    let first = gpu.read_rgba8(target.texture()).unwrap();
    let started = std::time::Instant::now();
    let mut frames = 1;
    while renderer.world_incomplete() {
        assert!(started.elapsed().as_secs() < 60, "meshing off the frame never finished ({frames} frames)");
        std::thread::sleep(std::time::Duration::from_millis(2));
        renderer.draw(&gpu, &target, frame()).unwrap();
        frames += 1;
    }
    let off = gpu.read_rgba8(target.texture()).unwrap();
    println!("off the frame: whole after {frames} frames, {:.0} ms", started.elapsed().as_secs_f64() * 1e3);
    assert!(off == inline, "the picture meshed off the frame differs from the one meshed in it");
    // Control: the first frame, its meshes still being made, is not yet the picture (the
    // comparison can see a mesh missing).
    assert!(first != inline, "the first frame already had every mesh: nothing was made off the frame");
}
