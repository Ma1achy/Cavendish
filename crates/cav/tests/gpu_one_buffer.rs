//! E7's sameness (`docs/slices/S25.md` §3, TASK-S25-11): the world drawn from one buffer of quads
//! with one draw is the same picture as each chunk drawn from its own buffers with its own
//! indirect draw (S4's way, kept as the reference: `WorldGpu::per_chunk_draw`), byte for byte.

use cav_engine::world::Streaming;
use cav_gpu::Gpu;
use cav_render::world::GpuCaps;
use cav_render::{Frame, Renderer};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

/// `town`'s world made whole for `view` and drawn whole at 480 × 270 by a renderer that draws it
/// from one buffer or per chunk, held to `caps` when given.
fn picture(gpu: &Gpu, spec: &SceneSpec, view: &ViewSpec, per_chunk: bool, caps: Option<GpuCaps>) -> Vec<u8> {
    picture_with(gpu, spec, view, per_chunk, caps, false)
}

/// [`picture`], with the one-buffer draw's offsets off by one quad when `fault` (the control).
fn picture_with(
    gpu: &Gpu,
    spec: &SceneSpec,
    view: &ViewSpec,
    per_chunk: bool,
    caps: Option<GpuCaps>,
    fault: bool,
) -> Vec<u8> {
    let mut streaming = Streaming::default();
    streaming.refresh(spec, std::slice::from_ref(view), &[PaneContent::Scene]);
    while streaming.pending() > 0 {
        streaming.step(usize::MAX, f64::INFINITY);
    }
    let renderer = Renderer::new(gpu);
    {
        let mut world = renderer.world_parts().1.lock().unwrap();
        if let Some(caps) = caps {
            *world = cav_render::world::WorldGpu::with_caps(caps);
        }
        world.per_chunk_draw = per_chunk;
        // The per-chunk path has no thin-face widening (`vs_chunk` sees one corner of a quad), so
        // the two paths are compared without it in both.
        world.thin_faces_unwidened = true;
        world.draw_offsets_off_by_one = fault;
    }
    let frame = Frame {
        scene: spec,
        view,
        highlight: None,
        time: cav_core::time::Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: streaming.frame(),
        lod: None,
    };
    renderer.render_rgba(gpu, frame, [480, 270]).unwrap()
}

#[test]
fn gpu_the_world_draws_the_same_from_one_buffer() {
    let gpu = Gpu::new().expect("a GPU");
    let mut spec = cav_sim::load("town").expect("town");
    spec.array.towers.clear();
    let template = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    let views: Vec<ViewSpec> = [
        ([20.0, 10.0, 0.0], 210.0, 30.0, 40.0),
        ([-30.0, 5.0, 2.0], 75.0, 12.0, 25.0),
        ([0.0, 0.0, 0.0], 0.0, 89.0, 120.0),
    ]
    .iter()
    .map(|&(target, yaw, pitch, distance)| {
        let mut v = template.clone();
        v.target = target;
        v.yaw = yaw;
        v.pitch = pitch;
        v.distance = distance;
        v
    })
    .collect();
    let mut drawn = 0;
    for (i, view) in views.iter().enumerate() {
        let one = picture(&gpu, &spec, view, false, None);
        let reference = picture(&gpu, &spec, view, true, None);
        assert!(one == reference, "view {i}: the one-buffer picture differs from the per-chunk one");
        drawn += one.chunks(4).filter(|p| p[..3] != one[..3]).count();
    }
    assert!(drawn > 100_000, "the views draw the world: {drawn} pixels");
    // At a cap (few meshes, the nearest drawn), the same.
    let caps = GpuCaps { meshes: 200, vertices: 40_000, bricks: 64 };
    assert!(
        picture(&gpu, &spec, &views[0], false, Some(caps))
            == picture(&gpu, &spec, &views[0], true, Some(caps))
    );
    // Control (the S25 interim review's M5): a fault in the one-buffer path, every draw reading
    // its quads one quad on in the buffer, is a different picture.
    assert!(
        picture_with(&gpu, &spec, &views[0], false, None, true)
            != picture(&gpu, &spec, &views[0], true, None)
    );
    // And the comparison sees a change of one cell (the camera's target moved 10 cm).
    let mut moved = views[0].clone();
    moved.target[0] += 0.1;
    assert!(picture(&gpu, &spec, &moved, false, None) != picture(&gpu, &spec, &views[0], true, None));
}
