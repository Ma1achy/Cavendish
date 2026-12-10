//! E7's sameness (`docs/slices/S25.md` §3, `TASK-S25-11`, `TASK-S25-59`): the world drawn from one
//! buffer of quads (`QuadArena`, `vs_quad`) and one arena of smooth coarse surfaces
//! (`SurfaceArena`, `vs_surface`) is the same picture as each chunk and smooth coarse surface drawn
//! from its own buffers with its own indirect draw (`WorldGpu::per_chunk_draw`, `vs_chunk` and
//! `vs_surface_chunk`), byte for byte.

use cav_engine::world::Streaming;
use cav_gpu::Gpu;
use cav_render::world::GpuCaps;
use cav_render::{Frame, Renderer};
use cav_sim::world::lod_view::LodFrame;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

fn picture(
    gpu: &Gpu,
    spec: &SceneSpec,
    view: &ViewSpec,
    use_cut: bool,
    per_chunk: bool,
    caps: Option<GpuCaps>,
) -> Vec<u8> {
    picture_with(gpu, spec, view, use_cut, per_chunk, caps, false)
}

fn picture_with(
    gpu: &Gpu,
    spec: &SceneSpec,
    view: &ViewSpec,
    use_cut: bool,
    per_chunk: bool,
    caps: Option<GpuCaps>,
    fault: bool,
) -> Vec<u8> {
    let mut streaming = Streaming::default();
    streaming.use_cut = use_cut;
    let views = std::slice::from_ref(view);
    let contents = [PaneContent::Scene];
    streaming.refresh(spec, views, &contents);
    for _ in 0..10_000 {
        if streaming.take_cut_dirty() {
            streaming.refresh(spec, views, &contents);
        }
        if streaming.pending() == 0 {
            break;
        }
        streaming.step(usize::MAX, f64::INFINITY);
    }
    let lod = use_cut.then(|| LodFrame {
        cut: streaming.cut_list(0).map(<[_]>::to_vec),
        handover: streaming.cut_handover(0),
        ..LodFrame::default()
    });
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
        lod: lod.as_ref(),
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
    for use_cut in [false, true] {
        let mut drawn = 0;
        for (i, view) in views.iter().enumerate() {
            let one = picture(&gpu, &spec, view, use_cut, false, None);
            let reference = picture(&gpu, &spec, view, use_cut, true, None);
            assert!(
                one == reference,
                "use_cut={use_cut} view {i}: the one-buffer picture differs from the per-chunk one"
            );
            drawn += one.chunks(4).filter(|p| p[..3] != one[..3]).count();
        }
        assert!(drawn > 100_000, "use_cut={use_cut}: the views draw the world: {drawn} pixels");
        // Control: shifting draw offsets by 1 quad / 1 surface index produces a different picture.
        assert!(
            picture_with(&gpu, &spec, &views[0], use_cut, false, None, true)
                != picture(&gpu, &spec, &views[0], use_cut, true, None),
            "use_cut={use_cut} control: off-by-one draw offset drew the same picture"
        );
    }
    // At a cap (few meshes, the nearest drawn), the same.
    let caps = GpuCaps { meshes: 200, vertices: 40_000, bricks: 64 };
    assert!(
        picture(&gpu, &spec, &views[0], false, false, Some(caps))
            == picture(&gpu, &spec, &views[0], false, true, Some(caps))
    );
    // And the comparison sees a change of one cell (the camera's target moved 10 cm).
    let mut moved = views[0].clone();
    moved.target[0] += 0.1;
    assert!(
        picture(&gpu, &spec, &moved, true, false, None) != picture(&gpu, &spec, &views[0], true, true, None)
    );
}
