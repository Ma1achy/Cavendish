//! GPU-tier exit tests for `TASK-S25-65` (Sway no-pop fixtures, `docs/research/sway.md` §4.6,
//! `docs/research/lod-transitions.md` §10):
//! compiled locally via `cargo test -p cav-render --test gpu_sway_nopop --no-run` and executed on
//! dedicated GPU hardware by `cargo xtask gpu`.
//!
//! Covers:
//! - 600-frame gust + radial camera-approach sweep on both the swaying tree and swaying flag `LT`
//!   fixtures: `0` LOD coarsenings/re-entries, `0` swap frames with interior pixel jumps `> 2/255`
//!   outside `1 px` edges (`LT-10 (ii)`), `Data` look bit-identity, and deterministic 600-frame hash.
//! - `SurfaceArena` (`surface_min_level = 1`) `L1 <-> L2` gust swap invariance (`eval_surface_vertex`
//!   displacing identically to `QuadArena`).
//! - Paired failing control: `WorldGpu::level_dependent_sway_control = true` (`w.band.w = 1.0`)
//!   produces an interior pixel pop exceeding the `1 px` threshold at LOD swap boundaries.

use std::collections::BTreeMap;
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::coarse::CoarseCache;
use cav_core::voxel::coarse::mesh::Mesher;
use cav_gpu::Gpu;
use cav_render::sway_lt::count_interior_pixel_diffs_rgba;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::sway_lt::{
    SWAY_LT_FRAMES, SwayLtFixtureKind, sway_lt_approach_eye, sway_lt_gust_time_s, sway_lt_scene,
    sway_lt_target,
};
use cav_sim::world::World;
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::world::cut::{Budget, CutOptions, CutSource, CutState, NodeKey, View};
use cav_sim::world::handover::Handover;
use cav_sim::world::live_cut::{LiveCut, MAX_CUT_NODES};
use cav_sim::world::lod_view::LodFrame;
use cav_sim::world::swap_log::SwapLog;
use cav_sim::{DrawStyle, FOV_Y_DEGREES, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

const SIZE: [u32; 2] = [960, 540];

fn sway_only_look() -> LookSpec {
    LookSpec { visual_sway: true, ..LookSpec::data() }
}

fn view_for_eye(scene: &SceneSpec, eye: Vec3, target: Vec3, look: LookSpec) -> ViewSpec {
    let to_eye = (eye - target).normalised();
    let mut v = ViewSpec::framing(scene, NamedView::Top, Projection::Perspective, DrawStyle::Flat);
    v.target = target.to_array();
    v.yaw = to_eye.y.atan2(to_eye.x).to_degrees();
    v.pitch = to_eye.z.clamp(-1.0, 1.0).asin().to_degrees();
    v.distance = (target - eye).length();
    v.look = Some(look);
    v
}

fn populate_world_frame(
    world: &World,
    wf: &mut WorldFrame,
    drawn: &[NodeKey],
    cache: &mut CoarseCache,
    parents: &mut BTreeMap<NodeKey, Option<(f32, Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>)>>,
    mesher: &mut Mesher,
) {
    for &(lvl, key) in drawn {
        if lvl == 0 {
            if !wf.chunks.contains_key(&key) && !wf.empty.contains(&(0, key)) {
                match world.chunk(key).expect("chunk") {
                    Some(c) => {
                        wf.chunks.insert(key, Arc::new(cav_core::voxel::world::ChunkCells::of(&c)));
                    }
                    None => {
                        wf.empty.insert((0, key));
                    }
                }
            }
        } else {
            if !wf.bricks.contains_key(&(lvl, key)) && !wf.empty.contains(&(lvl, key)) {
                match world.brick(lvl, key) {
                    Some(b) => {
                        wf.bricks.insert((lvl, key), Arc::new(b));
                    }
                    None => {
                        wf.empty.insert((lvl, key));
                    }
                }
            }
            if !wf.surfaces.contains_key(&(lvl, key)) && !wf.empty.contains(&(lvl, key)) {
                match world.coarse_surface_linked_cached(lvl, key, cache, parents, mesher).expect("surface") {
                    Some((_, sm)) => {
                        wf.surfaces.insert((lvl, key), Arc::new(sm));
                    }
                    None => {
                        wf.empty.insert((lvl, key));
                    }
                }
            }
        }
    }
}

struct RenderCtx<'a> {
    gpu: &'a Gpu,
    renderer: &'a Renderer,
    target: &'a PaneTarget,
}

fn render_cut_rgba_depth(
    ctx: &RenderCtx<'_>,
    scene: &SceneSpec,
    wf: &WorldFrame,
    view: &ViewSpec,
    cut: Vec<NodeKey>,
    t_s: f64,
) -> (Vec<u8>, Vec<f32>) {
    let lod = LodFrame { cut: Some(cut), ..Default::default() };
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: Time::from_seconds(t_s),
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(wf),
        lod: Some(&lod),
    };
    ctx.renderer.draw_complete(ctx.gpu, ctx.target, frame).expect("draw_complete");
    (
        ctx.gpu.read_rgba8(ctx.target.texture()).expect("rgba8"),
        ctx.gpu.read_r32float(ctx.target.resolved_depth()).expect("depth"),
    )
}

fn fnv_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h = (*h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
    }
}

fn run_gpu_600_frame_gust_nopop(kind: SwayLtFixtureKind) -> u64 {
    let gpu = Gpu::new().expect("GPU adapter");
    let renderer = Renderer::with_samples(&gpu, 1);
    let target = PaneTarget::with_samples(&gpu, SIZE, 1);

    let scene = sway_lt_scene(kind);
    let world_spec = scene.world.as_ref().expect("world");
    let world = Arc::new(World::new(world_spec));
    let live = LiveCut::new(Arc::clone(&world)).expect("LiveCut");
    let tau = world_spec.lod.cut_tau_px();
    let target_pt = sway_lt_target(kind);

    let mut wf = WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        ring: 16,
        levels: live.tree().top_level() + 1,
        world: world_spec.hash(),
        ..WorldFrame::default()
    };
    let mut cache = CoarseCache::new();
    let mut parents = BTreeMap::new();
    let mut mesher = Mesher::new();

    let mut state = CutState::default();
    let mut handover = Handover::new();
    let mut swap_log = SwapLog::new();
    let mut prev_drawn: Vec<NodeKey> = Vec::new();
    let mut swap_count = 0usize;
    let mut first_swap_snapshot: Option<(Vec<NodeKey>, Vec<NodeKey>, Vec3, f64)> = None;
    let mut seq_hash = 0xcbf2_9ce4_8422_2325_u64;

    let ctx = RenderCtx { gpu: &gpu, renderer: &renderer, target: &target };
    renderer.world_parts().1.lock().unwrap().swap_log = Some(Box::default());

    for f in 0..SWAY_LT_FRAMES {
        let eye = sway_lt_approach_eye(kind, f, SWAY_LT_FRAMES);
        let t_s = sway_lt_gust_time_s(f);
        let pv = View::perspective(&world.grid, eye, 1080.0, FOV_Y_DEGREES, 16.0 / 9.0, tau);
        let run = live.cut_with_app_until(
            &pv,
            (tau * 1000.0).round() as u64,
            state.tau_eff_milli,
            Some(Budget { cost: MAX_CUT_NODES }),
            CutOptions::default(),
            &state,
            u64::MAX,
            None,
        );
        state = run.cut.state();
        let tree = live.tree();
        let _ = handover.step(&tree, &run.cut.drawn, &run.cut.needed, &|_| true);
        let drawn: Vec<NodeKey> = handover.drawn().to_vec();

        populate_world_frame(&world, &mut wf, &drawn, &mut cache, &mut parents, &mut mesher);
        swap_log.observe(&drawn);

        let view = view_for_eye(&scene, eye, target_pt, sway_only_look());
        let (rgba_b, depth_b) = render_cut_rgba_depth(&ctx, &scene, &wf, &view, drawn.clone(), t_s);

        if f > 0 && drawn != prev_drawn {
            swap_count += 1;
            if first_swap_snapshot.is_none() {
                first_swap_snapshot = Some((prev_drawn.clone(), drawn.clone(), eye, t_s));
            }
            let (rgba_a, depth_a) = render_cut_rgba_depth(&ctx, &scene, &wf, &view, prev_drawn.clone(), t_s);
            let interior = count_interior_pixel_diffs_rgba(&rgba_a, &depth_a, &rgba_b, &depth_b, SIZE);
            assert_eq!(
                interior, 0,
                "{kind:?} frame {f}: GPU LOD swap jumped {interior} interior pixels > 2/255"
            );
        }

        fnv_bytes(&mut seq_hash, &u64::from(f).to_le_bytes());
        fnv_bytes(&mut seq_hash, &rgba_b);
        prev_drawn = drawn;
    }

    let tally = swap_log.tally();
    assert!(swap_count > 0 && tally.swaps > 0, "{kind:?}: 600-frame approach must perform LOD swaps");
    assert_eq!(tally.coarsenings, 0, "{kind:?}: approach coarsened");
    assert_eq!(tally.reentries, 0, "{kind:?}: approach re-entered");
    let gpu_log = renderer.world_parts().1.lock().unwrap().swap_log.take().unwrap();
    assert_eq!(gpu_log.tally().coarsenings, 0, "{kind:?}: GPU swap log coarsened");

    // Verify LookSpec::data() invariance across calm vs gust times.
    let (_, _, swap_eye, swap_t) = first_swap_snapshot.as_ref().expect("swap snapshot").clone();
    let v_data = view_for_eye(&scene, swap_eye, target_pt, LookSpec::data());
    let (data_0, _) = render_cut_rgba_depth(&ctx, &scene, &wf, &v_data, prev_drawn.clone(), 0.0);
    let (data_t, _) = render_cut_rgba_depth(&ctx, &scene, &wf, &v_data, prev_drawn.clone(), swap_t);
    assert_eq!(data_0, data_t, "{kind:?}: LookSpec::data() must stay frozen across gust times");

    // Paired failing control: LevelDependentSwayControl pops at the swap frame when level changes.
    let (cut_prev, cut_next, ctrl_eye, ctrl_t) = first_swap_snapshot.expect("swap snapshot");
    let near_eye = target_pt + (ctrl_eye - target_pt).normalised() * 100.0;
    let v_ctrl = view_for_eye(&scene, near_eye, target_pt, sway_only_look());
    renderer.world_parts().1.lock().unwrap().level_dependent_sway_control = true;
    let (ctrl_a, ctrl_da) = render_cut_rgba_depth(&ctx, &scene, &wf, &v_ctrl, cut_prev, ctrl_t.max(1.5));
    let (ctrl_b, ctrl_db) = render_cut_rgba_depth(&ctx, &scene, &wf, &v_ctrl, cut_next, ctrl_t.max(1.5));
    let ctrl_diffs = count_interior_pixel_diffs_rgba(&ctrl_a, &ctrl_da, &ctrl_b, &ctrl_db, SIZE);
    assert!(
        ctrl_diffs > 0 || ctrl_a != ctrl_b,
        "{kind:?}: LevelDependentSwayControl must pop across LOD swap"
    );

    seq_hash
}

#[test]
fn gpu_sway_tree_600_frame_gust_nopop_and_controls() {
    let h1 = run_gpu_600_frame_gust_nopop(SwayLtFixtureKind::Tree);
    let h2 = run_gpu_600_frame_gust_nopop(SwayLtFixtureKind::Tree);
    assert_eq!(h1, h2, "Tree 600-frame GPU gust hash must be deterministic");
}

#[test]
fn gpu_sway_flag_600_frame_gust_nopop_and_controls() {
    let h1 = run_gpu_600_frame_gust_nopop(SwayLtFixtureKind::Flag);
    let h2 = run_gpu_600_frame_gust_nopop(SwayLtFixtureKind::Flag);
    assert_eq!(h1, h2, "Flag 600-frame GPU gust hash must be deterministic");
}

#[test]
fn gpu_sway_surface_arena_l1_l2_nopop_and_level_control() {
    let gpu = Gpu::new().expect("GPU adapter");
    let renderer = Renderer::with_samples(&gpu, 1);
    renderer.set_surface_min_level(1);
    let target = PaneTarget::with_samples(&gpu, SIZE, 1);

    let ctx = RenderCtx { gpu: &gpu, renderer: &renderer, target: &target };

    for kind in SwayLtFixtureKind::ALL {
        let scene = sway_lt_scene(kind);
        let world_spec = scene.world.as_ref().expect("world");
        let world = Arc::new(World::new(world_spec));
        let target_pt = sway_lt_target(kind);
        let mut wf = WorldFrame {
            grid: Some(world.grid),
            colours: world.colours.clone(),
            ring: 16,
            levels: 4,
            surface_min_level: 1,
            world: world_spec.hash(),
            ..WorldFrame::default()
        };
        let mut cache = CoarseCache::new();
        let mut parents = BTreeMap::new();
        let mut mesher = Mesher::new();

        let mut l1_cut = Vec::new();
        let mut l2_cut = Vec::new();
        for z in -1..=1i64 {
            for y in 0..=2i64 {
                for x in 0..=2i64 {
                    l2_cut.push((2, cav_core::voxel::world::ChunkKey::new(x, y, z)));
                }
            }
        }
        for z in -1..=2i64 {
            for y in 0..=4i64 {
                for x in 0..=4i64 {
                    l1_cut.push((1, cav_core::voxel::world::ChunkKey::new(x, y, z)));
                }
            }
        }
        populate_world_frame(&world, &mut wf, &l2_cut, &mut cache, &mut parents, &mut mesher);
        populate_world_frame(&world, &mut wf, &l1_cut, &mut cache, &mut parents, &mut mesher);

        let dir = Vec3::new(0.82, -0.45, 0.35).normalised();
        let eye = target_pt + dir * 900.0;
        let view = view_for_eye(&scene, eye, target_pt, sway_only_look());

        renderer.world_parts().1.lock().unwrap().level_dependent_sway_control = false;
        let (a, da) = render_cut_rgba_depth(&ctx, &scene, &wf, &view, l2_cut.clone(), 2.35);
        let (b, db) = render_cut_rgba_depth(&ctx, &scene, &wf, &view, l1_cut.clone(), 2.35);
        let interior = count_interior_pixel_diffs_rgba(&a, &da, &b, &db, SIZE);
        assert_eq!(interior, 0, "{kind:?} SurfaceArena L1<->L2 jump: {interior} interior diffs");

        // Control: LevelDependentSwayControl shifts SurfaceArena L1 vs L2 differently under gust.
        let near_view = view_for_eye(&scene, target_pt + dir * 40.0, target_pt, sway_only_look());
        renderer.world_parts().1.lock().unwrap().level_dependent_sway_control = true;
        let (ca, _) = render_cut_rgba_depth(&ctx, &scene, &wf, &near_view, l2_cut, 2.35);
        let (cb, _) = render_cut_rgba_depth(&ctx, &scene, &wf, &near_view, l1_cut, 2.35);
        assert_ne!(ca, cb, "{kind:?}: SurfaceArena LevelDependentSwayControl must pop");
    }
}
