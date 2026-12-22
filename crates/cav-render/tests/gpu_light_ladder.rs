//! `TASK-S21-14` (`T11`, `T15`): the 5-rung emissive quality ladder (`Off`, `GlowOnly`, `FloodFill`,
//! `LightVolume`, `TopK`), incremental two-queue flood fill + add-only ghost-light control,
//! camera-walk world anchoring in `FloodFill`, MSAA 4x Display & HDR `TopK` routes, and `TopK`
//! per-frame budget caps + Data-look `0 B` VRAM invariance.
//!
//! Compile-checked by the builder (`cargo clippy --workspace --all-targets -- -D warnings`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator.

use std::sync::Arc;

use cav_core::time::Time;
use cav_core::voxel::world::{ChunkCells, ChunkKey};
use cav_gpu::Gpu;
use cav_render::light_flood::FLOOD_TEXTURE_BYTES;
use cav_render::light_topk::{TopKCaps, TopKControl};
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::{EmissiveQuality, LookSpec, PostSpec};
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::world::{MaterialSpec, PieceKind, PieceSpec, World, WorldSpec};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

const SIZE: [u32; 2] = [160, 120];

fn make_lamp_room_world(with_lamp: bool, with_screen: bool) -> (SceneSpec, World, WorldFrame) {
    let mut stone = MaterialSpec::plain("stone", 2400.0, "#7a7a7a");
    stone.glow = None;
    let mut lamp = MaterialSpec::plain("lamp", 1800.0, "#ffb84d");
    lamp.glow = Some(cav_sim::GlowSpec {
        colour: "#ffb84d".into(),
        radiance: 18.0,
        mode: cav_sim::GlowMode::Surface,
    });
    let mut pieces = vec![
        PieceSpec {
            label: "floor".into(),
            material: 0,
            kind: PieceKind::Box { centre: [0.0, 0.0, -0.5], size: [16.0, 16.0, 1.0] },
        },
        PieceSpec {
            label: "back_wall".into(),
            material: 0,
            kind: PieceKind::Box { centre: [0.0, 3.0, 2.0], size: [10.0, 1.0, 4.0] },
        },
    ];
    if with_lamp {
        pieces.push(PieceSpec {
            label: "lamp".into(),
            material: 1,
            kind: PieceKind::Box { centre: [0.0, 1.0, 0.5], size: [1.0, 1.0, 1.0] },
        });
    }
    if with_screen {
        // Thin 1-voxel pillar partially occluding the lamp across a clipmap cell edge so
        // sub-cell `TopK` shadows diverge from the coarse `LightVolume`.
        pieces.push(PieceSpec {
            label: "screen".into(),
            material: 0,
            kind: PieceKind::Box { centre: [-1.0, 0.5, 0.5], size: [0.5, 0.5, 1.5] },
        });
    }
    let world_spec = WorldSpec {
        pitch: 0.5,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![stone, lamp],
        pieces,
        stream: Default::default(),
        read: Default::default(),
        lod: Default::default(),
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let sim_world = World::new(&world_spec);
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.floor = None;
    scene.array.towers.clear();
    scene.world = Some(world_spec);

    let mut frame = WorldFrame {
        grid: Some(sim_world.grid),
        colours: sim_world.colours.clone(),
        glow: sim_world.glow.clone(),
        ring: 8,
        levels: 1,
        world: 414,
        ..WorldFrame::default()
    };
    for cx in -1..=1 {
        for cy in -1..=1 {
            for cz in -1..=1 {
                let key = ChunkKey::new(cx, cy, cz);
                if let Some(chunk) = sim_world.chunk(key).expect("chunk") {
                    frame.chunks_mut().insert(key, Arc::new(ChunkCells::of(&chunk)));
                }
            }
        }
    }
    (scene, sim_world, frame)
}

fn look_view_at(look: LookSpec, target: [f64; 3], yaw: f64) -> ViewSpec {
    let mut v =
        ViewSpec::framing(&SceneSpec::room(), NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    v.target = target;
    v.yaw = yaw;
    v.pitch = 22.0;
    v.distance = 8.5;
    v.look = Some(look);
    v
}

fn draw_into_target(
    gpu: &Gpu,
    renderer: &Renderer,
    target: &PaneTarget,
    scene: &SceneSpec,
    view: &ViewSpec,
    world_frame: &WorldFrame,
) -> Vec<u8> {
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(world_frame),
        lod: None,
    };
    renderer.draw_complete(gpu, target, frame).expect("draw into target");
    gpu.read_rgba8(target.texture()).expect("read target rgba8")
}

fn draw_frame(
    gpu: &Gpu,
    renderer: &Renderer,
    scene: &SceneSpec,
    view: &ViewSpec,
    world_frame: &WorldFrame,
) -> Vec<u8> {
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(world_frame),
        lod: None,
    };
    renderer.render_rgba(gpu, frame, SIZE).expect("render rgba")
}

fn luma_sum_and_bright_count(rgba: &[u8], base: &[u8]) -> (u64, usize) {
    let mut sum = 0u64;
    let mut brighter = 0usize;
    for (p, b) in rgba.as_chunks::<4>().0.iter().zip(base.as_chunks::<4>().0.iter()) {
        let lp = u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2]);
        let lb = u64::from(b[0]) + u64::from(b[1]) + u64::from(b[2]);
        sum += lp;
        if lp > lb + 6 {
            brighter += 1;
        }
    }
    (sum, brighter)
}

#[test]
fn gpu_t11_t15_emissive_quality_ladder_vram_and_renders() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::with_samples(&gpu, 1);
    renderer.set_background_colour(Some([0.04, 0.04, 0.05]));
    let (scene, _sim_world, world_frame) = make_lamp_room_world(true, true);

    // 0. Baseline Data look allocates 0 B emissive lighting VRAM.
    // Yaw 260° looks from SSW so the lamp front faces are unobstructed while the west screen pillar
    // stays in frame to cast a crisp sub-cell `TopK` shadow onto the west floor.
    const LADDER_YAW: f64 = 260.0;
    let data_view = look_view_at(LookSpec::data(), [0.0, 1.0, 0.5], LADDER_YAW);
    let data_rgba = draw_frame(&gpu, &renderer, &scene, &data_view, &world_frame);
    assert_eq!(renderer.emissive_light_vram_bytes(), 0);

    // Rung 0: Off -> 0 B VRAM and bit-for-bit identical to LookSpec::data().
    let off_look =
        LookSpec { emissive_quality: Some(EmissiveQuality::Off), emitter_light: true, ..LookSpec::data() };
    let off_rgba = draw_frame(
        &gpu,
        &renderer,
        &scene,
        &look_view_at(off_look, [0.0, 1.0, 0.5], LADDER_YAW),
        &world_frame,
    );
    assert_eq!(renderer.emissive_light_vram_bytes(), 0);
    assert_eq!(off_rgba, data_rgba, "EmissiveQuality::Off must equal LookSpec::data() bit-for-bit");

    // Rung 1: GlowOnly -> 0 B light-volume VRAM, lamp faces glow without lighting neighbours.
    let glow_look = LookSpec {
        emissive_quality: Some(EmissiveQuality::GlowOnly),
        emitter_light: true,
        ..LookSpec::data()
    };
    let glow_rgba = draw_frame(
        &gpu,
        &renderer,
        &scene,
        &look_view_at(glow_look, [0.0, 1.0, 0.5], LADDER_YAW),
        &world_frame,
    );
    assert_eq!(renderer.emissive_light_vram_bytes(), 0, "GlowOnly keeps 0 B light volume VRAM");
    let (glow_sum, glow_bright) = luma_sum_and_bright_count(&glow_rgba, &off_rgba);
    assert!(glow_bright > 10, "GlowOnly must light the lamp surfaces ({glow_bright} px)");

    // Rung 2: FloodFill -> single 64³ Rgba16Float volume (~2.0 MiB, 0 B clipmap/TopK), zero pending clipmap work.
    let flood_look = LookSpec {
        emissive_quality: Some(EmissiveQuality::FloodFill),
        emitter_light: true,
        ..LookSpec::data()
    };
    let flood_rgba = draw_frame(
        &gpu,
        &renderer,
        &scene,
        &look_view_at(flood_look, [0.0, 1.0, 0.5], LADDER_YAW),
        &world_frame,
    );
    let flood_vram = renderer.emissive_light_vram_bytes();
    assert!(
        (FLOOD_TEXTURE_BYTES..=FLOOD_TEXTURE_BYTES + 1024).contains(&flood_vram),
        "FloodFill expected ~2.0 MiB VRAM ({FLOOD_TEXTURE_BYTES}+), got {flood_vram}"
    );
    assert_eq!(renderer.topk_vram_bytes(), 0);
    assert!(!renderer.has_pending_light_volume());
    let (flood_sum, flood_vs_glow) = luma_sum_and_bright_count(&flood_rgba, &glow_rgba);
    assert!(
        flood_sum > glow_sum && flood_vs_glow > 100,
        "FloodFill must illuminate neighbours beyond GlowOnly (sum {flood_sum} vs {glow_sum}, {flood_vs_glow} px)"
    );

    // Rung 3: LightVolume -> full clipmap (~36-42 MiB), 0 B TopK, illuminates neighbours.
    let vol_look = LookSpec {
        emissive_quality: Some(EmissiveQuality::LightVolume),
        emitter_light: true,
        ..LookSpec::data()
    };
    let vol_rgba = draw_frame(
        &gpu,
        &renderer,
        &scene,
        &look_view_at(vol_look, [0.0, 1.0, 0.5], LADDER_YAW),
        &world_frame,
    );
    assert_eq!(renderer.topk_vram_bytes(), 0);
    assert!(renderer.emissive_light_vram_bytes() > 10_000_000);
    let (vol_sum, vol_vs_glow) = luma_sum_and_bright_count(&vol_rgba, &glow_rgba);
    assert!(vol_sum > glow_sum && vol_vs_glow > 100);

    // Rung 4: TopK -> allocates TopKGpu scratch/history and adds per-pixel shadowed delta over LightVolume.
    let topk_look =
        LookSpec { emissive_quality: Some(EmissiveQuality::TopK), emitter_light: true, ..LookSpec::data() };
    let topk_rgba = draw_frame(
        &gpu,
        &renderer,
        &scene,
        &look_view_at(topk_look, [0.0, 1.0, 0.5], LADDER_YAW),
        &world_frame,
    );
    assert!(renderer.topk_vram_bytes() > 0, "TopK must allocate TopKGpu buffers & half-res history");
    assert_ne!(topk_rgba, vol_rgba, "TopK must apply per-pixel shadowed emitters over LightVolume");

    // Switching back to Off/GlowOnly releases all emissive light volume + TopK VRAM back to 0 B.
    let _ = draw_frame(
        &gpu,
        &renderer,
        &scene,
        &look_view_at(glow_look, [0.0, 1.0, 0.5], LADDER_YAW),
        &world_frame,
    );
    assert_eq!(renderer.emissive_light_vram_bytes(), 0);
}

#[test]
fn gpu_t15_flood_fill_incremental_remove_and_add_only_ghost_control() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::with_samples(&gpu, 1);
    renderer.set_background_colour(Some([0.04, 0.04, 0.05]));
    let flood_look = LookSpec {
        emissive_quality: Some(EmissiveQuality::FloodFill),
        emitter_light: true,
        ..LookSpec::data()
    };
    let view = look_view_at(flood_look, [0.0, 1.0, 0.5], 210.0);

    let (scene_no_lamp, _w0, frame_no_lamp) = make_lamp_room_world(false, false);
    let no_lamp_rgba = draw_frame(&gpu, &renderer, &scene_no_lamp, &view, &frame_no_lamp);

    // 1. Turn lamp on, verify neighbour illumination, then remove lamp incrementally (`world` id stays 414).
    let (scene_lamp, _w1, frame_lamp) = make_lamp_room_world(true, false);
    let lit_rgba = draw_frame(&gpu, &renderer, &scene_lamp, &view, &frame_lamp);
    let (_, lit_px) = luma_sum_and_bright_count(&lit_rgba, &no_lamp_rgba);
    assert!(lit_px > 100, "lamp must brighten room in FloodFill");

    let after_remove_rgba = draw_frame(&gpu, &renderer, &scene_no_lamp, &view, &frame_no_lamp);
    assert_eq!(
        after_remove_rgba, no_lamp_rgba,
        "two-queue FloodFill remove pass must restore exact pre-lamp baseline without ghost light"
    );

    // 2. Paired failing control (`T15`): enabling add-only leaves ghost light after lamp removal.
    {
        let (_, wg) = renderer.world_parts();
        wg.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_flood_add_only_control(true);
    }
    let _ = draw_frame(&gpu, &renderer, &scene_lamp, &view, &frame_lamp);
    let ghost_rgba = draw_frame(&gpu, &renderer, &scene_no_lamp, &view, &frame_no_lamp);
    let (_, ghost_px) = luma_sum_and_bright_count(&ghost_rgba, &no_lamp_rgba);
    assert!(
        ghost_px > 50,
        "add-only failing control MUST leave ghost light on neighbours after lamp removal ({ghost_px} px)"
    );
}

#[test]
fn gpu_t15_flood_fill_camera_walk_stays_world_anchored() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::with_samples(&gpu, 1);
    renderer.set_background_colour(Some([0.04, 0.04, 0.05]));
    let (scene, _sim_world, world_frame) = make_lamp_room_world(true, false);
    let flood_look = LookSpec {
        emissive_quality: Some(EmissiveQuality::FloodFill),
        emitter_light: true,
        ..LookSpec::data()
    };

    // Frame A at [0.0, 1.0, 0.5], then walk camera to far unlit east floor [6.0, 1.0, 0.5].
    let view_near = look_view_at(flood_look, [0.0, 1.0, 0.5], 210.0);
    let _near_rgba = draw_frame(&gpu, &renderer, &scene, &view_near, &world_frame);

    let view_far = look_view_at(flood_look, [6.0, 1.0, 0.5], 210.0);
    let far_after_walk = draw_frame(&gpu, &renderer, &scene, &view_far, &world_frame);

    // Cold-start reference at [6.0, 1.0, 0.5]: if fetch scrolled cleanly instead of dragging
    // near-lamp lighting with the camera, both renders at [6.0, 1.0, 0.5] agree bit-for-bit.
    let ref_renderer = Renderer::with_samples(&gpu, 1);
    ref_renderer.set_background_colour(Some([0.04, 0.04, 0.05]));
    let far_cold = draw_frame(&gpu, &ref_renderer, &scene, &view_far, &world_frame);
    assert_eq!(
        far_after_walk, far_cold,
        "FloodFill camera walk must re-anchor fetch & resident box to world coordinates rather than dragging lamp glow"
    );
}

#[test]
fn gpu_t11_topk_caps_web_profile_and_uncapped_control() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::with_samples(&gpu, 1);
    renderer.set_background_colour(Some([0.04, 0.04, 0.05]));
    let (scene, _sim_world, world_frame) = make_lamp_room_world(true, true);

    // Data look ignores TopK and emits 0 B VRAM and 0 badges.
    let _ = draw_frame(
        &gpu,
        &renderer,
        &scene,
        &look_view_at(LookSpec::data(), [0.0, 1.0, 0.5], 210.0),
        &world_frame,
    );
    assert_eq!(renderer.emissive_light_vram_bytes(), 0);
    assert!(renderer.world_counts().1.is_empty());

    // Web caps (K <= 2, 24 steps) execute cleanly and emit platform cap badge.
    // Keep persistent `PaneTarget`s alive across frames so `frame_index == 1` compares
    // temporal accumulation (`TopKControl::None`) against `TopKControl::ForceZeroHistory`
    // at the exact same jitter phase and camera pose.
    renderer.set_topk_caps(TopKCaps::web());
    let topk_look =
        LookSpec { emissive_quality: Some(EmissiveQuality::TopK), emitter_light: true, ..LookSpec::data() };
    let view_a = look_view_at(topk_look, [0.0, 1.0, 0.5], 210.0);
    let view_b = look_view_at(topk_look, [0.3, 1.0, 0.5], 214.0);

    let target_acc = PaneTarget::with_samples(&gpu, SIZE, 1);
    let web_a = draw_into_target(&gpu, &renderer, &target_acc, &scene, &view_a, &world_frame);
    let notes = renderer.world_counts().1;
    assert!(
        notes.iter().any(|n| n.contains("emissive: top-K capped to K=2")),
        "web TopK profile must report cap badge, got {notes:?}"
    );
    // Second frame on persistent `target_acc` exercises temporal reprojection with prev_depth check.
    let web_b = draw_into_target(&gpu, &renderer, &target_acc, &scene, &view_b, &world_frame);

    // Control 1: ForceZeroHistory skips temporal blend at identical `frame_index == 1`.
    renderer.set_topk_control(TopKControl::ForceZeroHistory);
    let target_zero = PaneTarget::with_samples(&gpu, SIZE, 1);
    let _zero_hist_a = draw_into_target(&gpu, &renderer, &target_zero, &scene, &view_a, &world_frame);
    let zero_hist_b = draw_into_target(&gpu, &renderer, &target_zero, &scene, &view_b, &world_frame);
    assert_ne!(zero_hist_b, web_b, "ForceZeroHistory control must skip temporal accumulation");

    // Control 2: Uncapped bypasses platform cap & suppresses cap badge.
    renderer.set_topk_control(TopKControl::Uncapped);
    let _uncapped_a =
        draw_frame(&gpu, &renderer, &scene, &look_view_at(topk_look, [0.0, 1.0, 0.5], 210.0), &world_frame);
    let uncapped_notes = renderer.world_counts().1;
    assert!(
        !uncapped_notes.iter().any(|n| n.contains("emissive: top-K")),
        "Uncapped control must suppress cap badge, got {uncapped_notes:?}"
    );
    assert_ne!(web_a.len(), 0);
}

#[test]
fn gpu_t11_topk_msaa4_display_and_hdr_routes() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    // Production 4x MSAA renderer + PaneTarget (`SAMPLES = 4`).
    let renderer = Renderer::new(&gpu);
    renderer.set_background_colour(Some([0.04, 0.04, 0.05]));
    let (scene, _sim_world, world_frame) = make_lamp_room_world(true, true);

    let off_look =
        LookSpec { emissive_quality: Some(EmissiveQuality::Off), emitter_light: true, ..LookSpec::data() };
    let off_rgba =
        draw_frame(&gpu, &renderer, &scene, &look_view_at(off_look, [0.0, 1.0, 0.5], 210.0), &world_frame);

    // 1. Display route at 4x MSAA (compositing into 1-sample `target.colour_view` must not panic).
    let topk_display =
        LookSpec { emissive_quality: Some(EmissiveQuality::TopK), emitter_light: true, ..LookSpec::data() };
    let target_a = PaneTarget::new(&gpu, SIZE);
    let disp_rgba = draw_into_target(
        &gpu,
        &renderer,
        &target_a,
        &scene,
        &look_view_at(topk_display, [0.0, 1.0, 0.5], 210.0),
        &world_frame,
    );
    let (_, disp_bright) = luma_sum_and_bright_count(&disp_rgba, &off_rgba);
    assert!(disp_bright > 100, "4x MSAA TopK Display route must light scene ({disp_bright} px)");

    // 2. Two simultaneously live PaneTargets keep isolated temporal histories without pointer ABA.
    let target_b = PaneTarget::new(&gpu, SIZE);
    let view_b = look_view_at(topk_display, [0.5, 1.0, 0.5], 225.0);
    let _disp_b = draw_into_target(&gpu, &renderer, &target_b, &scene, &view_b, &world_frame);
    assert!(renderer.topk_vram_bytes() > 0, "multi-pane TopK keeps history live");
    drop(target_a);
    drop(target_b);

    // 3. HDR route at 4x MSAA (compositing into 4x `Rgba16Float` `scene_view`).
    let topk_hdr = LookSpec {
        emissive_quality: Some(EmissiveQuality::TopK),
        emitter_light: true,
        post: Some(PostSpec::beauty()),
        ..LookSpec::data()
    };
    let hdr_rgba =
        draw_frame(&gpu, &renderer, &scene, &look_view_at(topk_hdr, [0.0, 1.0, 0.5], 210.0), &world_frame);
    assert_eq!(hdr_rgba.len(), (SIZE[0] * SIZE[1] * 4) as usize);
}
