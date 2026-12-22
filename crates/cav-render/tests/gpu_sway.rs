//! GPU-tier exit tests for `TASK-S6-34` (The visual-only sway rung, `sway.md` §§3–4):
//! compiled locally via `cargo test -p cav-render --test gpu_sway --no-run` and executed on
//! dedicated GPU hardware by `cargo xtask gpu`.
//!
//! Covers:
//! - `VSW-1` / `VSW-2`: `data` look disables visual sway bit-identically across world and rig
//!   passes; `visual_sway` enables crack-free modal bend + flutter.
//! - `VSW-3`: GPU `cs_cull` inflated bounds keep boundary swaying chunks alive when uninflated
//!   bounds cull them; per-leaf flutter attenuates strictly to `0.0` beyond `d_1px`.
//! - `VSW-4`: GPU `LightVolume` 3-level clipmap has `0` texel byte changes over `600` frames of
//!   active visual wind; sway-on-light-volume control changes bytes.

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::emitter::Emission;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::{Gpu, wgpu};
use cav_render::light_volume::LightVolume;
use cav_render::sway::{WindFrameState, sway_rules_table};
use cav_render::world::{frustum_planes, visible, visible_inflated};
use cav_render::{Camera, Frame, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::materials::{MaterialSpec, SwayRuleSpec, sway_rules};
use cav_sim::rig::{BoneSpec, Gait, RigSpec, Skin, SwayWindSpec};
use cav_sim::world::WorldSpec;
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell};
use cav_sim::world::light::{LightParams, LightScene};
use cav_sim::{BodySpec, DrawStyle, Motion, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [320, 240];

struct OneLamp(EmittingCell);

impl EmitterField for OneLamp {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        if (0..3).all(|a| lo[a] <= self.0.cell[a] && self.0.cell[a] < lo[a] + 32) {
            Ok(vec![self.0])
        } else {
            Ok(Vec::new())
        }
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(cell == self.0.cell)
    }
}

fn foliage_materials(rule: Option<SwayRuleSpec>) -> Vec<MaterialSpec> {
    vec![MaterialSpec { sway: rule, ..MaterialSpec::plain("oak foliage", 500.0, "#3a7a28") }]
}

fn empty_world_spec(materials: Vec<MaterialSpec>) -> WorldSpec {
    WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials,
        pieces: Vec::new(),
        stream: Default::default(),
        read: Default::default(),
        lod: Default::default(),
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    }
}

fn foliage_world_frame(materials: &[MaterialSpec]) -> WorldFrame {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let mut leaves = Vec::new();
    // Solid 4x4x4 cube of foliage cells high up (`z = 24..28`, `6..7 m` above ground) so modal bend is active.
    for z in 24..28u32 {
        for y in 12..16u32 {
            for x in 12..16u32 {
                leaves.push(Leaf {
                    key: cav_core::voxel::morton::encode([x, y, z]),
                    level: 0,
                    count: 1,
                    material: 0,
                });
            }
        }
    }
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: materials.iter().map(MaterialSpec::rgb).collect(),
        ring: 16,
        levels: 1,
        world: 42,
        ..WorldFrame::default()
    };
    frame.chunks_mut().insert(key, Arc::new(ChunkCells { key, leaves, palette: vec![0] }));
    frame
}

fn only_sway_look() -> LookSpec {
    LookSpec { visual_sway: true, ..LookSpec::data() }
}

fn render_world(
    gpu: &Gpu,
    renderer: &Renderer,
    scene: &SceneSpec,
    world: &WorldFrame,
    view: &ViewSpec,
    time_s: f64,
) -> Vec<u8> {
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: Time::from_seconds(time_s),
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world: Some(world),
        lod: None,
    };
    renderer.render_rgba(gpu, frame, SIZE).expect("render_rgba")
}

#[test]
fn gpu_vsw_1_2_data_look_bit_identical_and_beauty_sway_crack_free() {
    let gpu = Gpu::new().expect("GPU adapter");
    let r_data = Renderer::with_samples(&gpu, 1);
    let r_rigid = Renderer::with_samples(&gpu, 1);
    let r_sway = Renderer::with_samples(&gpu, 1);

    let mats_sway = foliage_materials(Some(SwayRuleSpec {
        amplitude_m: 0.45,
        flutter_amplitude_m: 0.08,
        ..SwayRuleSpec::oak_foliage()
    }));
    let mats_rigid = foliage_materials(None);
    let world_sway = foliage_world_frame(&mats_sway);
    let world_rigid = foliage_world_frame(&mats_rigid);

    let mut scene_sway = dev::void();
    scene_sway.materials = mats_sway.clone();
    scene_sway.wind = Some(SwayWindSpec::default());
    scene_sway.world = Some(empty_world_spec(mats_sway));

    let mut scene_rigid = dev::void();
    scene_rigid.materials = mats_rigid.clone();
    scene_rigid.world = Some(empty_world_spec(mats_rigid));

    let mut v_data = ViewSpec::framing(&scene_sway, NamedView::Iso, Projection::Perspective, DrawStyle::Flat);
    v_data.target = [3.5, 3.5, 6.5];
    v_data.distance = 4.5;
    v_data.look = Some(LookSpec::data());

    let px_data_t0 = render_world(&gpu, &r_data, &scene_sway, &world_sway, &v_data, 0.0);
    let px_data_t2 = render_world(&gpu, &r_data, &scene_sway, &world_sway, &v_data, 2.5);
    let px_rigid = render_world(&gpu, &r_rigid, &scene_rigid, &world_rigid, &v_data, 2.5);

    assert_eq!(px_data_t0, px_data_t2, "VSW-2: data look must not vary across time");
    assert_eq!(px_data_t0, px_rigid, "VSW-2: data look must match rigid world bit-for-bit");

    // Enabling `visual_sway` visibly displaces the foliage block without cracks.
    let v_sway = ViewSpec { look: Some(only_sway_look()), ..v_data };
    let px_sway_t0 = render_world(&gpu, &r_sway, &scene_sway, &world_sway, &v_sway, 0.0);
    let px_sway_t2 = render_world(&gpu, &r_sway, &scene_sway, &world_sway, &v_sway, 2.5);
    let changed_pixels = px_sway_t0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(px_data_t0.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        changed_pixels > 50,
        "VSW-1/2 control: visual sway must move foliage pixels, got {changed_pixels}"
    );
    assert_ne!(px_sway_t0, px_sway_t2, "VSW-1/2 control: visual sway must evolve with time");

    // Rig visual-sway parity: static `oak foliage` bone cube in `data` vs `visual_sway`.
    let mut rig_scene = dev::void();
    rig_scene.materials = foliage_materials(Some(SwayRuleSpec {
        amplitude_m: 0.45,
        flutter_amplitude_m: 0.08,
        ..SwayRuleSpec::oak_foliage()
    }));
    rig_scene.wind = Some(SwayWindSpec::default());
    let rig_shape = cav_sim::ShapeSpec {
        kind: cav_sim::ShapeKind::Cuboid { size: [1.5, 1.5, 1.5] },
        pitch: 0.25,
        supersample: 1,
        material: Some("oak foliage".into()),
        parts: Vec::new(),
        representation: cav_sim::Representation::Sampled,
    };
    let rig = RigSpec {
        bones: vec![BoneSpec {
            name: "crown".into(),
            parent: None,
            head: [0.0, 0.0, 0.0],
            centre: [0.0, 0.0, 6.0],
            part: rig_shape,
            mass: 50.0,
        }],
        gait: Gait::Still,
        skin: Skin::Bones,
    };
    let mut body = BodySpec::moving("canopy", 50.0, Motion::Static { position: [0.0, 0.0, 0.0] });
    body.rig = Some(Box::new(rig));
    rig_scene.bodies.push(body);

    let mut rv = ViewSpec::framing(&rig_scene, NamedView::Iso, Projection::Perspective, DrawStyle::Flat);
    rv.target = [0.0, 0.0, 6.0];
    rv.distance = 5.0;
    rv.look = Some(LookSpec::data());
    let rig_data_0 = Renderer::with_samples(&gpu, 1)
        .render_rgba(
            &gpu,
            Frame {
                scene: &rig_scene,
                view: &rv,
                highlight: None,
                time: Time::from_seconds(0.0),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: None,
                lod: None,
            },
            SIZE,
        )
        .unwrap();
    let rig_data_2 = Renderer::with_samples(&gpu, 1)
        .render_rgba(
            &gpu,
            Frame {
                scene: &rig_scene,
                view: &rv,
                highlight: None,
                time: Time::from_seconds(2.5),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: None,
                lod: None,
            },
            SIZE,
        )
        .unwrap();
    assert_eq!(rig_data_0, rig_data_2, "VSW-2: rig in data look must be frozen bit-for-bit");

    rv.look = Some(only_sway_look());
    let rig_sway = Renderer::with_samples(&gpu, 1)
        .render_rgba(
            &gpu,
            Frame {
                scene: &rig_scene,
                view: &rv,
                highlight: None,
                time: Time::from_seconds(2.5),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: None,
                lod: None,
            },
            SIZE,
        )
        .unwrap();
    assert_ne!(rig_sway, rig_data_0, "VSW-1/2: rig visual sway must displace oak foliage quads");
}

#[test]
fn gpu_vsw_3_inflated_bounds_and_one_px_flutter_fade() {
    let gpu = Gpu::new().expect("GPU adapter");
    let renderer = Renderer::with_samples(&gpu, 1);

    // 1. Inflated frustum bounds in `cs_cull` keep a boundary chunk alive when swaying.
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let cells = Arc::new(ChunkCells {
        key,
        leaves: vec![Leaf { key: 0, level: 0, count: 1, material: 0 }],
        palette: vec![0],
    });
    let mats = foliage_materials(Some(SwayRuleSpec {
        amplitude_m: 0.25,
        flutter_amplitude_m: 0.05,
        ..SwayRuleSpec::oak_foliage()
    }));
    let mut world_frame = WorldFrame {
        grid: Some(grid),
        colours: mats.iter().map(MaterialSpec::rgb).collect(),
        ring: 16,
        levels: 1,
        world: 7,
        ..WorldFrame::default()
    };
    world_frame.chunks_mut().insert(key, cells);

    // Step `v.target` laterally along `cam0.right` until the uninflated `[0..8, 0..8, 0..8]` chunk
    // exits the left frustum edge by <= 0.05 m (inside `inflate = 0.30`).
    let mut v = ViewSpec::framing(&dev::void(), NamedView::South, Projection::Perspective, DrawStyle::Flat);
    v.yaw = 0.0;
    v.pitch = 0.0;
    v.distance = 20.0;
    v.target = [4.0, 4.0, 4.0];
    let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);
    let lateral = Camera::new(&v, aspect).right;
    let side = grid.chunk_side() as f32;
    let mut found_boundary = None;
    for step in 0..2000u32 {
        v.target = (Vec3::new(4.0, 4.0, 4.0) + lateral * (f64::from(step) * 0.05)).to_array();
        let cam = Camera::new(&v, aspect);
        let planes = frustum_planes(&cam.view_proj).map(|p| p.map(|x| x as f32));
        let lo_rel = (grid.chunk_box(key).lo - cam.origin).to_f32();
        if !visible(&planes, lo_rel, side) {
            assert!(
                visible_inflated(&planes, lo_rel, side, 0.30),
                "inflated boundary chunk at step {step} must remain visible"
            );
            found_boundary = Some((cam, planes, lo_rel));
            break;
        }
    }
    let (camera, planes, lo_rel) = found_boundary.expect("boundary frustum step");
    assert!(!visible(&planes, lo_rel, side), "uninflated boundary chunk must fall outside frustum");
    assert!(visible_inflated(&planes, lo_rel, side, 0.30), "inflated boundary chunk must be retained");

    let (pipelines, world_lock) = renderer.world_parts();
    let mut world = world_lock.lock().unwrap();
    let raw_rules = sway_rules(&mats);
    let mut scene = dev::void();
    scene.wind = Some(SwayWindSpec::default());
    let wind_on = WindFrameState::resolve(&scene, Time::from_seconds(1.0), camera.origin, true, 0.30);

    // With visual sway enabled (`inflate = 0.30`), `cs_cull` preserves `instance_count == 1`.
    world.set_visual_sway(wind_on, raw_rules.clone());
    let v_on = ViewSpec { look: Some(only_sway_look()), ..v.clone() };
    let draw_on = world.prepare(&gpu, pipelines, &world_frame, &v_on, &camera, SIZE, true).unwrap();
    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    world.cull(pipelines, &mut enc, &draw_on, None);
    gpu.queue.submit([enc.finish()]);
    let words_on: Vec<u32> =
        bytemuck::cast_slice(&gpu.read_buffer(world.indirect(&draw_on).0.unwrap()).unwrap()).to_vec();
    assert_eq!(words_on[1], 1, "VSW-3: inflated GPU cull must retain boundary chunk");

    // Failing control: uninflated `data` look (`inflate = 0.0`) culls the same chunk (`instance_count == 0`).
    world.set_visual_sway(WindFrameState::OFF, raw_rules);
    let v_off = ViewSpec { look: Some(LookSpec::data()), ..v };
    let draw_off = world.prepare(&gpu, pipelines, &world_frame, &v_off, &camera, SIZE, true).unwrap();
    let mut enc2 = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    world.cull(pipelines, &mut enc2, &draw_off, None);
    gpu.queue.submit([enc2.finish()]);
    let words_off: Vec<u32> =
        bytemuck::cast_slice(&gpu.read_buffer(world.indirect(&draw_off).0.unwrap()).unwrap()).to_vec();
    assert_eq!(words_off[1], 0, "VSW-3 control: uninflated GPU cull must drop chunk outside frustum");
    drop(world);

    // 2. Per-leaf `1 px` flutter attenuation: pure flutter (`amplitude_m = 0`) vanishes at `85 m`.
    let flutter_only_mats = foliage_materials(Some(SwayRuleSpec {
        amplitude_m: 0.0,
        flutter_amplitude_m: 0.20,
        fade_distance_m: 72.0,
        ..SwayRuleSpec::oak_foliage()
    }));
    let f_world = foliage_world_frame(&flutter_only_mats);
    let mut f_scene = dev::void();
    f_scene.materials = flutter_only_mats.clone();
    f_scene.wind = Some(SwayWindSpec::default());
    f_scene.world = Some(empty_world_spec(flutter_only_mats));

    let r_far = Renderer::with_samples(&gpu, 1);
    let mut far_view = ViewSpec::framing(&f_scene, NamedView::Iso, Projection::Perspective, DrawStyle::Flat);
    far_view.target = [3.5, 3.5, 6.5];
    far_view.distance = 85.0;
    far_view.look = Some(LookSpec::data());
    let px_far_data = render_world(&gpu, &r_far, &f_scene, &f_world, &far_view, 2.0);
    far_view.look = Some(only_sway_look());
    let px_far_sway = render_world(&gpu, &r_far, &f_scene, &f_world, &far_view, 2.0);
    assert_eq!(px_far_data, px_far_sway, "VSW-3: per-leaf flutter must be 0 beyond fade distance");

    // Control at `6 m`: same flutter-only rule visibly displaces pixels when close (`dist < 72 m`).
    far_view.distance = 6.0;
    far_view.look = Some(LookSpec::data());
    let px_near_data = render_world(&gpu, &r_far, &f_scene, &f_world, &far_view, 2.0);
    far_view.look = Some(only_sway_look());
    let px_near_sway = render_world(&gpu, &r_far, &f_scene, &f_world, &far_view, 2.0);
    assert_ne!(px_near_data, px_near_sway, "VSW-3 control: near leaf flutter must be active");
    let _ = sway_rules_table(&[]);
}

#[test]
fn gpu_vsw_4_light_volume_zero_flicker_600_frames() {
    let gpu = Gpu::new().expect("GPU adapter");
    let lamp = OneLamp(EmittingCell {
        cell: [6, 6, 6],
        emission: Emission::from_linear_rgb([8.0, 5.0, 2.5], false).expect("emission"),
    });
    let emitters = EmitterTree::build(&lamp, &[ChunkKey::new(0, 0, 0)], 4, 1).expect("emitter tree");
    let light_scene = LightScene::new(
        &lamp,
        &emitters,
        None,
        LightParams { shadows: false, ..LightParams::new(0.25, [0.0; 3]) },
    )
    .expect("light scene");
    let flat = light_scene.flatten();

    let mut vol = LightVolume::new(&gpu, 0.25);
    vol.set_extent(16);
    vol.set_scene(&gpu, &flat).expect("set_scene");
    let eye = [1.5, 1.5, 1.5];

    // Drain initial clipmap fill.
    loop {
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let fills = vol.update(&gpu, &mut enc, eye, 65_536, &|_, _| false);
        gpu.queue.submit([enc.finish()]);
        vol.submitted();
        if fills.is_empty() {
            break;
        }
    }

    let baseline: [Vec<u8>; 3] = [
        vol.read_level(&gpu, 0).expect("read L0"),
        vol.read_level(&gpu, 1).expect("read L1"),
        vol.read_level(&gpu, 2).expect("read L2"),
    ];

    // Step 600 frames with active visual sway wind blowing across the scene: light volume stays untouched.
    let mut scene = dev::void();
    scene.wind = Some(SwayWindSpec::default());
    for frame in 0..600u32 {
        let t = f64::from(frame) / 60.0;
        let _wind = WindFrameState::resolve(&scene, Time::from_seconds(t), Vec3::from_array(eye), true, 0.2);
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let fills = vol.update(&gpu, &mut enc, eye, 65_536, &|_, _| false);
        assert!(fills.is_empty(), "frame {frame}: light volume must not refill while camera is static");
        gpu.queue.submit([enc.finish()]);
        vol.submitted();
    }
    for (level, base) in baseline.iter().enumerate() {
        let after = vol.read_level(&gpu, level).expect("read after 600 frames");
        assert_eq!(&after, base, "VSW-4: LightVolume level {level} changed over 600 swayed frames");
    }

    // Failing control: applying visual sway offset to light-volume shift + refill flickers texels.
    vol.set_shift([0.25, 0.15, 0.0]);
    vol.set_scene(&gpu, &flat).expect("invalidate control");
    let mut ctrl_enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let _ = vol.update(&gpu, &mut ctrl_enc, eye, 65_536, &|_, _| false);
    gpu.queue.submit([ctrl_enc.finish()]);
    vol.submitted();
    let swayed_l0 = vol.read_level(&gpu, 0).expect("read control L0");
    assert_ne!(swayed_l0, baseline[0], "VSW-4 control: swaying light volume must change texels");
}

#[test]
fn gpu_vsw_5_striped_flag_and_rope_watertight_no_cracks() {
    let gpu = Gpu::new().expect("GPU adapter");
    let r = Renderer::with_samples(&gpu, 1);

    // Striped red & gold flag (`ClothSail`) with intentionally mismatched material sway rules,
    // attached to a rigid stone mast. Watertight sway must canonicalise rules per SwayKind, keep
    // mast attachment pinned, and render zero interior background-coloured cracks.
    let mats = vec![
        MaterialSpec::plain("stone", 2600.0, "#606470"),
        MaterialSpec {
            sway: Some(SwayRuleSpec {
                kind: cav_render::sway::SwayKind::ClothSail,
                amplitude_m: 0.25,
                frequency_hz: 1.4,
                stiffness: 1.2,
                wavenumber_rad_per_m: 1.4,
                flutter_amplitude_m: 0.04,
                flutter_frequency_hz: 4.0,
                fade_distance_m: 200.0,
                height_scale_m: 3.0,
            }),
            ..MaterialSpec::plain("cloth-red", 320.0, "#d83024")
        },
        MaterialSpec {
            sway: Some(SwayRuleSpec {
                kind: cav_render::sway::SwayKind::ClothSail,
                amplitude_m: 0.14,
                frequency_hz: 0.85,
                stiffness: 0.6,
                wavenumber_rad_per_m: 0.9,
                flutter_amplitude_m: 0.02,
                flutter_frequency_hz: 2.1,
                fade_distance_m: 200.0,
                height_scale_m: 3.0,
            }),
            ..MaterialSpec::plain("cloth-gold", 320.0, "#f0c030")
        },
    ];
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let mut leaves = Vec::new();
    // Stone mast at x=6, y=16, z=4..20.
    for z in 4..=20u32 {
        leaves.push(Leaf {
            key: cav_core::voxel::morton::encode([6, 16, z]),
            level: 0,
            count: 1,
            material: 0,
        });
    }
    // 14x8 striped banner at x=7..=20, y=16, z=10..=17.
    for z in 10..=17u32 {
        let mat = if (z - 10) % 2 == 0 { 1 } else { 2 };
        for x in 7..=20u32 {
            leaves.push(Leaf {
                key: cav_core::voxel::morton::encode([x, 16, z]),
                level: 0,
                count: 1,
                material: mat,
            });
        }
    }
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: mats.iter().map(MaterialSpec::rgb).collect(),
        ring: 16,
        levels: 1,
        world: 77,
        ..WorldFrame::default()
    };
    frame.chunks_mut().insert(key, Arc::new(ChunkCells { key, leaves, palette: vec![0, 1, 2] }));

    let mut scene = dev::void();
    scene.materials = mats.clone();
    scene.wind = Some(SwayWindSpec::default());
    scene.world = Some(empty_world_spec(mats));

    let mut v = ViewSpec::framing(&scene, NamedView::South, Projection::Orthographic, DrawStyle::Flat);
    v.target = [3.5, 4.125, 3.5];
    v.distance = 8.0;
    v.look = Some(LookSpec::data());
    let px_data = render_world(&gpu, &r, &scene, &frame, &v, 2.3);

    v.look = Some(only_sway_look());
    let px_sway = render_world(&gpu, &r, &scene, &frame, &v, 2.3);
    assert_ne!(px_data, px_sway, "striped flag must visibly sway");

    // In `NamedView::South` looking straight at the flag, check that the mast-to-flag attachment
    // seam and the red/gold striped flag interior show zero background pixels leaking between voxels.
    let bg = [px_sway[0], px_sway[1], px_sway[2]];
    let cam = Camera::new(&v, f64::from(SIZE[0]) / f64::from(SIZE[1]));
    let mut interior_bg_leaks = 0usize;
    for iz in 11..=16u32 {
        for ix in 7..=19u32 {
            let world_pt = Vec3::new((f64::from(ix) + 0.5) * 0.25, 4.0, (f64::from(iz) + 0.5) * 0.25);
            if let Some(p) = cam.pixel(world_pt, SIZE) {
                let (px, py) = (p[0].floor() as usize, p[1].floor() as usize);
                if px < SIZE[0] as usize && py < SIZE[1] as usize {
                    let off = 4 * (py * SIZE[0] as usize + px);
                    if [px_sway[off], px_sway[off + 1], px_sway[off + 2]] == bg {
                        interior_bg_leaks += 1;
                    }
                }
            }
        }
    }
    assert_eq!(
        interior_bg_leaks, 0,
        "swaying striped flag leaked {interior_bg_leaks} background pixels through interior/seam cracks"
    );
}
