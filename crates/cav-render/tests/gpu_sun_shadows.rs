//! TASK-S21-03 GPU verification suite: direct sun cast shadows through a camera-centred 3-level
//! coarse occupancy volume (`ShadowWindows` / `BlockGrid`), capped per frame (`SunShadowBudget`).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_sun_shadows --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator
//! (`cargo test -p cav-render --test gpu_sun_shadows`).

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::morton;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_prof::memory::{LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles};
use cav_render::daylight::Daylight;
use cav_render::sun_shadow::{SUN_SHADOW_BUFFER_BYTES, SunShadowBudget, SunShadowControl};
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::world::lod_view::LodFrame;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [320, 180];
const FLOOR_ALBEDO: [u8; 3] = [180, 175, 165];
const WALL_ALBEDO: [u8; 3] = [140, 120, 110];

fn make_frame_with_lod<'a>(
    scene: &'a SceneSpec,
    view: &'a ViewSpec,
    world: Option<&'a WorldFrame>,
    lod: Option<&'a LodFrame>,
) -> Frame<'a> {
    Frame {
        scene,
        view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world,
        lod,
    }
}

fn make_frame<'a>(scene: &'a SceneSpec, view: &'a ViewSpec, world: Option<&'a WorldFrame>) -> Frame<'a> {
    make_frame_with_lod(scene, view, world, None)
}

fn build_dev_world_frame(spec: &SceneSpec) -> WorldFrame {
    let world_spec = spec.world.as_ref().expect("world scene");
    let world = World::new(world_spec);
    let mut chunks = BTreeMap::new();
    let mut bricks = BTreeMap::new();
    for z in -1..=1 {
        for y in -1..=1 {
            for x in -1..=1 {
                let key = ChunkKey::new(x, y, z);
                if let Some(chunk) = world.chunk(key).expect("voxelise chunk") {
                    let cells = Arc::new(ChunkCells::of(&chunk));
                    if let Some(b) = world.brick(1, key.parent()) {
                        bricks.insert((1, key.parent()), Arc::new(b));
                    } else {
                        bricks.insert((1, key.parent()), Arc::new(Brick::of_cells(&cells)));
                    }
                    chunks.insert(key, cells);
                }
            }
        }
    }
    WorldFrame {
        grid: Some(world.grid),
        colours: world.colours.clone(),
        glow: world.glow.clone(),
        colour_rules: world.colour_rules.clone(),
        ring: ring(world_spec.lod.error_px),
        levels: 2,
        extent: world.extent(),
        chunks: Arc::new(chunks),
        bricks: Arc::new(bricks),
        world: world_spec.hash(),
        pending: 0,
        waiting: HashSet::new(),
        ..WorldFrame::default()
    }
}

fn build_wall_and_overhang_frame(include_coarse_brick: bool) -> WorldFrame {
    let pitch = 0.25;
    let grid = WorldGrid { origin: Vec3::ZERO, pitch, supersample: 1 };
    let mut chunks = BTreeMap::new();
    let mut bricks = BTreeMap::new();

    // Floor across `x in [-64, 96), y in [-32, 96), z = 0` (`-16..+24 m` in X, `-8..+24 m` in Y)
    // so orthographic Top views never clip past the floor edge into sky background.
    for cy in -1..=2 {
        for cx in -2..=2 {
            let ck = ChunkKey::new(cx, cy, 0);
            let mut leaves = Vec::new();
            for y in 0..32u32 {
                for x in 0..32u32 {
                    leaves.push(Leaf { key: morton::encode([x, y, 0]), level: 0, count: 1, material: 0 });
                }
            }
            // Wall at `x = 12..14` in chunk `(0, 0, 0)` (voxels `x = 12..14, y = 4..28, z = 1..17`: H = 4.0 m)
            // plus overhang eave extending out to `x = 14..22` at `z = 15..17`.
            if cx == 0 && cy == 0 {
                for z in 1..=16u32 {
                    for y in 4..28u32 {
                        for x in 12..=13u32 {
                            leaves.push(Leaf {
                                key: morton::encode([x, y, z]),
                                level: 0,
                                count: 1,
                                material: 1,
                            });
                        }
                    }
                }
                for z in 15..=16u32 {
                    for y in 4..28u32 {
                        for x in 14..=21u32 {
                            leaves.push(Leaf {
                                key: morton::encode([x, y, z]),
                                level: 0,
                                count: 1,
                                material: 1,
                            });
                        }
                    }
                }
            }
            leaves.sort_by_key(|l| l.key);
            chunks.insert(ck, Arc::new(ChunkCells { key: ck, leaves, palette: vec![0, 1] }));
        }
    }

    if include_coarse_brick {
        // Distant level-1 coarse brick `(1, (2, 0, 0))` spanning `x = 128..192` voxels (`32..48 m`).
        // Contains floor and a tall coarse tower at `lx = 24..28, ly = 8..24, lz = 1..16` (`x = 44..46 m`, H = 7.5 m).
        let bk = ChunkKey::new(2, 0, 0);
        let mut brick = Brick::empty(1, bk);
        for ly in 0..32 {
            for lx in 0..32 {
                brick.set([lx, ly, 0]);
            }
        }
        for lz in 1..16 {
            for ly in 8..24 {
                for lx in 24..28 {
                    brick.set([lx, ly, lz]);
                }
            }
        }
        bricks.insert((1, bk), Arc::new(brick));
    }

    WorldFrame {
        grid: Some(grid),
        colours: vec![FLOOR_ALBEDO, WALL_ALBEDO],
        ring: 20,
        levels: 4,
        world: if include_coarse_brick { 401 } else { 402 },
        chunks: Arc::new(chunks),
        bricks: Arc::new(bricks),
        ..WorldFrame::default()
    }
}

fn srgb_decode(byte: u8) -> f32 {
    let v = f32::from(byte) / 255.0;
    if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
}

fn srgb_encode(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

/// CPU daylight + scalar sun shadow shading (`sun_vis` in `0..=1`) via [`Daylight::shade`].
fn shade_daylight_shadowed(
    albedo_srgb: [u8; 3],
    normal: [f32; 3],
    daylight: &Daylight,
    sun_vis: f32,
) -> [u8; 3] {
    let albedo = albedo_srgb.map(srgb_decode);
    let d = Daylight { sun_colour: daylight.sun_colour.map(|c| c * sun_vis), ..*daylight };
    d.shade(albedo, normal, 0.0).map(srgb_encode)
}

fn unit3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1.0e-7);
    v.map(|c| c / len)
}

fn pixel(rgba: &[u8], size: [u32; 2], x: u32, y: u32) -> [u8; 3] {
    let i = ((y * size[0] + x) * 4) as usize;
    [rgba[i], rgba[i + 1], rgba[i + 2]]
}

fn max_channel_diff(a: &[u8], b: &[u8]) -> (usize, u8) {
    assert_eq!(a.len(), b.len());
    let mut changed = 0usize;
    let mut worst = 0u8;
    for (pa, pb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        let d = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
        changed += usize::from(d > 0);
        worst = worst.max(d);
    }
    (changed, worst)
}

fn set_daylight(renderer: &Renderer, daylight: Daylight) {
    let (_, world) = renderer.world_parts();
    world.lock().unwrap_or_else(std::sync::PoisonError::into_inner).daylight = daylight;
}

fn set_shadow_budget(renderer: &Renderer, budget: SunShadowBudget) {
    let (_, world) = renderer.world_parts();
    world.lock().unwrap_or_else(std::sync::PoisonError::into_inner).sun_shadow_budget = budget;
}

#[test]
fn gpu_ss2_data_look_and_non_shaded_styles_invariant_with_zero_shadow_bytes() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let wall_wf = build_wall_and_overhang_frame(false);
    let mut plain_scene = SceneSpec::room();
    plain_scene.room = None;
    plain_scene.array.towers.clear();

    let wb = dev::world_box();
    let wb_wf = build_dev_world_frame(&wb);
    let town_only = dev::town();
    let town_only_wf = build_dev_world_frame(&town_only);
    let town = dev::town_colour();
    let town_wf = build_dev_world_frame(&town);
    let thin = dev::thin3d();
    let thin_wf = build_dev_world_frame(&thin);

    // Views tested for SS-2: data look, no look, non-Shaded styles, and sun_shadows-off look.
    // Note: keep `ambient_occlusion: false` on the shared `renderer` so sticky `WorldGpu::bake_ao`
    // re-meshing (tested independently in `gpu_ao.rs`) does not shift 16.8 silhouette vertices on
    // subsequent data-look draws; we test full `LookSpec::beauty()` parity separately below.
    let base_view = ViewSpec {
        target: [3.0, 4.0, 0.25],
        distance: 14.0,
        look: Some(LookSpec::data()),
        ..ViewSpec::framing(&plain_scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded)
    };
    let no_look_view = ViewSpec { look: None, ..base_view.clone() };
    let no_shadow_beauty = ViewSpec {
        look: Some(LookSpec {
            ambient_occlusion: false,
            sun_shadows: false,
            post: None,
            ..LookSpec::beauty()
        }),
        ..base_view.clone()
    };
    let flat_view = ViewSpec { style: DrawStyle::Flat, look: Some(LookSpec::beauty()), ..base_view.clone() };
    let wire_view =
        ViewSpec { style: DrawStyle::Wireframe, look: Some(LookSpec::beauty()), ..base_view.clone() };
    let xray_view = ViewSpec { style: DrawStyle::XRay, look: Some(LookSpec::beauty()), ..base_view.clone() };
    let paper_view =
        ViewSpec { style: DrawStyle::Paper, look: Some(LookSpec::beauty()), ..base_view.clone() };

    // 1. Fresh renderer: zero bytes allocated across data, None, non-Shaded, and `sun_shadows: false`.
    let renderer = Renderer::new(&gpu);
    let data_before =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &base_view, Some(&wall_wf)), SIZE).unwrap();
    let none_before =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &no_look_view, Some(&wall_wf)), SIZE).unwrap();
    let off_beauty_before = renderer
        .render_rgba(&gpu, make_frame(&plain_scene, &no_shadow_beauty, Some(&wall_wf)), SIZE)
        .unwrap();
    let flat_before =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &flat_view, Some(&wall_wf)), SIZE).unwrap();
    let wire_before =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &wire_view, Some(&wall_wf)), SIZE).unwrap();
    let xray_before =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &xray_view, Some(&wall_wf)), SIZE).unwrap();
    let paper_before =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &paper_view, Some(&wall_wf)), SIZE).unwrap();
    assert_eq!(
        renderer.sun_shadow_bytes(),
        0,
        "data/off/non-shaded draws must allocate 0 shadow-volume bytes"
    );
    assert_eq!(data_before, none_before);

    // world_box, town, town-colour & thin3d in LookSpec::data() also allocate 0 shadow-volume bytes.
    let wb_data_view = ViewSpec::home(&wb);
    let wb_data = renderer.render_rgba(&gpu, make_frame(&wb, &wb_data_view, Some(&wb_wf)), SIZE).unwrap();
    let town_only_data_view = ViewSpec::home(&town_only);
    let town_only_data = renderer
        .render_rgba(&gpu, make_frame(&town_only, &town_only_data_view, Some(&town_only_wf)), SIZE)
        .unwrap();
    let town_data_view = ViewSpec::home(&town);
    let town_data =
        renderer.render_rgba(&gpu, make_frame(&town, &town_data_view, Some(&town_wf)), SIZE).unwrap();
    let thin_data_view = ViewSpec::home(&thin);
    let thin_data =
        renderer.render_rgba(&gpu, make_frame(&thin, &thin_data_view, Some(&thin_wf)), SIZE).unwrap();
    assert_eq!(renderer.sun_shadow_bytes(), 0);

    // 2. Render `sun_shadows: true` (`ambient_occlusion: false`): lazily allocates SUN_SHADOW_BUFFER_BYTES
    //    and shifts shaded wall shadow pixels by >= 10 sRGB codes.
    let sun_on_view = ViewSpec {
        look: Some(LookSpec { ambient_occlusion: false, post: None, ..LookSpec::beauty() }),
        ..base_view.clone()
    };
    let sun_on =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &sun_on_view, Some(&wall_wf)), SIZE).unwrap();
    assert_eq!(renderer.sun_shadow_bytes(), SUN_SHADOW_BUFFER_BYTES);

    let (changed, worst) = max_channel_diff(&off_beauty_before, &sun_on);
    assert!(
        changed > 200 && worst >= 10,
        "enabling sun_shadows on beauty look must shift wall shadow pixels ({changed} px, worst={worst})"
    );

    // Verify PR-M3 ledger agrees with wgpu backend counters while sun-shadow volume is live.
    let backend = gpu.backend_memory();
    let mut ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger);
    let check = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
    assert!(check.passed, "PR-M3 ledger check failed with sun shadows active: {check:?}");

    // 3. After `sun_shadows: true` has populated `@group(3)`, all off/data/non-Shaded draws remain
    //    byte-for-byte identical to before!
    let data_after =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &base_view, Some(&wall_wf)), SIZE).unwrap();
    let off_beauty_after = renderer
        .render_rgba(&gpu, make_frame(&plain_scene, &no_shadow_beauty, Some(&wall_wf)), SIZE)
        .unwrap();
    let flat_after =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &flat_view, Some(&wall_wf)), SIZE).unwrap();
    let wire_after =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &wire_view, Some(&wall_wf)), SIZE).unwrap();
    let xray_after =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &xray_view, Some(&wall_wf)), SIZE).unwrap();
    let paper_after =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &paper_view, Some(&wall_wf)), SIZE).unwrap();
    let wb_data_after =
        renderer.render_rgba(&gpu, make_frame(&wb, &wb_data_view, Some(&wb_wf)), SIZE).unwrap();
    let town_only_data_after = renderer
        .render_rgba(&gpu, make_frame(&town_only, &town_only_data_view, Some(&town_only_wf)), SIZE)
        .unwrap();
    let town_data_after =
        renderer.render_rgba(&gpu, make_frame(&town, &town_data_view, Some(&town_wf)), SIZE).unwrap();
    let thin_data_after =
        renderer.render_rgba(&gpu, make_frame(&thin, &thin_data_view, Some(&thin_wf)), SIZE).unwrap();
    assert_eq!(data_before, data_after, "data look must stay byte-identical");
    assert_eq!(
        off_beauty_before, off_beauty_after,
        "beauty with sun_shadows: false must stay byte-identical"
    );
    assert_eq!(flat_before, flat_after);
    assert_eq!(wire_before, wire_after);
    assert_eq!(xray_before, xray_after);
    assert_eq!(paper_before, paper_after);
    assert_eq!(wb_data, wb_data_after);
    assert_eq!(town_only_data, town_only_data_after);
    assert_eq!(town_data, town_data_after);
    assert_eq!(thin_data, thin_data_after);

    // Also confirm full `LookSpec::beauty()` (`sun_shadows: true, ambient_occlusion: true`) vs
    // `LookSpec { sun_shadows: false, ..LookSpec::beauty() }` matches on subsequent `LookSpec::data()`.
    let renderer_a = Renderer::new(&gpu);
    let renderer_b = Renderer::new(&gpu);
    let beauty_full = ViewSpec { look: Some(LookSpec::beauty()), ..base_view.clone() };
    let beauty_no_sun =
        ViewSpec { look: Some(LookSpec { sun_shadows: false, ..LookSpec::beauty() }), ..base_view.clone() };
    let _ =
        renderer_a.render_rgba(&gpu, make_frame(&plain_scene, &beauty_full, Some(&wall_wf)), SIZE).unwrap();
    let _ =
        renderer_b.render_rgba(&gpu, make_frame(&plain_scene, &beauty_no_sun, Some(&wall_wf)), SIZE).unwrap();
    assert_eq!(renderer_a.sun_shadow_bytes(), SUN_SHADOW_BUFFER_BYTES);
    assert_eq!(renderer_b.sun_shadow_bytes(), 0);
    let data_after_full_beauty =
        renderer_a.render_rgba(&gpu, make_frame(&plain_scene, &base_view, Some(&wall_wf)), SIZE).unwrap();
    let data_after_ao_only =
        renderer_b.render_rgba(&gpu, make_frame(&plain_scene, &base_view, Some(&wall_wf)), SIZE).unwrap();
    assert_eq!(
        data_after_full_beauty, data_after_ao_only,
        "data look after full beauty() (with sun_shadows) must match data look after sun_shadows: false"
    );

    // 4. Failing control (SS-2): forcing shadows on data look shifts pixels away from LookSpec::data().
    set_shadow_budget(
        &renderer,
        SunShadowBudget { control: SunShadowControl::ForceOnDataLook, ..SunShadowBudget::default() },
    );
    let data_forced =
        renderer.render_rgba(&gpu, make_frame(&plain_scene, &base_view, Some(&wall_wf)), SIZE).unwrap();
    let (forced_changed, forced_worst) = max_channel_diff(&data_before, &data_forced);
    assert!(
        forced_changed > 200 && forced_worst >= 10,
        "control ForceOnDataLook must shift data-look shadow pixels ({forced_changed} px, worst={forced_worst})"
    );
}

#[test]
fn gpu_ss3_ss4_wall_overhang_coarse_bricks_match_cpu_twin_and_zero_acne() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let wf = build_wall_and_overhang_frame(true);
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.array.towers.clear();

    // Use a 45 deg +X/+Z sun so wall height H = 4.0 m casts a 4.0 m (-X) shadow strip on the floor,
    // plus overhang eave casts shadow underneath, and coarse L1 tower casts shadow across x = 25..33 m.
    let daylight = Daylight { sun_direction: unit3([1.0, 0.0, 1.0]), fog_density: 0.0, ..Daylight::BEAUTY };
    let shadow_look = LookSpec {
        sky: false,
        aerial_perspective: false,
        ambient_occlusion: false,
        voxel_colour: false,
        post: None,
        ..LookSpec::beauty()
    };

    // Orthographic Top view centred on `[0.5, 4.0, 0.25]` so X increases right (+X) across screen
    // and we can read exact world X columns cleanly under 1x MSAA.
    let mut view_near =
        ViewSpec::framing(&scene, NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
    view_near.target = [1.5, 4.0, 0.25];
    view_near.distance = 20.0;
    view_near.look = Some(shadow_look);

    let renderer_1x = Renderer::with_samples(&gpu, 1);
    set_daylight(&renderer_1x, daylight);
    let target_1x = PaneTarget::with_samples(&gpu, SIZE, 1);
    renderer_1x.draw_complete(&gpu, &target_1x, make_frame(&scene, &view_near, Some(&wf))).unwrap();
    let img1 = gpu.read_rgba8(target_1x.texture()).unwrap();
    renderer_1x.draw_complete(&gpu, &target_1x, make_frame(&scene, &view_near, Some(&wf))).unwrap();
    let img2 = gpu.read_rgba8(target_1x.texture()).unwrap();
    assert_eq!(img1, img2, "consecutive shaded frames must be byte-identical (no shimmer)");

    let want_lit = shade_daylight_shadowed(FLOOR_ALBEDO, [0.0, 0.0, 1.0], &daylight, 1.0);
    let want_shadow = shade_daylight_shadowed(FLOOR_ALBEDO, [0.0, 0.0, 1.0], &daylight, 0.0);
    assert!(
        (0..3).map(|c| want_lit[c].abs_diff(want_shadow[c])).max().unwrap() > 20,
        "lit vs umbra must be well separated"
    );

    // Scan middle horizontal row across sunlit open ground (`x < -1.2 m`), umbra behind wall
    // (`-0.8 m < x < 2.8 m`), and sunlit ground far to the right (`x > 5.8 m` past eave).
    // With `Top` ortho (`distance = 20 m`, `FOV_Y = 35 deg` -> `span_y = 2*20*tan(17.5) ≈ 12.61 m`,
    // `span_x = 12.61 * 16/9 ≈ 22.42 m` -> `~14.27 px/m` around `target.x = 1.5 m`), skip only
    // columns within `0.15 m` (`~2 px`) of the vertical wall/overhang cliffs (`x = 3.0 m, 5.5 m`)
    // where `thin_face_offset` widens the edge-on vertical cliff face.
    let half_x = 20.0 * (0.5 * cav_sim::FOV_Y_DEGREES).to_radians().tan() * (SIZE[0] as f64 / SIZE[1] as f64);
    let y_mid = SIZE[1] / 2;
    let mut shadow_cols = 0usize;
    let mut lit_cols = 0usize;
    let mut acne_cols = 0usize;
    let mut first_anomaly = None;
    for x in 10..(SIZE[0] - 10) {
        let world_x =
            view_near.target[0] + ((f64::from(x) + 0.5) / (f64::from(SIZE[0]) * 0.5) - 1.0) * half_x;
        if (world_x - 3.0).abs() < 0.15 || (world_x - 5.5).abs() < 0.15 {
            continue;
        }
        let p = pixel(&img1, SIZE, x, y_mid);
        let d_lit = (0..3).map(|c| p[c].abs_diff(want_lit[c])).max().unwrap();
        let d_sh = (0..3).map(|c| p[c].abs_diff(want_shadow[c])).max().unwrap();
        if d_sh <= 2 {
            shadow_cols += 1;
        } else if d_lit <= 2 {
            lit_cols += 1;
        } else {
            // Check whether it matches the darker wall roof material itself (albedo WALL_ALBEDO).
            let wall_top = shade_daylight_shadowed(WALL_ALBEDO, [0.0, 0.0, 1.0], &daylight, 1.0);
            let d_wall = (0..3).map(|c| p[c].abs_diff(wall_top[c])).max().unwrap();
            if d_wall > 2 {
                if first_anomaly.is_none() {
                    first_anomaly = Some((x, p, want_lit, want_shadow, wall_top));
                }
                acne_cols += 1;
            }
        }
    }
    assert!(shadow_cols >= 25, "expected clear wall shadow band (~50 px at 12.5 px/m), got {shadow_cols}");
    assert!(lit_cols >= 120, "expected broad open sunlit floor, got {lit_cols}");
    assert_eq!(
        acne_cols, 0,
        "expected 0 mid-tone/acne anomalies on floor scan, got {acne_cols} (first={first_anomaly:?})"
    );

    // 4x MSAA parity check on sunlit ground (`0` self-shadowing acne under 4x MSAA too).
    let renderer_4x = Renderer::new(&gpu);
    set_daylight(&renderer_4x, daylight);
    let mut flat_open = ViewSpec::framing(&scene, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    flat_open.target = [-5.0, 4.0, 0.25];
    flat_open.distance = 4.0;
    flat_open.look = Some(shadow_look);
    let open_4x = renderer_4x.render_rgba(&gpu, make_frame(&scene, &flat_open, Some(&wf)), SIZE).unwrap();
    let acne_4x = open_4x
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| (0..3).any(|c| px[c].abs_diff(want_lit[c]) > 3))
        .count();
    assert_eq!(acne_4x, 0, "4x MSAA sunlit flat floor must have 0 self-shadow acne, got {acne_4x}");

    // Check coarse L1 brick tower shadow (`bk = (2, 0, 0)` tower at `x = 44..46 m`, top at `z = 8.0 m` ->
    // 45 deg shadow on `z = 0.5 m` floor across `x = 36.5..44.0 m`, target `[40.0, 8.0, 0.5]`).
    let mut coarse_view = view_near.clone();
    coarse_view.target = [40.0, 8.0, 0.5];
    coarse_view.distance = 22.0;
    let coarse_lod = LodFrame { list: Some(vec![(1, ChunkKey::new(2, 0, 0))]), ..LodFrame::default() };
    let coarse_ok = renderer_1x
        .render_rgba(&gpu, make_frame_with_lod(&scene, &coarse_view, Some(&wf), Some(&coarse_lod)), SIZE)
        .unwrap();
    let mid_coarse = pixel(&coarse_ok, SIZE, SIZE[0] / 2, SIZE[1] / 2);
    assert!(
        (0..3).all(|c| mid_coarse[c].abs_diff(want_shadow[c]) <= 2),
        "coarse L1 brick shadow must hit twin umbra {want_shadow:?}, got {mid_coarse:?}"
    );

    // Verify CPU `SunShadowWindows` twin directly matches the rendered umbra point.
    {
        let (_, wlock) = renderer_1x.world_parts();
        let w = wlock.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let win = w.sun_shadow_windows().expect("sun shadow windows allocated");
        let plan = w.sun_shadow_budget.plan(SIZE);
        let uni = win.lower_uniform(
            wf.grid.as_ref().unwrap(),
            coarse_view.target,
            daylight.sun_direction,
            &plan,
            SunShadowControl::None,
        );
        let cpu_vis = win.trace_cpu(&uni, [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5, [0.0, 0.0, 22.0]);
        assert!(cpu_vis < 0.05, "CPU twin at coarse view target must agree on umbra, got {cpu_vis}");
    }

    // Failing control 1 (SS-3): `OmitCoarseBricks` loses the coarse tower shadow completely (> 15 codes).
    set_shadow_budget(
        &renderer_1x,
        SunShadowBudget { control: SunShadowControl::OmitCoarseBricks, ..SunShadowBudget::default() },
    );
    let coarse_omitted = renderer_1x
        .render_rgba(&gpu, make_frame_with_lod(&scene, &coarse_view, Some(&wf), Some(&coarse_lod)), SIZE)
        .unwrap();
    let mid_omitted = pixel(&coarse_omitted, SIZE, SIZE[0] / 2, SIZE[1] / 2);
    assert!(
        (0..3).map(|c| mid_omitted[c].abs_diff(mid_coarse[c])).max().unwrap() > 15,
        "control OmitCoarseBricks must drop coarse brick shadow (ok={mid_coarse:?}, omitted={mid_omitted:?})"
    );

    // Failing control 2 (SS-3): `ShiftWindowOneBlock` shifts wall shadow edge in near view (> 10 codes diff).
    set_shadow_budget(&renderer_1x, SunShadowBudget::default());
    let near_ok = renderer_1x.render_rgba(&gpu, make_frame(&scene, &view_near, Some(&wf)), SIZE).unwrap();
    set_shadow_budget(
        &renderer_1x,
        SunShadowBudget { control: SunShadowControl::ShiftWindowOneBlock, ..SunShadowBudget::default() },
    );
    let near_shifted =
        renderer_1x.render_rgba(&gpu, make_frame(&scene, &view_near, Some(&wf)), SIZE).unwrap();
    let (shift_changed, shift_worst) = max_channel_diff(&near_ok, &near_shifted);
    assert!(
        shift_changed > 20 && shift_worst > 10,
        "control ShiftWindowOneBlock must displace wall shadow boundary ({shift_changed} px, worst={shift_worst})"
    );

    // Failing control 3 (SS-4): `ZeroOffset` on sunlit `-X`/`-Y` wall faces and floor causes widespread
    // self-shadowing acne (> 50 px) while production (`SunShadowControl::None`) stays clean.
    let front_sun =
        Daylight { sun_direction: unit3([-1.0, -0.8, 0.5]), fog_density: 0.0, ..Daylight::BEAUTY };
    set_daylight(&renderer_1x, front_sun);
    set_shadow_budget(&renderer_1x, SunShadowBudget::default());
    let mut iso_view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    iso_view.target = [3.0, 1.0, 2.0];
    iso_view.yaw = -135.0;
    iso_view.pitch = 35.0;
    iso_view.distance = 8.0;
    iso_view.look = Some(shadow_look);
    let wall_clean = renderer_1x.render_rgba(&gpu, make_frame(&scene, &iso_view, Some(&wf)), SIZE).unwrap();
    set_shadow_budget(
        &renderer_1x,
        SunShadowBudget { control: SunShadowControl::ZeroOffset, ..SunShadowBudget::default() },
    );
    let wall_zero = renderer_1x.render_rgba(&gpu, make_frame(&scene, &iso_view, Some(&wf)), SIZE).unwrap();
    let (acne_px, acne_worst) = max_channel_diff(&wall_clean, &wall_zero);
    assert!(
        acne_px > 50 && acne_worst > 10,
        "control ZeroOffset must create obvious self-shadow acne (> 50 px, got {acne_px} px, worst={acne_worst})"
    );

    // PR-M2a: 8-cycle GPU handle and byte stability with sun shadows active (`LookSpec::beauty()`).
    let renderer_stab = Renderer::new(&gpu);
    let beauty_stable_view = ViewSpec { look: Some(LookSpec::beauty()), ..iso_view };
    let mut samples = Vec::with_capacity(8);
    for cycle in 1..=8 {
        {
            let target = PaneTarget::new(&gpu, [640, 360]);
            let frame = Frame {
                scene: &scene,
                view: &beauty_stable_view,
                highlight: None,
                time: Time::from_seconds(cycle as f64 * 0.25),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&wf),
                lod: None,
            };
            renderer_stab.draw_complete(&gpu, &target, frame).unwrap();
            let _ = gpu.read_rgba8(target.texture()).unwrap();
        }
        assert_eq!(renderer_stab.sun_shadow_bytes(), SUN_SHADOW_BUFFER_BYTES);
        let _ = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer_stab.memory(&gpu, &mut ledger);
        samples.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let leak = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(leak.gpu_exact_passed && leak.passed, "PR-M2a 8-cycle sun shadow check failed: {leak:?}");
}

#[test]
fn gpu_ss5_ss6_edge_fade_and_per_frame_budget_cap_with_badge() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let wf = build_wall_and_overhang_frame(false);
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.array.towers.clear();

    let renderer = Renderer::with_samples(&gpu, 1);
    let target = PaneTarget::with_samples(&gpu, SIZE, 1);

    // 1. SS-6: Per-frame budget cap clips distant shadow rays and shows cap badge.
    let daylight = Daylight { sun_direction: unit3([1.0, 0.0, 0.35]), fog_density: 0.0, ..Daylight::BEAUTY };
    set_daylight(&renderer, daylight);
    let shadow_look = LookSpec {
        sky: false,
        aerial_perspective: false,
        ambient_occlusion: false,
        voxel_colour: false,
        post: None,
        ..LookSpec::beauty()
    };
    let mut view = ViewSpec::framing(&scene, NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
    view.target = [-1.0, 4.0, 0.25];
    view.distance = 22.0;
    view.look = Some(shadow_look);

    // Uncapped render: full shadow across `-7 m .. +3 m` from wall at `x = 3.0 m` (`sun dz/dx = 0.35`).
    set_shadow_budget(&renderer, SunShadowBudget::default());
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, Some(&wf))).unwrap();
    let uncapped = gpu.read_rgba8(target.texture()).unwrap();
    let (_, notes_uncapped) = renderer.world_counts();
    assert!(
        !notes_uncapped.iter().any(|n| n.starts_with("sun shadows capped:")),
        "uncapped frame must not emit cap badge: {notes_uncapped:?}"
    );

    // Tight ray budget (`max_rays_per_frame = 3_600` on `57_600` px with `max_steps_per_ray = 64` ->
    // effective `4` steps/ray): near-wall pixels stay shadowed, distant pixels become lit, badge shown.
    set_shadow_budget(
        &renderer,
        SunShadowBudget { max_steps_per_ray: 64, max_rays_per_frame: 3_600, ..SunShadowBudget::default() },
    );
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, Some(&wf))).unwrap();
    let capped = gpu.read_rgba8(target.texture()).unwrap();
    let (_, notes_capped) = renderer.world_counts();
    assert!(
        notes_capped.iter().any(|n| n.starts_with("sun shadows capped:")),
        "tight budget must emit sun-shadow cap badge: {notes_capped:?}"
    );
    let (cap_changed, cap_worst) = max_channel_diff(&uncapped, &capped);
    assert!(
        cap_changed > 50 && cap_worst > 15,
        "step cap must noticeably clip long shadow tail ({cap_changed} px, worst={cap_worst})"
    );

    // Failing control (SS-6): `IgnoreBudgetCap` suppresses badge and leaves shadow unclipped.
    set_shadow_budget(
        &renderer,
        SunShadowBudget {
            max_steps_per_ray: 64,
            max_rays_per_frame: 3_600,
            control: SunShadowControl::IgnoreBudgetCap,
            ..SunShadowBudget::default()
        },
    );
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, Some(&wf))).unwrap();
    let control_ignored = gpu.read_rgba8(target.texture()).unwrap();
    let (_, notes_ignored) = renderer.world_counts();
    assert!(
        !notes_ignored.iter().any(|n| n.starts_with("sun shadows capped:")),
        "IgnoreBudgetCap control suppresses badge"
    );
    let (ctl_diff, _) = max_channel_diff(&capped, &control_ignored);
    assert!(ctl_diff > 50, "IgnoreBudgetCap control ignores tight cap");

    // Restoring default clears the badge and matches uncapped pixel-for-pixel.
    set_shadow_budget(&renderer, SunShadowBudget::default());
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, Some(&wf))).unwrap();
    let restored = gpu.read_rgba8(target.texture()).unwrap();
    let (_, notes_restored) = renderer.world_counts();
    assert!(!notes_restored.iter().any(|n| n.starts_with("sun shadows capped:")));
    assert_eq!(uncapped, restored);

    // 2. SS-5: Smooth edge fade across coarsest volume boundary vs HardEdgeClip control.
    // Build a huge coarse brick floor & tall wall inside `levels = [0, 2, 4]` at `pitch = 0.25`
    // (coarsest block_m = 4.0 m -> outer 16-block fade band spans `-512 m .. -448 m` around target `[0, 0, 0]`).
    let pitch = 0.25;
    let grid = WorldGrid { origin: Vec3::ZERO, pitch, supersample: 1 };
    let mut edge_bricks = BTreeMap::new();
    // Level-4 brick covers `32 << 4 = 512` voxels = `128 m` (`bk.x = -4` covers `-512..-384 m`, `bk.x = -3` `-384..-256 m`).
    for bkx in -4..=-3 {
        let bk = ChunkKey::new(bkx, 0, 0);
        let mut b = Brick::empty(4, bk);
        for ly in 0..32 {
            for lx in 0..32 {
                b.set([lx, ly, 0]);
            }
        }
        if bkx == -3 {
            // Blocker wall at `x = -384..-376 m` (`lx = 0..2, lz = 1..6`, top `24 m`, height `20 m`).
            // Under low sun `[1, 0, 0.08]`, shadow extends `250 m` west across the entire `[-512, -448] m`
            // fade band while leaving the `pitch = 30 deg` sightline unobstructed (`z = 33.9 m > 24.0 m`).
            for lz in 1..6 {
                for ly in 0..32 {
                    for lx in 0..2 {
                        b.set([lx, ly, lz]);
                    }
                }
            }
        }
        edge_bricks.insert((4, bk), Arc::new(b));
    }
    let edge_wf = WorldFrame {
        grid: Some(grid),
        colours: vec![FLOOR_ALBEDO, WALL_ALBEDO],
        ring: 16,
        levels: 6,
        world: 902,
        bricks: Arc::new(edge_bricks),
        ..WorldFrame::default()
    };
    let renderer_edge = Renderer::with_samples(&gpu, 1);
    set_daylight(
        &renderer_edge,
        Daylight { sun_direction: unit3([1.0, 0.0, 0.08]), fog_density: 0.0, ..Daylight::BEAUTY },
    );
    let mut edge_view =
        ViewSpec::framing(&scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    edge_view.target = [0.0, 64.0, 4.0];
    edge_view.yaw = 0.0;
    edge_view.pitch = 30.0;
    edge_view.distance = 650.0;
    edge_view.look = Some(shadow_look);

    let edge_lod = LodFrame {
        list: Some(vec![(4, ChunkKey::new(-4, 0, 0)), (4, ChunkKey::new(-3, 0, 0))]),
        ..LodFrame::default()
    };
    let smooth_edge = renderer_edge
        .render_rgba(&gpu, make_frame_with_lod(&scene, &edge_view, Some(&edge_wf), Some(&edge_lod)), SIZE)
        .unwrap();
    set_shadow_budget(
        &renderer_edge,
        SunShadowBudget { control: SunShadowControl::HardEdgeClip, ..SunShadowBudget::default() },
    );
    let hard_edge = renderer_edge
        .render_rgba(&gpu, make_frame_with_lod(&scene, &edge_view, Some(&edge_wf), Some(&edge_lod)), SIZE)
        .unwrap();
    let (edge_diff, _) = max_channel_diff(&smooth_edge, &hard_edge);
    assert!(
        edge_diff > 5,
        "edge fade across coarsest boundary must differ from HardEdgeClip control (changed={edge_diff} px)"
    );
}
