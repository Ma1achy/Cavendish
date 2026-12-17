//! GPU verification suite for `TASK-S21-34` (Clouds C1: quantized 2-D voxel-cell cloud shell,
//! wind advection, Hillaire LUT lighting, dual-lobe HG silver lining, overcast thin-layer
//! transmittance, projected ground shadows along `h / tan(elevation)`, and data-look /
//! zero-coverage invariance).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_clouds --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator
//! (`cargo test -p cav-render --test gpu_clouds`).

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::atmosphere::AtmosphereLuts;
use cav_core::clouds::{
    CLOUD_TILE_SIDE, CloudC1Cpu, CloudControl, CloudSpec, CloudWindProfile, thin_layer_transmittance,
};
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::morton;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_core::wind::WindSpec;
use cav_gpu::Gpu;
use cav_prof::memory::{LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles};
use cav_render::clouds::{CloudDispatchMode, CloudRung};
use cav_render::daylight::{Daylight, tone};
use cav_render::sky::{DEFAULT_OBSERVER_HEIGHT_M, SkyCamera};
use cav_render::{Camera, Frame, PaneTarget, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [320, 180];

fn encode_srgb8(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

fn encode_srgb8_rgb(c: [f32; 3]) -> [u8; 3] {
    c.map(encode_srgb8)
}

fn pixel_rgb(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
}

fn max_channel_diff(a: [u8; 3], b: [u8; 3]) -> u8 {
    (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0)
}

fn sun_at(elev_deg: f64, az_deg: f64) -> [f32; 3] {
    let (el, az) = (elev_deg.to_radians(), az_deg.to_radians());
    [(el.cos() * az.sin()) as f32, (el.cos() * az.cos()) as f32, el.sin() as f32]
}

fn empty_sky_scene() -> SceneSpec {
    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.floor = None;
    scene.array.towers.clear();
    scene.bodies.clear();
    scene.world = None;
    scene
}

fn small_world_frame(spec: &SceneSpec) -> WorldFrame {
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
        chunks,
        bricks,
        world: world_spec.hash(),
        pending: 0,
        waiting: HashSet::new(),
        empty: HashSet::new(),
    }
}

fn flat_ground_and_wall_frame(with_wall: bool) -> WorldFrame {
    // Ground plane spanning x in [-32, +32) chunks (-256..+256 m at 0.25 m pitch) -> actually
    // cover -32..+32 m at 0.25 m pitch (`cx in -4..=3`, `cy in -4..=3`, `z = 0`).
    let pitch = 0.25;
    let grid = WorldGrid { origin: Vec3::ZERO, pitch, supersample: 1 };
    let mut chunks = BTreeMap::new();
    for cy in -4..=3 {
        for cx in -4..=3 {
            let ck = ChunkKey::new(cx, cy, 0);
            let mut leaves = Vec::new();
            for y in 0..32u32 {
                for x in 0..32u32 {
                    leaves.push(Leaf { key: morton::encode([x, y, 0]), level: 0, count: 1, material: 0 });
                }
            }
            if with_wall && cx == 0 && cy == 0 {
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
            }
            leaves.sort_by_key(|l| l.key);
            chunks.insert(ck, Arc::new(ChunkCells { key: ck, leaves, palette: vec![0, 1] }));
        }
    }
    WorldFrame {
        grid: Some(grid),
        colours: vec![[190, 190, 185], [130, 115, 100]],
        ring: 16,
        levels: 1,
        world: 888,
        chunks,
        ..WorldFrame::default()
    }
}

fn render_at_time(
    gpu: &Gpu,
    renderer: &Renderer,
    scene: &SceneSpec,
    world: Option<&WorldFrame>,
    view: &ViewSpec,
    time: Time,
) -> Vec<u8> {
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world,
        lod: None,
    };
    renderer.render_rgba(gpu, frame, SIZE).expect("render_rgba")
}

fn render_png_at_time(
    gpu: &Gpu,
    renderer: &Renderer,
    scene: &SceneSpec,
    world: Option<&WorldFrame>,
    view: &ViewSpec,
    time: Time,
) -> Vec<u8> {
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world,
        lod: None,
    };
    renderer.render_png(gpu, frame, SIZE).expect("render_png")
}

/// `C1-5`: Data-look byte-for-byte invariance, `0 B` VRAM, and `coverage = 0.0` clear-sky
/// byte-for-byte identity (with paired failing controls).
#[test]
fn gpu_c1_5_data_look_zero_bytes_and_zero_coverage_clear_sky_identity() {
    let gpu = Gpu::new().expect("GPU adapter");

    for (label, mut scene) in [("town", dev::town()), ("thin3d", dev::thin3d())] {
        scene.array.towers.clear();
        let wf = small_world_frame(&scene);
        let mut base_view =
            ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
        base_view.target = [0.0, 0.0, 2.0];
        base_view.pitch = 10.0;
        base_view.distance = 24.0;

        let renderer_clean = Renderer::new(&gpu);
        let view_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };
        let png_clean = render_png_at_time(&gpu, &renderer_clean, &scene, Some(&wf), &view_data, Time::ZERO);

        let renderer_clouds = Renderer::new(&gpu);
        {
            let mut cg = renderer_clouds.clouds_gpu().lock().unwrap();
            cg.spec = CloudSpec::overcast_stratus();
        }
        let png_data_with_overcast =
            render_png_at_time(&gpu, &renderer_clouds, &scene, Some(&wf), &view_data, Time::ZERO);
        assert_eq!(
            png_clean, png_data_with_overcast,
            "{label}: data look with overcast attached must be byte-identical"
        );
        assert_eq!(renderer_clouds.clouds_bytes(), 0, "{label}: data look must allocate 0 B cloud VRAM");

        // Non-shaded styles keep zero cloud VRAM and match data look without clouds.
        let beauty_no_vc = LookSpec { voxel_colour: false, ..LookSpec::beauty() };
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            let v_b = ViewSpec { style, look: Some(beauty_no_vc), ..base_view.clone() };
            let v_d = ViewSpec { style, look: Some(LookSpec::data()), ..base_view.clone() };
            let pb = render_png_at_time(&gpu, &renderer_clouds, &scene, Some(&wf), &v_b, Time::ZERO);
            let pd = render_png_at_time(&gpu, &renderer_clean, &scene, Some(&wf), &v_d, Time::ZERO);
            assert_eq!(pb, pd, "{label} {style:?}: non-shaded draw must ignore clouds");
        }
        assert_eq!(renderer_clouds.clouds_bytes(), 0);

        // Draw a cloudy beauty frame, then return to `LookSpec::data()` on the SAME renderer:
        // must still match `png_clean` byte-for-byte!
        let view_beauty = ViewSpec { look: Some(LookSpec::beauty()), ..base_view.clone() };
        let _beauty_cloudy =
            render_png_at_time(&gpu, &renderer_clouds, &scene, Some(&wf), &view_beauty, Time::ZERO);
        assert!(renderer_clouds.clouds_bytes() > 0);
        let png_data_after =
            render_png_at_time(&gpu, &renderer_clouds, &scene, Some(&wf), &view_data, Time::ZERO);
        assert_eq!(
            png_clean, png_data_after,
            "{label}: data look after cloudy beauty draw must restore exact bytes"
        );

        // Paired failing control: `ForceOnDataLook` mutates data-look bytes!
        let renderer_ctrl = Renderer::new(&gpu);
        {
            let mut cg = renderer_ctrl.clouds_gpu().lock().unwrap();
            cg.spec = CloudSpec::overcast_stratus();
            cg.control = CloudControl::ForceOnDataLook;
        }
        let png_ctrl = render_png_at_time(&gpu, &renderer_ctrl, &scene, Some(&wf), &view_data, Time::ZERO);
        assert_ne!(png_clean, png_ctrl, "{label}: control ForceOnDataLook must alter data-look bytes");
        assert!(renderer_ctrl.clouds_bytes() > 0);
    }

    // `coverage = 0.0` in `LookSpec::beauty()` equals clear sky bytes (`clouds: false`) and 0 B VRAM.
    let sky_scene = empty_sky_scene();
    let mut sky_view =
        ViewSpec::framing(&sky_scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    sky_view.pitch = -20.0;
    let no_post_beauty = LookSpec { post: None, ..LookSpec::beauty() };
    let view_cov0 = ViewSpec { look: Some(no_post_beauty), ..sky_view.clone() };
    let view_no_clouds = ViewSpec { look: Some(LookSpec { clouds: false, ..no_post_beauty }), ..sky_view };

    let renderer_clear = Renderer::new(&gpu);
    let rgba_cov0 = render_at_time(&gpu, &renderer_clear, &sky_scene, None, &view_cov0, Time::ZERO);
    let rgba_off = render_at_time(&gpu, &renderer_clear, &sky_scene, None, &view_no_clouds, Time::ZERO);
    assert_eq!(rgba_cov0, rgba_off, "coverage == 0.0 must equal clear sky bytes");
    assert_eq!(renderer_clear.clouds_bytes(), 0, "coverage == 0.0 must allocate 0 B cloud VRAM");

    // Control: `coverage > 0.0` alters >= 500 sky pixels.
    {
        let mut cg = renderer_clear.clouds_gpu().lock().unwrap();
        cg.spec = CloudSpec::fair_weather_cumulus();
    }
    let rgba_cumulus = render_at_time(&gpu, &renderer_clear, &sky_scene, None, &view_cov0, Time::ZERO);
    let changed = rgba_cumulus
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_off.as_chunks::<4>().0.iter())
        .filter(|(a, b)| max_channel_diff([a[0], a[1], a[2]], [b[0], b[1], b[2]]) > 2)
        .count();
    assert!(changed >= 500, "control coverage=0.45 must alter >= 500 pixels, got {changed}");
}

/// `C1-1`: Ground shadow lands at `offset = h / tan(elevation)` within 1 cell on GPU, avoids
/// double-darkening S21-03 building shadows, and fails when `IgnoreSunElevation` is planted.
#[test]
fn gpu_c1_1_projected_ground_shadow_geometry_no_double_darkening_and_control() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let wf = flat_ground_and_wall_frame(true);

    // Sun at 45° elevation from East (+X): shadow projects -X by h / tan(45°) = h.
    // Put cloud shell at h = 10.0 m AGL (`cell_m = 64.0 m`? Wait: use `domain_size_m = 1024.0` -> `cell_m = 4.0 m`
    // and `altitude_m = 12.0 m`, so offset = 12.0 / tan(45°) = 12.0 m = 3 cells!).
    let sun_dir = sun_at(45.0, 90.0); // East (+X), 45 deg elevation
    let mut spec = CloudSpec::fair_weather_cumulus();
    spec.altitude_m = 12.0;
    spec.domain_size_m = 1024.0; // 4.0 m per cell!
    spec.optical_depth_max = 24.0;

    // Plant a single isolated cloud patch covering `ix in 3..=4` (`x in [12, 20) m`) and
    // `iy in 0..=3` (`y in [0, 16) m`), so under 45° sun from +X (`h = 11.75 m` above ground),
    // its shadow lands at `x in [0.25, 8.25) m, y in [0, 16) m`, while `x in [12, 20) m` directly
    // beneath the cloud remains fully sunlit!
    let mut tile = vec![0u8; (CLOUD_TILE_SIDE * CLOUD_TILE_SIDE) as usize];
    for ix in 3..=4 {
        for iy in 0..=3 {
            tile[iy * CLOUD_TILE_SIDE as usize + ix] = 255;
        }
    }

    let look_clouds =
        LookSpec { sky: false, daylight: true, clouds: true, sun_shadows: true, ..LookSpec::data() };

    let mut top_view = ViewSpec::framing(&scene, NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
    top_view.target = [6.0, 6.0, 0.25];
    top_view.distance = 40.0;
    top_view.look = Some(look_clouds);

    let renderer = Renderer::new(&gpu);
    renderer.world_parts().1.lock().unwrap().daylight =
        Daylight { sun_direction: sun_dir, ..Daylight::BEAUTY };
    {
        let mut cg = renderer.clouds_gpu().lock().unwrap();
        cg.rung = CloudRung::ShellC1;
        cg.spec = spec;
        cg.test_tile_override = Some(tile.clone());
    }
    let rgba_cloudy = render_at_time(&gpu, &renderer, &scene, Some(&wf), &top_view, Time::ZERO);

    let view_no_clouds =
        ViewSpec { look: Some(LookSpec { clouds: false, ..look_clouds }), ..top_view.clone() };
    let rgba_clear = render_at_time(&gpu, &renderer, &scene, Some(&wf), &view_no_clouds, Time::ZERO);

    // Inspect pixel at world `(x = 2.0, y = 10.0)` (expected shadow spot, clear of the wall at
    // `y in [1.0, 7.0]`) vs `(x = 14.0, y = 10.0)` (directly underneath the cloud, must be sunlit!).
    let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);
    let cam = Camera::for_scene(&top_view, aspect, &scene, true);
    let world_to_px = |wx: f64, wy: f64, wz: f64| -> (u32, u32) {
        let p = cav_core::Vec3::new(wx, wy, wz) - cam.origin;
        let clip = cam.view_proj.transform(p);
        let ndc_x = clip[0] / clip[3];
        let ndc_y = clip[1] / clip[3];
        let px = ((ndc_x * 0.5 + 0.5) * f64::from(SIZE[0])).round() as u32;
        let py = ((0.5 - ndc_y * 0.5) * f64::from(SIZE[1])).round() as u32;
        (px.min(SIZE[0] - 1), py.min(SIZE[1] - 1))
    };

    let (sx, sy) = world_to_px(2.0, 10.0, 0.25);
    let (ux, uy) = world_to_px(14.0, 10.0, 0.25);
    let px_shadow_spot = pixel_rgb(&rgba_cloudy, SIZE[0], sx, sy);
    let px_clear_spot = pixel_rgb(&rgba_clear, SIZE[0], sx, sy);
    assert!(
        px_clear_spot[0] > px_shadow_spot[0] + 25,
        "projected cloud shadow must darken (2, 10): clear={px_clear_spot:?} vs cloudy={px_shadow_spot:?}"
    );
    let px_under_cloud = pixel_rgb(&rgba_cloudy, SIZE[0], ux, uy);
    let px_under_clear = pixel_rgb(&rgba_clear, SIZE[0], ux, uy);
    assert!(
        max_channel_diff(px_under_cloud, px_under_clear) <= 1,
        "directly under cloud at (14, 10) must stay sunlit: cloudy={px_under_cloud:?} vs clear={px_under_clear:?}"
    );

    // Verify S21-03 wall building shadow at `(2.5, 4.0, 0.25)` (wall at x=3..3.5, H=4m casts shadow
    // over x=-1..+3 at y=1..7) does NOT double-darken when cloud shadow also lands on it!
    let (wx_s, wy_s) = world_to_px(2.5, 4.0, 0.25);
    let wall_cloudy = pixel_rgb(&rgba_cloudy, SIZE[0], wx_s, wy_s);
    let wall_clear = pixel_rgb(&rgba_clear, SIZE[0], wx_s, wy_s);
    assert!(
        max_channel_diff(wall_cloudy, wall_clear) <= 1,
        "overlapping building shadow + cloud shadow must not double-darken: cloudy={wall_cloudy:?} vs clear={wall_clear:?}"
    );

    // Paired failing control: `IgnoreSunElevation` moves shadow from `(2, 10)` to `(14, 10)`!
    {
        let mut cg = renderer.clouds_gpu().lock().unwrap();
        cg.control = CloudControl::IgnoreSunElevation;
    }
    let rgba_bad = render_at_time(&gpu, &renderer, &scene, Some(&wf), &top_view, Time::ZERO);
    let bad_at_expected = pixel_rgb(&rgba_bad, SIZE[0], sx, sy);
    let bad_under_cloud = pixel_rgb(&rgba_bad, SIZE[0], ux, uy);
    assert!(
        bad_at_expected[0] > px_shadow_spot[0] + 25,
        "control IgnoreSunElevation must leave true shadow spot (2, 10) sunlit: bad={bad_at_expected:?}"
    );
    assert!(
        px_under_clear[0] > bad_under_cloud[0] + 25,
        "control IgnoreSunElevation drops shadow directly under cloud (14, 10): bad={bad_under_cloud:?}"
    );
}

/// `C1-2`, `C1-4`, `PR-M3`, `PR-M2a`: Sky shell GPU-vs-CPU `f32` twin parity (overcast, cumulus
/// silver lining, 2° sunset), deterministic wind advection & seek repeatability, and 8-cycle
/// GPU memory ledger checks.
#[test]
fn gpu_c1_2_c1_4_sky_shell_twin_parity_advection_and_ledger() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let sun_30 = sun_at(30.0, 220.0);
    let sky_beauty = LookSpec { post: None, ..LookSpec::beauty() };

    let wind_spec =
        WindSpec::neutral_log_from_reference_speed(2026, [1.0, 0.0], 12.0, 10.0, 0.10).expect("valid wind");
    let wind = CloudWindProfile::from_wind_spec(&wind_spec).expect("wind profile");

    let mut sunward = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    sunward.yaw = 220.0;
    sunward.pitch = -35.0; // looking upward toward 30 deg sun for silver lining
    sunward.look = Some(sky_beauty);

    for (spec_label, spec) in
        [("cumulus", CloudSpec::fair_weather_cumulus()), ("overcast", CloudSpec::overcast_stratus())]
    {
        for samples in [1u32, 4u32] {
            let renderer = Renderer::with_samples(&gpu, samples);
            renderer.world_parts().1.lock().unwrap().daylight =
                Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
            {
                let mut cg = renderer.clouds_gpu().lock().unwrap();
                cg.rung = CloudRung::ShellC1;
                cg.spec = spec;
                cg.wind = wind;
            }
            let rgba1 = render_at_time(&gpu, &renderer, &scene, None, &sunward, Time::from_seconds(42.0));
            let rgba2 = render_at_time(&gpu, &renderer, &scene, None, &sunward, Time::from_seconds(42.0));
            assert_eq!(rgba1, rgba2, "{spec_label} samples={samples}: consecutive frames must match");

            let sky_cfg = renderer.sky_gpu().lock().unwrap().sky;
            let luts = AtmosphereLuts::build(&sky_cfg.atmosphere, &Default::default(), sun_30);
            let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);
            let cam = Camera::for_scene(&sunward, aspect, &scene, true);
            let obs_h = DEFAULT_OBSERVER_HEIGHT_M;
            let sky_cam = SkyCamera::of(&cam, SIZE, obs_h);
            let cpu = CloudC1Cpu::build(
                &spec,
                &wind,
                &sky_cfg.atmosphere,
                Time::from_seconds(42.0),
                [cam.origin.x + cam.eye.x, cam.origin.y + cam.eye.y],
                cam.origin.to_array(),
                obs_h,
                sun_30,
                sky_cfg.exposure_scale,
                CloudControl::None,
            );

            let mut worst = 0u8;
            for gy in 0..9u32 {
                for gx in 0..16u32 {
                    let px = gx * 20 + 10;
                    let py = gy * 20 + 10;
                    let ray = sky_cam.pixel_ray(px, py);
                    let sky_lin = sky_cfg.sample_linear(Some(&luts.sky_view), obs_h, ray, sun_30);
                    let cloud_lin = cpu.eval_sky_ray(ray, sky_lin);
                    let want = encode_srgb8_rgb(tone(cloud_lin).map(|v| v.max(0.0)));
                    let got = pixel_rgb(&rgba1, SIZE[0], px, py);
                    worst = worst.max(max_channel_diff(got, want));
                }
            }
            assert!(
                worst <= 2,
                "{spec_label} samples={samples}: GPU vs CPU twin worst diff {worst} > 2 sRGB codes"
            );
        }
    }

    // Wind advection moves clouds between t = 0 and t = 20 s, and arbitrary seek order matches bits.
    let renderer = Renderer::new(&gpu);
    renderer.world_parts().1.lock().unwrap().daylight =
        Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
    {
        let mut cg = renderer.clouds_gpu().lock().unwrap();
        cg.rung = CloudRung::ShellC1;
        cg.spec = CloudSpec::fair_weather_cumulus();
        cg.wind = wind;
    }
    let png_t0 = render_png_at_time(&gpu, &renderer, &scene, None, &sunward, Time::ZERO);
    let png_t20 = render_png_at_time(&gpu, &renderer, &scene, None, &sunward, Time::from_seconds(20.0));
    assert_ne!(png_t0, png_t20, "wind advection must translate clouds over 20 s");
    let _seek_far = render_png_at_time(&gpu, &renderer, &scene, None, &sunward, Time::from_seconds(1.0e6));
    let png_t20_again = render_png_at_time(&gpu, &renderer, &scene, None, &sunward, Time::from_seconds(20.0));
    assert_eq!(png_t20, png_t20_again, "seek determinism: t=20s after 10^6s must be bit-identical");

    // Overcast `coverage = 1.0` ground sun term matches `thin_layer_transmittance` on GPU too.
    let g_eff = CloudSpec::overcast_stratus().cloud_type.effective_asymmetry_g() as f32;
    let tau_sample = 16.0_f32;
    let t_ref = thin_layer_transmittance(tau_sample, g_eff);
    assert!(t_ref > 0.05 && t_ref < 0.45);
    {
        let wf = flat_ground_and_wall_frame(false);
        let mut top_view =
            ViewSpec::framing(&scene, NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
        top_view.target = [0.0, 0.0, 0.25];
        top_view.distance = 20.0;
        let overcast_look = LookSpec { sky: false, daylight: true, clouds: true, ..LookSpec::data() };
        top_view.look = Some(overcast_look);
        let overcast_spec = CloudSpec::overcast_stratus();
        let renderer_ov = Renderer::new(&gpu);
        let dl = Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
        renderer_ov.world_parts().1.lock().unwrap().daylight = dl;
        {
            let mut cg = renderer_ov.clouds_gpu().lock().unwrap();
            cg.rung = CloudRung::ShellC1;
            cg.spec = overcast_spec;
        }
        let rgba_ov = render_at_time(&gpu, &renderer_ov, &scene, Some(&wf), &top_view, Time::ZERO);
        let got_ov = pixel_rgb(&rgba_ov, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);

        let atm_clear = renderer_ov.sky_gpu().lock().unwrap().sky.atmosphere;
        let cpu_ov = CloudC1Cpu::build(
            &overcast_spec,
            &CloudWindProfile::calm(),
            &atm_clear,
            Time::ZERO,
            [0.0, 0.0],
            [0.0, 0.0, 0.25],
            DEFAULT_OBSERVER_HEIGHT_M,
            sun_30,
            1.0,
            CloudControl::None,
        );
        let t_ov = cpu_ov.eval_ground_shadow([0.0, 0.0, 0.0]);
        let decode_c = |b: u8| -> f32 {
            let v = f32::from(b) / 255.0;
            if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
        };
        let albedo = [190u8, 190, 185].map(decode_c);
        let cos_sun = sun_30[2].max(0.0);
        let amb = dl.ambient([0.0, 0.0, 1.0]);
        let lin_want: [f32; 3] =
            std::array::from_fn(|c| albedo[c] * (dl.sun_colour[c] * cos_sun * t_ov + amb[c]));
        let want_ov = encode_srgb8_rgb(tone(lin_want).map(|v| v.max(0.0)));
        assert!(
            max_channel_diff(got_ov, want_ov) <= 2,
            "overcast ground sun term GPU={got_ov:?} vs thin-layer twin {want_ov:?} (T={t_ov:.3})"
        );
    }

    // PR-M3 & PR-M2a 8-cycle GPU memory ledger check with clouds active.
    let mut samples = Vec::with_capacity(8);
    let mut last_gpu_live_bytes = 0u64;
    for cycle in 1..=8 {
        {
            let target = PaneTarget::new(&gpu, [640, 360]);
            let frame = Frame {
                scene: &scene,
                view: &sunward,
                highlight: None,
                time: Time::from_seconds(cycle as f64 * 0.5),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: None,
                lod: None,
            };
            renderer.draw_complete(&gpu, &target, frame).expect("draw_complete");
            let _ = gpu.read_rgba8(target.texture()).expect("readback");
        }
        let _ = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        last_gpu_live_bytes = ledger.gpu_live_bytes();
        samples.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let report = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(report.gpu_exact_passed && report.passed, "PR-M2a leak check failed: {report:?}");
    let backend = gpu.backend_memory();
    if backend.total_bytes() > 0 {
        let check = check_gpu_ledger_vs_backend(last_gpu_live_bytes, backend.total_bytes());
        assert!(check.passed, "PR-M3 ledger mismatch: {check:?}");
    }
}

/// `C2-4`: Volumetric C2 multi-type clouds (`Cumulus`, `Stratus`, `Cirrus`, `Cumulonimbus`),
/// deterministic wind advection & seek across `10^6 s`, finite HDR radiances, and aerial
/// perspective on the cloud (`DisableAerialPerspective` failing control).
#[test]
fn gpu_c2_4_volumetric_multi_type_wind_seek_and_aerial_perspective() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let sun_30 = sun_at(30.0, 210.0);

    let wind_spec =
        WindSpec::neutral_log_from_reference_speed(2026, [1.0, 0.0], 14.0, 10.0, 0.10).expect("valid wind");
    let wind = CloudWindProfile::from_wind_spec(&wind_spec).expect("wind profile");

    let mut view_up = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view_up.yaw = 210.0;
    view_up.pitch = -22.0;
    view_up.look = Some(LookSpec::beauty());

    let clear_view =
        ViewSpec { look: Some(LookSpec { clouds: false, ..LookSpec::beauty() }), ..view_up.clone() };
    let renderer_clear = Renderer::new(&gpu);
    let rgba_clear = render_at_time(&gpu, &renderer_clear, &scene, None, &clear_view, Time::ZERO);

    for (label, spec) in [
        ("cumulus", CloudSpec::fair_weather_cumulus()),
        ("overcast_stratus", CloudSpec::overcast_stratus()),
        ("cirrus", CloudSpec::breezy_cirrus()),
        ("cumulonimbus", CloudSpec::storm_cumulonimbus()),
    ] {
        let renderer = Renderer::new(&gpu);
        renderer.world_parts().1.lock().unwrap().daylight =
            Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
        {
            let mut cg = renderer.clouds_gpu().lock().unwrap();
            cg.rung = CloudRung::VolumetricC2;
            cg.spec = spec;
            cg.wind = wind;
        }
        let rgba_a = render_at_time(&gpu, &renderer, &scene, None, &view_up, Time::from_seconds(12.0));
        let rgba_b = render_at_time(&gpu, &renderer, &scene, None, &view_up, Time::from_seconds(12.0));
        assert_eq!(rgba_a, rgba_b, "{label}: consecutive C2 frames must be bit-identical");

        let changed = rgba_a
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba_clear.as_chunks::<4>().0.iter())
            .filter(|(a, b)| max_channel_diff([a[0], a[1], a[2]], [b[0], b[1], b[2]]) > 2)
            .count();
        assert!(changed >= 200, "{label}: C2 volumetric clouds must alter >= 200 pixels, got {changed}");

        let half_rgb = renderer
            .clouds_gpu()
            .lock()
            .unwrap()
            .read_c2_half_res_rgb(&gpu)
            .expect("read_c2_half_res_rgb")
            .expect("c2 scratch allocated");
        assert!(
            half_rgb.iter().all(|rgb| rgb.iter().all(|v| v.is_finite() && *v >= 0.0)),
            "{label}: C2 half-res output must contain zero NaN/inf/negative values"
        );
    }

    // Wind advection and arbitrary seek determinism (0 -> 20 -> 10^6 -> 20 s).
    let renderer_seek = Renderer::new(&gpu);
    renderer_seek.world_parts().1.lock().unwrap().daylight =
        Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
    {
        let mut cg = renderer_seek.clouds_gpu().lock().unwrap();
        cg.rung = CloudRung::VolumetricC2;
        cg.spec = CloudSpec::fair_weather_cumulus();
        cg.wind = wind;
    }
    let png_0 = render_png_at_time(&gpu, &renderer_seek, &scene, None, &view_up, Time::ZERO);
    let png_20 = render_png_at_time(&gpu, &renderer_seek, &scene, None, &view_up, Time::from_seconds(20.0));
    assert_ne!(png_0, png_20, "C2 wind advection must move clouds over 20 s");
    let _far = render_png_at_time(&gpu, &renderer_seek, &scene, None, &view_up, Time::from_seconds(1.0e6));
    let png_20_again =
        render_png_at_time(&gpu, &renderer_seek, &scene, None, &view_up, Time::from_seconds(20.0));
    assert_eq!(png_20, png_20_again, "C2 seek 0 -> 10^6 -> 20 must be bit-identical");

    // Aerial perspective on distant low-elevation clouds vs DisableAerialPerspective control.
    let mut view_horiz = view_up.clone();
    view_horiz.pitch = -6.0;
    let renderer_ap = Renderer::new(&gpu);
    renderer_ap.world_parts().1.lock().unwrap().daylight =
        Daylight { sun_direction: sun_30, fog_density: 0.0012, ..Daylight::BEAUTY };
    {
        let mut cg = renderer_ap.clouds_gpu().lock().unwrap();
        cg.rung = CloudRung::VolumetricC2;
        cg.spec = CloudSpec::overcast_stratus();
    }
    let rgba_ap_on = render_at_time(&gpu, &renderer_ap, &scene, None, &view_horiz, Time::ZERO);
    {
        let mut cg = renderer_ap.clouds_gpu().lock().unwrap();
        cg.control = CloudControl::DisableAerialPerspective;
    }
    let rgba_ap_off = render_at_time(&gpu, &renderer_ap, &scene, None, &view_horiz, Time::ZERO);
    let ap_diff = rgba_ap_on
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_ap_off.as_chunks::<4>().0.iter())
        .filter(|(a, b)| max_channel_diff([a[0], a[1], a[2]], [b[0], b[1], b[2]]) > 2)
        .count();
    assert!(
        ap_diff >= 100,
        "aerial perspective on horizon clouds must differ from DisableAerialPerspective (diff={ap_diff})"
    );
}

/// `C2-5`: C2 data-look invariance (`0 B` VRAM, bit-identical PNGs before and after cloudy beauty
/// draw), 8-cycle `PR-M2a` / `PR-M3` `GpuMemoryLedger` checks, and `1080p` GTX 1660 SUPER timing.
#[test]
fn gpu_c2_5_data_look_zero_bytes_eight_cycle_ledger_and_1080p_cost() {
    let gpu = Gpu::new().expect("GPU adapter");
    for (label, mut scene) in
        [("town", dev::town()), ("town-colour", dev::town_colour()), ("thin3d", dev::thin3d())]
    {
        scene.array.towers.clear();
        let wf = small_world_frame(&scene);
        let mut base_view =
            ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
        base_view.target = [0.0, 0.0, 2.0];
        base_view.pitch = -12.0;
        base_view.distance = 24.0;

        let renderer_clean = Renderer::new(&gpu);
        let view_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };
        let png_clean = render_png_at_time(&gpu, &renderer_clean, &scene, Some(&wf), &view_data, Time::ZERO);

        let renderer_c2 = Renderer::new(&gpu);
        {
            let mut cg = renderer_c2.clouds_gpu().lock().unwrap();
            cg.rung = CloudRung::VolumetricC2;
            cg.spec = CloudSpec::storm_cumulonimbus();
        }
        let png_data_c2 = render_png_at_time(&gpu, &renderer_c2, &scene, Some(&wf), &view_data, Time::ZERO);
        assert_eq!(png_clean, png_data_c2, "{label}: C2 data look must remain bit-identical");
        assert_eq!(renderer_c2.clouds_bytes(), 0, "{label}: C2 data look must allocate 0 B cloud VRAM");

        // Non-shaded styles keep zero cloud VRAM and match data look without clouds.
        let beauty_no_vc = LookSpec { voxel_colour: false, ..LookSpec::beauty() };
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            let v_b = ViewSpec { style, look: Some(beauty_no_vc), ..base_view.clone() };
            let v_d = ViewSpec { style, look: Some(LookSpec::data()), ..base_view.clone() };
            let pb = render_png_at_time(&gpu, &renderer_c2, &scene, Some(&wf), &v_b, Time::ZERO);
            let pd = render_png_at_time(&gpu, &renderer_clean, &scene, Some(&wf), &v_d, Time::ZERO);
            assert_eq!(pb, pd, "{label} {style:?}: non-shaded draw must ignore C2 clouds");
        }
        assert_eq!(renderer_c2.clouds_bytes(), 0, "{label}: non-shaded draws keep 0 B");

        // Cloudy beauty draw allocates C2 textures, then subsequent data draw still matches `png_clean`.
        let view_beauty = ViewSpec { look: Some(LookSpec::beauty()), ..base_view };
        let _beauty = render_png_at_time(&gpu, &renderer_c2, &scene, Some(&wf), &view_beauty, Time::ZERO);
        assert!(renderer_c2.clouds_bytes() >= 8 * 1024 * 1024);
        let png_data_after =
            render_png_at_time(&gpu, &renderer_c2, &scene, Some(&wf), &view_data, Time::ZERO);
        assert_eq!(
            png_clean, png_data_after,
            "{label}: data look after C2 beauty draw must restore exact bytes"
        );

        // Paired failing control: `ForceOnDataLook` mutates data-look bytes and allocates > 0 B!
        let renderer_ctrl = Renderer::new(&gpu);
        {
            let mut cg = renderer_ctrl.clouds_gpu().lock().unwrap();
            cg.rung = CloudRung::VolumetricC2;
            cg.spec = CloudSpec::storm_cumulonimbus();
            cg.control = CloudControl::ForceOnDataLook;
        }
        let png_ctrl = render_png_at_time(&gpu, &renderer_ctrl, &scene, Some(&wf), &view_data, Time::ZERO);
        assert_ne!(png_clean, png_ctrl, "{label}: control ForceOnDataLook must alter data-look bytes");
        assert!(renderer_ctrl.clouds_bytes() > 0);
    }

    let mut scene = dev::town();
    scene.array.towers.clear();
    let wf = small_world_frame(&scene);
    let mut base_view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    base_view.target = [0.0, 0.0, 2.0];
    base_view.pitch = -12.0;
    base_view.distance = 24.0;
    let view_beauty = ViewSpec { look: Some(LookSpec::beauty()), ..base_view };
    let renderer_c2 = Renderer::new(&gpu);
    {
        let mut cg = renderer_c2.clouds_gpu().lock().unwrap();
        cg.rung = CloudRung::VolumetricC2;
        cg.spec = CloudSpec::storm_cumulonimbus();
    }

    // 8-cycle PR-M2a & PR-M3 GPU memory ledger stability with C2 active.
    let mut samples = Vec::with_capacity(8);
    let mut last_gpu_live_bytes = 0u64;
    for cycle in 1..=8 {
        {
            let target = PaneTarget::new(&gpu, [640, 360]);
            let frame = Frame {
                scene: &scene,
                view: &view_beauty,
                highlight: None,
                time: Time::from_seconds(cycle as f64 * 0.5),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&wf),
                lod: None,
            };
            renderer_c2.draw_complete(&gpu, &target, frame).expect("draw_complete");
            let _ = gpu.read_rgba8(target.texture()).expect("readback");
        }
        let _ = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer_c2.memory(&gpu, &mut ledger);
        last_gpu_live_bytes = ledger.gpu_live_bytes();
        samples.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let report = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(report.gpu_exact_passed && report.passed, "C2 PR-M2a leak check failed: {report:?}");
    let backend = gpu.backend_memory();
    if backend.total_bytes() > 0 {
        let check = check_gpu_ledger_vs_backend(last_gpu_live_bytes, backend.total_bytes());
        assert!(check.passed, "C2 PR-M3 ledger mismatch: {check:?}");
    }

    // Measure 1920 x 1080 C2 cloud pass cost if timestamp queries are active (`CAV_GPU_TIMING`).
    let target_1080p = PaneTarget::new(&gpu, [1920, 1080]);
    for f in 0..5u32 {
        let frame = Frame {
            scene: &scene,
            view: &view_beauty,
            highlight: None,
            time: Time::from_seconds(f as f64 * 0.1),
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: Some(&wf),
            lod: None,
        };
        renderer_c2.draw_complete(&gpu, &target_1080p, frame).expect("draw_complete 1080p");
        let _ = gpu.read_rgba8(target_1080p.texture()).expect("readback 1080p");
        if let Some(times) = renderer_c2.gpu_timing() {
            let mut march_ms = None;
            let mut comp_ms = None;
            for s in &times.scopes {
                if s.name == "gpu.clouds.march" {
                    march_ms = Some(s.ms);
                } else if s.name == "gpu.clouds.composite" {
                    comp_ms = Some(s.ms);
                }
            }
            if let (Some(m), Some(c)) = (march_ms, comp_ms) {
                eprintln!(
                    "C2 1080p GPU timing frame {}: march={m:.3} ms, composite={c:.3} ms, total={:.3} ms",
                    times.frame,
                    m + c
                );
            }
        }
    }
}

fn decode_srgb8_lum(px: [u8; 3]) -> f64 {
    let dec = |b: u8| -> f64 {
        let v = f64::from(b) / 255.0;
        if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * dec(px[0]) + 0.7152 * dec(px[1]) + 0.0722 * dec(px[2])
}

/// `CD-1`, `CD-3`: History-free `CloudDome` produces bit-identical bytes independent of camera path
/// (vs `QuarterResReproject` failing control whose history depends on camera path) and tracks a
/// `5 m` horizontal pan via its spatial re-march threshold (vs `DisableDomeRemarch` failing control).
#[test]
fn gpu_cd1_cd3_dome_path_identity_reprojection_control_and_5m_pan() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let sun_30 = sun_at(30.0, 210.0);
    let wind_spec =
        WindSpec::neutral_log_from_reference_speed(2026, [1.0, 0.0], 14.0, 10.0, 0.10).expect("valid wind");
    let wind = CloudWindProfile::from_wind_spec(&wind_spec).expect("wind profile");

    let mut final_view =
        ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    final_view.yaw = 210.0;
    final_view.pitch = -22.0;
    final_view.look = Some(LookSpec { post: None, ..LookSpec::beauty() });
    let t = Time::from_seconds(12.0);

    // CD-1: CloudDome at K = 1 and K = 16 gives bit-identical PNGs across distinct camera paths.
    for slices in [1u32, 16u32] {
        let render_path = |yaws: &[f64]| -> Vec<u8> {
            let r = Renderer::new(&gpu);
            r.world_parts().1.lock().unwrap().daylight =
                Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
            {
                let mut cg = r.clouds_gpu().lock().unwrap();
                cg.rung = CloudRung::VolumetricC2;
                cg.dispatch_mode = CloudDispatchMode::CloudDome { slices };
                cg.spec = CloudSpec::fair_weather_cumulus();
                cg.wind = wind;
            }
            for &y in yaws {
                let v = ViewSpec { yaw: y, ..final_view.clone() };
                let _ = render_png_at_time(&gpu, &r, &scene, None, &v, t);
            }
            render_png_at_time(&gpu, &r, &scene, None, &final_view, t)
        };
        let png_east = render_path(&[180.0, 190.0, 200.0]);
        let png_west = render_path(&[240.0, 230.0, 220.0]);
        assert_eq!(
            png_east, png_west,
            "CD-1 CloudDome(K={slices}) must yield bit-identical PNG bytes regardless of camera path"
        );
    }

    // CD-1 paired failing control: QuarterResReproject depends on camera path history.
    let render_reproj_path = |yaws: &[f64]| -> Vec<u8> {
        let r = Renderer::new(&gpu);
        r.world_parts().1.lock().unwrap().daylight = Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
        {
            let mut cg = r.clouds_gpu().lock().unwrap();
            cg.rung = CloudRung::VolumetricC2;
            cg.dispatch_mode = CloudDispatchMode::QuarterResReproject;
            cg.spec = CloudSpec::fair_weather_cumulus();
            cg.wind = wind;
        }
        for &y in yaws {
            let v = ViewSpec { yaw: y, ..final_view.clone() };
            let _ = render_at_time(&gpu, &r, &scene, None, &v, t);
        }
        render_at_time(&gpu, &r, &scene, None, &final_view, t)
    };
    let reproj_east = render_reproj_path(&[180.0, 190.0, 200.0]);
    let reproj_west = render_reproj_path(&[240.0, 230.0, 220.0]);
    let reproj_diff = reproj_east
        .as_chunks::<4>()
        .0
        .iter()
        .zip(reproj_west.as_chunks::<4>().0.iter())
        .filter(|(a, b)| max_channel_diff([a[0], a[1], a[2]], [b[0], b[1], b[2]]) > 1)
        .count();
    assert!(
        reproj_diff >= 50,
        "CD-1 control QuarterResReproject must depend on camera path (diff={reproj_diff})"
    );

    // CD-3: 5 m horizontal pan with spatial re-march threshold vs DisableDomeRemarch control.
    let mut low_cu = CloudSpec::fair_weather_cumulus();
    low_cu.altitude_m = 200.0;
    low_cu.thickness_m = 300.0;
    low_cu.coverage = 0.70;
    let pan_time = Time::from_seconds(120.0);
    let mut pan_view =
        ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    pan_view.yaw = 210.0;
    pan_view.pitch = -55.0;
    pan_view.distance = 10.0;
    pan_view.look = Some(LookSpec { post: None, ..LookSpec::beauty() });

    let r_ref = Renderer::new(&gpu);
    r_ref.world_parts().1.lock().unwrap().daylight = Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
    {
        let mut cg = r_ref.clouds_gpu().lock().unwrap();
        cg.rung = CloudRung::VolumetricC2;
        cg.dispatch_mode = CloudDispatchMode::HalfResScreen;
        cg.spec = low_cu;
        cg.wind = wind;
    }
    let view_5m = ViewSpec { target: [5.0, 0.0, 2.0], ..pan_view.clone() };
    let rgba_ref_5m = render_at_time(&gpu, &r_ref, &scene, None, &view_5m, pan_time);

    let run_pan = |ctrl: CloudControl| -> Vec<u8> {
        let r = Renderer::new(&gpu);
        r.world_parts().1.lock().unwrap().daylight = Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
        {
            let mut cg = r.clouds_gpu().lock().unwrap();
            cg.rung = CloudRung::VolumetricC2;
            cg.dispatch_mode = CloudDispatchMode::CloudDome { slices: 16 };
            cg.spec = low_cu;
            cg.wind = wind;
            cg.control = ctrl;
        }
        for step in 0..=5u32 {
            let v = ViewSpec { target: [f64::from(step), 0.0, 2.0], ..pan_view.clone() };
            let out = render_at_time(&gpu, &r, &scene, None, &v, pan_time);
            if step == 5 {
                return out;
            }
        }
        unreachable!()
    };
    let rgba_dome_5m = run_pan(CloudControl::None);
    let rgba_frozen_5m = run_pan(CloudControl::DisableDomeRemarch);

    let mean_lum = |rgba: &[u8]| -> f64 {
        let px = rgba.as_chunks::<4>().0;
        px.iter().map(|p| decode_srgb8_lum([p[0], p[1], p[2]])).sum::<f64>() / (px.len() as f64)
    };
    let lum_ref = mean_lum(&rgba_ref_5m);
    let lum_dome = mean_lum(&rgba_dome_5m);
    let dome_pan_err = ((lum_dome - lum_ref) / lum_ref.max(1.0e-6)).abs();
    assert!(
        dome_pan_err <= 0.02,
        "CD-3 CloudDome 5 m pan must match HalfResScreen mean luminance within 2% (err={:.2}%)",
        100.0 * dome_pan_err
    );
    let frozen_diff = rgba_frozen_5m
        .as_chunks::<4>()
        .0
        .iter()
        .zip(rgba_ref_5m.as_chunks::<4>().0.iter())
        .filter(|(a, b)| max_channel_diff([a[0], a[1], a[2]], [b[0], b[1], b[2]]) > 5)
        .count();
    assert!(
        frozen_diff >= 50,
        "CD-3 control DisableDomeRemarch must show parallax discrepancy under 5 m pan (diff={frozen_diff})"
    );
}

/// `CD-2`, `CD-4`, `CD-5`: Cloud Dome `K`-slice convergence (`<= 2 %` vs `HalfResScreen`), data-look
/// `0 B` VRAM & 8-cycle ledger exactness, and 3-way `1920 × 1080` GTX 1660 SUPER timing (`CloudDome`
/// `K = 1, 4, 16` vs `QuarterResReproject` vs `HalfResScreen`).
#[test]
fn gpu_cd2_cd4_k_slice_convergence_and_1080p_three_way_benchmark() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let sun_30 = sun_at(30.0, 210.0);
    let wind_spec =
        WindSpec::neutral_log_from_reference_speed(2026, [1.0, 0.0], 14.0, 10.0, 0.10).expect("valid wind");
    let wind = CloudWindProfile::from_wind_spec(&wind_spec).expect("wind profile");

    let mut view_sky =
        ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view_sky.yaw = 210.0;
    view_sky.pitch = -22.0;
    view_sky.look = Some(LookSpec { post: None, ..LookSpec::beauty() });
    let t = Time::from_seconds(12.0);

    // CD-2: Convergence across K = 1, 4, 16 vs HalfResScreen.
    for (label, spec) in [
        ("overcast_stratus", CloudSpec::overcast_stratus()),
        ("fair_weather_cumulus", CloudSpec::fair_weather_cumulus()),
    ] {
        let render_mode = |mode: CloudDispatchMode| -> Vec<u8> {
            let r = Renderer::new(&gpu);
            r.world_parts().1.lock().unwrap().daylight =
                Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
            {
                let mut cg = r.clouds_gpu().lock().unwrap();
                cg.rung = CloudRung::VolumetricC2;
                cg.dispatch_mode = mode;
                cg.spec = spec;
                cg.wind = wind;
            }
            render_at_time(&gpu, &r, &scene, None, &view_sky, t)
        };
        let rgba_ref = render_mode(CloudDispatchMode::HalfResScreen);
        let px_ref = rgba_ref.as_chunks::<4>().0;
        let mean_ref =
            px_ref.iter().map(|p| decode_srgb8_lum([p[0], p[1], p[2]])).sum::<f64>() / (px_ref.len() as f64);
        let ref_sq = px_ref.iter().map(|p| decode_srgb8_lum([p[0], p[1], p[2]]).powi(2)).sum::<f64>();

        let mut last_err = (0.0_f64, 0.0_f64);
        for slices in [1u32, 4u32, 16u32] {
            let rgba_d = render_mode(CloudDispatchMode::CloudDome { slices });
            let px_d = rgba_d.as_chunks::<4>().0;
            let mean_d =
                px_d.iter().map(|p| decode_srgb8_lum([p[0], p[1], p[2]])).sum::<f64>() / (px_d.len() as f64);
            let sq_err = px_d
                .iter()
                .zip(px_ref.iter())
                .map(|(a, b)| {
                    (decode_srgb8_lum([a[0], a[1], a[2]]) - decode_srgb8_lum([b[0], b[1], b[2]])).powi(2)
                })
                .sum::<f64>();
            let mean_err = ((mean_d - mean_ref) / mean_ref.max(1.0e-6)).abs();
            let srgb_rel_l2 = (sq_err / ref_sq.max(1.0e-12)).sqrt();
            eprintln!(
                "CD-2 {label} K={slices}: mean_lum_err={:.3}%, srgb_rel_l2={:.3}%",
                100.0 * mean_err,
                100.0 * srgb_rel_l2
            );
            last_err = (mean_err, srgb_rel_l2);
        }
        assert!(last_err.0 <= 0.02, "CD-2 {label} K=16 mean_lum_err={:.3}% exceeds 2%", 100.0 * last_err.0);

        // Verify linear sky radiance convergence (before `neutral_tone` quadratic dark toe `6.25 x^2`)
        // matching `CD-2` (`512 × 256` Hillaire-latitude dome at `K = 16` vs `HalfResScreen`).
        let render_raw = |mode: CloudDispatchMode| -> Vec<[f32; 3]> {
            let r = Renderer::new(&gpu);
            r.world_parts().1.lock().unwrap().daylight =
                Daylight { sun_direction: sun_30, ..Daylight::BEAUTY };
            {
                let mut cg = r.clouds_gpu().lock().unwrap();
                cg.rung = CloudRung::VolumetricC2;
                cg.dispatch_mode = mode;
                cg.control = CloudControl::DisableAerialPerspective;
                cg.spec = spec;
                cg.wind = wind;
            }
            let _ = render_at_time(&gpu, &r, &scene, None, &view_sky, t);
            r.clouds_gpu().lock().unwrap().read_c2_half_res_rgb(&gpu).unwrap().unwrap()
        };
        let half_raw = render_raw(CloudDispatchMode::HalfResScreen);
        let dome_raw = render_raw(CloudDispatchMode::CloudDome { slices: 16 });
        let cam = Camera::for_scene(&view_sky, (SIZE[0] as f64) / (SIZE[1] as f64), &scene, false);
        let sky_cam = SkyCamera::of(&cam, SIZE, DEFAULT_OBSERVER_HEIGHT_M);
        let (_, anchor_h) = cav_core::clouds::cloud_dome_quantize_anchor(
            [cam.origin.x + cam.eye.x, cam.origin.y + cam.eye.y],
            DEFAULT_OBSERVER_HEIGHT_M,
            spec.altitude_m,
        );
        let lat_horiz = cav_core::clouds::cloud_dome_horizon_lat(6_360_000.0, anchor_h);
        let (fw, fh, hw, hh) =
            (SIZE[0] as usize, SIZE[1] as usize, (SIZE[0] / 2) as usize, (SIZE[1] / 2) as usize);
        let (mut sq_lin, mut sr_lin, mut sum_d_lin, mut sum_h_lin) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        for y in 0..fh {
            for x in 0..fw {
                let sx = 2.0 * ((x as f32 + 0.5) / fw as f32) - 1.0;
                let sy = 1.0 - 2.0 * ((y as f32 + 0.5) / fh as f32);
                let raw = [
                    sky_cam.forward[0] + sx * sky_cam.right_scaled[0] + sy * sky_cam.up_scaled[0],
                    sky_cam.forward[1] + sx * sky_cam.right_scaled[1] + sy * sky_cam.up_scaled[1],
                    sky_cam.forward[2] + sx * sky_cam.right_scaled[2] + sy * sky_cam.up_scaled[2],
                ];
                let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]).sqrt();
                let rd = [raw[0] / len, raw[1] / len, raw[2] / len];
                let (px, py) = cav_core::clouds::cloud_dome_dir_to_texel(rd, lat_horiz);
                let gx0 = px.floor() as i32;
                let fx = px - gx0 as f32;
                let wx0 = gx0.rem_euclid(512) as usize;
                let wx1 = (gx0 + 1).rem_euclid(512) as usize;
                let lat = rd[2].clamp(-1.0, 1.0).asin();
                let (ymin, ymax) = if lat < lat_horiz { (0, 127) } else { (128, 255) };
                let gy0 = (py.floor() as i32).clamp(ymin, ymax);
                let gy1 = (gy0 + 1).clamp(ymin, ymax);
                let fy = (py - gy0 as f32).clamp(0.0, 1.0);
                let ld = |tx: usize, ty: i32| dome_raw[(ty as usize) * 512 + tx];
                let (c00, c10, c01, c11) = (ld(wx0, gy0), ld(wx1, gy0), ld(wx0, gy1), ld(wx1, gy1));
                let mut d_lin = [0.0_f32; 3];
                for c in 0..3 {
                    let t0 = c00[c] + (c10[c] - c00[c]) * fx;
                    let t1 = c01[c] + (c11[c] - c01[c]) * fx;
                    d_lin[c] = t0 + (t1 - t0) * fy;
                }
                let px_h = (x as f32 + 0.5) * 0.5 - 0.5;
                let py_h = (y as f32 + 0.5) * 0.5 - 0.5;
                let x0 = (px_h.floor() as i32).clamp(0, hw as i32 - 1) as usize;
                let x1 = (px_h.floor() as i32 + 1).clamp(0, hw as i32 - 1) as usize;
                let y0 = (py_h.floor() as i32).clamp(0, hh as i32 - 1) as usize;
                let y1 = (py_h.floor() as i32 + 1).clamp(0, hh as i32 - 1) as usize;
                let wx = px_h - px_h.floor();
                let wy = py_h - py_h.floor();
                let mut h_lin = [0.0_f32; 3];
                for c in 0..3 {
                    let t0 = half_raw[y0 * hw + x0][c] * (1.0 - wx) + half_raw[y0 * hw + x1][c] * wx;
                    let t1 = half_raw[y1 * hw + x0][c] * (1.0 - wx) + half_raw[y1 * hw + x1][c] * wx;
                    h_lin[c] = t0 * (1.0 - wy) + t1 * wy;
                }
                let lum = |v: [f32; 3]| {
                    0.2126 * f64::from(v[0]) + 0.7152 * f64::from(v[1]) + 0.0722 * f64::from(v[2])
                };
                let l_d = lum(d_lin);
                let l_h = lum(h_lin);
                sum_d_lin += l_d;
                sum_h_lin += l_h;
                sq_lin += (l_d - l_h).powi(2);
                sr_lin += l_h.powi(2);
            }
        }
        let lin_mean_err = ((sum_d_lin - sum_h_lin) / sum_h_lin.max(1.0e-6)).abs();
        let lin_rel_l2 = (sq_lin / sr_lin.max(1.0e-12)).sqrt();
        eprintln!(
            "CD-2 {label} K=16 linear_sky_radiance: mean_err={:.3}%, rel_l2={:.3}%",
            100.0 * lin_mean_err,
            100.0 * lin_rel_l2
        );
        assert!(
            lin_mean_err <= 0.02,
            "CD-2 {label} K=16 linear mean_err={:.3}% exceeds 2%",
            100.0 * lin_mean_err
        );
        if label == "overcast_stratus" {
            assert!(
                lin_rel_l2 <= 0.02,
                "CD-2 {label} K=16 linear rel_l2={:.3}% exceeds 2%",
                100.0 * lin_rel_l2
            );
        }
    }

    // CD-5 & CD-4 on `town` with `CloudSpec::storm_cumulonimbus()`:
    let mut town = dev::town();
    town.array.towers.clear();
    let wf = small_world_frame(&town);
    let mut base_view = ViewSpec::framing(&town, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    base_view.target = [0.0, 0.0, 2.0];
    base_view.pitch = -12.0;
    base_view.distance = 24.0;

    let renderer_clean = Renderer::new(&gpu);
    let view_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };
    let png_clean = render_png_at_time(&gpu, &renderer_clean, &town, Some(&wf), &view_data, Time::ZERO);

    let renderer_dome = Renderer::new(&gpu);
    {
        let mut cg = renderer_dome.clouds_gpu().lock().unwrap();
        cg.rung = CloudRung::VolumetricC2;
        cg.dispatch_mode = CloudDispatchMode::CloudDome { slices: 1 };
        cg.spec = CloudSpec::storm_cumulonimbus();
    }
    let png_data_dome = render_png_at_time(&gpu, &renderer_dome, &town, Some(&wf), &view_data, Time::ZERO);
    assert_eq!(png_clean, png_data_dome, "CD-5: CloudDome data look must be bit-identical");
    assert_eq!(renderer_dome.clouds_bytes(), 0, "CD-5: CloudDome data look must allocate 0 B");

    let view_beauty = ViewSpec { look: Some(LookSpec::beauty()), ..base_view };
    let mut samples = Vec::with_capacity(8);
    let mut last_gpu_live_bytes = 0u64;
    for cycle in 1..=8 {
        {
            let target = PaneTarget::new(&gpu, [640, 360]);
            let frame = Frame {
                scene: &town,
                view: &view_beauty,
                highlight: None,
                time: Time::from_seconds(cycle as f64 * 0.5),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&wf),
                lod: None,
            };
            renderer_dome.draw_complete(&gpu, &target, frame).expect("draw_complete");
            let _ = gpu.read_rgba8(target.texture()).expect("readback");
        }
        let _ = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer_dome.memory(&gpu, &mut ledger);
        last_gpu_live_bytes = ledger.gpu_live_bytes();
        samples.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let report = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(report.gpu_exact_passed && report.passed, "CD-5 PR-M2a leak check failed: {report:?}");
    let backend = gpu.backend_memory();
    if backend.total_bytes() > 0 {
        let check = check_gpu_ledger_vs_backend(last_gpu_live_bytes, backend.total_bytes());
        assert!(check.passed, "CD-5 PR-M3 ledger mismatch: {check:?}");
    }

    // CD-4: 3-way 1920 x 1080 GTX 1660 SUPER timing comparison (`CloudDome` K=1,4,16 vs
    // `QuarterResReproject` vs `HalfResScreen`).
    let target_1080p = PaneTarget::new(&gpu, [1920, 1080]);
    for mode_label in [
        ("CloudDome_K1", CloudDispatchMode::CloudDome { slices: 1 }),
        ("CloudDome_K4", CloudDispatchMode::CloudDome { slices: 4 }),
        ("CloudDome_K16", CloudDispatchMode::CloudDome { slices: 16 }),
        ("QuarterResReproject", CloudDispatchMode::QuarterResReproject),
        ("HalfResScreen", CloudDispatchMode::HalfResScreen),
    ] {
        let (mode_label, mode) = mode_label;
        let r_bench = Renderer::new(&gpu);
        {
            let mut cg = r_bench.clouds_gpu().lock().unwrap();
            cg.rung = CloudRung::VolumetricC2;
            cg.dispatch_mode = mode;
            cg.spec = CloudSpec::storm_cumulonimbus();
        }
        // Ramp GPU out of idle P8/P5 clock before sampling steady-state timestamps.
        for f in 0..8u32 {
            let warm = Frame {
                scene: &town,
                view: &view_beauty,
                highlight: None,
                time: Time::from_seconds(f64::from(f) * 0.05),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&wf),
                lod: None,
            };
            r_bench.draw_complete(&gpu, &target_1080p, warm).expect("warmup 1080p");
        }
        let mut steady_totals = Vec::new();
        for f in 0..10u32 {
            let frame = Frame {
                scene: &town,
                view: &view_beauty,
                highlight: None,
                time: Time::from_seconds(0.5 + f64::from(f) * 0.1),
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&wf),
                lod: None,
            };
            r_bench.draw_complete(&gpu, &target_1080p, frame).expect("draw_complete 1080p");
            let _ = gpu.read_rgba8(target_1080p.texture()).expect("readback 1080p");
            if let Some(times) = r_bench.gpu_timing() {
                let march_ms = times.scope_ms("gpu.clouds.march");
                let comp_ms = times.scope_ms("gpu.clouds.composite");
                if let (Some(m), Some(c)) = (march_ms, comp_ms) {
                    let tot = m + c;
                    eprintln!(
                        "CD-4 1080p {mode_label} frame {}: march={m:.3} ms, composite={c:.3} ms, total={tot:.3} ms",
                        times.frame
                    );
                    if f >= 3 {
                        steady_totals.push(tot);
                    }
                }
            }
        }
        if !steady_totals.is_empty() {
            steady_totals.sort_by(f64::total_cmp);
            let median = steady_totals[steady_totals.len() / 2];
            eprintln!("CD-4 1080p {mode_label} median_steady_total={median:.3} ms");
            if matches!(mode, CloudDispatchMode::CloudDome { slices: 1 }) {
                assert!(
                    median <= 1.50,
                    "CD-4 interactive CloudDome(K=1) 1080p median {median:.3} ms exceeds 1.50 ms budget"
                );
            }
            if matches!(mode, CloudDispatchMode::HalfResScreen) {
                assert!(
                    median > 1.50,
                    "CD-4 control HalfResScreen 1080p median {median:.3} ms must exceed 1.50 ms"
                );
            }
        }
    }
}
