//! GPU verification suite for `TASK-S21-38` (`WeatherSpec` & `WeatherPreset` driving
//! `AtmosphereGpu` and `CloudsGpu`: Koschmieder visibility, grey-white fog vs PR 437 sky-blue
//! control, cloud/wind coupling, and data-look `0 B` VRAM / byte-identical invariance).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_weather --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator
//! (`cargo test -p cav-render --test gpu_weather`).

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::atmosphere::AtmosphereLuts;
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::morton;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_prof::memory::{LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles};
use cav_render::aerial::Aerial;
use cav_render::daylight::{Daylight, tone};
use cav_render::sky::{DEFAULT_OBSERVER_HEIGHT_M, SkyCamera, UNIT_WHITE_PER_SR};
use cav_render::{Camera, Frame, PaneTarget, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::weather::{WeatherPreset, WeatherSpec};
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [320, 180];

fn encode_srgb8(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

fn pixel_rgb(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 3] {
    let idx = ((y * width + x) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
}

fn max_channel_diff(a: [u8; 3], b: [u8; 3]) -> u8 {
    (0..3).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0)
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
                        bricks.insert(
                            (1, key.parent()),
                            Arc::new(cav_core::voxel::world::Brick::of_cells(&cells)),
                        );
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

fn single_chunk_wall(pitch: f64, albedo: [u8; 3], world_id: u64) -> WorldFrame {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let cells =
        ChunkCells { key, leaves: vec![Leaf { key: 0, level: 5, count: 1, material: 0 }], palette: vec![0] };
    let mut chunks = BTreeMap::new();
    chunks.insert(key, Arc::new(cells));
    WorldFrame {
        grid: Some(grid),
        colours: vec![albedo],
        ring: 16,
        levels: 1,
        world: world_id,
        chunks: Arc::new(chunks),
        ..WorldFrame::default()
    }
}

fn slab_at_400m_frame() -> WorldFrame {
    // 8 m x 8 m flat vertical dark wall at y = 400 m (facing -Y toward observer at origin).
    let pitch = 1.0;
    let grid = WorldGrid { origin: Vec3::new(-4.0, 400.0, 0.0), pitch, supersample: 1 };
    let ck = ChunkKey::new(0, 0, 0);
    let mut leaves = Vec::new();
    for z in 0..8u32 {
        for x in 0..8u32 {
            leaves.push(Leaf { key: morton::encode([x, 0, z]), level: 0, count: 1, material: 0 });
        }
    }
    leaves.sort_by_key(|l| l.key);
    let mut chunks = BTreeMap::new();
    chunks.insert(ck, Arc::new(ChunkCells { key: ck, leaves, palette: vec![0] }));
    WorldFrame {
        grid: Some(grid),
        colours: vec![[40, 40, 40]],
        ring: 16,
        levels: 1,
        world: 777,
        chunks: Arc::new(chunks),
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

/// `WTH-1`: `WeatherSpec::hazy()` (`V = 15 km`) drives `AtmosphereGpu` with Koschmieder visibility,
/// matching the CPU `f32` `Aerial::apply` twin within `<= 2` sRGB codes on a `1 600 m` wall and
/// shifting pixels away from `Clear` (`50 km`).
#[test]
fn gpu_wth1_weather_visibility_drives_atmosphere_gpu_and_matches_cpu_twin() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    // Neutral shaded `+Y` wall (`[140, 140, 140]`) viewed from North (`NamedView::North`, looking
    // `-Y/+Z` into the forward-scattering Mie lobe of `Daylight::BEAUTY.sun_direction`) at
    // `1 600 m`, where `Hazy (15 km)` shifts clearly brighter in airlight than `Clear (50 km)`.
    let albedo_srgb = [140_u8, 140, 140];
    let pitch_m = 80.0;
    let side = 32.0 * pitch_m;
    let wf = single_chunk_wall(pitch_m, albedo_srgb, 213_801);
    let sun = Daylight::BEAUTY.sun_direction;

    let mut view = ViewSpec::framing(&scene, NamedView::North, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.5 * side, side, 0.5 * side];
    view.distance = 1_600.0;
    view.pitch = -20.0;

    let base_beauty = LookSpec { post: None, sun_shadows: false, ..LookSpec::beauty() };
    let renderer = Renderer::new(&gpu);

    let view_clear = ViewSpec {
        look: Some(LookSpec { weather: Some(WeatherSpec::clear()), ..base_beauty }),
        ..view.clone()
    };
    let rgba_clear = render_at_time(&gpu, &renderer, &scene, Some(&wf), &view_clear, Time::ZERO);

    let hazy = WeatherSpec::hazy();
    let view_hazy = ViewSpec { look: Some(LookSpec { weather: Some(hazy), ..base_beauty }), ..view.clone() };
    let rgba_hazy = render_at_time(&gpu, &renderer, &scene, Some(&wf), &view_hazy, Time::ZERO);

    let px_clear = pixel_rgb(&rgba_clear, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    let px_hazy = pixel_rgb(&rgba_hazy, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    assert!(
        max_channel_diff(px_clear, px_hazy) >= 6,
        "Hazy (15 km) must shift 1 600 m wall away from Clear (50 km): clear={px_clear:?}, hazy={px_hazy:?}"
    );

    // Compare centre wall pixel against CPU f32 Aerial::apply twin for Hazy.
    let hazy_atm = hazy.to_atmosphere();
    let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);
    let cam = Camera::for_scene(&view_hazy, aspect, &scene, true);
    let sky_cam = SkyCamera::of(&cam, SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let luts = AtmosphereLuts::build(&hazy_atm, &sky_cam.to_aerial_camera(), sun);
    let ap = Aerial::new(&hazy_atm, SIZE, DEFAULT_OBSERVER_HEIGHT_M, UNIT_WHITE_PER_SR);

    let decode_c = |b: u8| -> f32 {
        let v = f32::from(b) / 255.0;
        if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let albedo = albedo_srgb.map(decode_c);
    let lit_wall = {
        let l = Daylight::BEAUTY.light([0.0, 1.0, 0.0]);
        std::array::from_fn(|c| albedo[c] * l[c])
    };
    let eye_rel = cam.eye.to_f32();
    let pos_rel = [0.0_f32, 0.0, 0.0];
    let with_ap = ap.apply(
        &luts.aerial_perspective,
        lit_wall,
        pos_rel,
        eye_rel,
        cam.forward.to_f32(),
        false,
        SIZE[0] / 2,
        SIZE[1] / 2,
    );
    let want_hazy = tone(with_ap).map(encode_srgb8);
    assert!(
        max_channel_diff(px_hazy, want_hazy) <= 2,
        "Hazy 1 600 m wall GPU={px_hazy:?} vs CPU twin={want_hazy:?}"
    );
}

/// `WTH-2`: `WeatherSpec::fog()` renders grey-white fog on both the sky and 400 m wall, while
/// PR 437's flat sky-blue fog (`horizon = [0.62, 0.72, 0.85]`) fails the colour check.
#[test]
fn gpu_wth2_fog_preset_renders_grey_white_and_pr437_control_is_sky_blue() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let wf = slab_at_400m_frame();

    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.0, 400.0, 4.0];
    view.distance = 400.0;
    view.yaw = 0.0;
    view.pitch = 0.0;

    let base_beauty = LookSpec { post: None, ..LookSpec::beauty() };
    let renderer = Renderer::new(&gpu);

    let view_fog = ViewSpec {
        look: Some(LookSpec { weather: Some(WeatherSpec::fog()), ..base_beauty }),
        ..view.clone()
    };
    let rgba_fog = render_at_time(&gpu, &renderer, &scene, Some(&wf), &view_fog, Time::ZERO);

    // Check sky pixel above the wall (`y = 20`) and wall pixel at centre (`y = 90`).
    for (label, py) in [("fog sky", 20u32), ("fog 400 m wall", SIZE[1] / 2)] {
        let rgb = pixel_rgb(&rgba_fog, SIZE[0], SIZE[0] / 2, py);
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
        let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
        assert!(
            max_c - min_c <= 35 && rgb[2] <= rgb[0].saturating_add(15),
            "{label} must be grey-white (not sky-blue): {rgb:?}"
        );
    }

    // Paired failing control: PR 437 flat fog (`aerial_perspective: false`, `fog_density = 0.0015`)
    // washes the 400 m dark wall toward sky-blue `[0.62, 0.72, 0.85]` (`B - R > 25` sRGB codes).
    let renderer_pr437 = Renderer::new(&gpu);
    renderer_pr437.world_parts().1.lock().unwrap().daylight =
        Daylight { fog_density: 0.0015, ..Daylight::BEAUTY };
    let view_pr437 = ViewSpec {
        look: Some(LookSpec { aerial_perspective: false, clouds: false, weather: None, ..base_beauty }),
        ..view
    };
    let rgba_pr437 = render_at_time(&gpu, &renderer_pr437, &scene, Some(&wf), &view_pr437, Time::ZERO);
    let px_pr437 = pixel_rgb(&rgba_pr437, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    let decode_c = |b: u8| -> f32 {
        let v = f32::from(b) / 255.0;
        if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let lin_pr437 = px_pr437.map(decode_c);
    let lin_b_over_r = lin_pr437[2] / lin_pr437[0].max(1.0e-6);
    assert!(
        px_pr437[2] > px_pr437[0] + 15 && lin_b_over_r >= 1.25,
        "PR 437 control must fail grey-white check with sky-blue wash: {px_pr437:?} (linear B/R={lin_b_over_r:.3})"
    );
}

/// `WTH-3`: Weather presets drive `CloudsGpu` (`Clear` = 0 B, `FairWeatherCumulus` & `Overcast`
/// alter `>= 500` pixels with `> 0 B` VRAM and deterministic wind advection), plus `PR-M3` /
/// `PR-M2a` 8-cycle GPU memory ledger check across presets.
#[test]
fn gpu_wth3_weather_drives_clouds_wind_and_passes_memory_ledger() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let mut sky_view = ViewSpec::framing(&scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    sky_view.pitch = -25.0;

    let base_beauty = LookSpec { post: None, ..LookSpec::beauty() };
    let renderer = Renderer::new(&gpu);

    let view_clear = ViewSpec {
        look: Some(LookSpec { weather: Some(WeatherSpec::clear()), ..base_beauty }),
        ..sky_view.clone()
    };
    let rgba_clear = render_at_time(&gpu, &renderer, &scene, None, &view_clear, Time::ZERO);
    assert_eq!(renderer.clouds_bytes(), 0, "Clear preset must allocate 0 B CloudsGpu VRAM");

    for preset in [WeatherPreset::FairWeatherCumulus, WeatherPreset::Overcast, WeatherPreset::Storm] {
        let v_p = ViewSpec {
            look: Some(LookSpec { weather: Some(preset.spec()), ..base_beauty }),
            ..sky_view.clone()
        };
        let rgba_p = render_at_time(&gpu, &renderer, &scene, None, &v_p, Time::ZERO);
        assert!(renderer.clouds_bytes() > 0, "{preset:?} must allocate CloudsGpu VRAM");
        let changed = rgba_p
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba_clear.as_chunks::<4>().0.iter())
            .filter(|(a, b)| max_channel_diff([a[0], a[1], a[2]], [b[0], b[1], b[2]]) > 2)
            .count();
        assert!(changed >= 500, "{preset:?} must alter >= 500 sky pixels vs Clear, got {changed}");
    }

    // Wind advection in FairWeatherCumulus is active and seek-deterministic.
    let v_cumulus = ViewSpec {
        look: Some(LookSpec { weather: Some(WeatherSpec::fair_weather_cumulus()), ..base_beauty }),
        ..sky_view.clone()
    };
    let png_t0 = render_png_at_time(&gpu, &renderer, &scene, None, &v_cumulus, Time::ZERO);
    let png_t20 = render_png_at_time(&gpu, &renderer, &scene, None, &v_cumulus, Time::from_seconds(20.0));
    assert_ne!(png_t0, png_t20, "FairWeatherCumulus wind must advect clouds over 20 s");
    let _seek = render_png_at_time(&gpu, &renderer, &scene, None, &v_cumulus, Time::from_seconds(1.0e6));
    let png_t20_again =
        render_png_at_time(&gpu, &renderer, &scene, None, &v_cumulus, Time::from_seconds(20.0));
    assert_eq!(png_t20, png_t20_again, "seek determinism failed after 10^6 s");

    // PR-M3 & PR-M2a 8-cycle GPU memory ledger check cycling presets.
    let mut samples = Vec::with_capacity(8);
    let mut last_gpu_live_bytes = 0u64;
    for cycle in 1..=8 {
        let preset = WeatherPreset::ALL[(cycle - 1) % WeatherPreset::ALL.len()];
        let v_cycle = ViewSpec {
            look: Some(LookSpec { weather: Some(preset.spec()), ..base_beauty }),
            ..sky_view.clone()
        };
        {
            let target = PaneTarget::new(&gpu, [640, 360]);
            let frame = Frame {
                scene: &scene,
                view: &v_cycle,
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

/// `WTH-5`: Data look and non-`Shaded` draw styles ignore `WeatherSpec`, allocate `0 B`
/// `CloudsGpu` & `0` `AtmosphereGpu` LUTs, and stay bit-for-bit identical even after `Fog` and
/// `Storm` beauty draws on the same `Renderer`.
#[test]
fn gpu_wth5_data_look_ignores_weather_zero_vram_and_byte_identical() {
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

        let renderer_w = Renderer::new(&gpu);
        let unvalidated_data_fog = LookSpec { weather: Some(WeatherSpec::fog()), ..LookSpec::data() };
        let view_data_fog = ViewSpec { look: Some(unvalidated_data_fog), ..base_view.clone() };
        let png_data_fog =
            render_png_at_time(&gpu, &renderer_w, &scene, Some(&wf), &view_data_fog, Time::ZERO);
        assert_eq!(png_clean, png_data_fog, "{label}: data look with fog weather must be byte-identical");
        assert_eq!(renderer_w.clouds_bytes(), 0);
        assert!(!renderer_w.sky_gpu().lock().unwrap().has_atmosphere_luts());

        let storm_no_vc =
            LookSpec { voxel_colour: false, weather: Some(WeatherSpec::storm()), ..LookSpec::beauty() };
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            let v_s = ViewSpec { style, look: Some(storm_no_vc), ..base_view.clone() };
            let v_d = ViewSpec { style, look: Some(LookSpec::data()), ..base_view.clone() };
            let ps = render_png_at_time(&gpu, &renderer_w, &scene, Some(&wf), &v_s, Time::ZERO);
            let pd = render_png_at_time(&gpu, &renderer_clean, &scene, Some(&wf), &v_d, Time::ZERO);
            assert_eq!(ps, pd, "{label} {style:?}: non-shaded style must ignore weather");
        }
        assert_eq!(renderer_w.clouds_bytes(), 0);
        assert!(!renderer_w.sky_gpu().lock().unwrap().has_atmosphere_luts());

        // Draw Fog and Storm beauty frames, then return to `LookSpec::data()` on the same Renderer.
        for preset in [WeatherPreset::Fog, WeatherPreset::Storm] {
            let v_b = ViewSpec {
                look: Some(LookSpec { weather: Some(preset.spec()), ..LookSpec::beauty() }),
                ..base_view.clone()
            };
            let _ = render_png_at_time(&gpu, &renderer_w, &scene, Some(&wf), &v_b, Time::ZERO);
        }
        let png_after = render_png_at_time(&gpu, &renderer_w, &scene, Some(&wf), &view_data, Time::ZERO);
        assert_eq!(
            png_clean, png_after,
            "{label}: data look after fog/storm beauty must match byte-for-byte"
        );
    }
}
