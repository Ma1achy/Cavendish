//! GPU verification suite for `TASK-S21-39` (Rain and wetness: Marshall–Palmer extinction,
//! wet ground albedo darkening + Fresnel specular layer, deterministic stateless screen-space
//! streaks, optional ~42° antisolar Mie/Airy rainbow, and `data`-look `0 B` VRAM invariance).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_rain --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator
//! (`cargo test -p cav-render --test gpu_rain`).

use std::collections::BTreeMap;
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::atmosphere::AtmosphereLuts;
use cav_core::rain::{
    RainExtinctionControl, RainbowPhaseLut, marshall_palmer_extinction_analytic_per_m,
    marshall_palmer_extinction_with_control,
};
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::morton;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_prof::memory::{LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles};
use cav_render::aerial::Aerial;
use cav_render::daylight::{Daylight, tone};
use cav_render::rain::{
    RainControl, RainUniform, WET_ALBEDO_FACTOR, eval_rain_pixel_twin, wet_surface_radiance,
};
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
        waiting: std::collections::HashSet::new(),
        ..WorldFrame::default()
    }
}

fn wall_at_400m_frame(albedo: [u8; 3]) -> WorldFrame {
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
        colours: vec![albedo],
        ring: 16,
        levels: 1,
        world: 213_901,
        chunks: Arc::new(chunks),
        ..WorldFrame::default()
    }
}

fn horizontal_floor_frame(albedo: [u8; 3]) -> WorldFrame {
    let pitch = 1.0;
    let grid = WorldGrid { origin: Vec3::new(-8.0, -8.0, 0.0), pitch, supersample: 1 };
    let ck = ChunkKey::new(0, 0, 0);
    let mut leaves = Vec::new();
    for y in 0..16u32 {
        for x in 0..16u32 {
            leaves.push(Leaf { key: morton::encode([x, y, 0]), level: 0, count: 1, material: 0 });
        }
    }
    leaves.sort_by_key(|l| l.key);
    let mut chunks = BTreeMap::new();
    chunks.insert(ck, Arc::new(ChunkCells { key: ck, leaves, palette: vec![0] }));
    WorldFrame {
        grid: Some(grid),
        colours: vec![albedo],
        ring: 16,
        levels: 1,
        world: 213_902,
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

/// `RAIN-1`: Marshall–Palmer rain extinction attenuates a `400 m` wall on GPU (`50 mm/h` vs dry
/// `50 km`), matching the CPU `f32` `Aerial::apply` twin within `<= 2` sRGB codes while
/// `FixedClearAerosol` control fails.
#[test]
fn gpu_rain1_marshall_palmer_extinction_attenuates_distant_wall_and_controls_fail() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let albedo_srgb = [40_u8, 40, 40];
    let wf = wall_at_400m_frame(albedo_srgb);
    let sun = Daylight::BEAUTY.sun_direction;

    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view.target = [0.0, 400.0, 4.0];
    view.distance = 400.0;
    view.yaw = 0.0;
    view.pitch = 0.0;

    let base_beauty = LookSpec { post: None, clouds: false, sun_shadows: false, ..LookSpec::beauty() };
    let renderer = Renderer::new(&gpu);

    let view_dry = ViewSpec {
        look: Some(LookSpec { weather: Some(WeatherSpec::clear()), ..base_beauty }),
        ..view.clone()
    };
    let rgba_dry = render_at_time(&gpu, &renderer, &scene, Some(&wf), &view_dry, Time::ZERO);

    let rain_50 = WeatherSpec { precipitation_mm_h: 50.0, ground_wetness: 0.0, ..WeatherSpec::clear() };
    let view_rain =
        ViewSpec { look: Some(LookSpec { weather: Some(rain_50), ..base_beauty }), ..view.clone() };
    let rgba_rain = render_at_time(&gpu, &renderer, &scene, Some(&wf), &view_rain, Time::ZERO);

    let px_dry = pixel_rgb(&rgba_dry, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    let px_rain = pixel_rgb(&rgba_rain, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    assert!(
        max_channel_diff(px_dry, px_rain) >= 4,
        "50 mm/h rain must shift 400 m wall by >= 4 sRGB codes: dry={px_dry:?}, rain={px_rain:?}"
    );

    // Compare against CPU f32 Aerial::apply twin for WeatherSpec::to_atmosphere_with_rain().
    let rain_atm = rain_50.to_atmosphere_with_rain();
    let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);
    let cam = Camera::for_scene(&view_rain, aspect, &scene, true);
    let sky_cam = SkyCamera::of(&cam, SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let luts = AtmosphereLuts::build(&rain_atm, &sky_cam.to_aerial_camera(), sun);
    let ap = Aerial::new(&rain_atm, SIZE, DEFAULT_OBSERVER_HEIGHT_M, UNIT_WHITE_PER_SR);

    let decode_c = |b: u8| -> f32 {
        let v = f32::from(b) / 255.0;
        if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let albedo = albedo_srgb.map(decode_c);
    let lit_wall = {
        let l = Daylight::BEAUTY.light([0.0, -1.0, 0.0]);
        std::array::from_fn(|c| albedo[c] * l[c])
    };
    let with_ap = ap.apply(
        &luts.aerial_perspective,
        lit_wall,
        [0.0, 0.0, 0.0],
        cam.eye.to_f32(),
        cam.forward.to_f32(),
        false,
        SIZE[0] / 2,
        SIZE[1] / 2,
    );
    let rain_src = rain_50.to_rain_source(scene.wind.as_ref());
    let rain_u = RainUniform::of(
        &cam,
        SIZE,
        &rain_src,
        Time::ZERO,
        sun,
        Daylight::BEAUTY.sun_colour,
        Daylight::BEAUTY.sky,
        UNIT_WHITE_PER_SR,
        true,
        &RainbowPhaseLut::build(rain_50.precipitation_mm_h),
        [0.0, 0.0],
    );
    let d_raw = (cam.near / 400.0) as f32;
    let rain_add = eval_rain_pixel_twin(&rain_u, SIZE[0] / 2, SIZE[1] / 2, d_raw);
    let toned = tone(with_ap);
    let want = [0, 1, 2].map(|c| encode_srgb8(toned[c] + rain_add[c]));
    assert!(max_channel_diff(px_rain, want) <= 2, "50 mm/h 400 m wall GPU={px_rain:?} vs CPU twin={want:?}");

    // Paired failing control check on Marshall-Palmer extinction.
    let analytic = marshall_palmer_extinction_analytic_per_m(50.0);
    let ctrl_fixed = marshall_palmer_extinction_with_control(50.0, RainExtinctionControl::FixedClearAerosol);
    assert!((analytic - ctrl_fixed) / analytic > 0.80);
}

/// `RAIN-2`: Ground wetness darkens diffuse albedo by `WET_ALBEDO_FACTOR` (`0.45×`) on steep-viewed
/// `+z` ground (matching CPU twin within `<= 2` sRGB codes while `RainControl::DryAlbedo` fails),
/// and adds a grazing Fresnel + GGX specular layer.
#[test]
fn gpu_rain2_wetness_darkens_albedo_and_adds_specular_fresnel_layer() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let albedo_srgb = [160_u8, 160, 160];
    let wf = horizontal_floor_frame(albedo_srgb);

    // 1. Steep viewing angle (looking nearly straight down onto +Z floor): diffuse darkening dominates.
    let mut steep_view =
        ViewSpec::framing(&scene, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    steep_view.target = [0.0, 0.0, 1.0];
    steep_view.distance = 8.0;
    steep_view.pitch = 75.0;
    steep_view.yaw = 0.0;

    let base_beauty = LookSpec {
        post: None,
        clouds: false,
        sun_shadows: false,
        aerial_perspective: false,
        ..LookSpec::beauty()
    };
    let renderer = Renderer::new(&gpu);

    let view_dry = ViewSpec {
        look: Some(LookSpec { weather: Some(WeatherSpec::clear()), ..base_beauty }),
        ..steep_view.clone()
    };
    let rgba_dry = render_at_time(&gpu, &renderer, &scene, Some(&wf), &view_dry, Time::ZERO);

    let wet_weather = WeatherSpec { precipitation_mm_h: 0.0, ground_wetness: 1.0, ..WeatherSpec::clear() };
    let view_wet =
        ViewSpec { look: Some(LookSpec { weather: Some(wet_weather), ..base_beauty }), ..steep_view.clone() };
    let rgba_wet = render_at_time(&gpu, &renderer, &scene, Some(&wf), &view_wet, Time::ZERO);

    let px_dry = pixel_rgb(&rgba_dry, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    let px_wet = pixel_rgb(&rgba_wet, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    assert!(
        px_dry[1] > px_wet[1].saturating_add(20),
        "wet ground must darken significantly vs dry: dry={px_dry:?}, wet={px_wet:?}"
    );

    // Compare steep pixel against CPU f32 twin `wet_surface_radiance`.
    let decode_c = |b: u8| -> f32 {
        let v = f32::from(b) / 255.0;
        if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    let albedo = albedo_srgb.map(decode_c);
    let cam = Camera::for_scene(&view_wet, f64::from(SIZE[0]) / f64::from(SIZE[1]), &scene, true);
    let lin_wet = wet_surface_radiance(
        albedo,
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        cam.eye.to_f32(),
        cam.forward.to_f32(),
        false,
        &Daylight::BEAUTY,
        true,
        0.0,
        0.0,
        1.0,
        1.0,
        false,
    );
    let want_wet = tone(lin_wet).map(encode_srgb8);
    assert!(
        max_channel_diff(px_wet, want_wet) <= 2,
        "wet ground GPU={px_wet:?} vs CPU twin={want_wet:?} (WET_ALBEDO_FACTOR={WET_ALBEDO_FACTOR})"
    );

    // Paired failing control (`RainControl::DryAlbedo`): fails the darkening check.
    renderer.set_rain_control(RainControl::DryAlbedo);
    let rgba_ctrl = render_at_time(&gpu, &renderer, &scene, Some(&wf), &view_wet, Time::ZERO);
    renderer.clear_rain_control();
    let px_ctrl = pixel_rgb(&rgba_ctrl, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    assert!(
        px_ctrl[1] >= px_dry[1].saturating_sub(3),
        "DryAlbedo control must fail darkening check: ctrl={px_ctrl:?}, dry={px_dry:?}"
    );

    // 2. Grazing angle toward sun reflection: specular Fresnel layer brightens wet dark floor.
    let dark_wf = horizontal_floor_frame([30, 30, 30]);
    let mut grazing = ViewSpec::framing(&scene, NamedView::North, Projection::Perspective, DrawStyle::Shaded);
    grazing.target = [0.0, 0.0, 1.0];
    grazing.distance = 8.0;
    grazing.yaw = 39.3;
    grazing.pitch = 6.0;
    let rgba_dark_dry = render_at_time(
        &gpu,
        &renderer,
        &scene,
        Some(&dark_wf),
        &ViewSpec { look: view_dry.look, ..grazing.clone() },
        Time::ZERO,
    );
    let rgba_dark_wet = render_at_time(
        &gpu,
        &renderer,
        &scene,
        Some(&dark_wf),
        &ViewSpec { look: view_wet.look, ..grazing },
        Time::ZERO,
    );
    let g_dry = pixel_rgb(&rgba_dark_dry, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    let g_wet = pixel_rgb(&rgba_dark_wet, SIZE[0], SIZE[0] / 2, SIZE[1] / 2);
    assert!(
        g_wet[2] > g_dry[2].saturating_add(5),
        "grazing wet floor must show Fresnel specular sky/sun sheen: dry={g_dry:?}, wet={g_wet:?}"
    );
}

/// `RAIN-3`: Screen-space rain streaks are strictly deterministic at fixed `Time` with zero
/// history, advance cleanly with `Time`, and `RainControl::PerFrameRandomStreak` fails the
/// identical-frames test.
#[test]
fn gpu_rain3_streaks_deterministic_no_history_and_random_control_fails() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    let mut sky_view = ViewSpec::framing(&scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    sky_view.pitch = -10.0;

    let rain_weather =
        WeatherSpec { precipitation_mm_h: 25.0, ground_wetness: 0.8, rainbow: false, ..WeatherSpec::storm() };
    let view = ViewSpec {
        look: Some(LookSpec { post: None, clouds: false, weather: Some(rain_weather), ..LookSpec::beauty() }),
        ..sky_view
    };

    let renderer = Renderer::new(&gpu);
    let t_fixed = Time::from_seconds(12.5);
    let png_a = render_png_at_time(&gpu, &renderer, &scene, None, &view, t_fixed);
    let png_b = render_png_at_time(&gpu, &renderer, &scene, None, &view, t_fixed);
    assert_eq!(png_a, png_b, "identical fixed frames must produce bit-identical PNG bytes");

    // Seek-determinism after large time jump.
    let _ = render_png_at_time(&gpu, &renderer, &scene, None, &view, Time::from_seconds(1_000_000.0));
    let png_seek_back = render_png_at_time(&gpu, &renderer, &scene, None, &view, t_fixed);
    assert_eq!(png_a, png_seek_back, "seek determinism failed after 10^6 s");

    // Advancing time moves streaks.
    let png_later = render_png_at_time(&gpu, &renderer, &scene, None, &view, Time::from_seconds(12.6));
    assert_ne!(png_a, png_later, "advancing time must shift rain streaks");

    // Paired failing control (`PerFrameRandomStreak`): identical fixed frames diverge!
    renderer.set_rain_control(RainControl::PerFrameRandomStreak);
    let png_rand_1 = render_png_at_time(&gpu, &renderer, &scene, None, &view, t_fixed);
    let png_rand_2 = render_png_at_time(&gpu, &renderer, &scene, None, &view, t_fixed);
    renderer.clear_rain_control();
    assert_ne!(png_rand_1, png_rand_2, "PerFrameRandomStreak control must fail identical-frames determinism");
}

/// `RAIN-4`: Optional spectral Mie/Airy rainbow appears along the `~42°` antisolar arc when
/// `rainbow == true`, with `R - B > 0` on the outer rim and exact `0` contribution when
/// `rainbow == false`.
#[test]
fn gpu_rain4_optional_mie_rainbow_at_antisolar_42_deg() {
    let gpu = Gpu::new().expect("GPU adapter");
    let scene = empty_sky_scene();
    // Look West (`NamedView::East`) tilted ~25° upward while Sun is ~18° up in the East, placing
    // the ~42° antisolar rainbow arc cleanly across the middle of the sky viewport.
    let mut sky_view = ViewSpec::framing(&scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    sky_view.pitch = -25.0;

    let mut sunshower = WeatherSpec {
        preset: WeatherPreset::Clear,
        visibility_m: 35_000.0,
        ground_fog: None,
        height_fog: None,
        clouds: cav_sim::weather::CloudWeatherSpec::clear(),
        wind: None,
        precipitation_mm_h: 12.0,
        ground_wetness: 0.5,
        rainbow: false,
    };
    let base_look = LookSpec { post: None, clouds: false, ..LookSpec::beauty() };

    let renderer = Renderer::new(&gpu);
    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = [0.95_f32, 0.0, 0.312_25];

    let view_no_bow =
        ViewSpec { look: Some(LookSpec { weather: Some(sunshower), ..base_look }), ..sky_view.clone() };
    let rgba_no_bow = render_at_time(&gpu, &renderer, &scene, None, &view_no_bow, Time::ZERO);

    sunshower.rainbow = true;
    let view_bow = ViewSpec { look: Some(LookSpec { weather: Some(sunshower), ..base_look }), ..sky_view };
    let rgba_bow = render_at_time(&gpu, &renderer, &scene, None, &view_bow, Time::ZERO);

    let mut max_red_delta = 0_i32;
    let mut max_outer_rim_r_minus_b = 0_i32;
    let mut bow_pixels = 0_usize;
    for y in 0..SIZE[1] {
        for x in 0..SIZE[0] {
            let a = pixel_rgb(&rgba_no_bow, SIZE[0], x, y);
            let b = pixel_rgb(&rgba_bow, SIZE[0], x, y);
            let dr = i32::from(b[0]) - i32::from(a[0]);
            let db = i32::from(b[2]) - i32::from(a[2]);
            if max_channel_diff(a, b) > 4 {
                bow_pixels += 1;
            }
            if dr > max_red_delta {
                max_red_delta = dr;
            }
            if dr > 6 && dr - db > max_outer_rim_r_minus_b {
                max_outer_rim_r_minus_b = dr - db;
            }
        }
    }
    assert!(
        bow_pixels >= 200 && max_red_delta >= 12 && max_outer_rim_r_minus_b > 0,
        "optional ~42 deg rainbow must light >= 200 pixels with red outer rim (R - B > 0): pixels={bow_pixels}, max_dr={max_red_delta}, outer_r_minus_b={max_outer_rim_r_minus_b}"
    );

    // Below-horizon sun produces exact zero rainbow contribution (`rainbow == true` matches `false`).
    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = [0.95_f32, 0.0, -0.312_25];
    let rgba_sub_bow = render_at_time(&gpu, &renderer, &scene, None, &view_bow, Time::ZERO);
    let rgba_sub_no_bow = render_at_time(&gpu, &renderer, &scene, None, &view_no_bow, Time::ZERO);
    assert_eq!(rgba_sub_bow, rgba_sub_no_bow, "below-horizon sun must yield exact 0.0 rainbow contribution");
}

/// `RAIN-5`: Data look and non-`Shaded` draw styles allocate `0 B` `RainGpu` VRAM, stay
/// bit-identical before and after heavy storm/rainbow beauty draws, and pass `PR-M2a` / `PR-M3`.
#[test]
fn gpu_rain5_data_look_invariance_zero_vram_and_ledger() {
    let gpu = Gpu::new().expect("GPU adapter");
    let mut scene = dev::town();
    scene.array.towers.clear();
    let wf = small_world_frame(&scene);

    let mut base_view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    base_view.target = [0.0, 0.0, 2.0];
    base_view.pitch = 10.0;
    base_view.distance = 24.0;

    let renderer_clean = Renderer::new(&gpu);
    let view_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };
    let png_clean = render_png_at_time(&gpu, &renderer_clean, &scene, Some(&wf), &view_data, Time::ZERO);

    let renderer = Renderer::new(&gpu);
    let mut storm_bow = WeatherSpec::storm();
    storm_bow.rainbow = true;
    let unvalidated_data = LookSpec { weather: Some(storm_bow), ..LookSpec::data() };
    let png_data_storm = render_png_at_time(
        &gpu,
        &renderer,
        &scene,
        Some(&wf),
        &ViewSpec { look: Some(unvalidated_data), ..base_view.clone() },
        Time::ZERO,
    );
    assert_eq!(png_clean, png_data_storm, "data look must ignore rain/wetness/rainbow");
    assert_eq!(renderer.rain_bytes(), 0, "data look must allocate 0 B RainGpu VRAM");

    let beauty_storm_no_vc = LookSpec { voxel_colour: false, weather: Some(storm_bow), ..LookSpec::beauty() };
    for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
        let vs = ViewSpec { style, look: Some(beauty_storm_no_vc), ..base_view.clone() };
        let vd = ViewSpec { style, look: Some(LookSpec::data()), ..base_view.clone() };
        let ps = render_png_at_time(&gpu, &renderer, &scene, Some(&wf), &vs, Time::ZERO);
        let pd = render_png_at_time(&gpu, &renderer_clean, &scene, Some(&wf), &vd, Time::ZERO);
        assert_eq!(ps, pd, "{style:?} must ignore rain/wetness/rainbow");
    }
    assert_eq!(renderer.rain_bytes(), 0, "non-Shaded styles must allocate 0 B RainGpu VRAM");

    // Draw Clear beauty (0 B RainGpu) then Storm+Rainbow beauty (> 0 B RainGpu), then return to data.
    let view_clear = ViewSpec {
        look: Some(LookSpec { weather: Some(WeatherSpec::clear()), ..LookSpec::beauty() }),
        ..base_view.clone()
    };
    let _ = render_png_at_time(&gpu, &renderer, &scene, Some(&wf), &view_clear, Time::ZERO);
    assert_eq!(renderer.rain_bytes(), 0, "Clear weather must allocate 0 B RainGpu VRAM");

    let view_storm =
        ViewSpec { look: Some(LookSpec { weather: Some(storm_bow), ..LookSpec::beauty() }), ..base_view };
    let _ = render_png_at_time(&gpu, &renderer, &scene, Some(&wf), &view_storm, Time::ZERO);
    assert!(renderer.rain_bytes() > 0, "active Storm rain must allocate RainGpu uniform buffer");

    // Storm -> Clear dry transition releases RainGpu immediately to 0 B.
    let _ = render_png_at_time(&gpu, &renderer, &scene, Some(&wf), &view_clear, Time::ZERO);
    assert_eq!(renderer.rain_bytes(), 0, "storm -> Clear dry transition must release RainGpu to 0 B");

    // Storm -> Data transition also releases RainGpu to 0 B and stays bit-identical.
    let _ = render_png_at_time(&gpu, &renderer, &scene, Some(&wf), &view_storm, Time::ZERO);
    assert!(renderer.rain_bytes() > 0);
    let png_after = render_png_at_time(&gpu, &renderer, &scene, Some(&wf), &view_data, Time::ZERO);
    assert_eq!(png_clean, png_after, "data look after Storm+Rainbow must stay bit-identical");
    assert_eq!(
        renderer.rain_bytes(),
        0,
        "returning to data look after Storm+Rainbow must release RainGpu to 0 B"
    );

    // PR-M2a / PR-M3 8-cycle GPU memory ledger check cycling dry/rainy/rainbow presets.
    let sky_scene = empty_sky_scene();
    let sky_view = ViewSpec::framing(&sky_scene, NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    let mut samples = Vec::with_capacity(8);
    let mut last_gpu_live_bytes = 0u64;
    for cycle in 1..=8 {
        let preset = WeatherPreset::ALL[(cycle - 1) % WeatherPreset::ALL.len()].spec();
        let rainy = WeatherSpec { precipitation_mm_h: 20.0, rainbow: true, ..preset };
        for (sub, w) in [preset, rainy].into_iter().enumerate() {
            let v_cycle = ViewSpec {
                look: Some(LookSpec { post: None, weather: Some(w), ..LookSpec::beauty() }),
                ..sky_view.clone()
            };
            let target = PaneTarget::new(&gpu, [640, 360]);
            let frame = Frame {
                scene: &sky_scene,
                view: &v_cycle,
                highlight: None,
                time: Time::from_seconds(cycle as f64 * 0.25 + sub as f64 * 0.1),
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
