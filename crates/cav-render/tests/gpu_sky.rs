//! GPU parity, data-look byte invariance, foreground MSAA preservation and paired failing-control
//! tests for the beauty look's sky dome (`TASK-S21-04`, `docs/slices/S21/TASK-S21-04-report.md`).
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_sky --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator (`cargo test -p cav-render --test gpu_sky`).
//!
//! ## Pre-registered pass criteria (`SKY-1`, `SKY-3`)
//! 1. **`SKY-1`, data-look byte-for-byte invariance:** when `ResolvedLook.sky == false` (no look,
//!    `LookSpec::data()`, non-`Shaded` draw styles `Flat` / `Wireframe` / `XRay` / `Paper`, or
//!    custom `LookSpec { sky: false, .. }`), zero `AtmosphereGpu` textures are allocated on a
//!    data-only renderer, and rendered RGBA / PNG bytes on `town`, `thin3d` and single-chunk scenes
//!    are byte-for-byte identical to flat `BACKGROUND_SRGB` clear (and stay byte-identical even
//!    after the same `Renderer` has drawn a beauty frame). *Control:* `LookSpec::beauty()` in
//!    `DrawStyle::Shaded` allocates the LUTs and changes `>= 1 000` background sky pixels by `> 8`
//!    sRGB codes.
//! 2. **`SKY-3`, GPU sky dome vs CPU `f32` twin (`<= 2` sRGB codes):** rendered sky-only background
//!    pixels (`1` and `4` samples/px) agree within `<= 2` sRGB codes (`2 / 255`) per channel of
//!    [`cav_render::sky::Sky::sample_finished`] + sRGB encoding across elevation, azimuth, zenith
//!    pole (`NamedView::Bottom`) and `Perspective` / `Orthographic` views in both
//!    [`SkyMode::Atmosphere`] (`SkyViewLut`) and [`SkyMode::Analytic`], with and without the
//!    `daylight` tone curve; two consecutive frames are byte-for-byte identical. *Controls:*
//!    planting `sky.fault = 1` (mirrored horizontal ray offset) or setting `sky: false` exceeds `2`
//!    sRGB codes.
//! 3. **`SKY-3`, foreground geometry and Reversed-Z depth invariance:** opaque foreground pixels
//!    (`depth > 0.0`) are byte-for-byte identical with `sky: true` vs `sky: false`, uncovered sky
//!    pixels keep `resolved_depth == 0.0`, and 4x-MSAA silhouette pixels blend strictly between
//!    the lit foreground face and the local sky radiance without clear-colour halos.

use std::collections::{BTreeMap, HashSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::atmosphere::AtmosphereLuts;
use cav_core::time::Time;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_render::daylight::Daylight;
use cav_render::sky::{DEFAULT_OBSERVER_HEIGHT_M, Sky, SkyCamera, SkyMode};
use cav_render::{BACKGROUND_SRGB, Camera, Frame, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [320, 180];
const PITCH: f64 = 0.25;
const CUBE_ALBEDO: [u8; 3] = [200, 100, 50];

fn encode_srgb8(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

fn encode_srgb8_rgb(c: [f32; 3]) -> [u8; 3] {
    c.map(encode_srgb8)
}

fn decode_srgb(byte: u8) -> f32 {
    let v = f32::from(byte) / 255.0;
    if v <= 0.040_45 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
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

fn cube_frame() -> WorldFrame {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: vec![CUBE_ALBEDO],
        ring: 16,
        levels: 1,
        world: 404,
        ..WorldFrame::default()
    };
    let cells = ChunkCells {
        key,
        leaves: vec![cav_core::voxel::Leaf { key: 0, level: 5, count: 1, material: 0 }],
        palette: vec![0],
    };
    frame.chunks_mut().insert(key, Arc::new(cells));
    frame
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
        chunks: Arc::new(chunks),
        bricks: Arc::new(bricks),
        world: world_spec.hash(),
        pending: 0,
        waiting: HashSet::new(),
        ..WorldFrame::default()
    }
}

fn render_world(
    gpu: &Gpu,
    renderer: &Renderer,
    scene: &SceneSpec,
    world: Option<&WorldFrame>,
    view: &ViewSpec,
) -> Vec<u8> {
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world,
        lod: None,
    };
    renderer.render_rgba(gpu, frame, SIZE).expect("render_rgba")
}

fn render_world_png(
    gpu: &Gpu,
    renderer: &Renderer,
    scene: &SceneSpec,
    world: Option<&WorldFrame>,
    view: &ViewSpec,
) -> Vec<u8> {
    let frame = Frame {
        scene,
        view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world,
        lod: None,
    };
    renderer.render_png(gpu, frame, SIZE).expect("render_png")
}

#[test]
fn gpu_sky1_data_look_and_non_shaded_styles_are_byte_for_byte_invariant() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let bg_linear = BACKGROUND_SRGB.map(decode_srgb);

    for (label, mut scene) in [("town", dev::town()), ("thin3d", dev::thin3d())] {
        scene.array.towers.clear();
        let wf = small_world_frame(&scene);

        let mut base_view =
            ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
        base_view.target = [0.0, 0.0, 2.0];
        base_view.pitch = 10.0;
        base_view.distance = 24.0;

        let renderer_data = Renderer::new(&gpu);
        let view_none = ViewSpec { look: None, ..base_view.clone() };
        let view_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };

        let png_none = render_world_png(&gpu, &renderer_data, &scene, Some(&wf), &view_none);
        let png_data = render_world_png(&gpu, &renderer_data, &scene, Some(&wf), &view_data);
        assert_eq!(png_none, png_data, "{label}: no-look and data-look PNGs must be byte-identical");
        assert!(
            !renderer_data.sky_gpu().lock().unwrap().has_atmosphere_luts(),
            "{label}: data-only renderer must allocate zero AtmosphereGpu LUTs"
        );

        // Compare against explicit flat `BACKGROUND_SRGB` override (the pre-S21-04 background clear).
        renderer_data.set_background_colour(Some(bg_linear));
        let png_flat_bg = render_world_png(&gpu, &renderer_data, &scene, Some(&wf), &view_data);
        renderer_data.set_background_colour(None);
        assert_eq!(
            png_data, png_flat_bg,
            "{label}: data-look PNG must be byte-for-byte identical to flat BACKGROUND_SRGB clear"
        );

        // Non-shaded styles keep their plain backgrounds even when `LookSpec::beauty()` is set
        // (`voxel_colour` disabled so `Flat` compares sky invariance alone).
        let beauty_no_vc = LookSpec { voxel_colour: false, ..LookSpec::beauty() };
        for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
            let v_beauty = ViewSpec { style, look: Some(beauty_no_vc), ..base_view.clone() };
            let v_plain = ViewSpec { style, look: Some(LookSpec::data()), ..base_view.clone() };
            let p_b = render_world_png(&gpu, &renderer_data, &scene, Some(&wf), &v_beauty);
            let p_d = render_world_png(&gpu, &renderer_data, &scene, Some(&wf), &v_plain);
            assert_eq!(p_b, p_d, "{label} {style:?}: non-shaded draw must not run the sky pass");
        }
        assert!(
            !renderer_data.sky_gpu().lock().unwrap().has_atmosphere_luts(),
            "{label}: non-shaded styles must allocate zero AtmosphereGpu LUTs"
        );

        // Control: `LookSpec::beauty()` in `DrawStyle::Shaded` allocates the LUTs and paints the sky
        // dome across background pixels; afterwards, switching back to `LookSpec::data()` on a fresh
        // non-AO world or `LookSpec { sky: true, ..LookSpec::data() }` vs `LookSpec::data()` on the
        // same renderer restores the exact data-look bytes!
        let sky_only_view =
            ViewSpec { look: Some(LookSpec { sky: true, ..LookSpec::data() }), ..base_view.clone() };
        let rgba_data_before = render_world(&gpu, &renderer_data, &scene, Some(&wf), &view_data);
        let rgba_sky = render_world(&gpu, &renderer_data, &scene, Some(&wf), &sky_only_view);
        assert!(
            renderer_data.sky_gpu().lock().unwrap().has_atmosphere_luts(),
            "{label}: shaded sky look must allocate AtmosphereGpu LUTs on demand"
        );
        let changed_bg = rgba_sky
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba_data_before.as_chunks::<4>().0.iter())
            .filter(|(s, d)| max_channel_diff([s[0], s[1], s[2]], [d[0], d[1], d[2]]) > 8)
            .count();
        assert!(
            changed_bg >= 1_000,
            "{label} SKY-1 control: sky: true must alter >= 1000 background pixels by > 8 codes, got {changed_bg}"
        );

        // Returning to `LookSpec::data()` on the very same `Renderer` (with `AtmosphereGpu` now
        // resident in VRAM) produces byte-identical PNG bytes to the fresh data-only render!
        let png_data_after = render_world_png(&gpu, &renderer_data, &scene, Some(&wf), &view_data);
        assert_eq!(
            png_data_after, png_data,
            "{label}: data-look PNG after a sky draw must match fresh data-only PNG byte for byte"
        );
    }
}

#[test]
fn gpu_sky3_atmosphere_and_analytic_sky_match_cpu_f32_twin_within_two_srgb_codes() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let scene = empty_sky_scene();
    let sun = Daylight::BEAUTY.sun_direction;

    // Pre-build CPU `f32` `SkyViewLut` twin once for `Sky::default()` (`Atmosphere::clear_50km()`).
    let default_sky = Sky::default();
    let luts = AtmosphereLuts::build(&default_sky.atmosphere, &Default::default(), sun);

    let mut views = Vec::new();
    // 1. Perspective views looking South (horizon + elevation sweep), East (cross-sun azimuth
    //    sweep), Bottom (straight up at zenith pole `[0, 0, +1]`), and pitched up toward the sun.
    // Scope out `post` (bloom, TASK-S21-21) so `SKY-3` checks the raw sky dome pixels against the CPU twin.
    let sky_beauty = LookSpec { post: None, ..LookSpec::beauty() };
    for named in [NamedView::South, NamedView::East, NamedView::Bottom] {
        let mut v = ViewSpec::framing(&scene, named, Projection::Perspective, DrawStyle::Shaded);
        v.look = Some(sky_beauty);
        views.push((format!("persp-{named:?}-beauty"), v, true));
    }
    let mut sunward = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    sunward.yaw = 220.0;
    sunward.pitch = -30.0; // looking 30 deg above the horizon toward the SW sun
    sunward.look = Some(sky_beauty);
    views.push(("persp-sunward-beauty".to_owned(), sunward.clone(), true));

    // Un-tonemapped `sky`-only custom look (`daylight: false, sky: true`).
    let mut raw_sky_view = sunward;
    raw_sky_view.look = Some(LookSpec { sky: true, ..LookSpec::data() });
    views.push(("persp-sunward-untoned".to_owned(), raw_sky_view, false));

    // 2. Orthographic view (parallel rays along `camera.forward`).
    let mut ortho_east =
        ViewSpec::framing(&scene, NamedView::East, Projection::Orthographic, DrawStyle::Shaded);
    ortho_east.look = Some(sky_beauty);
    views.push(("ortho-east-beauty".to_owned(), ortho_east, true));

    for samples in [1_u32, 4_u32] {
        let renderer = Renderer::with_samples(&gpu, samples);
        for mode in [SkyMode::Atmosphere, SkyMode::Analytic] {
            {
                let mut sg = renderer.sky_gpu().lock().unwrap();
                sg.sky = Sky { mode, ..Sky::default() };
            }

            let mut worst_overall = 0_u8;
            for (v_label, view, tone_map) in &views {
                let rgba1 = render_world(&gpu, &renderer, &scene, None, view);
                let rgba2 = render_world(&gpu, &renderer, &scene, None, view);
                assert_eq!(
                    rgba1, rgba2,
                    "samples={samples} {mode:?} {v_label}: two consecutive frames must be byte-identical"
                );

                let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);
                let cam = Camera::for_scene(view, aspect, &scene, true);
                let sky_cfg = renderer.sky_gpu().lock().unwrap().sky;
                let obs_h = sky_cfg.observer_height_m(&scene, &cam);
                assert_eq!(obs_h, DEFAULT_OBSERVER_HEIGHT_M);
                let sky_cam = SkyCamera::of(&cam, SIZE, obs_h);

                // Check a dense 16 x 9 grid plus the 4 exact corners and centre pixel.
                let mut coords: Vec<(u32, u32)> = vec![
                    (0, 0),
                    (SIZE[0] - 1, 0),
                    (0, SIZE[1] - 1),
                    (SIZE[0] - 1, SIZE[1] - 1),
                    (SIZE[0] / 2, SIZE[1] / 2),
                ];
                for gy in 0..9 {
                    for gx in 0..16 {
                        coords.push((gx * 20 + 10, gy * 20 + 10));
                    }
                }

                for (px, py) in coords {
                    let got = pixel_rgb(&rgba1, SIZE[0], px, py);
                    let ray = sky_cam.pixel_ray(px, py);
                    let want_lin = sky_cfg.sample_finished(Some(&luts.sky_view), obs_h, ray, sun, *tone_map);
                    let want = encode_srgb8_rgb(want_lin);
                    let diff = max_channel_diff(got, want);
                    worst_overall = worst_overall.max(diff);
                    assert!(
                        diff <= 2,
                        "SKY-3 failed (samples={samples}, {mode:?}, {v_label}, px=({px},{py}), ray={ray:?}): \
                         GPU {got:?} vs CPU twin {want:?} (diff={diff} > 2)"
                    );
                }
            }
            eprintln!("SKY-3 parity (samples={samples}, {mode:?}): worst sRGB diff = {worst_overall} / 255");
        }
    }

    // Failing controls for SKY-3:
    let renderer = Renderer::new(&gpu);
    let mut ctrl_view =
        ViewSpec::framing(&scene, NamedView::North, Projection::Perspective, DrawStyle::Shaded);
    ctrl_view.look = Some(sky_beauty);
    let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);
    let cam = Camera::for_scene(&ctrl_view, aspect, &scene, true);
    let sky_cam = SkyCamera::of(&cam, SIZE, DEFAULT_OBSERVER_HEIGHT_M);

    // Control (i): planting `fault = 1` (mirroring horizontal `sx`) breaks the <= 2 sRGB bound on
    // off-centre pixels (`North` view has West/solar side on the left and East/anti-solar on the right).
    for mode in [SkyMode::Atmosphere, SkyMode::Analytic] {
        {
            let mut sg = renderer.sky_gpu().lock().unwrap();
            sg.sky = Sky { mode, fault: 1, ..Sky::default() };
        }
        let faulty_rgba = render_world(&gpu, &renderer, &scene, None, &ctrl_view);
        let got_left = pixel_rgb(&faulty_rgba, SIZE[0], 16, SIZE[1] / 2 - 20);
        let true_cfg = Sky { mode, fault: 0, ..Sky::default() };
        let want_left = encode_srgb8_rgb(true_cfg.sample_finished(
            Some(&luts.sky_view),
            DEFAULT_OBSERVER_HEIGHT_M,
            sky_cam.pixel_ray(16, SIZE[1] / 2 - 20),
            sun,
            true,
        ));
        let err = max_channel_diff(got_left, want_left);
        assert!(
            err > 2,
            "SKY-3 control (i) ({mode:?}): fault=1 must break 2 sRGB codes on off-axis pixel, got {got_left:?} vs {want_left:?} (err={err})"
        );
    }

    // Control (ii): `sky: false` clears to flat background instead of the sky dome and breaks 2 codes.
    {
        let mut sg = renderer.sky_gpu().lock().unwrap();
        sg.sky = Sky::default();
    }
    let no_sky_view = ViewSpec { look: Some(LookSpec { sky: false, ..sky_beauty }), ..ctrl_view };
    let no_sky_rgba = render_world(&gpu, &renderer, &scene, None, &no_sky_view);
    let got_top = pixel_rgb(&no_sky_rgba, SIZE[0], SIZE[0] / 2, 8);
    let want_top = encode_srgb8_rgb(default_sky.sample_finished(
        Some(&luts.sky_view),
        DEFAULT_OBSERVER_HEIGHT_M,
        sky_cam.pixel_ray(SIZE[0] / 2, 8),
        sun,
        true,
    ));
    assert!(
        max_channel_diff(got_top, want_top) > 20,
        "SKY-3 control (ii): sky: false must diverge from sky dome by > 20 sRGB codes ({got_top:?} vs {want_top:?})"
    );
}

#[test]
fn gpu_sky3_opaque_foreground_and_msaa_silhouettes_preserve_geometry_and_zero_sky_depth() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let scene = empty_sky_scene();
    let world = cube_frame();

    let sky_only_beauty = LookSpec { post: None, ..LookSpec::beauty() };
    let mut view_with_sky =
        ViewSpec::framing(&SceneSpec::room(), NamedView::East, Projection::Perspective, DrawStyle::Shaded);
    view_with_sky.target = [4.0, 4.0, 4.0];
    view_with_sky.distance = 22.0;
    view_with_sky.look = Some(sky_only_beauty);

    let view_no_sky =
        ViewSpec { look: Some(LookSpec { sky: false, ..sky_only_beauty }), ..view_with_sky.clone() };

    let rgba_sky = render_world(&gpu, &renderer, &scene, Some(&world), &view_with_sky);
    let rgba_no_sky = render_world(&gpu, &renderer, &scene, Some(&world), &view_no_sky);
    let depth_sky = renderer
        .render_depth(
            &gpu,
            Frame {
                scene: &scene,
                view: &view_with_sky,
                highlight: None,
                time: Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&world),
                lod: None,
            },
            SIZE,
        )
        .expect("render_depth");

    // 1. Interior opaque cube pixels (`depth > 0` away from silhouette) are byte-for-byte identical!
    let mut interior_checked = 0_usize;
    for y in (SIZE[1] / 2 - 20)..=(SIZE[1] / 2 + 20) {
        for x in (SIZE[0] / 2 - 20)..=(SIZE[0] / 2 + 20) {
            let d = depth_sky[(y * SIZE[0] + x) as usize];
            assert!(d > 0.0, "cube centre pixel ({x},{y}) must have Reversed-Z depth > 0, got {d}");
            assert_eq!(
                pixel_rgb(&rgba_sky, SIZE[0], x, y),
                pixel_rgb(&rgba_no_sky, SIZE[0], x, y),
                "opaque foreground pixel ({x},{y}) must be byte-for-byte untouched by the sky pass"
            );
            interior_checked += 1;
        }
    }
    assert!(interior_checked >= 1_600);

    // 2. Uncovered sky corners keep `resolved_depth == 0.0` (`depth_write_enabled = false`) and
    //    differ from the flat `Daylight.horizon` clear.
    for (sx, sy) in [(8_u32, 8_u32), (SIZE[0] - 8, 8), (8, SIZE[1] - 8), (SIZE[0] - 8, SIZE[1] - 8)] {
        let d = depth_sky[(sy * SIZE[0] + sx) as usize];
        assert_eq!(d, 0.0, "uncovered sky pixel ({sx},{sy}) must retain Reversed-Z depth 0.0");
        assert_ne!(
            pixel_rgb(&rgba_sky, SIZE[0], sx, sy),
            pixel_rgb(&rgba_no_sky, SIZE[0], sx, sy),
            "uncovered sky pixel ({sx},{sy}) must draw the sky dome instead of flat horizon"
        );
    }

    // 3. Scan across the cube's top horizontal edge at `x = SIZE[0] / 2` to verify that any 4x-MSAA
    //    partially covered silhouette pixel lies strictly inside the channel interval bounded by
    //    the adjacent lit top/east cube pixels and the adjacent sky pixel (zero clear-colour halo).
    let mid_x = SIZE[0] / 2;
    let face_px = pixel_rgb(&rgba_sky, SIZE[0], mid_x, SIZE[1] / 2);
    let top_sky_px = pixel_rgb(&rgba_sky, SIZE[0], mid_x, 4);
    assert_ne!(face_px, top_sky_px);
    for y in 4..(SIZE[1] / 2) {
        let prev = pixel_rgb(&rgba_sky, SIZE[0], mid_x, y - 1);
        let curr = pixel_rgb(&rgba_sky, SIZE[0], mid_x, y);
        let next = pixel_rgb(&rgba_sky, SIZE[0], mid_x, y + 1);
        let d_curr = depth_sky[(y * SIZE[0] + mid_x) as usize];
        let d_next = depth_sky[((y + 1) * SIZE[0] + mid_x) as usize];
        if d_curr == 0.0 && d_next > 0.0 {
            // Boundary transition row: `curr` (if partially covered, its min-resolved depth is 0.0)
            // must lie within +/- 2 sRGB codes of the interval between `prev` (sky) and `next` (cube).
            for c in 0..3 {
                let lo = prev[c].min(next[c]).saturating_sub(2);
                let hi = prev[c].max(next[c]).saturating_add(2);
                assert!(
                    (lo..=hi).contains(&curr[c]),
                    "MSAA silhouette halo at ({mid_x},{y}) ch {c}: curr={curr:?} outside prev={prev:?}..next={next:?}"
                );
            }
        }
    }
}
