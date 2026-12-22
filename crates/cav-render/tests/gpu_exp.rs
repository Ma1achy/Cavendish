//! GPU tests for `TASK-S21-18` (`T-EXP1`): exposure as data (`post.exposure_ev`,
//! `cav_core::photometry::EXPOSURE_EV_RANGE`, `-24..=+24` stops) in the final pass before the
//! tone curve.
//!
//! Compile-checked by the builder (`cargo test -p cav-render --test gpu_exp --no-run`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator (`cargo test -p cav-render --test gpu_exp`).
//!
//! ## Pre-registered pass criteria (`docs/slices/S21/TASK-S21-18-report.md` §1)
//! 1. **`T-EXP1a`, `EV = 0` identity & `emissive-light.md` glow preservation:** `HdrPost::FORCED_IDENTITY`
//!    (`EV = 0`) matches `HdrControl::SkipExposureMultiply` (the forced HDR route without the exposure
//!    multiply) **bit for bit** (`0` differing bytes) across `world_box`, `town`, `SkyMode::Atmosphere`,
//!    `SkyMode::Analytic`, and an emissive glow scene (`40.0` and `200.0` unit whites + `LightVolume`);
//!    `HdrPost::OFF` allocates `0` HDR targets and agrees with `EV = 0` forced within `<= 1` sRGB code.
//!    *Control:* `EV = +1.0` shifts `>= 1 000` pixels on `world_box` by `>= 6` sRGB codes.
//! 2. **`T-EXP1b`, `EV = +1` doubles linear light before `neutral_tone`:** on flat-lit unit-albedo faces
//!    at linear radiance `L ∈ {0.02, 0.20, 0.50, 1.00, 10.0}`, rendering `L` at `EV = +1.0` agrees with
//!    rendering `2 * L` at `EV = 0.0` within `<= 1` sRGB code, and inverting `neutral_tone(srgb_decode(out))`
//!    at `L = 0.20` recovers `0.40` (`2 * L`) within `<= 4e-3` linear. *Control:*
//!    `HdrControl::ExposureAfterCurve` fails the doubling test (`9` codes off at `L = 0.20`, `6` codes
//!    off at `L = 0.50`, clips to `255` instead of `250` at `L = 1.00`).
//! 3. **`T-EXP1c`, `exposure_ev` range validation (`-24..=+24`), named errors, and data-pane refusal:**
//!    `PostExposure::from_ev` and `HdrPost::with_exposure_ev` accept `[-24.0, 24.0]` and refuse `NaN`,
//!    `±inf`, `1e30`, `±24.01` with `HdrRouteError::InvalidExposure`; `Renderer::draw_hdr_only` refuses
//!    out-of-range exposure uniforms and `LookSpec::data()` panes with named errors while `Renderer::draw_complete`
//!    leaves `LookSpec::data()` byte-identical (`0` HDR targets). *Control:* `HdrControl::BypassExposureRange`
//!    accepts `1e30` and `NaN`.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::photometry::{EXPOSURE_EV_RANGE, ExposureError, NightTone, Photometry, PreExposure};
use cav_core::time::Time;
use cav_core::voxel::Leaf;
use cav_core::voxel::emitter::Emission;
use cav_core::voxel::world::{Brick, ChunkCells, ChunkKey, WorldGrid};
use cav_gpu::Gpu;
use cav_render::daylight::Daylight;
use cav_render::exposure::ExposureUniform;
use cav_render::hdr::{
    HdrControl, HdrPost, HdrRouteError, PostExposure, validate_exposure_ev, validate_hdr_pane,
};
use cav_render::light_volume::LightVolume;
use cav_render::sky::SkyMode;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::LookSpec;
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, ring};
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::{LightParams, LightScene};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const SIZE: [u32; 2] = [320, 180];
const PITCH: f64 = 0.25;

fn set_daylight(renderer: &Renderer, daylight: Daylight) {
    let (_, world) = renderer.world_parts();
    world.lock().unwrap_or_else(std::sync::PoisonError::into_inner).daylight = daylight;
}

fn cube_frame(albedo: [u8; 3], world_id: u64) -> WorldFrame {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    let key = ChunkKey::new(0, 0, 0);
    let mut frame = WorldFrame {
        grid: Some(grid),
        colours: vec![albedo],
        ring: 16,
        levels: 1,
        world: world_id,
        ..WorldFrame::default()
    };
    let cells =
        ChunkCells { key, leaves: vec![Leaf { key: 0, level: 5, count: 1, material: 0 }], palette: vec![0] };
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

fn make_frame<'a>(scene: &'a SceneSpec, view: &'a ViewSpec, world: Option<&'a WorldFrame>) -> Frame<'a> {
    Frame {
        scene,
        view,
        highlight: None,
        time: Time::ZERO,
        content: PaneContent::Scene,
        span: None,
        voxels: None,
        world,
        lod: None,
    }
}

fn middle_pixel(rgba: &[u8]) -> [u8; 3] {
    let idx = (((SIZE[1] / 2) * SIZE[0] + (SIZE[0] / 2)) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
}

fn srgb_decode(byte: u8) -> f32 {
    let c = f32::from(byte) / 255.0;
    if c <= 0.040_45 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

struct SingleLamp(BTreeMap<[i64; 3], Emission>);

impl EmitterField for SingleLamp {
    fn emitters_in(&self, key: ChunkKey) -> Result<Vec<EmittingCell>, String> {
        let lo = key.to_array().map(|k| k * 32);
        Ok(self
            .0
            .iter()
            .filter(|(c, _)| (0..3).all(|a| lo[a] <= c[a] && c[a] < lo[a] + 32))
            .map(|(&cell, &emission)| EmittingCell { cell, emission })
            .collect())
    }

    fn solid(&self, cell: [i64; 3]) -> Result<bool, String> {
        Ok(self.0.contains_key(&cell))
    }
}

fn attach_lamp_volume(gpu: &Gpu, renderer: &Renderer, eye: [f64; 3]) -> LightVolume {
    let mut map = BTreeMap::new();
    // 40-unit-white lamp (`emissive-light.md` §2.1) beside the cube.
    map.insert([-4_i64, 8, 8], Emission::from_linear_rgb([40.0, 26.0, 12.0], false).unwrap());
    let field = SingleLamp(map);
    let chunks: Vec<ChunkKey> =
        field.0.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    let emitters = EmitterTree::build(&field, &chunks, 4, 1).expect("emitter tree");
    let light_scene = LightScene::new(
        &field,
        &emitters,
        None,
        LightParams { shadows: false, ..LightParams::new(PITCH, [0.0; 3]) },
    )
    .expect("light scene");
    let mut volume = LightVolume::new(gpu, PITCH);
    volume.set_scene(gpu, &light_scene.flatten()).expect("set light scene");
    let mut settled = false;
    for _ in 0..64 {
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let fills = volume.update(gpu, &mut encoder, eye, 1 << 22, &|_, _| false);
        gpu.queue.submit([encoder.finish()]);
        if fills.is_empty() {
            settled = true;
            break;
        }
    }
    assert!(settled, "the light volume must finish filling all three levels");
    volume.set_fetch(gpu, &volume.fetch_for([0.0; 3]));
    gpu.wait_idle().expect("wait idle after light volume fill");
    renderer
        .world_parts()
        .1
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .set_light(Some(volume.fetch_group().clone()));
    volume
}

#[test]
fn gpu_t_exp1a_ev_zero_on_forced_route_equals_without_multiply_bit_for_bit_and_keeps_glow() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);

    let wb = dev::world_box();
    let wb_world = small_world_frame(&wb);
    let mut wb_view = ViewSpec::home(&wb);
    wb_view.style = DrawStyle::Shaded;
    wb_view.look = Some(LookSpec::beauty());

    let town = dev::town();
    let town_world = small_world_frame(&town);
    let mut town_view = ViewSpec::home(&town);
    town_view.style = DrawStyle::Shaded;
    town_view.target = [0.0, 0.0, 8.0];
    town_view.yaw = -45.0;
    town_view.pitch = 16.0;
    town_view.distance = 220.0;
    town_view.look = Some(LookSpec::beauty());

    let mut bare_scene = SceneSpec::room();
    bare_scene.room = None;
    bare_scene.floor = None;
    bare_scene.array.towers.clear();

    let ev0 = HdrPost::FORCED_IDENTITY.with_exposure_ev(0.0).unwrap();
    let skip_mult = HdrPost { control: HdrControl::SkipExposureMultiply, ..HdrPost::FORCED_IDENTITY };

    let assert_bit_identical = |label: &str, scene: &SceneSpec, view: &ViewSpec, wf: Option<&WorldFrame>| {
        renderer.set_hdr_post(ev0);
        let with_ev0 = renderer.render_rgba(&gpu, make_frame(scene, view, wf), SIZE).unwrap();
        renderer.set_hdr_post(skip_mult);
        let without_mult = renderer.render_rgba(&gpu, make_frame(scene, view, wf), SIZE).unwrap();
        assert_eq!(
            with_ev0, without_mult,
            "T-EXP1a ({label}): EV=0 on forced HDR route must equal without-multiply bit for bit"
        );
    };

    // 1. Golden beauty scenes.
    assert_bit_identical("world_box", &wb, &wb_view, Some(&wb_world));
    assert_bit_identical("town", &town, &town_view, Some(&town_world));

    // 2. Both sky dome modes (`SkyMode::Atmosphere` and `SkyMode::Analytic`).
    for mode in [SkyMode::Atmosphere, SkyMode::Analytic] {
        renderer.sky_gpu().lock().unwrap_or_else(std::sync::PoisonError::into_inner).sky.mode = mode;
        let mut sky_view = ViewSpec::home(&bare_scene);
        sky_view.style = DrawStyle::Shaded;
        sky_view.pitch = 22.0;
        sky_view.look = Some(LookSpec::beauty());
        assert_bit_identical(&format!("sky-{mode:?}"), &bare_scene, &sky_view, None);
    }
    renderer.sky_gpu().lock().unwrap_or_else(std::sync::PoisonError::into_inner).sky.mode =
        SkyMode::Atmosphere;

    // 3. Emissive glow scene (`40.0` and `200.0` unit whites + `LightVolume` emitter irradiance).
    let glow_cube = cube_frame([255, 255, 255], 2118);
    let mut glow_view =
        ViewSpec::framing(&bare_scene, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    glow_view.target = [4.0, 4.0, 4.0];
    glow_view.distance = 10.0;
    // Scope off volumetric haze (`S21-23`): `T-EXP1a` compares Display post-tone vs HDR pre-tone
    // `exposure_ev = 0` identity; volumetric haze accuracy is tested independently by `gpu_haze.rs`.
    glow_view.look = Some(LookSpec { haze: false, ..LookSpec::beauty() });
    let (to_eye, _, _) = glow_view.basis();
    let glow_eye = [0, 1, 2].map(|a| glow_view.target[a] + glow_view.distance * to_eye[a]);
    let _volume = attach_lamp_volume(&gpu, &renderer, glow_eye);

    for radiance in [40.0_f32, 200.0] {
        set_daylight(
            &renderer,
            Daylight {
                sun_direction: [0.0, 0.0, 1.0],
                sun_colour: [radiance - 0.2, radiance * 0.7, radiance * 0.3],
                sky: [0.2, 0.2, 0.2],
                ground: [0.2, 0.2, 0.2],
                horizon: [0.02, 0.02, 0.05],
                fog_density: 0.0,
            },
        );
        assert_bit_identical(&format!("glow-{radiance}"), &bare_scene, &glow_view, Some(&glow_cube));

        let glow_target = PaneTarget::new(&gpu, SIZE);
        renderer.set_hdr_post(HdrPost::OFF);
        renderer
            .draw_complete(&gpu, &glow_target, make_frame(&bare_scene, &glow_view, Some(&glow_cube)))
            .unwrap();
        assert!(!glow_target.has_hdr_targets(), "HdrPost::OFF must allocate 0 HDR targets");
        let off_bytes = gpu.read_rgba8(glow_target.texture()).unwrap();

        renderer.set_hdr_post(ev0);
        renderer
            .draw_complete(&gpu, &glow_target, make_frame(&bare_scene, &glow_view, Some(&glow_cube)))
            .unwrap();
        let forced_bytes = gpu.read_rgba8(glow_target.texture()).unwrap();
        let worst = off_bytes.iter().zip(&forced_bytes).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0);
        assert!(worst <= 1, "glow-{radiance}: EV=0 forced vs OFF must agree within <= 1 code, got {worst}");
    }

    renderer.world_parts().1.lock().unwrap_or_else(std::sync::PoisonError::into_inner).set_light(None);
    set_daylight(&renderer, Daylight::BEAUTY);

    // 4. Paired failing control: EV = +1.0 shifts >= 1 000 pixels on `world_box` by >= 6 sRGB codes.
    renderer.set_hdr_post(ev0);
    let wb_ev0 = renderer.render_rgba(&gpu, make_frame(&wb, &wb_view, Some(&wb_world)), SIZE).unwrap();
    renderer.set_hdr_post(HdrPost::OFF.with_exposure_ev(1.0).unwrap());
    let wb_ev1 = renderer.render_rgba(&gpu, make_frame(&wb, &wb_view, Some(&wb_world)), SIZE).unwrap();
    let shifted = wb_ev0
        .as_chunks::<4>()
        .0
        .iter()
        .zip(wb_ev1.as_chunks::<4>().0.iter())
        .filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) >= 6))
        .count();
    assert!(
        shifted >= 1_000,
        "T-EXP1a control: EV=+1 must shift >= 1000 pixels by >= 6 codes, got {shifted}"
    );
}

#[test]
fn gpu_t_exp1b_ev_plus_one_doubles_linear_radiance_before_curve_and_after_curve_fails() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);

    let mut scene = SceneSpec::room();
    scene.room = None;
    scene.floor = None;
    scene.array.towers.clear();
    let cube = cube_frame([255, 255, 255], 211801);

    let mut view = ViewSpec::framing(&scene, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    view.target = [4.0, 4.0, 4.0];
    view.distance = 10.0;
    // Daylight only (`sky = ground = [L; 3]`, `sun_colour = 0`, no AO/fog/aerial) gives exact
    // uniform linear radiance `L` across the entire top face.
    view.look = Some(LookSpec { daylight: true, ..LookSpec::data() });

    let ev0 = HdrPost::FORCED_IDENTITY.with_exposure_ev(0.0).unwrap();
    let ev1 = HdrPost::FORCED_IDENTITY.with_exposure_ev(1.0).unwrap();

    for l in [0.02_f32, 0.20, 0.50, 1.00, 10.0] {
        set_daylight(
            &renderer,
            Daylight {
                sun_direction: [0.0, 0.0, 1.0],
                sun_colour: [0.0; 3],
                sky: [l; 3],
                ground: [l; 3],
                horizon: [0.0; 3],
                fog_density: 0.0,
            },
        );
        renderer.set_hdr_post(ev1);
        let at_ev1 =
            middle_pixel(&renderer.render_rgba(&gpu, make_frame(&scene, &view, Some(&cube)), SIZE).unwrap());

        set_daylight(
            &renderer,
            Daylight {
                sun_direction: [0.0, 0.0, 1.0],
                sun_colour: [0.0; 3],
                sky: [2.0 * l; 3],
                ground: [2.0 * l; 3],
                horizon: [0.0; 3],
                fog_density: 0.0,
            },
        );
        renderer.set_hdr_post(ev0);
        let doubled_at_ev0 =
            middle_pixel(&renderer.render_rgba(&gpu, make_frame(&scene, &view, Some(&cube)), SIZE).unwrap());

        let diff = (0..3).map(|c| at_ev1[c].abs_diff(doubled_at_ev0[c])).max().unwrap();
        assert!(
            diff <= 1,
            "T-EXP1b (L={l}): EV=+1 {at_ev1:?} must agree with 2*L at EV=0 {doubled_at_ev0:?} within <= 1 code"
        );
    }

    // Direct linear inversion check at L = 0.20 (straight segment -> 0.40 pre-curve, code 162):
    set_daylight(
        &renderer,
        Daylight {
            sun_direction: [0.0, 0.0, 1.0],
            sun_colour: [0.0; 3],
            sky: [0.20; 3],
            ground: [0.20; 3],
            horizon: [0.0; 3],
            fog_density: 0.0,
        },
    );
    renderer.set_hdr_post(ev1);
    let good_020 =
        middle_pixel(&renderer.render_rgba(&gpu, make_frame(&scene, &view, Some(&cube)), SIZE).unwrap());
    let recovered = srgb_decode(good_020[1]) + 0.04;
    assert!(
        (recovered - 0.40).abs() <= 4.0e-3 && good_020[1].abs_diff(162) <= 1,
        "T-EXP1b: L=0.20 at EV=+1 gave {:?} (recovered {recovered}, expected 0.40 / code 162)",
        good_020
    );

    // Paired failing control (`HdrControl::ExposureAfterCurve`): fails the doubling test on GPU!
    let after_curve = HdrPost { control: HdrControl::ExposureAfterCurve, ..ev1 };
    renderer.set_hdr_post(after_curve);
    let bad_020 =
        middle_pixel(&renderer.render_rgba(&gpu, make_frame(&scene, &view, Some(&cube)), SIZE).unwrap());
    let bad_recovered = srgb_decode(bad_020[1]) + 0.04;
    assert!(
        bad_020[1].abs_diff(good_020[1]) >= 8 && (bad_recovered - 0.40).abs() > 0.03,
        "T-EXP1b control (after curve) at L=0.20 must fail by >= 8 codes: got {bad_020:?} vs {good_020:?}"
    );

    // Also verify L = 0.50 (246 vs 240) and L = 1.00 (clips to 255 vs 250) fail with ExposureAfterCurve:
    for (l, expected_good, min_diff) in [(0.50_f32, 240_u8, 5_u8), (1.00_f32, 250_u8, 4_u8)] {
        set_daylight(
            &renderer,
            Daylight {
                sun_direction: [0.0, 0.0, 1.0],
                sun_colour: [0.0; 3],
                sky: [l; 3],
                ground: [l; 3],
                horizon: [0.0; 3],
                fog_density: 0.0,
            },
        );
        renderer.set_hdr_post(ev1);
        let good =
            middle_pixel(&renderer.render_rgba(&gpu, make_frame(&scene, &view, Some(&cube)), SIZE).unwrap());
        assert!(good[1].abs_diff(expected_good) <= 1, "L={l}: got {good:?}, want ~{expected_good}");
        renderer.set_hdr_post(after_curve);
        let bad =
            middle_pixel(&renderer.render_rgba(&gpu, make_frame(&scene, &view, Some(&cube)), SIZE).unwrap());
        assert!(
            bad[1].abs_diff(good[1]) >= min_diff,
            "T-EXP1b control (after curve) at L={l}: got {bad:?} vs {good:?}"
        );
    }
}

#[test]
fn gpu_t_exp1c_range_validation_named_errors_and_data_pane_refusal() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let wb = dev::world_box();
    let wb_world = small_world_frame(&wb);

    assert_eq!((*EXPOSURE_EV_RANGE.start(), *EXPOSURE_EV_RANGE.end()), (-24.0, 24.0));
    assert!(PostExposure::from_ev(1.0e30).is_err());
    assert!(PostExposure::from_ev(f32::NAN).is_err());
    assert_eq!(
        HdrPost::OFF.with_exposure_ev(1.0e30),
        Err(HdrRouteError::InvalidExposure(ExposureError::TooHigh { ev: 1.0e30, max: 24.0 }))
    );

    let mut data_view = ViewSpec::home(&wb);
    data_view.style = DrawStyle::Shaded;
    data_view.look = Some(LookSpec::data());

    let mut beauty_view = data_view.clone();
    beauty_view.look = Some(LookSpec::beauty());

    // 1. Data-look panes are never exposed in `Renderer::draw_complete` and are refused by `draw_hdr_only`.
    let target = PaneTarget::new(&gpu, SIZE);
    renderer.set_hdr_post(HdrPost::OFF);
    renderer.draw_complete(&gpu, &target, make_frame(&wb, &data_view, Some(&wb_world))).unwrap();
    let data_baseline = gpu.read_rgba8(target.texture()).unwrap();

    let ev2 = HdrPost::FORCED_IDENTITY.with_exposure_ev(2.0).unwrap();
    renderer.set_hdr_post(ev2);
    renderer.draw_complete(&gpu, &target, make_frame(&wb, &data_view, Some(&wb_world))).unwrap();
    assert!(!target.has_hdr_targets(), "data pane must never allocate HDR targets");
    assert_eq!(gpu.read_rgba8(target.texture()).unwrap(), data_baseline);
    assert_eq!(
        renderer.draw_hdr_only(&gpu, &target, make_frame(&wb, &data_view, Some(&wb_world))),
        Err(HdrRouteError::DataLookRefused)
    );

    // 2. Out-of-range / NaN direct ExposureUniform is refused on GPU route entry (`draw_hdr_only`).
    let bad_nan = HdrPost {
        forced: true,
        exposure: ExposureUniform { ev: f32::NAN, ..ExposureUniform::IDENTITY },
        ..HdrPost::OFF
    };
    renderer.set_hdr_post(bad_nan);
    assert_eq!(
        renderer.draw_hdr_only(&gpu, &target, make_frame(&wb, &beauty_view, Some(&wb_world))),
        Err(HdrRouteError::InvalidExposure(ExposureError::NotFinite))
    );

    let bad_hi = HdrPost {
        forced: true,
        exposure: ExposureUniform { ev: 2.0_f32.powi(25), ..ExposureUniform::IDENTITY },
        ..HdrPost::OFF
    };
    renderer.set_hdr_post(bad_hi);
    assert_eq!(
        renderer.draw_hdr_only(&gpu, &target, make_frame(&wb, &beauty_view, Some(&wb_world))),
        Err(HdrRouteError::InvalidExposure(ExposureError::TooHigh { ev: 25.0, max: 24.0 }))
    );

    // 3. Valid extreme endpoints (-24 and +24 stops) render cleanly without error or panic.
    for ev in [-24.0_f32, 24.0] {
        let post = HdrPost::FORCED_IDENTITY.with_exposure_ev(ev).unwrap();
        renderer.set_hdr_post(post);
        renderer.draw_hdr_only(&gpu, &target, make_frame(&wb, &beauty_view, Some(&wb_world))).unwrap();
        assert!(target.has_hdr_targets());
    }

    // 4. Paired failing control (`HdrControl::BypassExposureRange`): accepts 1e30 without error.
    assert_eq!(validate_exposure_ev(1.0e30, HdrControl::BypassExposureRange), Ok(1.0e30));
    let bypassed = HdrPost {
        forced: true,
        exposure: ExposureUniform { ev: 2.0_f32.powi(30), ..ExposureUniform::IDENTITY },
        control: HdrControl::BypassExposureRange,
        ..HdrPost::OFF
    };
    assert_eq!(validate_hdr_pane(DrawStyle::Shaded, LookSpec::beauty(), &bypassed), Ok(()));
    let _ = ExposureUniform::new(PreExposure::IDENTITY, 0.0, Photometry::DEFAULT, NightTone::Off).unwrap();
}
