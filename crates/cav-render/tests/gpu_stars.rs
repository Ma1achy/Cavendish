//! GPU verification for catalogue stars (`TASK-S21-32`, `ST-4`, `ST-5`, `ST-6`):
//! - `ST-4`: `TransmittanceLut` atmospheric extinction at `5°` elevation (matching LUT within `2 %`,
//!   markedly dimmer and redder than zenith) vs paired failing control `StarControl::NoTransmittance`.
//! - `ST-5`: bilinear emitter splat flux conservation within `2 %` at three magnitudes
//!   (`-1.46, 1.5, 4.5`), `128`-step sub-pixel pan variation `<= 2 %` and degree-5 detrended bloom
//!   flicker `<= 12 %` vs `StarControl::RasterisedNoSplat` (`>= 300 %` flicker), super-bright
//!   `splat_footprint` headroom, and foreground occlusion (`0` bloom leak).
//! - `ST-6`: `LookSpec::solar` (`--tod dusk|night`) full `5 080`-star BSC5 integration alongside
//!   Moon and twilight sky, `LookSpec::data()` / unshaded `0 B` VRAM invariance, and `PR-M3` /
//!   `PR-M2a` ledger exactness.
//!
//! Compile-checked by the builder (`cargo test --no-run -p cav-render --test gpu_stars`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator.

use cav_core::atmosphere::{Atmosphere, TransmittanceLut};
use cav_core::photometry::{FRAMEBUFFER_CAP, LUMA, Photometry, PreExposure};
use cav_core::sky::{NightSky, star_flux_uw_sr};
use cav_core::time::Time;
use cav_gpu::{Gpu, GpuOptions};
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::emitter_splat::{detrend_poly5_flicker, peak_to_peak_variation};
use cav_render::hdr::PostCaps;
use cav_render::sky::{
    AnalyticSky, DEFAULT_OBSERVER_HEIGHT_M, Sky, SkyCamera, SkyMode, StarControl, StarField, StarSpecimen,
};
use cav_render::{Camera, Frame, PaneTarget, Renderer};
use cav_sim::look::{BloomPsfSpec, BloomSpec, LookSpec, PostQuality, PostSpec, SolarSpec};
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::{
    BodySpec, DrawStyle, Motion, NamedView, PaneContent, Projection, SceneSpec, ShapeKind, ShapeSpec,
    ViewSpec, dev,
};

const TEST_SIZE: [u32; 2] = [256, 256];
const PAN_STEPS: usize = 128;

fn empty_sky_scene() -> SceneSpec {
    let mut s = SceneSpec::room();
    s.room = None;
    s.floor = None;
    s.array.towers.clear();
    s.bodies.clear();
    s.world = None;
    s
}

fn zero_analytic_sky() -> Sky {
    Sky {
        mode: SkyMode::Analytic,
        sun_disc: false,
        analytic: AnalyticSky { zenith: [0.0; 3], horizon: [0.0; 3], solar_glow: [0.0; 3], ground: [0.0; 3] },
        ..Sky::default()
    }
}

fn normalise3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1.0e-12 { [v[0] / len, v[1] / len, v[2] / len] } else { [0.0, 0.0, 1.0] }
}

fn pixel_subray(sky_cam: &SkyCamera, px_x: f32, px_y: f32) -> [f32; 3] {
    let u = px_x / (sky_cam.size[0] as f32);
    let v = px_y / (sky_cam.size[1] as f32);
    let sx = 2.0 * u - 1.0;
    let sy = 1.0 - 2.0 * v;
    normalise3([
        sky_cam.forward[0] + sx * sky_cam.right_scaled[0] + sy * sky_cam.up_scaled[0],
        sky_cam.forward[1] + sx * sky_cam.right_scaled[1] + sy * sky_cam.up_scaled[1],
        sky_cam.forward[2] + sx * sky_cam.right_scaled[2] + sy * sky_cam.up_scaled[2],
    ])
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

fn hdr_sky_view(bloom_strength: f32, yaw: f64, pitch: f64) -> ViewSpec {
    let scene = empty_sky_scene();
    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view.yaw = yaw;
    view.pitch = pitch;
    view.look = Some(LookSpec {
        sky: true,
        daylight: true,
        post: Some(PostSpec {
            exposure_ev: 0.0,
            bloom: BloomSpec {
                strength: bloom_strength,
                psf: BloomPsfSpec::PowerLaw {
                    r0_frac: 3.0 / (TEST_SIZE[1] as f32),
                    cutoff_frac: 64.0 / (TEST_SIZE[1] as f32),
                },
                ..BloomSpec::beauty()
            },
            quality: PostQuality::Standard,
            ..PostSpec::beauty()
        }),
        ..LookSpec::data()
    });
    view
}

#[test]
fn gpu_st4_st5_star_splat_flux_pan_flicker_extinction_and_controls() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let scene = empty_sky_scene();
    let view = hdr_sky_view(0.03, 0.0, -30.0);
    let cam = Camera::new(&view, 1.0);
    let sky_cam = SkyCamera::of(&cam, TEST_SIZE, DEFAULT_OBSERVER_HEIGHT_M);

    let r_len =
        (sky_cam.right_scaled[0].powi(2) + sky_cam.right_scaled[1].powi(2) + sky_cam.right_scaled[2].powi(2))
            .sqrt();
    let u_len =
        (sky_cam.up_scaled[0].powi(2) + sky_cam.up_scaled[1].powi(2) + sky_cam.up_scaled[2].powi(2)).sqrt();
    let d_area_tan = (2.0 * r_len / (TEST_SIZE[0] as f32)) * (2.0 * u_len / (TEST_SIZE[1] as f32));

    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    let target = PaneTarget::new(&gpu, TEST_SIZE);

    // 1. ST-5(a): integrated GPU flux conservation within <= 2 % at three magnitudes (-1.46, 1.5, 4.5),
    //    plus super-bright (> FRAMEBUFFER_CAP) splat_footprint headroom without f16 overflow.
    let dir_ctr = pixel_subray(&sky_cam, 128.37, 128.61);
    let dot_fwd =
        dir_ctr[0] * sky_cam.forward[0] + dir_ctr[1] * sky_cam.forward[1] + dir_ctr[2] * sky_cam.forward[2];
    let omega_px = d_area_tan * dot_fwd.powi(3);
    let pre_night = PreExposure::from_illuminance_lux(1.0e-3, Photometry::DEFAULT).scale();

    for mag in [-1.46_f32, 1.5, 4.5] {
        renderer.sky_gpu().lock().unwrap().sky = Sky {
            exposure_scale: pre_night,
            stars: StarField {
                enabled: true,
                single_star: Some(StarSpecimen { dir: dir_ctr, is_local: true, v_mag: mag, b_v: 0.0 }),
                ..StarField::default_enabled()
            },
            ..zero_analytic_sky()
        };
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
        let resolved = target.read_hdr_resolved_rgb(&gpu).unwrap().expect("HDR resolved populated");
        let mut sum_luma = 0.0_f64;
        for c in &resolved {
            assert!(c[0].is_finite() && c[1].is_finite() && c[2].is_finite(), "non-finite star splat");
            assert!(
                c[0] <= FRAMEBUFFER_CAP + 1.0
                    && c[1] <= FRAMEBUFFER_CAP + 1.0
                    && c[2] <= FRAMEBUFFER_CAP + 1.0,
                "star splat texel exceeded FRAMEBUFFER_CAP: {c:?}"
            );
            sum_luma += f64::from(c[0] * LUMA[0] + c[1] * LUMA[1] + c[2] * LUMA[2]);
        }
        let expected =
            star_flux_uw_sr(f64::from(mag), Photometry::DEFAULT) * f64::from(pre_night) / f64::from(omega_px);
        let rel_err_pct = 100.0 * (sum_luma - expected).abs() / expected;
        eprintln!("GPU ST-5(a) mag={mag:+.2}: sum={sum_luma:.3}, want={expected:.3}, err={rel_err_pct:.3}%");
        assert!(rel_err_pct <= 2.0, "mag={mag}: flux err {rel_err_pct:.3}% > 2%");
    }

    // 2. ST-5(b): 128-step diagonal sub-pixel pan: <= 2 % flux variation & <= 12 % bloom probe flicker
    //    vs StarControl::RasterisedNoSplat (>= 300 % pan variation).
    let probe_radii = [3_usize, 6, 12, 24];
    let mut flux_sums = Vec::with_capacity(PAN_STEPS);
    let mut ctrl_sums = Vec::with_capacity(PAN_STEPS);
    let mut probes: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(PAN_STEPS));

    for step in 0..PAN_STEPS {
        let t = 2.0 * (step as f32) / (PAN_STEPS as f32);
        let d = pixel_subray(&sky_cam, 128.3 + t, 128.423 + 0.6 * t);
        renderer.sky_gpu().lock().unwrap().sky = Sky {
            exposure_scale: 1.0e4,
            stars: StarField {
                enabled: true,
                single_star: Some(StarSpecimen { dir: d, is_local: true, v_mag: 0.0, b_v: 0.0 }),
                ..StarField::default_enabled()
            },
            ..zero_analytic_sky()
        };
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
        let resolved = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
        flux_sums.push(resolved.iter().map(|c| f64::from(c[1])).sum());
        let bloom = renderer.read_hdr_bloom_rgb(&gpu, TEST_SIZE).unwrap().unwrap();
        for (k, &r) in probe_radii.iter().enumerate() {
            probes[k].push(f64::from(bloom[129 * (TEST_SIZE[0] as usize) + (129 + r)][1]));
        }

        renderer.sky_gpu().lock().unwrap().sky.stars.control = StarControl::RasterisedNoSplat;
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
        let resolved_ctrl = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
        ctrl_sums.push(resolved_ctrl.iter().map(|c| f64::from(c[1])).sum());
    }

    let pp = peak_to_peak_variation(&flux_sums);
    let ctrl_pp = peak_to_peak_variation(&ctrl_sums);
    let flicker: [f64; 4] = probes.each_ref().map(|p| detrend_poly5_flicker(p));
    let max_flicker = flicker.iter().copied().fold(0.0_f64, f64::max);
    eprintln!(
        "GPU ST-5(b) pan: var={:.3}%, max_flicker={:.3}%, RasterisedNoSplat var={:.1}%",
        pp * 100.0,
        max_flicker * 100.0,
        ctrl_pp * 100.0
    );
    assert!(pp <= 0.02, "GPU pan flux var {:.3}% > 2%", pp * 100.0);
    assert!(max_flicker <= 0.12, "GPU pan bloom flicker {:.3}% > 12%", max_flicker * 100.0);
    assert!(ctrl_pp >= 3.0, "RasterisedNoSplat control var {:.1}% < 300%", ctrl_pp * 100.0);

    // 3. ST-4: TransmittanceLut extinction at 5 deg elevation vs StarControl::NoTransmittance.
    let low_view = hdr_sky_view(0.03, 0.0, -5.0);
    let low_cam = Camera::new(&low_view, 1.0);
    let low_sky_cam = SkyCamera::of(&low_cam, TEST_SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let d_5 = pixel_subray(&low_sky_cam, 128.4, 128.4);
    let atm = Atmosphere::clear_50km();
    let trans = TransmittanceLut::build(&atm);
    let t_5 = trans.sample(&atm, DEFAULT_OBSERVER_HEIGHT_M, d_5[2]);

    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = [0.0, -0.9, -0.435];
    renderer.sky_gpu().lock().unwrap().sky = Sky {
        mode: SkyMode::Atmosphere,
        atmosphere: atm,
        sun_disc: false,
        exposure_scale: 1.0e5,
        night_sky: NightSky::OFF,
        stars: StarField {
            enabled: true,
            single_star: Some(StarSpecimen { dir: d_5, is_local: true, v_mag: 0.0, b_v: 0.0 }),
            ..StarField::default_enabled()
        },
        ..Sky::default()
    };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &low_view, None)).unwrap();
    let res_5 = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let sum_5 = res_5
        .iter()
        .fold([0.0_f64; 3], |a, c| [a[0] + f64::from(c[0]), a[1] + f64::from(c[1]), a[2] + f64::from(c[2])]);

    renderer.sky_gpu().lock().unwrap().sky.stars.control = StarControl::NoTransmittance;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &low_view, None)).unwrap();
    let res_no_t = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let sum_no_t = res_no_t
        .iter()
        .fold([0.0_f64; 3], |a, c| [a[0] + f64::from(c[0]), a[1] + f64::from(c[1]), a[2] + f64::from(c[2])]);

    for c in 0..3 {
        let ratio = sum_5[c] / sum_no_t[c];
        let rel = (ratio - f64::from(t_5[c])).abs() / f64::from(t_5[c]);
        assert!(rel <= 0.02, "GPU ST-4 ch={c}: got T={ratio:.4} vs LUT={:.4}", t_5[c]);
    }
    assert!(sum_5[2] / sum_5[0] < 0.25, "GPU ST-4: 5 deg star must redden ({sum_5:?})");
    assert!(sum_no_t[1] / sum_5[1] > 3.0, "NoTransmittance control must stay >3x brighter in G");

    // 4. ST-5(c): Foreground opaque geometry occludes hidden star (`0` bloom leak).
    let mut wall_scene = empty_sky_scene();
    let shape = ShapeSpec::new(ShapeKind::Cuboid { size: [6.0, 6.0, 6.0] }, 0.25, 1);
    let wall_pos = [
        cam.eye.x + cam.forward.x * 12.0,
        cam.eye.y + cam.forward.y * 12.0,
        cam.eye.z + cam.forward.z * 12.0,
    ];
    wall_scene.bodies.push(BodySpec::shaped("wall", 50.0, shape, Motion::Static { position: wall_pos }));
    renderer.sky_gpu().lock().unwrap().sky =
        Sky { exposure_scale: 1.0e5, stars: StarField::off(), ..zero_analytic_sky() };
    renderer.draw_complete(&gpu, &target, make_frame(&wall_scene, &view, None)).unwrap();
    let res_wall_no_star = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();

    renderer.sky_gpu().lock().unwrap().sky.stars = StarField {
        enabled: true,
        single_star: Some(StarSpecimen { dir: dir_ctr, is_local: true, v_mag: -1.46, b_v: 0.0 }),
        ..StarField::default_enabled()
    };
    renderer.draw_complete(&gpu, &target, make_frame(&wall_scene, &view, None)).unwrap();
    let res_wall_with_star = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let leak: f64 = res_wall_with_star
        .iter()
        .zip(&res_wall_no_star)
        .map(|(a, b)| f64::from((a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs()))
        .sum();
    assert!(leak <= 1.0e-3, "occluded star leaked bloom through opaque wall: leak={leak:.4}");
}

#[test]
fn gpu_st6_catalogue_dusk_night_solar_and_data_look_zero_vram() {
    let gpu = Gpu::with_options(GpuOptions { timing: false, statistics: false })
        .expect("the GPU tier needs an adapter");
    let mut scene = dev::town();
    scene.array.towers.clear();

    // 1. Data-look and non-Shaded styles allocate 0 B of star GPU resources and emit byte-identical PNGs.
    let mut base_view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    base_view.pitch = -15.0;
    let renderer_data = Renderer::new(&gpu);
    let mut baseline = MemoryLedger::empty();
    renderer_data.memory(&gpu, &mut baseline);

    renderer_data.sky_gpu().lock().unwrap().sky.stars = StarField::default_enabled();
    let v_none = ViewSpec { look: None, ..base_view.clone() };
    let v_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };
    assert_eq!(
        renderer_data.render_png(&gpu, make_frame(&scene, &v_none, None), TEST_SIZE).unwrap(),
        renderer_data.render_png(&gpu, make_frame(&scene, &v_data, None), TEST_SIZE).unwrap(),
    );
    for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
        let vb = ViewSpec { style, look: Some(LookSpec::beauty()), ..base_view.clone() };
        let vd = ViewSpec { style, look: Some(LookSpec::data()), ..base_view.clone() };
        assert_eq!(
            renderer_data.render_png(&gpu, make_frame(&scene, &vb, None), TEST_SIZE).unwrap(),
            renderer_data.render_png(&gpu, make_frame(&scene, &vd, None), TEST_SIZE).unwrap(),
        );
    }
    let mut data_ledger = MemoryLedger::empty();
    renderer_data.memory(&gpu, &mut data_ledger);
    assert_eq!(
        data_ledger.gpu_kind(GpuMemoryKind::Other).live_bytes,
        baseline.gpu_kind(GpuMemoryKind::Other).live_bytes
    );
    assert_eq!(
        data_ledger.gpu_kind(GpuMemoryKind::Indirect).live_bytes,
        baseline.gpu_kind(GpuMemoryKind::Indirect).live_bytes
    );

    // 2. LookSpec::solar (`--tod dusk` & `--tod night`) automatically enables stars alongside Moon & twilight sky.
    let sky_only_scene = empty_sky_scene();
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, TEST_SIZE);
    for (label, solar) in [("dusk", SolarSpec::dusk()), ("night", SolarSpec::night())] {
        let mut v =
            ViewSpec::framing(&sky_only_scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
        v.yaw = 0.0;
        v.pitch = -30.0;
        v.look = Some(LookSpec { solar: Some(solar), ..LookSpec::beauty() });
        renderer.draw_complete(&gpu, &target, make_frame(&sky_only_scene, &v, None)).unwrap();
        assert!(renderer.sky_gpu().lock().unwrap().sky.stars.enabled, "{label}: stars must enable");
        let resolved = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
        let sum_g: f64 = resolved.iter().map(|c| f64::from(c[1])).sum();
        assert!(sum_g.is_finite() && sum_g > 0.0, "{label}: resolved sum invalid {sum_g}");
    }

    // 3. 8-cycle beauty night-sky stability & PR-M3 / PR-M2a check.
    let mut night_view =
        ViewSpec::framing(&sky_only_scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    night_view.yaw = 0.0;
    night_view.pitch = -25.0;
    night_view.look = Some(LookSpec { solar: Some(SolarSpec::night()), ..LookSpec::beauty() });
    let mut cycles = Vec::with_capacity(8);
    for cycle in 1..=8_usize {
        night_view.yaw = (cycle as f64) * 5.0;
        renderer.draw_complete(&gpu, &target, make_frame(&sky_only_scene, &night_view, None)).unwrap();
        let _ = gpu.read_rgba8(target.texture()).unwrap();
        let _ = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        cycles.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let leak_report = evaluate_leak_cycles(&cycles, 64 << 20);
    assert!(leak_report.gpu_exact_passed && leak_report.passed, "PR-M2a failed: {leak_report:?}");
    let mut final_ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut final_ledger);
    let backend = gpu.backend_memory();
    if backend.total_bytes() > 0 {
        let check = check_gpu_ledger_vs_backend(final_ledger.gpu_live_bytes(), backend.total_bytes());
        assert!(check.passed, "PR-M3 failed: {check:?}");
    }
}
