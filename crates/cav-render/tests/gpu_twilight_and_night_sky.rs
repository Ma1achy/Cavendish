//! GPU parity, twilight-to-night continuity, Earth's shadow, Moon + Sun atmospheric scattering,
//! night-sky emission, data-look invariance, and memory-ledger tests (`TASK-S21-31`, `TW-1`..`TW-5`).
//!
//! Compile-checked by the builder (`cargo test --no-run -p cav-render --test gpu_twilight_and_night_sky`)
//! and executed on the build PC's GTX 1660 SUPER by the coordinator.

use std::f32::consts::PI;

use cav_core::atmosphere::{AerialCamera, Atmosphere, AtmosphereLuts};
use cav_core::photometry::{LUMA, Photometry, PreExposure};
use cav_core::sky::disc::{MOON_MEAN_ANGULAR_RADIUS_RAD, moon_atmosphere_irradiance_over_sun};
use cav_core::sky::{HandoverControl, JulianDate, NightSky, Site, SkyClock};
use cav_core::time::Time;
use cav_gpu::{Gpu, GpuOptions, wgpu};
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::atmosphere::AtmosphereGpu;
use cav_render::hdr::{HdrPost, PostCaps};
use cav_render::sky::{DEFAULT_OBSERVER_HEIGHT_M, MoonDisc, Sky, SkyCamera, SkyMode};
use cav_render::{Camera, Frame, PaneTarget, Renderer};
use cav_sim::look::{BloomSpec, LookSpec, PostQuality, PostSpec};
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const TEST_SIZE: [u32; 2] = [256, 256];

fn sun_vec(elev_deg: f32, az_deg: f32) -> [f32; 3] {
    let e = elev_deg.to_radians();
    let a = az_deg.to_radians();
    [e.cos() * a.sin(), e.cos() * a.cos(), e.sin()]
}

fn empty_sky_scene() -> SceneSpec {
    let mut s = SceneSpec::room();
    s.room = None;
    s.floor = None;
    s.array.towers.clear();
    s.bodies.clear();
    s.world = None;
    s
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

fn hdr_sky_view(yaw: f64, pitch: f64) -> ViewSpec {
    let scene = empty_sky_scene();
    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view.yaw = yaw;
    view.pitch = pitch;
    view.look = Some(LookSpec {
        sky: true,
        daylight: true,
        post: Some(PostSpec {
            exposure_ev: 0.0,
            bloom: BloomSpec { strength: 0.0, sun_glare: 0.0, ..BloomSpec::beauty() },
            quality: PostQuality::Standard,
            ..PostSpec::default()
        }),
        ..LookSpec::data()
    });
    view
}

fn display_sky_view(yaw: f64, pitch: f64) -> ViewSpec {
    let scene = empty_sky_scene();
    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view.yaw = yaw;
    view.pitch = pitch;
    view.look = Some(LookSpec { sky: true, daylight: true, ..LookSpec::data() });
    view
}

fn encode_srgb8(linear: f32) -> u8 {
    let v = linear.clamp(0.0, 1.0);
    let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
    (s * 255.0).round() as u8
}

fn encode_srgb8_rgb(c: [f32; 3]) -> [u8; 3] {
    c.map(encode_srgb8)
}

fn max_lut_diff(a: &[[f32; 4]], b: &[[f32; 4]]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0_f32, |worst, (x, y)| {
        let d =
            (x[0] - y[0]).abs().max((x[1] - y[1]).abs()).max((x[2] - y[2]).abs()).max((x[3] - y[3]).abs());
        worst.max(d)
    })
}

fn luma(rgb: [f32; 3]) -> f64 {
    f64::from(rgb[0]) * f64::from(LUMA[0])
        + f64::from(rgb[1]) * f64::from(LUMA[1])
        + f64::from(rgb[2]) * f64::from(LUMA[2])
}

#[test]
fn gpu_tw1_tw3_twilight_luts_earth_shadow_moon_and_night_sky_parity() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let atm = Atmosphere::clear_50km();
    let mut atmo_gpu = AtmosphereGpu::new(&gpu);
    let cam = AerialCamera::default();
    let moon_state = SkyClock::new(Site::BEECROFT, JulianDate::from_utc(2026, 5, 1, 20, 0, 0.0)).moon();
    let moon_dir = [0.0_f32, 0.707_106_77, 0.707_106_77];
    let moon_irr = moon_atmosphere_irradiance_over_sun(&moon_state, true);

    // 1. GPU vs CPU `f32` LUT parity (<= 1e-3) across twilight & deep astronomical night, both
    //    Sun-only and Moon + Sun.
    for (label, sun, m_irr) in [
        ("twilight -3 deg (Sun)", sun_vec(-3.0, 220.0), [0.0; 3]),
        ("deep twilight -14 deg (Sun)", sun_vec(-14.0, 220.0), [0.0; 3]),
        ("twilight -12 deg (Sun + Moon)", sun_vec(-12.0, 220.0), moon_irr),
        ("night -25 deg (Moon)", sun_vec(-25.0, 220.0), moon_irr),
    ] {
        let cpu = AtmosphereLuts::build_with_lights(&atm, &cam, sun, moon_dir, m_irr);
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        atmo_gpu.rebuild_timed_with_lights(&gpu, &mut encoder, &atm, &cam, sun, moon_dir, m_irr, None);
        gpu.queue.submit([encoder.finish()]);
        let got = atmo_gpu.read_all(&gpu, cam.max_distance_m).expect("read GPU LUTs");
        let worst = max_lut_diff(&got.transmittance.texels, &cpu.transmittance.texels)
            .max(max_lut_diff(&got.multi_scatter.texels, &cpu.multi_scatter.texels))
            .max(max_lut_diff(&got.sky_view.texels, &cpu.sky_view.texels))
            .max(max_lut_diff(&got.aerial_perspective.texels, &cpu.aerial_perspective.texels));
        eprintln!("GPU TW LUT parity ({label}): worst={worst:.3e}");
        assert!(worst <= 1.0e-3, "{label}: GPU LUT parity {worst:.3e} > 1e-3");
    }

    // 2. Rendered sRGB8 sky parity (<= 2 codes) in twilight (-6 deg) and Earth's shadow crescent check.
    let scene = empty_sky_scene();
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    let disp_view = display_sky_view(40.0, -6.0);
    let disp_cam = Camera::new(&disp_view, 1.0);
    let disp_sky_cam = SkyCamera::of(&disp_cam, TEST_SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let twi_sun = sun_vec(-4.0, 220.0);
    let twi_luts = AtmosphereLuts::build(&atm, &disp_sky_cam.to_aerial_camera(), twi_sun);
    let e_twi = twi_luts.horizontal_illuminance_lux(
        &atm,
        DEFAULT_OBSERVER_HEIGHT_M,
        twi_sun,
        [0.0, 0.0, -1.0],
        [0.0; 3],
        &NightSky::JENSEN_2001,
        Photometry::DEFAULT,
    );
    let pre_twi = PreExposure::from_illuminance_lux(e_twi, Photometry::DEFAULT);
    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = twi_sun;
    renderer.sky_gpu().lock().unwrap().sky =
        Sky { mode: SkyMode::Atmosphere, exposure_scale: pre_twi.scale(), ..Sky::default() };
    let rgba = renderer.render_rgba(&gpu, make_frame(&scene, &disp_view, None), TEST_SIZE).unwrap();
    let mut worst_srgb_diff = 0_u8;
    let sky_cfg = renderer.sky_gpu().lock().unwrap().sky;
    for &(px, py) in &[(16_u32, 32_u32), (128, 64), (240, 96), (128, 128)] {
        let dir = disp_sky_cam.pixel_ray(px, py);
        let want = encode_srgb8_rgb(sky_cfg.sample_finished(
            Some(&twi_luts.sky_view),
            DEFAULT_OBSERVER_HEIGHT_M,
            dir,
            twi_sun,
            true,
        ));
        let idx = ((py * TEST_SIZE[0] + px) * 4) as usize;
        let got = [rgba[idx], rgba[idx + 1], rgba[idx + 2]];
        let diff = got[0].abs_diff(want[0]).max(got[1].abs_diff(want[1])).max(got[2].abs_diff(want[2]));
        worst_srgb_diff = worst_srgb_diff.max(diff);
    }
    assert!(worst_srgb_diff <= 2, "GPU twilight sRGB diff {worst_srgb_diff} > 2 codes");

    // 3. HDR moonless astronomical night (`Sun = -25 deg`): GPU zenith luminance within 2x of Jensen's
    //    sum (`6.29e-5 cd/m^2`), dropping when `airglow_w_m2_sr = 0.0`, and collapsing to `0.0` under
    //    the paired failing control `NightSky::OFF`.
    renderer.set_hdr_post(HdrPost::FORCED_IDENTITY);
    let target = PaneTarget::new(&gpu, TEST_SIZE);
    let zen_view = hdr_sky_view(0.0, -89.0);
    let night_sun = sun_vec(-25.0, 220.0);
    let night_luts = AtmosphereLuts::build(&atm, &AerialCamera::default(), night_sun);
    let e_night = night_luts.horizontal_illuminance_lux(
        &atm,
        DEFAULT_OBSERVER_HEIGHT_M,
        night_sun,
        [0.0, 0.0, -1.0],
        [0.0; 3],
        &NightSky::JENSEN_2001,
        Photometry::DEFAULT,
    );
    let pre_night = PreExposure::from_illuminance_lux(e_night, Photometry::DEFAULT);
    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = night_sun;
    renderer.sky_gpu().lock().unwrap().sky = Sky {
        mode: SkyMode::Atmosphere,
        sun_disc: false,
        exposure_scale: pre_night.scale(),
        night_sky: NightSky::JENSEN_2001,
        ..Sky::default()
    };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &zen_view, None)).unwrap();
    let res_jensen = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let ctr = res_jensen[128 * (TEST_SIZE[0] as usize) + 128];
    let unexposed_uw = [ctr[0] / pre_night.scale(), ctr[1] / pre_night.scale(), ctr[2] / pre_night.scale()];
    let zen_cd_m2 = NightSky::rgb_unit_whites_to_cd_m2(unexposed_uw, Photometry::DEFAULT);
    let ratio = zen_cd_m2 / NightSky::JENSEN_2001.toa_zenith_cd_m2();
    assert!(
        (0.5..=2.0).contains(&ratio),
        "GPU TW-3 moonless zenith {zen_cd_m2:.3e} cd/m^2 outside [0.5x, 2x] Jensen ({ratio:.3}x)"
    );

    renderer.sky_gpu().lock().unwrap().sky.night_sky =
        NightSky { airglow_w_m2_sr: 0.0, ..NightSky::JENSEN_2001 };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &zen_view, None)).unwrap();
    let res_no_ag = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let ctr_no_ag = res_no_ag[128 * (TEST_SIZE[0] as usize) + 128];
    assert!(luma(ctr_no_ag) > 0.0 && luma(ctr_no_ag) < luma(ctr));

    renderer.sky_gpu().lock().unwrap().sky.night_sky = NightSky::OFF;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &zen_view, None)).unwrap();
    let res_off = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    assert_eq!(res_off[128 * (TEST_SIZE[0] as usize) + 128], [0.0; 3]);

    // 4. GPU handover continuity check across -17.9 vs -18.1 deg (<= 2 %) vs `HardSwitchMinus18` (> 20 %).
    let s179 = sun_vec(-17.9, 220.0);
    let s181 = sun_vec(-18.1, 220.0);
    let l179 = AtmosphereLuts::build(&atm, &AerialCamera::default(), s179);
    let l181 = AtmosphereLuts::build(&atm, &AerialCamera::default(), s181);
    let p179 = PreExposure::from_illuminance_lux(
        l179.horizontal_illuminance_lux(
            &atm,
            DEFAULT_OBSERVER_HEIGHT_M,
            s179,
            [0.0, 0.0, -1.0],
            [0.0; 3],
            &NightSky::JENSEN_2001,
            Photometry::DEFAULT,
        ),
        Photometry::DEFAULT,
    );
    let p181 = PreExposure::from_illuminance_lux(
        l181.horizontal_illuminance_lux(
            &atm,
            DEFAULT_OBSERVER_HEIGHT_M,
            s181,
            [0.0, 0.0, -1.0],
            [0.0; 3],
            &NightSky::JENSEN_2001,
            Photometry::DEFAULT,
        ),
        Photometry::DEFAULT,
    );
    let sample_zen_gpu = |sun: [f32; 3], scale: f32, ctrl: HandoverControl| -> f64 {
        renderer.world_parts().1.lock().unwrap().daylight.sun_direction = sun;
        renderer.sky_gpu().lock().unwrap().sky = Sky {
            mode: SkyMode::Atmosphere,
            sun_disc: false,
            exposure_scale: scale,
            night_sky: NightSky::JENSEN_2001,
            handover_control: ctrl,
            ..Sky::default()
        };
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &zen_view, None)).unwrap();
        let res = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
        luma(res[128 * (TEST_SIZE[0] as usize) + 128])
    };
    let y_cont_a = sample_zen_gpu(s179, p179.scale(), HandoverControl::None);
    let y_cont_b = sample_zen_gpu(s181, p181.scale(), HandoverControl::None);
    let step_cont_pct = 100.0 * (y_cont_b - y_cont_a).abs() / y_cont_a.max(y_cont_b);
    assert!(step_cont_pct <= 2.0, "GPU -17.9..-18.1 deg handover step {step_cont_pct:.2}% > 2.0%");

    let y_hard_a = sample_zen_gpu(s179, p179.scale(), HandoverControl::HardSwitchMinus18);
    let y_hard_b = sample_zen_gpu(s181, p181.scale(), HandoverControl::HardSwitchMinus18);
    let step_hard_pct = 100.0 * (y_hard_b - y_hard_a).abs() / y_hard_a.max(y_hard_b);
    assert!(step_hard_pct > 20.0, "GPU HardSwitchMinus18 control must jump > 20 %, got {step_hard_pct:.2}%");
    eprintln!(
        "GPU TW-1/3: sRGB_diff={worst_srgb_diff}, moonless_zen={zen_cd_m2:.3e} cd/m^2 ({ratio:.3}x), \
         -18 deg step cont={step_cont_pct:.2}% vs HardSwitch={step_hard_pct:.2}%"
    );
}

#[test]
fn gpu_tw5_data_look_zero_vram_invariance_and_memory_ledger() {
    let gpu = Gpu::with_options(GpuOptions { timing: false, statistics: false })
        .expect("the GPU tier needs an adapter");
    let mut scene = dev::town();
    scene.array.towers.clear();
    let mut base_view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    base_view.pitch = -15.0;

    // 1. Data look and non-Shaded styles allocate `0 B` of sky/atmosphere resources and emit
    //    byte-identical PNGs with twilight + night-sky + Moon configured.
    let renderer_data = Renderer::new(&gpu);
    let mut baseline_ledger = MemoryLedger::empty();
    renderer_data.memory(&gpu, &mut baseline_ledger);
    let baseline_other = baseline_ledger.gpu_kind(GpuMemoryKind::Other).live_bytes;
    let baseline_indirect = baseline_ledger.gpu_kind(GpuMemoryKind::Indirect).live_bytes;
    renderer_data.world_parts().1.lock().unwrap().daylight.sun_direction = sun_vec(-6.0, 220.0);
    {
        let mut sg = renderer_data.sky_gpu().lock().unwrap();
        sg.sky.night_sky = NightSky::JENSEN_2001;
        sg.sky.moon = MoonDisc {
            enabled: true,
            direction: [0.0, 0.707_106_77, 0.707_106_77],
            angular_radius_rad: MOON_MEAN_ANGULAR_RADIUS_RAD as f32,
            elongation_rad: PI,
            earthshine: true,
            atmosphere_light: true,
        };
    }

    let v_none = ViewSpec { look: None, ..base_view.clone() };
    let v_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };
    assert_eq!(
        renderer_data.render_png(&gpu, make_frame(&scene, &v_none, None), TEST_SIZE).unwrap(),
        renderer_data.render_png(&gpu, make_frame(&scene, &v_data, None), TEST_SIZE).unwrap()
    );
    for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
        let vb = ViewSpec { style, look: Some(LookSpec::beauty()), ..base_view.clone() };
        let vd = ViewSpec { style, look: Some(LookSpec::data()), ..base_view.clone() };
        assert_eq!(
            renderer_data.render_png(&gpu, make_frame(&scene, &vb, None), TEST_SIZE).unwrap(),
            renderer_data.render_png(&gpu, make_frame(&scene, &vd, None), TEST_SIZE).unwrap()
        );
    }
    assert!(!renderer_data.sky_gpu().lock().unwrap().has_atmosphere_luts());
    let mut data_ledger = MemoryLedger::empty();
    renderer_data.memory(&gpu, &mut data_ledger);
    assert_eq!(data_ledger.gpu_kind(GpuMemoryKind::Other).live_bytes, baseline_other);
    assert_eq!(data_ledger.gpu_kind(GpuMemoryKind::Indirect).live_bytes, baseline_indirect);

    // 2. 8-cycle beauty twilight/night render stability & `PR-M3` cross-check.
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, TEST_SIZE);
    let beauty_twi = hdr_sky_view(0.0, -15.0);
    let mut cycles = Vec::with_capacity(8);
    for cycle in 1..=8_usize {
        renderer.world_parts().1.lock().unwrap().daylight.sun_direction = sun_vec(-2.0 * cycle as f32, 220.0);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &beauty_twi, None)).unwrap();
        let _ = gpu.read_rgba8(target.texture()).unwrap();
        let _ = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        cycles.push(LeakCycleSample::from_ledger(cycle, 64 << 20, &ledger));
    }
    let leak_report = evaluate_leak_cycles(&cycles, 64 << 20);
    assert!(
        leak_report.gpu_exact_passed && leak_report.passed,
        "PR-M2a 8-cycle leak check failed: {leak_report:?}"
    );
    let mut final_ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut final_ledger);
    let backend = gpu.backend_memory();
    if backend.total_bytes() > 0 {
        let check = check_gpu_ledger_vs_backend(final_ledger.gpu_live_bytes(), backend.total_bytes());
        assert!(check.passed, "PR-M3 check failed: {check:?}");
    }
}
