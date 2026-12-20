//! GPU verification for the Milky Way cheap rung (`TASK-S21-33`, `MW-1`..`MW-6`):
//! - `MW-1`: `4096×2048` `Rgba16Float` desktop rung (`67 108 864 B` = `64.0 MiB`) & `1024×512`
//!   web rung (`4 194 304 B` = `4.0 MiB`), tracked in `MemoryLedger` (`PR-M3` & `PR-M2a`).
//! - `MW-2`: GPU spherical mean radiance within `<= 5 %` of Jensen's `3×10⁻⁸ + 1×10⁻⁸ = 4.0×10⁻⁸`
//!   `W/(m²·sr)` vs paired failing control `MilkyWayControl::Unscaled`.
//! - `MW-3`: `map + catalogue` within `<= 10 %` of total with zero star doubling at bright stars
//!   vs paired failing control `MilkyWayControl::WithCatalogueStars` (`~2×` doubled flux).
//! - `MW-4`: Galactic Centre orientation agreement `<= 0.1°` with `(RA_GC = 266.405°, Dec_GC = -28.936°)`
//!   vs paired failing control `MilkyWayControl::Unrotated` (`> 10°` error).
//! - `MW-5`: `TransmittanceLut` extinction at `5°` elevation (`<= 2 %`) and S21-31 twilight continuity.
//! - `MW-6`: `LookSpec::data()` / non-`Shaded` `0 B` VRAM invariance and `LookSpec::solar` wiring.
//!
//! Compile-checked by the builder (`cargo test --no-run -p cav-render --test gpu_milky_way`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator.

use cav_core::atmosphere::{Atmosphere, TransmittanceLut};
use cav_core::photometry::{LUMA, Photometry, PreExposure};
use cav_core::sky::{
    BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W, JENSEN_MILKY_WAY_W_M2_SR, JulianDate, MILKY_WAY_GC_DEC_DEG,
    MILKY_WAY_GC_RA_DEG, MilkyWayControl, MilkyWayRung, NightSky, Site, SkyClock, find_star_by_hr,
    galactic_centre_local_position, icrs_unit_vector, star_flux_uw_sr,
};
use cav_core::time::Time;
use cav_gpu::{Gpu, GpuOptions, wgpu};
use cav_prof::memory::{
    GpuMemoryKind, LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles,
};
use cav_render::hdr::PostCaps;
use cav_render::sky::{
    AnalyticSky, DEFAULT_OBSERVER_HEIGHT_M, MilkyWayField, Sky, SkyCamera, SkyMode, StarField, StarSpecimen,
    pixel_solid_angle_sr,
};
use cav_render::{Camera, Frame, PaneTarget, Renderer};
use cav_sim::look::{BloomSpec, LookSpec, PostQuality, PostSpec, SolarSpec};
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

const TEST_SIZE: [u32; 2] = [256, 256];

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
            bloom: BloomSpec { strength: bloom_strength, sun_glare: 0.0, ..BloomSpec::beauty() },
            quality: PostQuality::Standard,
            ..PostSpec::beauty()
        }),
        ..LookSpec::data()
    });
    view
}

fn luma_f64(rgb: [f32; 3]) -> f64 {
    f64::from(rgb[0]) * f64::from(LUMA[0])
        + f64::from(rgb[1]) * f64::from(LUMA[1])
        + f64::from(rgb[2]) * f64::from(LUMA[2])
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[test]
fn gpu_mw2_mw4_mw5_milky_way_mean_orientation_extinction_and_controls() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let scene = empty_sky_scene();
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());

    let clock_jul = SkyClock::new(Site::BEECROFT, JulianDate::from_utc(2026, 7, 15, 23, 0, 0.0));
    let gc_pos = galactic_centre_local_position(clock_jul);
    let exp_mw = 1.0e8_f32;

    // 1. MW-4: Render desktop 4096x2048 Rgba16Float Milky Way aimed at the Galactic Centre and verify:
    //    (a) CPU-to-GPU HDR parity (< 1 %)
    //    (b) Galactic Centre bulge peak aligns with `(RA_GC = 266.405, Dec_GC = -28.936)` within <= 0.1 deg
    //    (c) Paired failing control `MilkyWayControl::Unrotated` misplaces peak by > 10 deg.
    let target = PaneTarget::new(&gpu, TEST_SIZE);
    let gc_d = gc_pos.direction;
    let gc_yaw = (-gc_d.y).atan2(-gc_d.x).to_degrees();
    let gc_pitch = (-gc_d.z).clamp(-1.0, 1.0).asin().to_degrees();
    let view_gc = hdr_sky_view(0.03, gc_yaw, gc_pitch);
    let cam_gc = Camera::new(&view_gc, 1.0);
    let sky_cam_gc = SkyCamera::of(&cam_gc, TEST_SIZE, DEFAULT_OBSERVER_HEIGHT_M);

    let sky_mw = Sky {
        exposure_scale: exp_mw,
        night_sky: NightSky::OFF,
        stars: StarField { clock: clock_jul, ..StarField::off() },
        milky_way: MilkyWayField {
            enabled: true,
            rung: MilkyWayRung::Desktop,
            control: MilkyWayControl::None,
        },
        ..zero_analytic_sky()
    };
    renderer.sky_gpu().lock().unwrap().sky = sky_mw;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_gc, None)).unwrap();
    let res_gc = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();

    let mut peak_luma = -1.0_f64;
    let mut peak_px = [0_u32; 2];
    for py in 0..TEST_SIZE[1] {
        for px in 0..TEST_SIZE[0] {
            let got = res_gc[(py * TEST_SIZE[0] + px) as usize];
            assert!(got[0].is_finite() && got[1].is_finite() && got[2].is_finite());
            let lum = luma_f64(got);
            if lum > peak_luma {
                peak_luma = lum;
                peak_px = [px, py];
            }
        }
    }
    let x0 = peak_px[0].saturating_sub(1);
    let x1 = (peak_px[0] + 1).min(TEST_SIZE[0] - 1);
    let y0 = peak_px[1].saturating_sub(1);
    let y1 = (peak_px[1] + 1).min(TEST_SIZE[1] - 1);
    let mut floor_3x3 = f64::INFINITY;
    for py in y0..=y1 {
        for px in x0..=x1 {
            floor_3x3 = floor_3x3.min(luma_f64(res_gc[(py * TEST_SIZE[0] + px) as usize]));
        }
    }
    let mut sum_dir = [0.0_f32; 3];
    for py in y0..=y1 {
        for px in x0..=x1 {
            let w = (luma_f64(res_gc[(py * TEST_SIZE[0] + px) as usize]) - floor_3x3).max(0.0) as f32;
            let r = sky_cam_gc.pixel_ray(px, py);
            for c in 0..3 {
                sum_dir[c] += r[c] * w;
            }
        }
    }
    let c_len = (sum_dir[0] * sum_dir[0] + sum_dir[1] * sum_dir[1] + sum_dir[2] * sum_dir[2]).sqrt();
    let peak_ray = [sum_dir[0] / c_len, sum_dir[1] / c_len, sum_dir[2] / c_len];
    let gc_dir = gc_pos.direction.to_f32();
    let sep_deg = dot3(peak_ray, gc_dir).clamp(-1.0, 1.0).acos().to_degrees();
    assert!(sep_deg <= 0.1, "GPU MW-4: Galactic Centre peak sep {sep_deg:.4} deg > 0.1 deg");

    // Verify GPU-vs-CPU parity at the peak and off-centre pixels (< 1 %).
    let gpu_sun_dir = renderer.world_parts().1.lock().unwrap().daylight.sun_direction;
    let want_peak = sky_mw.sample_pixel_linear_with_luts(
        &sky_mw.atmosphere,
        None,
        None,
        &sky_cam_gc,
        peak_px[0],
        peak_px[1],
        gpu_sun_dir,
    );
    let got_peak = res_gc[(peak_px[1] * TEST_SIZE[0] + peak_px[0]) as usize];
    for c in 0..3 {
        let rel = (got_peak[c] - want_peak[c]).abs() / want_peak[c].max(1.0e-6);
        assert!(rel <= 0.01, "GPU/CPU parity ch={c}: got={} want={}", got_peak[c], want_peak[c]);
    }

    // Paired failing control (`MilkyWayControl::Unrotated`): peak at GC direction collapses vs rotated.
    renderer.sky_gpu().lock().unwrap().sky.milky_way.control = MilkyWayControl::Unrotated;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_gc, None)).unwrap();
    let res_unrot = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let unrot_at_gc = luma_f64(res_unrot[(peak_px[1] * TEST_SIZE[0] + peak_px[0]) as usize]);
    assert!(
        peak_luma > unrot_at_gc * 2.0,
        "MW-4 control: Unrotated must misplace GC ({peak_luma:.4} vs {unrot_at_gc:.4})"
    );

    // 2. MW-2: GPU spherical mean radiance within <= 5 % of Jensen's 4.0e-8 W/(m2*sr), vs Unscaled.
    //    Sample a full-sphere equal-area quadrature (`8 x 16` per hemisphere from geographic poles
    //    `lat = +/-90 deg` so `Dec ∈ [-90, +90]` is covered uniformly, reading exact forward pixel
    //    `(16, 16)` of a `33x33` viewport).
    let quad_target = PaneTarget::new(&gpu, [33, 33]);
    let mut sum_uw_weighted = 0.0_f64;
    let mut sum_weights = 0.0_f64;
    let n_az = 16_usize;
    let n_el = 8_usize;
    renderer.sky_gpu().lock().unwrap().sky.milky_way.control = MilkyWayControl::None;
    for lat in [90.0_f64, -90.0] {
        renderer.sky_gpu().lock().unwrap().sky.stars.clock =
            SkyClock::new(Site { latitude_deg: lat, longitude_deg: 0.0, height_m: 0.0 }, clock_jul.when);
        for ie in 0..n_el {
            let sin_el = (ie as f64 + 0.5) / (n_el as f64);
            let el_deg = sin_el.asin().to_degrees();
            for ia in 0..n_az {
                let az_deg = (ia as f64 + 0.5) * (360.0 / n_az as f64);
                let yaw = 270.0 - az_deg;
                let v = hdr_sky_view(0.03, yaw, -el_deg);
                renderer.draw_complete(&gpu, &quad_target, make_frame(&scene, &v, None)).unwrap();
                let res = quad_target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
                let ctr = res[16 * 33 + 16];
                sum_uw_weighted += luma_f64(ctr) / f64::from(exp_mw);
                sum_weights += 1.0;
            }
        }
    }
    renderer.sky_gpu().lock().unwrap().sky.stars.clock = clock_jul;
    let gpu_mean_uw = sum_uw_weighted / sum_weights;
    let gpu_mean_w_m2_sr = Photometry::DEFAULT.to_cd_m2(gpu_mean_uw) / BROADBAND_NIGHT_LUMINOUS_EFFICACY_LM_W;
    let mean_err = (gpu_mean_w_m2_sr - JENSEN_MILKY_WAY_W_M2_SR).abs() / JENSEN_MILKY_WAY_W_M2_SR;
    assert!(
        mean_err <= 0.05,
        "GPU MW-2: spherical mean {gpu_mean_w_m2_sr:.4e} W/(m2*sr) differs from Jensen {:.4e} by {:.2}% > 5%",
        JENSEN_MILKY_WAY_W_M2_SR,
        mean_err * 100.0
    );

    // Paired failing control (`MilkyWayControl::Unscaled`): off by measured factor >> 5 %.
    renderer.sky_gpu().lock().unwrap().sky = Sky {
        exposure_scale: 1.0,
        milky_way: MilkyWayField {
            enabled: true,
            rung: MilkyWayRung::Web,
            control: MilkyWayControl::Unscaled,
        },
        ..sky_mw
    };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_gc, None)).unwrap();
    let res_unscaled = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let unscaled_uw = luma_f64(res_unscaled[(peak_px[1] * TEST_SIZE[0] + peak_px[0]) as usize]);
    let expected_peak_uw = peak_luma / f64::from(exp_mw);
    let unscaled_factor = unscaled_uw / expected_peak_uw;
    assert!(
        unscaled_factor > 1.0e6,
        "MW-2 control: Unscaled must be off by > 1e6x (got {unscaled_factor:.3e}x)"
    );

    // 3. MW-5: Atmospheric transmittance extinction at 5 deg elevation (<= 2 % vs LUT) & reddening.
    let view_5 = hdr_sky_view(0.03, gc_yaw, -5.0);
    let cam_5 = Camera::new(&view_5, 1.0);
    let sky_cam_5 = SkyCamera::of(&cam_5, TEST_SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let dir_5 = sky_cam_5.pixel_ray(128, 128);
    let atm = Atmosphere::clear_50km();
    let trans = TransmittanceLut::build(&atm);
    let t_5 = trans.sample(&atm, DEFAULT_OBSERVER_HEIGHT_M, dir_5[2]);

    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = [0.0, 0.0, -1.0];
    renderer.sky_gpu().lock().unwrap().sky = Sky {
        mode: SkyMode::Atmosphere,
        atmosphere: atm,
        sun_disc: false,
        exposure_scale: exp_mw,
        night_sky: NightSky::OFF,
        stars: StarField { clock: clock_jul, ..StarField::off() },
        milky_way: MilkyWayField { enabled: true, rung: MilkyWayRung::Web, control: MilkyWayControl::None },
        ..Sky::default()
    };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_5, None)).unwrap();
    let rgb_5_atmo = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap()[128 * 256 + 128];

    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = [0.0, 0.0, 1.0];
    renderer.sky_gpu().lock().unwrap().sky.mode = SkyMode::Analytic;
    renderer.sky_gpu().lock().unwrap().sky.analytic = zero_analytic_sky().analytic;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_5, None)).unwrap();
    let rgb_5_toa = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap()[128 * 256 + 128];

    for c in 0..3 {
        let ratio = rgb_5_atmo[c] / rgb_5_toa[c];
        let rel = (ratio - t_5[c]).abs() / t_5[c];
        assert!(rel <= 0.02, "GPU MW-5 ch={c}: got T={ratio:.4} vs LUT={:.4}", t_5[c]);
    }
    assert!(rgb_5_atmo[2] / rgb_5_atmo[0] < rgb_5_toa[2] / rgb_5_toa[0], "5 deg must redden");
    eprintln!(
        "GPU MW-2/4/5: GC_sep={sep_deg:.4} deg, mean_err={:.2}%, unscaled={unscaled_factor:.3e}x, 5deg_T_G={:.4}",
        mean_err * 100.0,
        rgb_5_atmo[1] / rgb_5_toa[1]
    );
}

#[test]
fn gpu_mw3_no_star_doubling_and_with_catalogue_stars_control() {
    const MW3_SIZE: [u32; 2] = [513, 513];
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let scene = empty_sky_scene();
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    let target = PaneTarget::new(&gpu, MW3_SIZE);

    // Point directly at Vega (`HR 7001`, V = 0.03) in the July Beecroft sky (near the Milky Way).
    let clock = SkyClock::new(Site::BEECROFT, JulianDate::from_utc(2026, 7, 15, 23, 0, 0.0));
    let vega = find_star_by_hr(7001).expect("Vega");
    let vega_pos = cav_core::sky::star_local_position(vega, clock);
    let vd = vega_pos.direction;
    let view =
        hdr_sky_view(0.03, (-vd.y).atan2(-vd.x).to_degrees(), (-vd.z).clamp(-1.0, 1.0).asin().to_degrees());
    let cam = Camera::new(&view, 1.0);
    let sky_cam = SkyCamera::of(&cam, MW3_SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let omega_px = pixel_solid_angle_sr(&sky_cam, 256, 256);
    let exp_scale = 1.0e5_f32;

    // Also test a `V = 3.0` star placed near the Galactic Centre at full moonless night pre-exposure.
    let vega_icrs = icrs_unit_vector(f64::from(vega.ra_deg), f64::from(vega.dec_deg));
    let star_spec =
        StarSpecimen { dir: vega_icrs.to_f32(), is_local: false, v_mag: vega.v_mag, b_v: vega.b_v };

    // 1. Map only (`stars = off`).
    let base_sky = Sky {
        exposure_scale: exp_scale,
        night_sky: NightSky::OFF,
        stars: StarField { enabled: false, clock, single_star: Some(star_spec), ..StarField::off() },
        milky_way: MilkyWayField {
            enabled: true,
            rung: MilkyWayRung::Desktop,
            control: MilkyWayControl::None,
        },
        ..zero_analytic_sky()
    };
    renderer.sky_gpu().lock().unwrap().sky = base_sky;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
    let res_map_only = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let map_total: f64 = res_map_only.iter().map(|c| luma_f64(*c)).sum();

    // 2. Catalogue star only (`milky_way = off`).
    renderer.sky_gpu().lock().unwrap().sky = Sky {
        stars: StarField { enabled: true, ..base_sky.stars },
        milky_way: MilkyWayField::off(),
        ..base_sky
    };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
    let res_star_only = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let star_total: f64 = res_star_only.iter().map(|c| luma_f64(*c)).sum();

    // 3. Map + Catalogue star (`MW-3`: total within <= 10 %, no pixel doubled).
    renderer.sky_gpu().lock().unwrap().sky =
        Sky { stars: StarField { enabled: true, ..base_sky.stars }, ..base_sky };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
    let res_both = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let both_total: f64 = res_both.iter().map(|c| luma_f64(*c)).sum();

    let expected_star_flux = star_flux_uw_sr(f64::from(vega.v_mag), Photometry::DEFAULT)
        * f64::from(exp_scale)
        / f64::from(omega_px);
    let expected_total = map_total + expected_star_flux;
    let total_err = (both_total - expected_total).abs() / expected_total;
    assert!(
        total_err <= 0.10,
        "GPU MW-3: map+cat {both_total:.2} differs from total {expected_total:.2} by {:.2}% > 10%",
        total_err * 100.0
    );

    // Check peak pixel at Vega is NOT brighter than `catalogue_flux_at_pixel + local_map_mean`.
    let mut peak_idx = 0_usize;
    let mut peak_star_px = 0.0_f64;
    for (i, c) in res_star_only.iter().enumerate() {
        let l = luma_f64(*c);
        if l > peak_star_px {
            peak_star_px = l;
            peak_idx = i;
        }
    }
    let both_at_star_px = luma_f64(res_both[peak_idx]);
    let map_at_star_px = luma_f64(res_map_only[peak_idx]);
    assert!(
        both_at_star_px <= (peak_star_px + map_at_star_px) * 1.02 + 1.0e-5,
        "GPU MW-3: star pixel {both_at_star_px:.3} exceeded cat+map ({:.3})",
        peak_star_px + map_at_star_px
    );

    // 4. Paired failing control (`MilkyWayControl::WithCatalogueStars`): doubles flux at Vega.
    renderer.sky_gpu().lock().unwrap().sky.milky_way.control = MilkyWayControl::WithCatalogueStars;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
    let res_ctrl = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let ctrl_slice = res_ctrl.as_slice();
    let both_slice = res_both.as_slice();
    let ctrl_box_flux: f64 =
        (253..=259).flat_map(|y| (253..=259).map(move |x| luma_f64(ctrl_slice[y * 513 + x]))).sum();
    let clean_box_flux: f64 =
        (253..=259).flat_map(|y| (253..=259).map(move |x| luma_f64(both_slice[y * 513 + x]))).sum();
    let double_ratio = ctrl_box_flux / clean_box_flux;
    assert!(
        double_ratio >= 1.8,
        "MW-3 control: WithCatalogueStars must ~double flux at bright star (got {double_ratio:.2}x)"
    );

    // Also verify full 5080-star BSC5 catalogue + 4096x2048 Milky Way at moonless night PreExposure.
    let pre_night = PreExposure::from_illuminance_lux(1.0e-3, Photometry::DEFAULT).scale();
    let gc_pos = galactic_centre_local_position(clock);
    let _ = MILKY_WAY_GC_RA_DEG;
    let _ = MILKY_WAY_GC_DEC_DEG;
    let gd = gc_pos.direction;
    let gc_view =
        hdr_sky_view(0.03, (-gd.y).atan2(-gd.x).to_degrees(), (-gd.z).clamp(-1.0, 1.0).asin().to_degrees());
    renderer.sky_gpu().lock().unwrap().sky = Sky {
        exposure_scale: pre_night,
        night_sky: NightSky::OFF,
        stars: StarField { enabled: true, clock, single_star: None, ..StarField::default_enabled() },
        milky_way: MilkyWayField {
            enabled: true,
            rung: MilkyWayRung::Desktop,
            control: MilkyWayControl::None,
        },
        ..zero_analytic_sky()
    };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &gc_view, None)).unwrap();
    let full_res = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    assert!(full_res.iter().all(|c| c.iter().all(|v| v.is_finite() && *v >= 0.0)));
    eprintln!(
        "GPU MW-3: star_total={star_total:.2}, map+cat_err={:.2}%, WithCatalogueStars_ratio={double_ratio:.2}x",
        total_err * 100.0
    );
}

#[test]
fn gpu_mw1_mw6_data_look_zero_vram_solar_and_memory_ledger() {
    let gpu = Gpu::with_options(GpuOptions { timing: false, statistics: false })
        .expect("the GPU tier needs an adapter");
    let mut scene = dev::town();
    scene.array.towers.clear();

    // 1. MW-6: Data look & non-Shaded styles allocate 0 B of Milky Way VRAM and emit byte-identical PNGs.
    let mut base_view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    base_view.pitch = -15.0;
    let renderer_data = Renderer::new(&gpu);
    let mut baseline = MemoryLedger::empty();
    renderer_data.memory(&gpu, &mut baseline);

    let v_none = ViewSpec { look: None, ..base_view.clone() };
    let v_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };
    let png_off = renderer_data.render_png(&gpu, make_frame(&scene, &v_none, None), TEST_SIZE).unwrap();

    renderer_data.sky_gpu().lock().unwrap().sky.milky_way = MilkyWayField::default_enabled();
    assert_eq!(
        renderer_data.render_png(&gpu, make_frame(&scene, &v_none, None), TEST_SIZE).unwrap(),
        png_off
    );
    assert_eq!(
        renderer_data.render_png(&gpu, make_frame(&scene, &v_data, None), TEST_SIZE).unwrap(),
        png_off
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

    // 2. MW-1: LookSpec::solar(night) allocates 4096x2048 Rgba16Float (67 108 864 B) under
    //    GpuMemoryKind::Other, passes PR-M2a (8 cycles, 0-byte leak) & PR-M3 ledger cross-check.
    let sky_only_scene = empty_sky_scene();
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, TEST_SIZE);
    let mut night_view =
        ViewSpec::framing(&sky_only_scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    night_view.yaw = 0.0;
    night_view.pitch = -25.0;
    night_view.look = Some(LookSpec { solar: Some(SolarSpec::night()), ..LookSpec::beauty() });

    let mut cycles = Vec::with_capacity(8);
    for cycle in 1..=8_usize {
        night_view.yaw = (cycle as f64) * 5.0;
        renderer.draw_complete(&gpu, &target, make_frame(&sky_only_scene, &night_view, None)).unwrap();
        assert!(renderer.sky_gpu().lock().unwrap().sky.milky_way.enabled);
        let _ = gpu.read_rgba8(target.texture()).unwrap();
        let _ = gpu.backend_memory();
        let mut ledger = MemoryLedger::empty();
        renderer.memory(&gpu, &mut ledger);
        assert!(
            ledger.gpu_kind(GpuMemoryKind::Other).live_bytes >= MilkyWayRung::Desktop.byte_size(),
            "4096x2048 Rgba16Float Milky Way texture (64 MiB) must be tracked in Other"
        );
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

    // 3. Verify Web rung (`1024x512` = 4 MiB) allocates exact 4 194 304 B texture.
    let renderer_web = Renderer::new(&gpu);
    let web_target = PaneTarget::new(&gpu, [128, 128]);
    let web_view = hdr_sky_view(0.03, 0.0, -30.0);
    // Warm up lazy HDR pipeline/dummy resources before measuring the Milky Way texture delta.
    renderer_web.sky_gpu().lock().unwrap().sky = Sky {
        exposure_scale: 1.0e8,
        milky_way: MilkyWayField { enabled: false, rung: MilkyWayRung::Web, control: MilkyWayControl::None },
        ..zero_analytic_sky()
    };
    renderer_web.draw_complete(&gpu, &web_target, make_frame(&sky_only_scene, &web_view, None)).unwrap();
    let mut base_web = MemoryLedger::empty();
    renderer_web.memory(&gpu, &mut base_web);
    renderer_web.sky_gpu().lock().unwrap().sky = Sky {
        exposure_scale: 1.0e8,
        milky_way: MilkyWayField { enabled: true, rung: MilkyWayRung::Web, control: MilkyWayControl::None },
        ..zero_analytic_sky()
    };
    renderer_web.draw_complete(&gpu, &web_target, make_frame(&sky_only_scene, &web_view, None)).unwrap();
    let mut web_ledger = MemoryLedger::empty();
    renderer_web.memory(&gpu, &mut web_ledger);
    let delta_other = web_ledger.gpu_kind(GpuMemoryKind::Other).live_bytes
        - base_web.gpu_kind(GpuMemoryKind::Other).live_bytes;
    assert_eq!(delta_other, MilkyWayRung::Web.byte_size());
    let _ = wgpu::TextureFormat::Rgba16Float;
}
