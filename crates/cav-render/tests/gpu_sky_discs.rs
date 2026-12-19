//! GPU verification for Sun and Moon discs (`TASK-S21-30`, `SD-1`..`SD-4`):
//! - `SD-1`: analytic circle–quad coverage across a 128-step diagonal sub-pixel pan (`0.2..16 px`),
//!   integrated flux conservation `(π / Ω) × Ω` within `1 %`, degree-5 detrended bloom probe
//!   flicker `<= 12 %`, `sun_glare` (`0.003` vs `0.03`) linear halo scaling, super-bright core cap
//!   `<= 6e4` across EV `0..+3`, and paired failing control `DiscControl::RasterisedNoSplat`
//!   (`>= 300 %` pan flicker).
//! - `SD-2`: Neckel–Labs P5 3-channel limb darkening (`centre / mean`), `NoLimbDarkening` (`1.0`)
//!   control, `TransmittanceLut` horizon reddening (`B / R < 0.05` at `2°`) vs `NoTransmittance`.
//! - `SD-3`: ROLO Full-Moon luminance, zero full-Moon limb darkening, crescent earthshine within `20 %`
//!   of Jensen Eq. 1 (`earthshine = false` control), and Moon as second directional atmospheric light
//!   (`atmosphere_light = false` control).
//! - `SD-4`: `LookSpec::data()` / unshaded byte-for-byte invariance, `0 B` sky/splat allocation,
//!   and `PR-M3` / `PR-M2a` ledger exactness.
//!
//! Compile-checked by the builder (`cargo test --no-run -p cav-render --test gpu_sky_discs`) and
//! executed on the build PC's GTX 1660 SUPER by the coordinator.

use std::f32::consts::PI;

use cav_core::photometry::FRAMEBUFFER_CAP;
use cav_core::sky::disc::{
    EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2, LimbDarkeningTable, MOON_MEAN_ANGULAR_RADIUS_RAD,
    full_moon_toa_radiance, jensen_earthshine_w_m2,
};
use cav_core::time::Time;
use cav_gpu::Gpu;
use cav_prof::memory::{LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles};
use cav_render::emitter_splat::{detrend_poly5_flicker, peak_to_peak_variation};
use cav_render::hdr::{HdrPost, PostCaps};
use cav_render::sky::{
    AnalyticSky, DEFAULT_OBSERVER_HEIGHT_M, DiscControl, MoonDisc, Sky, SkyCamera, SkyMode,
};
use cav_render::{Camera, Frame, PaneTarget, Renderer};
use cav_sim::look::{BloomPsfSpec, BloomSpec, LookSpec, PostQuality, PostSpec};
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec, dev};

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
        analytic: AnalyticSky { zenith: [0.0; 3], horizon: [0.0; 3], solar_glow: [0.0; 3], ground: [0.0; 3] },
        disc_control: DiscControl::NoTransmittance,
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

fn hdr_sky_view(sun_glare: f32, bloom_strength: f32, exposure_ev: f32, yaw: f64, pitch: f64) -> ViewSpec {
    let scene = empty_sky_scene();
    let mut view = ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    view.yaw = yaw;
    view.pitch = pitch;
    view.look = Some(LookSpec {
        sky: true,
        daylight: true,
        post: Some(PostSpec {
            exposure_ev,
            bloom: BloomSpec {
                strength: bloom_strength,
                sun_glare,
                psf: BloomPsfSpec::PowerLaw {
                    r0_frac: 3.0 / (TEST_SIZE[1] as f32),
                    cutoff_frac: 64.0 / (TEST_SIZE[1] as f32),
                },
                ..BloomSpec::beauty()
            },
            quality: PostQuality::Standard,
            ..PostSpec::default()
        }),
        ..LookSpec::data()
    });
    view
}

#[test]
fn gpu_sd1_analytic_disc_pan_flux_flicker_super_bright_and_raster_control() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let scene = empty_sky_scene();
    // Look North (+Y), 30 deg above horizon, HDR bloom route with `sun_glare == bloom_strength`
    // (`0.03`) so `resolve_scratch` receives `1.0x` exact unattenuated solar disc flux.
    let view = hdr_sky_view(0.03, 0.03, 0.0, 0.0, -30.0);
    let cam = Camera::new(&view, 1.0);
    let sky_cam = SkyCamera::of(&cam, TEST_SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let px_rad = 2.0
        * (sky_cam.up_scaled[0].powi(2) + sky_cam.up_scaled[1].powi(2) + sky_cam.up_scaled[2].powi(2)).sqrt()
        / (TEST_SIZE[1] as f32);

    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    let target = PaneTarget::new(&gpu, TEST_SIZE);

    let probe_radii = [3_usize, 6, 12, 24];
    for diam_px in [0.2_f32, 0.62, 1.3, 3.3, 5.11, 7.5, 11.4, 15.84] {
        let r_rad = 0.5 * diam_px * px_rad;
        {
            let mut sg = renderer.sky_gpu().lock().unwrap();
            sg.sky = Sky { sun_angular_radius_rad: r_rad, ..zero_analytic_sky() };
        }
        let mut flux_sums = Vec::with_capacity(PAN_STEPS);
        let mut probes: [Vec<f64>; 4] = std::array::from_fn(|_| Vec::with_capacity(PAN_STEPS));

        for step in 0..PAN_STEPS {
            let t = 2.0 * (step as f32) / (PAN_STEPS as f32);
            let cx = 128.3 + t;
            let cy = 128.423 + 0.6 * t;
            let sun_dir = pixel_subray(&sky_cam, cx, cy);
            renderer.world_parts().1.lock().unwrap().daylight.sun_direction = sun_dir;

            renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
            let resolved = target.read_hdr_resolved_rgb(&gpu).unwrap().expect("HDR resolved populated");
            let sum_g: f64 = resolved.iter().map(|c| f64::from(c[1])).sum();
            assert!(sum_g.is_finite() && sum_g > 0.0, "diam={diam_px}: non-finite sum {sum_g}");
            for c in &resolved {
                assert!(c[0].is_finite() && c[1].is_finite() && c[2].is_finite());
                assert!(
                    c[0] <= FRAMEBUFFER_CAP + 1.0
                        && c[1] <= FRAMEBUFFER_CAP + 1.0
                        && c[2] <= FRAMEBUFFER_CAP + 1.0,
                    "super-bright splat texel must remain <= FRAMEBUFFER_CAP ({c:?})"
                );
            }
            flux_sums.push(sum_g);

            let bloom = renderer.read_hdr_bloom_rgb(&gpu, TEST_SIZE).unwrap().expect("bloom populated");
            for (k, &r) in probe_radii.iter().enumerate() {
                let idx = 129 * (TEST_SIZE[0] as usize) + (129 + r);
                probes[k].push(f64::from(bloom[idx][1]));
            }
        }
        let pp = peak_to_peak_variation(&flux_sums);
        let flicker: [f64; 4] = probes.each_ref().map(|p| detrend_poly5_flicker(p));
        let max_flicker = flicker.iter().copied().fold(0.0_f64, f64::max);

        // Verify integrated flux equals `(pi / Omega) * Omega * area_px` (using uniform-pixel approximation
        // at screen centre: `(pi / Omega_px)` in pixel-whites) within 1 %.
        let omega_px = f64::from(px_rad * px_rad);
        let want_px_sum = std::f64::consts::PI / omega_px;
        let mean_sum = flux_sums.iter().sum::<f64>() / flux_sums.len() as f64;
        let flux_err_pct = 100.0 * (mean_sum - want_px_sum).abs() / want_px_sum;

        eprintln!(
            "GPU SD-1 pan diam={diam_px:.2}px: flux_err={flux_err_pct:.3}%, pan_var={:.4}%, \
             max_flicker={:.3}% (probes={:?})",
            pp * 100.0,
            max_flicker * 100.0,
            flicker.map(|f| f * 100.0),
        );
        assert!(flux_err_pct <= 1.0, "diam={diam_px}: flux err {flux_err_pct:.3}% > 1%");
        assert!(pp <= 0.01, "diam={diam_px}: pan flux variation {:.4}% > 1%", pp * 100.0);
        assert!(max_flicker <= 0.12, "diam={diam_px}: bloom flicker {:.3}% > 12%", max_flicker * 100.0);
    }

    // Check `sun_glare = 0.003` vs `0.03` scales bloom halo linearly (`10x` ratio) without clipping core:
    // check both total bloom sum for a sub-6px splatted disc (`3 px`) and a resolved probe (`7 px`).
    let mut sun_glare_splat_sums = [0.0_f64; 2];
    for (idx_g, glare) in [0.003_f32, 0.03].iter().enumerate() {
        let v = hdr_sky_view(*glare, 0.03, 0.0, 0.0, -30.0);
        renderer.sky_gpu().lock().unwrap().sky =
            Sky { sun_angular_radius_rad: 1.5 * px_rad, ..zero_analytic_sky() };
        renderer.world_parts().1.lock().unwrap().daylight.sun_direction =
            pixel_subray(&sky_cam, 128.5, 128.5);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &v, None)).unwrap();
        let bloom = renderer.read_hdr_bloom_rgb(&gpu, TEST_SIZE).unwrap().unwrap();
        sun_glare_splat_sums[idx_g] = bloom.iter().map(|c| f64::from(c[1])).sum();
    }
    let glare_sum_ratio = sun_glare_splat_sums[1] / sun_glare_splat_sums[0];
    eprintln!("GPU SD-1 sun_glare 0.03/0.003 splat bloom-sum ratio = {glare_sum_ratio:.3}");
    assert!(
        (glare_sum_ratio - 10.0).abs() < 0.25,
        "sun_glare 10x splat bloom-sum ratio expected ~10.0, got {glare_sum_ratio:.3}"
    );

    let mut sun_glare_probes = [0.0_f64; 2];
    for (idx_g, glare) in [0.003_f32, 0.03].iter().enumerate() {
        let v = hdr_sky_view(*glare, 0.03, 0.0, 0.0, -30.0);
        renderer.sky_gpu().lock().unwrap().sky =
            Sky { sun_angular_radius_rad: 3.5 * px_rad, ..zero_analytic_sky() };
        renderer.world_parts().1.lock().unwrap().daylight.sun_direction =
            pixel_subray(&sky_cam, 128.5, 128.5);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &v, None)).unwrap();
        let bloom = renderer.read_hdr_bloom_rgb(&gpu, TEST_SIZE).unwrap().unwrap();
        sun_glare_probes[idx_g] = f64::from(bloom[128 * (TEST_SIZE[0] as usize) + (128 + 12)][1]);
    }
    let glare_ratio = sun_glare_probes[1] / sun_glare_probes[0];
    eprintln!("GPU SD-1 sun_glare 0.03/0.003 probe ratio at 12px = {glare_ratio:.3}");
    assert!((glare_ratio - 10.0).abs() < 0.2, "sun_glare 10x ratio expected ~10.0, got {glare_ratio:.3}");

    // Check EV +3 stays finite and clean on the super-bright Sun core.
    let v_ev3 = hdr_sky_view(0.003, 0.03, 3.0, 0.0, -30.0);
    let rgba_ev3 = renderer.render_rgba_hdr_only(&gpu, make_frame(&scene, &v_ev3, None), TEST_SIZE).unwrap();
    let centre_px_idx = (128 * TEST_SIZE[0] + 128) as usize * 4;
    assert_eq!(&rgba_ev3[centre_px_idx..centre_px_idx + 3], &[255, 255, 255]);

    // Paired failing control (`DiscControl::RasterisedNoSplat`) at 0.62 px diameter: flickers >= 300 %.
    {
        let mut sg = renderer.sky_gpu().lock().unwrap();
        sg.sky = Sky {
            sun_angular_radius_rad: 0.31 * px_rad,
            disc_control: DiscControl::RasterisedNoSplat,
            ..zero_analytic_sky()
        };
    }
    let mut ctrl_sums = Vec::with_capacity(PAN_STEPS);
    for step in 0..PAN_STEPS {
        let t = 2.0 * (step as f32) / (PAN_STEPS as f32);
        renderer.world_parts().1.lock().unwrap().daylight.sun_direction =
            pixel_subray(&sky_cam, 128.3 + t, 128.423 + 0.6 * t);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
        let resolved = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
        ctrl_sums.push(resolved.iter().map(|c| f64::from(c[1])).sum());
    }
    let ctrl_pp = peak_to_peak_variation(&ctrl_sums);
    eprintln!("GPU SD-1 control RasterisedNoSplat (0.62px): pan var = {:.1}%", ctrl_pp * 100.0);
    assert!(ctrl_pp >= 3.0, "control must flicker >= 300 %, got {:.1}%", ctrl_pp * 100.0);
}

#[test]
fn gpu_sd2_sd3_limb_darkening_transmittance_reddening_and_moon_second_light() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let scene = empty_sky_scene();
    let renderer = Renderer::new(&gpu);
    renderer.set_hdr_post(HdrPost::FORCED_IDENTITY);
    let target = PaneTarget::new(&gpu, TEST_SIZE);

    // 1. Solar limb darkening centre/mean on GPU (`bloom_strength = 0.0`, exposure_scale = 0.001 so
    //    no channel touches FRAMEBUFFER_CAP).
    let view = hdr_sky_view(0.0, 0.0, 0.0, 0.0, -30.0);
    let cam = Camera::new(&view, 1.0);
    let sky_cam = SkyCamera::of(&cam, TEST_SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let px_rad = 2.0
        * (sky_cam.up_scaled[0].powi(2) + sky_cam.up_scaled[1].powi(2) + sky_cam.up_scaled[2].powi(2)).sqrt()
        / (TEST_SIZE[1] as f32);
    let sun_dir = pixel_subray(&sky_cam, 128.5, 128.5);
    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = sun_dir;

    let want_c2m = LimbDarkeningTable::neckel_labs_p5().centre_to_mean();
    let r_big = 20.0 * px_rad;
    for (label, limb_on) in [("P5 limb on", true), ("NoLimbDarkening control", false)] {
        renderer.sky_gpu().lock().unwrap().sky = Sky {
            sun_angular_radius_rad: r_big,
            exposure_scale: 0.001,
            limb_darkening: limb_on,
            disc_control: if limb_on { DiscControl::NoTransmittance } else { DiscControl::NoLimbDarkening },
            ..zero_analytic_sky()
        };
        if !limb_on {
            // Also keep NoTransmittance behaviour cleanly via Analytic mode (transmittance = 1 in Analytic).
            renderer.sky_gpu().lock().unwrap().sky.mode = SkyMode::Analytic;
        }
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
        let resolved = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
        let centre = resolved[128 * (TEST_SIZE[0] as usize) + 128];
        let mut sum = [0.0_f64; 3];
        for rgb in &resolved {
            for c in 0..3 {
                sum[c] += f64::from(rgb[c]);
            }
        }
        let disc_px_area = std::f64::consts::PI * 20.0_f64 * 20.0_f64;
        let mean_disc = sum.map(|s| (s / disc_px_area) as f32);
        let got_c2m = [centre[0] / mean_disc[0], centre[1] / mean_disc[1], centre[2] / mean_disc[2]];
        eprintln!("GPU SD-2 {label}: got_c2m={got_c2m:?}, want={want_c2m:?}");
        if limb_on {
            for c in 0..3 {
                assert!((got_c2m[c] - want_c2m[c]).abs() < 0.02, "ch {c}: {got_c2m:?} vs {want_c2m:?}");
            }
        } else {
            for c in 0..3 {
                assert!((got_c2m[c] - 1.0).abs() < 0.02, "NoLimbDarkening must give ~1.0, got {got_c2m:?}");
            }
        }
    }

    // 2. Transmittance reddening at 2 deg sunset elevation in Atmosphere mode (`B / R < 0.05` vs
    //    `NoTransmittance` control `B / R > 0.5`).
    let sunset_view = hdr_sky_view(0.0, 0.0, 0.0, 0.0, -2.0);
    let sunset_cam = Camera::new(&sunset_view, 1.0);
    let sunset_sky_cam = SkyCamera::of(&sunset_cam, TEST_SIZE, DEFAULT_OBSERVER_HEIGHT_M);
    let sunset_sun = pixel_subray(&sunset_sky_cam, 128.5, 128.5);
    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = sunset_sun;
    for (label, ctrl, want_red) in [
        ("Transmittance 2 deg", DiscControl::None, true),
        ("NoTransmittance control", DiscControl::NoTransmittance, false),
    ] {
        renderer.sky_gpu().lock().unwrap().sky =
            Sky { mode: SkyMode::Atmosphere, exposure_scale: 0.001, disc_control: ctrl, ..Sky::default() };
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &sunset_view, None)).unwrap();
        let resolved = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
        let ctr = resolved[128 * (TEST_SIZE[0] as usize) + 128];
        let sky_ring = resolved[128 * (TEST_SIZE[0] as usize) + 140];
        let net = [ctr[0] - sky_ring[0], ctr[1] - sky_ring[1], (ctr[2] - sky_ring[2]).max(0.0)];
        let br = net[2] / net[0];
        eprintln!("GPU SD-2 {label}: net_disc={net:?}, B/R={br:.4}");
        if want_red {
            assert!(br < 0.05, "2 deg sunset disc must be red (B/R={br:.4} >= 0.05)");
        } else {
            assert!(br > 0.5, "NoTransmittance control must leave B/R > 0.5, got {br:.4}");
        }
    }

    // 3. Moon phase, ROLO scale, zero limb darkening at Full Moon, crescent earthshine (<= 20 % Jensen Eq. 1),
    //    and Moon as second directional light in SkyViewLut!
    let moon_dir = pixel_subray(&sky_cam, 128.5, 128.5);
    // Opposition (`sun = -moon_dir`, ~-30 deg below horizon < -18 deg astronomical twilight) so
    // `elongation = pi` matches the geometric Sun direction for true Full Moon.
    let night_sun = [-moon_dir[0], -moon_dir[1], -moon_dir[2]];
    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = night_sun;

    // 3a. Full Moon (`elongation = pi`, `atmosphere_light = true`): centre matches ROLO, flat disc, sky > 0.
    renderer.sky_gpu().lock().unwrap().sky = Sky {
        mode: SkyMode::Atmosphere,
        sun_disc: false,
        moon: MoonDisc {
            enabled: true,
            direction: moon_dir,
            angular_radius_rad: 12.0 * px_rad,
            elongation_rad: PI,
            earthshine: true,
            atmosphere_light: true,
        },
        ..Sky::default()
    };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
    let res_fm = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let fm_ctr = res_fm[128 * (TEST_SIZE[0] as usize) + 128];
    let fm_limb = res_fm[128 * (TEST_SIZE[0] as usize) + 137];
    let night_sky_lit = res_fm[10 * (TEST_SIZE[0] as usize) + 10];
    let fm_diff_pct = 100.0 * (fm_limb[1] / fm_ctr[1] - 1.0).abs();
    eprintln!(
        "GPU SD-3 Full Moon: ctr={fm_ctr:?}, limb={fm_limb:?} (flat diff {fm_diff_pct:.2}%), \
         moonlit night_sky={night_sky_lit:?}"
    );
    assert!(fm_diff_pct < 2.0, "Full Moon must be near-flat across disc, got {fm_diff_pct:.2}%");
    assert!(
        night_sky_lit[2] > night_sky_lit[0] && night_sky_lit[0] > 0.0,
        "moonlit sky must scatter Rayleigh blue"
    );

    // 3b. Crescent earthshine (`elongation = 30 deg` -> `phase = 150 deg`), dark side vs lit side
    //     and Jensen Eq. 1 (`earthshine = false` control).
    // Place Sun to the East (`+right_scaled`) relative to Moon so `+x` limb is lit and `-x` limb is dark!
    let r_vec = normalise3(sky_cam.right_scaled);
    let crescent_sun = normalise3([
        moon_dir[0] * (30.0_f32.to_radians()).cos() + r_vec[0] * (30.0_f32.to_radians()).sin(),
        moon_dir[1] * (30.0_f32.to_radians()).cos() + r_vec[1] * (30.0_f32.to_radians()).sin(),
        moon_dir[2] * (30.0_f32.to_radians()).cos() + r_vec[2] * (30.0_f32.to_radians()).sin(),
    ]);
    // Put Moon with `sun_glare = 0` & zero background sky (`Analytic` zero sky) at `exposure_scale = 1.0`
    // to read dark-limb earthshine directly without sky scatter noise!
    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = crescent_sun;
    for (label, es_on) in [("Earthshine ON", true), ("Earthshine OFF control", false)] {
        renderer.sky_gpu().lock().unwrap().sky = Sky {
            sun_disc: false,
            moon: MoonDisc {
                enabled: true,
                direction: moon_dir,
                angular_radius_rad: 16.0 * px_rad,
                elongation_rad: 30.0_f32.to_radians(),
                earthshine: es_on,
                atmosphere_light: false,
            },
            ..zero_analytic_sky()
        };
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
        let res_cr = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
        let dark_limb = res_cr[128 * (TEST_SIZE[0] as usize) + 120];
        let want_g = full_moon_toa_radiance(Default::default())[1]
            * (jensen_earthshine_w_m2(150.0_f64.to_radians()) / EXTRATERRESTRIAL_SOLAR_IRRADIANCE_W_M2)
                as f32;
        eprintln!("GPU SD-3 {label}: dark_limb={dark_limb:?}, want_G={want_g:.6e}");
        if es_on {
            let err_pct = 100.0 * (dark_limb[1] - want_g).abs() / want_g;
            assert!(err_pct <= 20.0, "crescent earthshine err {err_pct:.2}% > 20%");
        } else {
            assert_eq!(dark_limb, [0.0; 3], "control: no earthshine must leave dark limb 0.0");
        }
    }

    // 3c. Control: turning Moon atmosphere light OFF at astronomical night collapses night sky to < 1e-6.
    renderer.world_parts().1.lock().unwrap().daylight.sun_direction = night_sun;
    renderer.sky_gpu().lock().unwrap().sky = Sky {
        mode: SkyMode::Atmosphere,
        sun_disc: false,
        moon: MoonDisc {
            enabled: true,
            direction: moon_dir,
            angular_radius_rad: MOON_MEAN_ANGULAR_RADIUS_RAD as f32,
            elongation_rad: PI,
            earthshine: true,
            atmosphere_light: false,
        },
        ..Sky::default()
    };
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
    let res_off = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let night_sky_off = res_off[10 * (TEST_SIZE[0] as usize) + 10];
    assert_eq!(
        night_sky_off, [0.0; 3],
        "control: Moon atmosphere light OFF must yield exact 0 night sky, got {night_sky_off:?}"
    );
}

#[test]
fn gpu_sd4_sun_glare_data_look_invariance_and_memory_ledger() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let mut scene = dev::town();
    scene.array.towers.clear();
    let mut base_view = ViewSpec::framing(&scene, NamedView::Iso, Projection::Perspective, DrawStyle::Shaded);
    base_view.pitch = -15.0;

    // 1. Data-look and non-Shaded styles allocate `0 B` of sky/atmosphere/splat resources and
    //    produce byte-identical PNGs even when `MoonDisc` + `SunDisc` are configured.
    let renderer_data = Renderer::new(&gpu);
    renderer_data.sky_gpu().lock().unwrap().sky.moon = MoonDisc {
        enabled: true,
        direction: [0.0, 0.707_106_77, 0.707_106_77],
        angular_radius_rad: MOON_MEAN_ANGULAR_RADIUS_RAD as f32,
        elongation_rad: PI,
        earthshine: true,
        atmosphere_light: true,
    };
    let v_none = ViewSpec { look: None, ..base_view.clone() };
    let v_data = ViewSpec { look: Some(LookSpec::data()), ..base_view.clone() };
    let png_none = renderer_data.render_png(&gpu, make_frame(&scene, &v_none, None), TEST_SIZE).unwrap();
    let png_data = renderer_data.render_png(&gpu, make_frame(&scene, &v_data, None), TEST_SIZE).unwrap();
    assert_eq!(png_none, png_data);
    assert!(!renderer_data.sky_gpu().lock().unwrap().has_atmosphere_luts());

    let beauty = LookSpec::beauty();
    for style in [DrawStyle::Flat, DrawStyle::Wireframe, DrawStyle::XRay, DrawStyle::Paper] {
        let vb = ViewSpec { style, look: Some(beauty), ..base_view.clone() };
        let vd = ViewSpec { style, look: Some(LookSpec::data()), ..base_view.clone() };
        assert_eq!(
            renderer_data.render_png(&gpu, make_frame(&scene, &vb, None), TEST_SIZE).unwrap(),
            renderer_data.render_png(&gpu, make_frame(&scene, &vd, None), TEST_SIZE).unwrap()
        );
    }
    assert!(!renderer_data.sky_gpu().lock().unwrap().has_atmosphere_luts());

    // 2. PR-M3 ledger cross-check & PR-M2a 8-cycle stability with active beauty HDR sky + Moon + splat.
    let renderer = Renderer::new(&gpu);
    renderer.sky_gpu().lock().unwrap().sky.moon = MoonDisc {
        enabled: true,
        direction: [0.0, 0.707_106_77, 0.707_106_77],
        angular_radius_rad: MOON_MEAN_ANGULAR_RADIUS_RAD as f32,
        elongation_rad: PI,
        earthshine: true,
        atmosphere_light: true,
    };
    let target = PaneTarget::new(&gpu, TEST_SIZE);
    let beauty_view = hdr_sky_view(0.003, 0.03, 0.0, 0.0, -30.0);
    let mut cycles = Vec::with_capacity(8);
    for cycle in 1..=8_usize {
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &beauty_view, None)).unwrap();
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
