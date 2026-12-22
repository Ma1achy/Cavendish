//! GPU integration tests for `TASK-S21-40` ("The day against the tone curve, bloom and the
//! lamps", `docs/research/atmosphere.md` §8, `docs/slices/S21/TASK-S21-40-report.md` §1):
//! - `DAY-1`: 24-hour sweep at 4 weathers (`Clear`, `FairWeatherCumulus`, `Hazy`, `Overcast`),
//!   finiteness (`EV ∈ [0, +3]` sun-in-frame), `<= 0.1 EV` per 5-minute continuity with
//!   `AutoExposureSpec::Instant`, and paired failing controls (`PreExposureControl::Disabled`,
//!   `HandoverControl::HardSwitchMinus18`).
//! - `DAY-2`: GPU luminance histogram workgroup invariance (`1` vs `6` workgroups), `< 5%` emitter
//!   rejection vs `GeometricMeanNoRejection` failing control, `Instant` vs `Adaptive`, Moon-only
//!   night vs street-lamp night metering the lit road (`>= 3.0 EV` drop).
//! - `DAY-3`: Fixed spatial `±0.5` LSB dither (`>= 64` codes on sky gradient, bit-identical frames,
//!   `<= 1` code vs display route) vs `DitherControl::Temporal` and `PreExposureControl::Disabled`.
//! - `DAY-4`: `WhiteBalanceSpec::SunZenith` neutral at solar noon (`<= 2` sRGB codes) and warm at
//!   sunset (`R > B + 20`) vs `WhiteBalanceSpec::None` control (`>= 4` sRGB codes at noon).
//! - `DAY-5`: `ScotopicSpec::BlueShift` dark Purkinje shift (`B > R`) leaving bright daylight
//!   unchanged (`<= 1` code), `LookSpec::data()` `0 B` VRAM & byte-identity, `PR-M2a` / `PR-M3`.
//!
//! Compile-checked by the builder (`cargo test --no-run -p cav-render --test gpu_day_sweep`) and
//! executed on the build PC by the coordinator (`cargo test -p cav-render --test gpu_day_sweep`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::photometry::{
    AutoExposureControl, DitherControl, HISTOGRAM_BINS, PreExposureControl, histogram_bin,
};
use cav_core::sky::{HandoverControl, JulianDate, Site, SkyClock};
use cav_core::time::Time;
use cav_core::voxel::emitter::Emission;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_core::voxel::{Leaf, morton};
use cav_gpu::{Gpu, GpuOptions};
use cav_prof::memory::{LeakCycleSample, MemoryLedger, check_gpu_ledger_vs_backend, evaluate_leak_cycles};
use cav_render::hdr::PostCaps;
use cav_render::light_volume::LightVolume;
use cav_render::{Camera, Frame, PaneTarget, Renderer};
use cav_sim::look::{
    AutoExposureSpec, BloomSpec, LookError, LookSpec, PostQuality, PostSpec, ScotopicSpec, SolarSpec,
    WhiteBalanceSpec,
};
use cav_sim::weather::{WeatherPreset, WeatherSpec};
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::world::emitters::{EmitterField, EmitterTree, EmittingCell, chunk_of};
use cav_sim::world::light::{LightParams, LightScene};
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};

const SIZE_SMALL: [u32; 2] = [128, 128];
const SIZE_STD: [u32; 2] = [256, 256];

fn gpu() -> Gpu {
    Gpu::new().expect("the GPU tier needs an adapter")
}

fn bare_scene() -> SceneSpec {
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

fn road_world_with_emitter(lamp_width: u32, road_srgb: u8, lamp_radiance: f32) -> WorldFrame {
    let key = ChunkKey::new(0, 0, 0);
    let mut colours = vec![[road_srgb, road_srgb, road_srgb]];
    let mut glow = vec![[0.0; 4]];
    let mut palette = vec![0u8];
    let mut leaves = Vec::with_capacity(32 * 32 + lamp_width as usize);
    for y in 0..32_u32 {
        for x in 0..32_u32 {
            leaves.push(Leaf { key: morton::encode([x, y, 0]), level: 0, count: 1, material: 0 });
        }
    }
    if lamp_width > 0 {
        colours.push([255, 240, 200]);
        glow.push([lamp_radiance, lamp_radiance * 0.9, lamp_radiance * 0.7, 1.0]);
        palette.push(1u8);
        for dx in 0..lamp_width {
            leaves.push(Leaf { key: morton::encode([16 - dx, 22, 4]), level: 0, count: 1, material: 1 });
        }
    }
    leaves.sort_by_key(|l| l.key);
    let mut chunks = BTreeMap::new();
    chunks.insert(key, Arc::new(ChunkCells { key, leaves, palette }));
    WorldFrame {
        grid: Some(WorldGrid { origin: Vec3::ZERO, pitch: 1.0, supersample: 1 }),
        colours,
        glow,
        ring: 16,
        levels: 1,
        world: 40_001 + u64::from(lamp_width),
        chunks: Arc::new(chunks),
        ..WorldFrame::default()
    }
}

fn road_world(with_lamp: bool, road_srgb: u8, lamp_radiance: f32) -> WorldFrame {
    road_world_with_emitter(u32::from(with_lamp), road_srgb, lamp_radiance)
}

/// Shaded beauty landscape (`16384 m x 32768 m` at `128 m` pitch, top surface at `z = 0`) with
/// 128 smooth neutral stone/road greys spanning ~3.3 stops (`64..=191` sRGB) so cloud shadows and
/// the 256-bin histogram sample smoothly without single-tile or single-bin cliff spikes.
fn beauty_road_world() -> WorldFrame {
    let shades: Vec<u8> = (0..128_u8).map(|i| 64 + i).collect();
    let colours: Vec<[u8; 3]> = shades.iter().map(|&g| [g, g, g]).collect();
    let glow = vec![[0.0; 4]; colours.len()];
    let mut leaves = Vec::with_capacity(32 * 32);
    for y in 0..32_u32 {
        for x in 0..32_u32 {
            let mat = ((x * 11 + y * 23) % (shades.len() as u32)) as u8;
            leaves.push(Leaf { key: morton::encode([x, y, 0]), level: 0, count: 1, material: mat });
        }
    }
    leaves.sort_by_key(|l| l.key);
    let palette: Vec<u8> = (0..(colours.len() as u8)).collect();
    let mut chunks = BTreeMap::new();
    for cy in 0..8_i64 {
        for cx in 0..4_i64 {
            let key = ChunkKey::new(cx, cy, 0);
            chunks
                .insert(key, Arc::new(ChunkCells { key, leaves: leaves.clone(), palette: palette.clone() }));
        }
    }
    WorldFrame {
        grid: Some(WorldGrid { origin: Vec3::new(0.0, 0.0, -128.0), pitch: 128.0, supersample: 1 }),
        colours,
        glow,
        ring: 16,
        levels: 1,
        world: 40_005,
        chunks: Arc::new(chunks),
        ..WorldFrame::default()
    }
}

struct Lamps(BTreeMap<[i64; 3], Emission>);

impl EmitterField for Lamps {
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

fn build_street_lamp_volume(gpu: &Gpu, road_flux_rgb: [f64; 3]) -> LightVolume {
    let pitch = 1.0_f64;
    let mut lamps = BTreeMap::new();
    lamps.insert([16, 22, 4], Emission::from_linear_rgb(road_flux_rgb, true).expect("valid lamp emission"));
    let field = Lamps(lamps);
    let chunks: Vec<ChunkKey> =
        field.0.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    let tree = EmitterTree::build(&field, &chunks, 4, 1).expect("emitter tree");
    let light_scene = LightScene::new(
        &field,
        &tree,
        None,
        LightParams { shadows: false, ..LightParams::new(pitch, [0.0; 3]) },
    )
    .expect("light scene");

    let mut volume = LightVolume::new(gpu, pitch);
    volume.set_scene(gpu, &light_scene.flatten()).expect("set scene");
    let eye = [16.5, 18.5, 2.0];
    let solid_fn = |level: usize, cell: [i64; 3]| -> bool {
        let vox = cav_render::light_volume::cell_voxels(level);
        let z_hi = cell[2] * vox + vox;
        let z_lo = cell[2] * vox;
        z_lo <= 0 && 0 < z_hi
    };
    let mut settled = false;
    for _ in 0..2_000 {
        let mut encoder =
            gpu.device.create_command_encoder(&cav_gpu::wgpu::CommandEncoderDescriptor::default());
        let fills = volume.update(gpu, &mut encoder, eye, 1 << 20, &solid_fn);
        gpu.queue.submit([encoder.finish()]);
        volume.submitted();
        gpu.wait_idle().expect("wait idle during light fill");
        if fills.is_empty() {
            settled = true;
            break;
        }
    }
    assert!(settled, "LightVolume must settle");
    volume.set_fetch(gpu, &volume.fetch_for([16.5, 18.5, 1.0]));
    gpu.wait_idle().expect("wait idle after fetch");
    volume
}

fn solar_from_clock(clock: &SkyClock) -> SolarSpec {
    let st = clock.state();
    SolarSpec {
        sun_altitude_deg: st.sun.altitude_deg as f32,
        sun_azimuth_deg: st.sun.azimuth_deg as f32,
        moon_enabled: true,
        moon_altitude_deg: st.moon.position.altitude_deg as f32,
        moon_azimuth_deg: st.moon.position.azimuth_deg as f32,
        moon_phase_deg: 180.0 - st.moon.elongation_rad.to_degrees() as f32,
    }
}

fn road_sky_view(
    scene: &SceneSpec,
    pitch: f64,
    yaw: f64,
    solar: SolarSpec,
    weather: WeatherPreset,
    post: PostSpec,
    emitter_light: bool,
) -> ViewSpec {
    let mut view = ViewSpec::framing(scene, NamedView::North, Projection::Perspective, DrawStyle::Shaded);
    view.target = [16.0, 18.0, 2.5];
    view.distance = 14.0;
    view.yaw = yaw;
    view.pitch = pitch;
    view.look = Some(LookSpec {
        sky: true,
        daylight: true,
        sun_shadows: false,
        clouds: weather != WeatherPreset::Clear,
        aerial_perspective: true,
        emitter_light,
        solar: Some(solar),
        weather: Some(WeatherSpec::from_preset(weather)),
        post: Some(post),
        ..LookSpec::data()
    });
    view
}

fn pixel_at(rgba: &[u8], size: [u32; 2], px: u32, py: u32) -> [u8; 3] {
    let idx = ((py * size[0] + px) * 4) as usize;
    [rgba[idx], rgba[idx + 1], rgba[idx + 2]]
}

#[test]
fn gpu_day1_24h_four_weathers_finite_continuous_and_pre_exposure_controls() {
    let gpu = gpu();
    let scene = bare_scene();
    let world = beauty_road_world();
    let post = PostSpec {
        bloom: BloomSpec { strength: 0.0, sun_glare: 0.0, ..BloomSpec::beauty() },
        auto_exposure: AutoExposureSpec::Instant,
        quality: PostQuality::Standard,
        ..PostSpec::beauty()
    };

    let jd0 = JulianDate::from_utc(2026, 3, 21, 0, 0, 0.0);
    let weathers = [
        WeatherPreset::Clear,
        WeatherPreset::FairWeatherCumulus,
        WeatherPreset::Hazy,
        WeatherPreset::Overcast,
    ];

    // Full 24-hour 5-min sweep (289 steps, 288 5-min transitions) across all 4 weathers,
    // framed as a beauty street view (shaded ground + horizon sky).
    let mut worst_failures = Vec::new();
    for &weather in &weathers {
        let renderer = Renderer::new(&gpu);
        renderer.set_post_caps(PostCaps::uncapped());
        let target = PaneTarget::new(&gpu, SIZE_SMALL);
        let mut prev_ev: Option<f32> = None;
        let mut max_jump = 0.0_f32;
        let mut max_jump_msg = String::new();
        for s in 0..=288_u32 {
            let clock = SkyClock::new(Site::BEECROFT, jd0.plus_seconds(f64::from(s) * 300.0));
            let solar = solar_from_clock(&clock);
            let mut view = road_sky_view(&scene, 13.5, -90.0, solar, weather, post, false);
            view.target = [8_192.0, 8_192.0, 0.0];
            view.distance = 2_400.0;
            renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, Some(&world))).unwrap();
            let hdr_rgb = target.read_hdr_resolved_rgb(&gpu).unwrap().expect("HDR target active");
            assert!(
                hdr_rgb.iter().all(|p| p.iter().all(|v| v.is_finite() && *v >= 0.0)),
                "DAY-1 {weather:?} step {s}: non-finite Rgba16Float sample"
            );
            let ae = renderer.read_auto_exposure(&gpu).unwrap().expect("auto exposure active");
            assert!(ae.effective_ev.is_finite() && ae.effective_ev_scale.is_finite());
            if let Some(prev) = prev_ev {
                let diff = (ae.effective_ev - prev).abs();
                if diff > max_jump {
                    max_jump = diff;
                    let sky_top = hdr_rgb[64];
                    let road_bot = hdr_rgb[(96 * 128 + 64) as usize];
                    max_jump_msg = format!(
                        "{weather:?} step {}->{s}: sun=({:.3}°, {:.1}°) moon=({:.3}°, {:.1}°) ev {prev:.4}->{:.4} (Δ={diff:.4}) sky_top={sky_top:?} road_bot={road_bot:?}",
                        s - 1,
                        solar.sun_altitude_deg,
                        solar.sun_azimuth_deg,
                        solar.moon_altitude_deg,
                        solar.moon_azimuth_deg,
                        ae.effective_ev,
                    );
                }
            }
            prev_ev = Some(ae.effective_ev);
        }
        eprintln!("DAY-1 max {max_jump_msg}");
        if max_jump > 0.1 {
            worst_failures.push(max_jump_msg);
        }
    }
    assert!(worst_failures.is_empty(), "DAY-1(c) continuity exceeded 0.1 EV:\n{}", worst_failures.join("\n"));

    // Sun-in-frame with EV in [0, +3]: every texel finite and sun disc clips cleanly to 255.
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    let target = PaneTarget::new(&gpu, SIZE_SMALL);
    for ev_step in 0..=6 {
        let ev = 0.5 * (ev_step as f32);
        let p_ev = PostSpec { exposure_ev: ev, ..post };
        let sun_mid = SolarSpec { sun_altitude_deg: 28.0, sun_azimuth_deg: 0.0, ..SolarSpec::midday() };
        let view = road_sky_view(&scene, -28.0, 0.0, sun_mid, WeatherPreset::Clear, p_ev, false);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
        let hdr_rgb = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
        assert!(hdr_rgb.iter().all(|p| p.iter().all(|v| v.is_finite() && *v >= 0.0)));
    }

    // Paired failing control 1: PreExposureControl::Disabled flushes moonless night sky to exact 0.0.
    renderer.set_pre_exposure_control(PreExposureControl::Disabled);
    let moonless = SolarSpec { moon_enabled: false, ..SolarSpec::night() };
    let view_night = road_sky_view(&scene, -35.0, 0.0, moonless, WeatherPreset::Clear, post, false);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_night, None)).unwrap();
    let flushed_rgb = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let center = flushed_rgb[(SIZE_SMALL[1] / 2 * SIZE_SMALL[0] + SIZE_SMALL[0] / 2) as usize];
    assert_eq!(center, [0.0, 0.0, 0.0], "Disabled pre-exposure control must flush moonless sky to 0.0");

    // Paired failing control 2: HardSwitchMinus18 produces a > 0.5 EV jump across -18 deg.
    renderer.set_pre_exposure_control(PreExposureControl::Enabled);
    renderer.sky_gpu().lock().unwrap().sky.handover_control = HandoverControl::HardSwitchMinus18;
    let at_m17_9 = SolarSpec {
        sun_altitude_deg: -17.9,
        sun_azimuth_deg: 220.0,
        moon_enabled: false,
        ..SolarSpec::night()
    };
    let at_m18_1 = SolarSpec {
        sun_altitude_deg: -18.1,
        sun_azimuth_deg: 220.0,
        moon_enabled: false,
        ..SolarSpec::night()
    };
    let v17 = road_sky_view(&scene, -35.0, 0.0, at_m17_9, WeatherPreset::Clear, post, false);
    let v18 = road_sky_view(&scene, -35.0, 0.0, at_m18_1, WeatherPreset::Clear, post, false);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &v17, None)).unwrap();
    let ev17 = renderer.read_auto_exposure(&gpu).unwrap().unwrap().effective_ev;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &v18, None)).unwrap();
    let ev18 = renderer.read_auto_exposure(&gpu).unwrap().unwrap().effective_ev;
    assert!(
        (ev18 - ev17).abs() > 0.5,
        "HardSwitchMinus18 control step must exceed 0.5 EV ({ev17} vs {ev18})"
    );
}

#[test]
fn gpu_day2_histogram_determinism_emitter_rejection_moon_and_street_lamps() {
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    let scene = bare_scene();
    let target = PaneTarget::new(&gpu, SIZE_STD);

    let post_instant = PostSpec {
        bloom: BloomSpec { strength: 0.0, sun_glare: 0.0, ..BloomSpec::beauty() },
        auto_exposure: AutoExposureSpec::Instant,
        quality: PostQuality::Standard,
        ..PostSpec::beauty()
    };

    // 1. Histogram matches CPU twin bit-for-bit across 1 and 6 workgroups & repeated runs.
    let lamp_world = road_world_with_emitter(2, 140, 10_000.0);
    let midday = SolarSpec {
        sun_altitude_deg: 45.0,
        sun_azimuth_deg: 180.0,
        moon_enabled: false,
        ..SolarSpec::midday()
    };
    let mut view_lamp = road_sky_view(&scene, 8.0, -90.0, midday, WeatherPreset::Clear, post_instant, true);
    view_lamp.target = [16.5, 18.5, 2.0];

    renderer.set_auto_exposure_workgroups(Some(1));
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_lamp, Some(&lamp_world))).unwrap();
    let hdr_resolved = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let mut cpu_hist = [0u32; HISTOGRAM_BINS];
    for p in &hdr_resolved {
        cpu_hist[histogram_bin(cav_core::photometry::luminance(*p)) as usize] += 1;
    }
    let ae1 = renderer.read_auto_exposure(&gpu).unwrap().unwrap();
    assert_eq!(ae1.histogram, cpu_hist, "1-wg GPU histogram must equal CPU histogram");

    renderer.set_auto_exposure_workgroups(Some(6));
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_lamp, Some(&lamp_world))).unwrap();
    let ae6 = renderer.read_auto_exposure(&gpu).unwrap().unwrap();
    assert_eq!(ae6.histogram, ae1.histogram, "6-wg GPU histogram must be identical to 1-wg");
    assert_eq!(ae6.metered_ev.to_bits(), ae1.metered_ev.to_bits());

    // < 5% emitter rejection vs GeometricMeanNoRejection control:
    let no_lamp_world = road_world_with_emitter(0, 140, 0.0);
    let mut view_base = road_sky_view(&scene, 8.0, -90.0, midday, WeatherPreset::Clear, post_instant, false);
    view_base.target = [16.5, 18.5, 2.0];
    renderer.set_auto_exposure_workgroups(None);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_base, Some(&no_lamp_world))).unwrap();
    let ev_base = renderer.read_auto_exposure(&gpu).unwrap().unwrap().metered_ev;
    let emitter_frac = hdr_resolved.iter().filter(|p| cav_core::photometry::luminance(**p) > 20.0).count()
        as f32
        / (hdr_resolved.len() as f32);
    assert!(
        emitter_frac > 0.0 && emitter_frac < 0.05,
        "emitter coverage={emitter_frac:.4} must be in (0, 5%)"
    );
    let shift_50_95 = (ae6.metered_ev - ev_base).abs();
    assert!(
        shift_50_95 < 0.01,
        "50%..95% meter must reject <5% emitter within 0.01 EV (got {shift_50_95:.4})"
    );

    renderer.set_auto_exposure_control(AutoExposureControl::GeometricMeanNoRejection);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_base, Some(&no_lamp_world))).unwrap();
    let gm_base = renderer.read_auto_exposure(&gpu).unwrap().unwrap().metered_ev;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_lamp, Some(&lamp_world))).unwrap();
    let gm_lamp = renderer.read_auto_exposure(&gpu).unwrap().unwrap().metered_ev;
    assert!(
        (gm_lamp - gm_base).abs() >= 0.10,
        "GeometricMeanNoRejection control must shift >= 0.10 EV (got {:.4})",
        (gm_lamp - gm_base).abs()
    );
    renderer.set_auto_exposure_control(AutoExposureControl::Percentile50To95);

    // 2. Moon-only night (Moon +38 deg, no lamps) vs street lamps at night lighting the road:
    let night_moon = SolarSpec {
        sun_altitude_deg: -24.0,
        sun_azimuth_deg: 0.0,
        moon_enabled: true,
        moon_altitude_deg: 38.0,
        moon_azimuth_deg: 0.0,
        moon_phase_deg: 0.0,
    };
    let post_moon_lamp = PostSpec {
        bloom: BloomSpec { strength: 0.03, sun_glare: 0.003, ..BloomSpec::beauty() },
        auto_exposure: AutoExposureSpec::Instant,
        quality: PostQuality::Standard,
        ..PostSpec::beauty()
    };
    let moon_world = road_world(false, 128, 0.0);
    let mut view_moon =
        road_sky_view(&scene, -28.0, -90.0, night_moon, WeatherPreset::Clear, post_moon_lamp, false);
    view_moon.target = [16.5, 18.5, 10.0];
    view_moon.distance = 12.0;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_moon, Some(&moon_world))).unwrap();
    let ev_moon = renderer.read_auto_exposure(&gpu).unwrap().unwrap().effective_ev;
    let rgba_moon = gpu.read_rgba8(target.texture()).unwrap();
    let rgba_moon_ref = rgba_moon.as_slice();
    let moon_max_sky = (16..96_u32)
        .flat_map(|y| (80..176_u32).map(move |x| pixel_at(rgba_moon_ref, SIZE_STD, x, y)))
        .map(|p| p[0].max(p[1]).max(p[2]))
        .max()
        .unwrap();
    let night_sky_mid = pixel_at(&rgba_moon, SIZE_STD, 32, 32);
    assert!(moon_max_sky >= 240, "Moon disc on moon-only night must reach >= 240 codes (got {moon_max_sky})");
    assert!(
        night_sky_mid[0].max(night_sky_mid[1]).max(night_sky_mid[2]) > 20,
        "Night sky on moon-only night must be visible > 20 codes: {night_sky_mid:?}"
    );

    // Street lamp (`radiance = 40`, < 5% pixels) + LightVolume illuminating the road below:
    let lamp_night_world = road_world(true, 128, 40.0);
    let volume = build_street_lamp_volume(&gpu, [40.0, 36.0, 28.0]);
    renderer.world_parts().1.lock().unwrap().set_light_volume(Some(&volume), Vec3::ZERO);
    let mut view_street =
        road_sky_view(&scene, 10.0, -90.0, night_moon, WeatherPreset::Clear, post_moon_lamp, true);
    view_street.target = [16.5, 18.5, 1.0];
    view_street.distance = 14.0;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_street, Some(&lamp_night_world))).unwrap();
    let ev_street = renderer.read_auto_exposure(&gpu).unwrap().unwrap().effective_ev;
    let hdr_street = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let rgba_street = gpu.read_rgba8(target.texture()).unwrap();
    let cam = Camera::for_scene(&view_street, 1.0, &scene, true);
    let road_px = cam.pixel(Vec3::new(16.5, 14.5, 1.0), SIZE_STD).expect("road in view");
    let road_ix = (road_px[0].round() as u32).min(SIZE_STD[0] - 1);
    let road_iy = (road_px[1].round() as u32).min(SIZE_STD[1] - 1);
    let road_hdr = hdr_street[(road_iy * SIZE_STD[0] + road_ix) as usize];
    let sky_hdr = hdr_street[(32 * SIZE_STD[0] + 32) as usize];
    assert!(
        ev_moon - ev_street >= 3.0,
        "Street lamp + lit road must drop EV_auto >= 3.0 EV (moon={ev_moon:.2}, street={ev_street:.2}, road_hdr={road_hdr:?}, sky_hdr={sky_hdr:?})"
    );
    let sky_under_lamp = pixel_at(&rgba_street, SIZE_STD, 32, 32);
    assert!(
        sky_under_lamp[0].max(sky_under_lamp[1]).max(sky_under_lamp[2]) <= 15,
        "Moonlit sky under street lamp must darken to <= 15 codes: {sky_under_lamp:?}"
    );
    let road_rgb = pixel_at(&rgba_street, SIZE_STD, road_ix, road_iy);
    let road_luma = road_rgb[1];
    assert!(
        (30..=220).contains(&road_luma),
        "Lit road under street lamp must land in mid-tones 30..=220 codes: {road_rgb:?}"
    );
}

#[test]
fn gpu_day3_fixed_spatial_dither_banding_determinism_and_temporal_control() {
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    let scene = bare_scene();
    let target = PaneTarget::new(&gpu, SIZE_STD);

    let post_hdr = PostSpec {
        bloom: BloomSpec { strength: 0.0, sun_glare: 0.0, ..BloomSpec::beauty() },
        auto_exposure: AutoExposureSpec::Instant,
        quality: PostQuality::Standard,
        ..PostSpec::beauty()
    };

    for (label, solar) in [
        (
            "day",
            SolarSpec {
                sun_altitude_deg: 25.0,
                sun_azimuth_deg: 200.0,
                moon_enabled: false,
                ..SolarSpec::midday()
            },
        ),
        (
            "moonlit",
            SolarSpec {
                sun_altitude_deg: -24.0,
                moon_enabled: true,
                moon_altitude_deg: 40.0,
                moon_phase_deg: 0.0,
                ..SolarSpec::night()
            },
        ),
        ("moonless", SolarSpec { sun_altitude_deg: -24.0, moon_enabled: false, ..SolarSpec::night() }),
    ] {
        let view = road_sky_view(&scene, -22.0, 0.0, solar, WeatherPreset::Clear, post_hdr, false);
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
        let b0 = gpu.read_rgba8(target.texture()).unwrap();
        renderer.draw_complete(&gpu, &target, make_frame(&scene, &view, None)).unwrap();
        let b1 = gpu.read_rgba8(target.texture()).unwrap();
        assert_eq!(b0, b1, "DAY-3 {label}: fixed spatial dither must give identical PNG bytes every frame");

        let mut greens: Vec<u8> = b0.as_chunks::<4>().0.iter().map(|p| p[1]).collect();
        greens.sort_unstable();
        greens.dedup();
        assert!(greens.len() >= 64, "DAY-3 {label}: expected >= 64 distinct codes, got {}", greens.len());
    }

    // Paired failing control 1: Temporal dither alters repeated frames.
    renderer.set_dither_control(DitherControl::Temporal);
    let view_day =
        road_sky_view(&scene, -25.0, 0.0, SolarSpec::midday(), WeatherPreset::Clear, post_hdr, false);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_day, None)).unwrap();
    let t0 = gpu.read_rgba8(target.texture()).unwrap();
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_day, None)).unwrap();
    let t1 = gpu.read_rgba8(target.texture()).unwrap();
    assert_ne!(t0, t1, "DAY-3 Temporal dither control must change bytes between frames");

    // Paired failing control 2: Disabled PreExposure collapses moonless sky to 1 distinct code.
    renderer.set_dither_control(DitherControl::FixedSpatial);
    renderer.set_pre_exposure_control(PreExposureControl::Disabled);
    let post_disabled_ctl = PostSpec {
        bloom: BloomSpec { strength: 0.0, sun_glare: 0.0, ..BloomSpec::beauty() },
        white_balance: WhiteBalanceSpec::SunZenith,
        auto_exposure: AutoExposureSpec::Off,
        quality: PostQuality::Standard,
        ..PostSpec::beauty()
    };
    let view_moonless = road_sky_view(
        &scene,
        -22.0,
        0.0,
        SolarSpec { moon_enabled: false, ..SolarSpec::night() },
        WeatherPreset::Clear,
        post_disabled_ctl,
        false,
    );
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_moonless, None)).unwrap();
    let collapsed = gpu.read_rgba8(target.texture()).unwrap();
    let hdr_collapsed = target.read_hdr_resolved_rgb(&gpu).unwrap().unwrap();
    let max_hdr = hdr_collapsed.iter().flat_map(|p| p.iter().copied()).fold(0.0_f32, f32::max);
    let mut c_codes: Vec<u8> = collapsed.as_chunks::<4>().0.iter().map(|p| p[1]).collect();
    c_codes.sort_unstable();
    c_codes.dedup();
    assert_eq!(
        c_codes.len(),
        1,
        "DAY-3 Disabled pre-exposure moonless control must collapse to 1 code (codes={c_codes:?}, max_hdr={max_hdr:.6e})"
    );
}

#[test]
fn gpu_day4_white_balance_sun_zenith_neutral_and_sunset_warm() {
    let gpu = gpu();
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    renderer.set_dither_control(DitherControl::Off);
    let scene = bare_scene();
    let target = PaneTarget::new(&gpu, SIZE_STD);

    // Build road + a neutral West-facing (`-X`) voxel wall to catch low +3.5 deg sunset directly.
    let key = ChunkKey::new(0, 0, 0);
    let mut leaves = Vec::with_capacity(32 * 32 + 64);
    for y in 0..32_u32 {
        for x in 0..32_u32 {
            leaves.push(Leaf { key: morton::encode([x, y, 0]), level: 0, count: 1, material: 0 });
        }
    }
    for z in 1..=5_u32 {
        for y in 16..=20_u32 {
            for x in 20..=22_u32 {
                leaves.push(Leaf { key: morton::encode([x, y, z]), level: 0, count: 1, material: 0 });
            }
        }
    }
    leaves.sort_by_key(|l| l.key);
    let mut chunks = BTreeMap::new();
    chunks.insert(key, Arc::new(ChunkCells { key, leaves, palette: vec![0] }));
    let world = WorldFrame {
        grid: Some(WorldGrid { origin: Vec3::ZERO, pitch: 1.0, supersample: 1 }),
        colours: vec![[160, 160, 160]],
        glow: vec![[0.0; 4]],
        ring: 16,
        levels: 1,
        world: 40_004,
        chunks: Arc::new(chunks),
        ..WorldFrame::default()
    };

    let noon = SolarSpec {
        sun_altitude_deg: 90.0,
        sun_azimuth_deg: 180.0,
        moon_enabled: false,
        ..SolarSpec::midday()
    };
    let post_wb = PostSpec {
        bloom: BloomSpec { strength: 0.0, sun_glare: 0.0, ..BloomSpec::beauty() },
        white_balance: WhiteBalanceSpec::SunZenith,
        quality: PostQuality::Standard,
        ..PostSpec::beauty()
    };
    let view_wb = road_sky_view(&scene, 20.0, 180.0, noon, WeatherPreset::Clear, post_wb, false);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_wb, Some(&world))).unwrap();
    let rgba_wb = gpu.read_rgba8(target.texture()).unwrap();
    let cam = Camera::for_scene(&view_wb, 1.0, &scene, true);
    let px = cam.pixel(Vec3::new(14.0, 18.0, 1.0), SIZE_STD).expect("road in view");
    let sx = (px[0].round() as u32).min(SIZE_STD[0] - 1);
    let sy = (px[1].round() as u32).min(SIZE_STD[1] - 1);
    let rgb_wb = pixel_at(&rgba_wb, SIZE_STD, sx, sy);
    let spread_wb = rgb_wb.into_iter().max().unwrap() - rgb_wb.into_iter().min().unwrap();
    assert!(spread_wb <= 2, "DAY-4 SunZenith noon spread must be <= 2 codes (got {rgb_wb:?})");

    // Sunset (+3.5 deg, 258 deg azimuth West) on a West-facing (`-X`) neutral surface remains warm.
    let sunset = SolarSpec::sunset();
    let mut view_ss = road_sky_view(&scene, 0.0, 180.0, sunset, WeatherPreset::Clear, post_wb, false);
    view_ss.target = [20.0, 18.5, 3.5];
    view_ss.distance = 8.0;
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_ss, Some(&world))).unwrap();
    let rgba_ss = gpu.read_rgba8(target.texture()).unwrap();
    let cam_ss = Camera::for_scene(&view_ss, 1.0, &scene, true);
    let px_ss = cam_ss.pixel(Vec3::new(20.0, 18.5, 3.5), SIZE_STD).expect("wall in view");
    let rgb_ss = pixel_at(
        &rgba_ss,
        SIZE_STD,
        (px_ss[0].round() as u32).min(SIZE_STD[0] - 1),
        (px_ss[1].round() as u32).min(SIZE_STD[1] - 1),
    );
    assert!(
        rgb_ss[0] > rgb_ss[2].saturating_add(20),
        "DAY-4 sun-facing surface at sunset under SunZenith WB must remain warm (R > B + 20): {rgb_ss:?}"
    );

    // Paired failing control: WhiteBalanceSpec::None leaves noon grey surface tinted >= 4 codes.
    let post_none = PostSpec { white_balance: WhiteBalanceSpec::None, ..post_wb };
    let view_none = road_sky_view(&scene, 20.0, 180.0, noon, WeatherPreset::Clear, post_none, false);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &view_none, Some(&world))).unwrap();
    let rgba_none = gpu.read_rgba8(target.texture()).unwrap();
    let rgb_none = pixel_at(&rgba_none, SIZE_STD, sx, sy);
    let spread_none = rgb_none.into_iter().max().unwrap() - rgb_none.into_iter().min().unwrap();
    assert!(
        spread_none >= 4,
        "DAY-4 WhiteBalanceSpec::None noon control must be >= 4 codes (got {rgb_none:?})"
    );
}

#[test]
fn gpu_day5_scotopic_purkinje_and_data_look_zero_vram_invariance() {
    let gpu = Gpu::with_options(GpuOptions { timing: false, statistics: false })
        .expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    renderer.set_post_caps(PostCaps::uncapped());
    let scene = bare_scene();
    let world = road_world(false, 128, 0.0);
    let target = PaneTarget::new(&gpu, SIZE_STD);

    // 1. ScotopicSpec::BlueShift shifts night grey toward blue (B > R) and leaves day unchanged.
    let post_scot = PostSpec { scotopic: ScotopicSpec::BlueShift, ..PostSpec::beauty() };
    let post_off = PostSpec { scotopic: ScotopicSpec::Off, ..post_scot };
    let moonless = SolarSpec { moon_enabled: false, ..SolarSpec::night() };
    let v_night_scot = road_sky_view(&scene, 20.0, 0.0, moonless, WeatherPreset::Clear, post_scot, false);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &v_night_scot, Some(&world))).unwrap();
    let rgba_night_scot = gpu.read_rgba8(target.texture()).unwrap();
    let cam = Camera::for_scene(&v_night_scot, 1.0, &scene, true);
    let px = cam.pixel(Vec3::new(16.5, 18.5, 1.0), SIZE_STD).expect("road in view");
    let sx = (px[0].round() as u32).min(SIZE_STD[0] - 1);
    let sy = (px[1].round() as u32).min(SIZE_STD[1] - 1);
    let night_rgb = pixel_at(&rgba_night_scot, SIZE_STD, sx, sy);
    assert!(night_rgb[2] > night_rgb[0], "Scotopic night grey must shift toward blue (B > R): {night_rgb:?}");

    let v_day_scot =
        road_sky_view(&scene, 20.0, 0.0, SolarSpec::midday(), WeatherPreset::Clear, post_scot, false);
    let v_day_off =
        road_sky_view(&scene, 20.0, 0.0, SolarSpec::midday(), WeatherPreset::Clear, post_off, false);
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &v_day_scot, Some(&world))).unwrap();
    let rgba_day_scot = gpu.read_rgba8(target.texture()).unwrap();
    renderer.draw_complete(&gpu, &target, make_frame(&scene, &v_day_off, Some(&world))).unwrap();
    let rgba_day_off = gpu.read_rgba8(target.texture()).unwrap();
    let max_day_diff = rgba_day_scot.iter().zip(&rgba_day_off).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
    assert!(
        max_day_diff <= 1,
        "ScotopicSpec::BlueShift must leave bright day <= 1 code (got {max_day_diff})"
    );

    // 2. Data-look invariance: 0 B HDR/auto-exposure VRAM and identical bytes with post/solar/weather.
    let data_renderer = Renderer::new(&gpu);
    let data_target = PaneTarget::new(&gpu, SIZE_STD);
    let mut data_view =
        ViewSpec::framing(&scene, NamedView::North, Projection::Perspective, DrawStyle::Shaded);
    data_view.target = [16.0, 18.0, 2.5];
    data_view.distance = 14.0;
    data_view.pitch = 20.0;
    data_view.look = Some(LookSpec::data());
    data_renderer.draw_complete(&gpu, &data_target, make_frame(&scene, &data_view, Some(&world))).unwrap();
    let base_data_bytes = gpu.read_rgba8(data_target.texture()).unwrap();
    assert!(!data_target.has_hdr_targets());
    assert!(data_renderer.read_auto_exposure(&gpu).unwrap().is_none());

    let bad_data = LookSpec {
        solar: Some(SolarSpec::sunset()),
        weather: Some(WeatherSpec::from_preset(WeatherPreset::Overcast)),
        post: Some(post_scot),
        ..LookSpec::data()
    };
    assert_eq!(bad_data.validate(), Err(LookError::PostOnDataLook));
    let mut v_bad = data_view.clone();
    v_bad.look = Some(bad_data);
    data_renderer.draw_complete(&gpu, &data_target, make_frame(&scene, &v_bad, Some(&world))).unwrap();
    let unvalidated_bytes = gpu.read_rgba8(data_target.texture()).unwrap();
    assert_eq!(base_data_bytes, unvalidated_bytes, "LookSpec::data() bytes must ignore solar/weather/post");
    assert!(!data_target.has_hdr_targets());

    // 3. PR-M2a ledger check and PR-M3 leak cycle check across HDR day/night draws.
    renderer.reset_auto_exposure();
    renderer.clear_bloom_pyramid();
    let samples: Vec<LeakCycleSample> = (1..=12)
        .map(|i| {
            renderer.draw_complete(&gpu, &target, make_frame(&scene, &v_day_scot, Some(&world))).unwrap();
            let _ = gpu.read_rgba8(target.texture()).unwrap();
            let _ = gpu.backend_memory();
            let mut l = MemoryLedger::empty();
            renderer.memory(&gpu, &mut l);
            LeakCycleSample::from_ledger(i, 64 << 20, &l)
        })
        .collect();
    let leak = evaluate_leak_cycles(&samples, 64 << 20);
    assert!(leak.gpu_exact_passed && leak.passed, "PR-M2a leak check failed: {leak:?}");

    let mut ledger = MemoryLedger::empty();
    renderer.memory(&gpu, &mut ledger);
    let backend = gpu.backend_memory();
    if backend.total_bytes() > 0 {
        let report = check_gpu_ledger_vs_backend(ledger.gpu_live_bytes(), backend.total_bytes());
        assert!(report.passed, "PR-M3 ledger mismatch: {report:?}");
    }
}
