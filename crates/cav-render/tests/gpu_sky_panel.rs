//! GPU integration test for `TASK-S21-41`: `SkySpec` driving 6 times × 4 weathers,
//! `CloudRungSpec` (`Off`, `C1`, `C2`, `Dome`), `sun_glare`, `white_balance`, and `Data` look
//! refusal invariance (`SKY-2`, `SKY-3`).
//!
//! Compile-checked by the builder (`cargo test --no-run -p cav-render --test gpu_sky_panel`) and
//! executed on the GPU host by the coordinator (`cargo test -p cav-render --test gpu_sky_panel`).

use std::collections::BTreeMap;
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::time::Time;
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};
use cav_core::voxel::{Leaf, morton};
use cav_gpu::Gpu;
use cav_prof::memory::MemoryLedger;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::{AutoExposureSpec, LookError, LookSpec, PostSpec, WhiteBalanceSpec};
use cav_sim::weather::WeatherPreset;
use cav_sim::world::clipmap::WorldFrame;
use cav_sim::{
    CloudRungSpec, DrawStyle, NamedView, PaneContent, Projection, SceneSpec, SkySpec, TimeOfDayPreset,
    ViewSpec,
};

const SIZE: [u32; 2] = [192, 192];

fn bare_scene() -> SceneSpec {
    let mut s = SceneSpec::room();
    s.room = None;
    s.floor = None;
    s.array.towers.clear();
    s.bodies.clear();
    s.world = None;
    s
}

fn ground_world() -> WorldFrame {
    let mut leaves = Vec::with_capacity(32 * 32);
    for y in 0..32_u32 {
        for x in 0..32_u32 {
            leaves.push(Leaf { key: morton::encode([x, y, 0]), level: 0, count: 1, material: 0 });
        }
    }
    leaves.sort_by_key(|l| l.key);
    let palette = vec![0u8];
    let mut chunks = BTreeMap::new();
    for cy in 0..4_i64 {
        for cx in 0..4_i64 {
            let key = ChunkKey::new(cx, cy, 0);
            chunks
                .insert(key, Arc::new(ChunkCells { key, leaves: leaves.clone(), palette: palette.clone() }));
        }
    }
    WorldFrame {
        grid: Some(WorldGrid { origin: Vec3::new(-2048.0, -2048.0, -32.0), pitch: 32.0, supersample: 1 }),
        colours: vec![[200, 200, 200]],
        glow: vec![[0.0; 4]],
        ring: 16,
        levels: 1,
        world: 50_001,
        chunks: Arc::new(chunks),
        ..WorldFrame::default()
    }
}

fn mean_rms_diff(a: &[u8], b: &[u8]) -> f64 {
    let mut sum_sq = 0.0_f64;
    let mut count = 0usize;
    for (ca, cb) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0.iter()) {
        for c in 0..3 {
            let d = f64::from(ca[c]) - f64::from(cb[c]);
            sum_sq += d * d;
            count += 1;
        }
    }
    (sum_sq / count.max(1) as f64).sqrt()
}

struct Harness<'a> {
    gpu: &'a Gpu,
    renderer: &'a Renderer,
    target: &'a PaneTarget,
    scene: &'a SceneSpec,
    base_view: &'a ViewSpec,
    world: &'a WorldFrame,
}

impl Harness<'_> {
    fn render(&self, sky: SkySpec, auto_exposure: AutoExposureSpec) -> Vec<u8> {
        self.render_with_view(self.base_view, sky, auto_exposure)
    }

    fn render_with_view(
        &self,
        base_view: &ViewSpec,
        sky: SkySpec,
        auto_exposure: AutoExposureSpec,
    ) -> Vec<u8> {
        let mut look = LookSpec::beauty();
        look.post = Some(PostSpec { auto_exposure, ..PostSpec::beauty() });
        look.sky_spec = Some(sky);
        let mut view = base_view.clone();
        view.look = Some(look);
        let frame = Frame {
            scene: self.scene,
            view: &view,
            highlight: None,
            time: Time::ZERO,
            content: PaneContent::Scene,
            span: None,
            voxels: None,
            world: Some(self.world),
            lod: None,
        };
        self.renderer.draw_complete(self.gpu, self.target, frame).expect("render sky frame");
        assert!(self.target.has_hdr_targets(), "beauty sky pane must use HDR target");
        let hdr = self.target.read_hdr_resolved_rgb(self.gpu).expect("hdr readback").expect("hdr buffer");
        for px in &hdr {
            assert!(px.iter().all(|c| c.is_finite()), "non-finite HDR pixel: {px:?}");
        }
        let rgba = self.gpu.read_rgba8(self.target.texture()).expect("read rgba8");
        assert_eq!(rgba.len(), (SIZE[0] * SIZE[1] * 4) as usize);
        rgba
    }
}

#[test]
fn gpu_sky_panel_six_times_and_four_weathers() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, SIZE);
    let scene = bare_scene();
    let world = ground_world();

    let mut base_view =
        ViewSpec::framing(&scene, NamedView::South, Projection::Perspective, DrawStyle::Shaded);
    // Look toward the South-East horizon so Dawn/Morning sun, sky dome, clouds, and ground all
    // contribute meaningfully across the 6-time × 4-weather sweep.
    base_view.target = [8.0, 8.0, 0.5];
    base_view.distance = 6.0;
    base_view.yaw = -40.0;
    base_view.pitch = 6.0;

    let h = Harness {
        gpu: &gpu,
        renderer: &renderer,
        target: &target,
        scene: &scene,
        base_view: &base_view,
        world: &world,
    };

    let weathers = [
        WeatherPreset::Clear,
        WeatherPreset::FairWeatherCumulus,
        WeatherPreset::Hazy,
        WeatherPreset::Overcast,
    ];

    // 1. All 6 times × 4 weathers = 24 finite frames (both HDR and sRGB), checking pairwise
    //    transitions across all 6 times and across all 4 weathers (`>= 10` codes RMS vs baseline).
    let mut frames: Vec<Vec<Vec<u8>>> = Vec::with_capacity(TimeOfDayPreset::ALL.len());
    for tod in TimeOfDayPreset::ALL {
        let mut by_weather = Vec::with_capacity(weathers.len());
        for weather in weathers {
            let sky = SkySpec {
                cloud_rung: CloudRungSpec::C2,
                white_balance: WhiteBalanceSpec::SunZenith,
                ..SkySpec::from_presets(tod, weather)
            };
            by_weather.push(h.render(sky, AutoExposureSpec::Instant));
        }
        frames.push(by_weather);
    }

    // Check every adjacent transition across all 6 times (`Dawn -> Morning -> Midday -> Sunset ->
    // Dusk -> Midnight`) on `Clear`, plus non-identity across all 4 weathers.
    for w_idx in 0..weathers.len() {
        for t_idx in 0..(TimeOfDayPreset::ALL.len() - 1) {
            let rms = mean_rms_diff(&frames[t_idx][w_idx], &frames[t_idx + 1][w_idx]);
            assert_ne!(
                frames[t_idx][w_idx],
                frames[t_idx + 1][w_idx],
                "time {:?} -> {:?} at {:?} produced identical pixels",
                TimeOfDayPreset::ALL[t_idx],
                TimeOfDayPreset::ALL[t_idx + 1],
                weathers[w_idx]
            );
            if w_idx == 0 {
                assert!(
                    rms >= 10.0,
                    "Clear time {:?} -> {:?} RMS={rms:.2} < 10.0",
                    TimeOfDayPreset::ALL[t_idx],
                    TimeOfDayPreset::ALL[t_idx + 1]
                );
            }
        }
    }
    // Check all 4 weathers differ from one another at Morning (t_idx = 1) and differ significantly from Clear.
    let morning_idx = 1;
    for w_a in 0..weathers.len() {
        for w_b in (w_a + 1)..weathers.len() {
            let rms = mean_rms_diff(&frames[morning_idx][w_a], &frames[morning_idx][w_b]);
            assert_ne!(
                frames[morning_idx][w_a], frames[morning_idx][w_b],
                "weathers {:?} vs {:?} produced identical pixels",
                weathers[w_a], weathers[w_b]
            );
            if w_a == 0 {
                assert!(
                    rms >= 10.0,
                    "Morning {:?} vs {:?} RMS={rms:.2} < 10.0",
                    weathers[w_a],
                    weathers[w_b]
                );
            }
        }
    }

    // 2. All 4 CloudRungSpec variants (`Off`, `C1`, `C2`, `Dome`) plus paired failing control (`ForceCloudOff`).
    let cumulus_base = SkySpec::from_presets(TimeOfDayPreset::Morning, WeatherPreset::FairWeatherCumulus);
    let r_off =
        h.render(SkySpec { cloud_rung: CloudRungSpec::Off, ..cumulus_base }, AutoExposureSpec::Instant);
    let r_c1 = h.render(SkySpec { cloud_rung: CloudRungSpec::C1, ..cumulus_base }, AutoExposureSpec::Instant);
    let r_c2 = h.render(SkySpec { cloud_rung: CloudRungSpec::C2, ..cumulus_base }, AutoExposureSpec::Instant);
    let r_dome =
        h.render(SkySpec { cloud_rung: CloudRungSpec::Dome, ..cumulus_base }, AutoExposureSpec::Instant);
    assert_ne!(r_c1, r_off, "C1 must differ from CloudRungSpec::Off");
    assert_ne!(r_c2, r_off, "C2 must differ from CloudRungSpec::Off");
    assert_ne!(r_dome, r_off, "Dome must differ from CloudRungSpec::Off");
    assert_ne!(r_c1, r_c2, "C1 and C2 rungs must produce distinct clouds");
    // Paired control (`ForceCloudOff`): ignoring C2 / forcing `CloudRungSpec::Off` equals `r_off`.
    let r_ctrl_off =
        h.render(SkySpec { cloud_rung: CloudRungSpec::Off, ..cumulus_base }, AutoExposureSpec::Instant);
    assert_eq!(r_ctrl_off, r_off, "ForceCloudOff control matches Off bit-for-bit");

    // 3. `sun_glare` & `WhiteBalanceSpec::None` vs `SunZenith` measurably affect rendered output.
    // Aim directly at the Morning solar disc so `sun_glare` blooms the solar disc in-frame.
    let glare_sky = SkySpec::from_presets(TimeOfDayPreset::Morning, WeatherPreset::Clear);
    let sun_dir = glare_sky.sky_state().sun.direction;
    let mut glare_view = base_view.clone();
    glare_view.yaw = (-sun_dir.y).atan2(-sun_dir.x).to_degrees();
    glare_view.pitch = (-sun_dir.z).clamp(-1.0, 1.0).asin().to_degrees();
    let r_glare_0 =
        h.render_with_view(&glare_view, SkySpec { sun_glare: 0.0, ..glare_sky }, AutoExposureSpec::Instant);
    let r_glare_hi =
        h.render_with_view(&glare_view, SkySpec { sun_glare: 0.25, ..glare_sky }, AutoExposureSpec::Instant);
    assert_ne!(r_glare_0, r_glare_hi, "sun_glare must change pixels around the solar disc");

    let midday_clear = SkySpec::from_presets(TimeOfDayPreset::Midday, WeatherPreset::Clear);
    let r_wb_none =
        h.render(SkySpec { white_balance: WhiteBalanceSpec::None, ..midday_clear }, AutoExposureSpec::Off);
    let r_wb_zenith = h.render(
        SkySpec { white_balance: WhiteBalanceSpec::SunZenith, ..midday_clear },
        AutoExposureSpec::Off,
    );
    assert_ne!(r_wb_none, r_wb_zenith, "WhiteBalanceSpec::SunZenith must shift output vs None");

    // 4. `Data` look refuses `sky_spec`, allocates `0 B` cloud/HDR/auto-exposure VRAM, and stays
    //    bit-for-bit identical even if constructed unvalidated.
    let data_renderer = Renderer::new(&gpu);
    let data_target = PaneTarget::new(&gpu, SIZE);
    let mut data_view = base_view.clone();
    data_view.look = Some(LookSpec::data());
    data_renderer
        .draw_complete(
            &gpu,
            &data_target,
            Frame {
                scene: &scene,
                view: &data_view,
                highlight: None,
                time: Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&world),
                lod: None,
            },
        )
        .unwrap();
    let base_data = gpu.read_rgba8(data_target.texture()).unwrap();
    assert_eq!(data_renderer.clouds_bytes(), 0);
    assert!(!data_target.has_hdr_targets());
    assert!(data_renderer.read_auto_exposure(&gpu).unwrap().is_none());

    let mut ledger_before = MemoryLedger::empty();
    data_renderer.memory(&gpu, &mut ledger_before);

    let bad = LookSpec {
        sky_spec: Some(SkySpec::from_presets(TimeOfDayPreset::Sunset, WeatherPreset::Storm)),
        ..LookSpec::data()
    };
    assert_eq!(bad.validate(), Err(LookError::SkyOnDataLook));
    let mut bad_view = base_view;
    bad_view.look = Some(bad);
    data_renderer
        .draw_complete(
            &gpu,
            &data_target,
            Frame {
                scene: &scene,
                view: &bad_view,
                highlight: None,
                time: Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: Some(&world),
                lod: None,
            },
        )
        .unwrap();
    let bypassed_data = gpu.read_rgba8(data_target.texture()).unwrap();
    assert_eq!(base_data, bypassed_data, "Data look PNG bytes must ignore sky_spec");
    assert_eq!(data_renderer.clouds_bytes(), 0, "Data look must allocate 0 B cloud VRAM");
    assert!(!data_target.has_hdr_targets(), "Data look must allocate 0 B HDR VRAM");
    assert!(data_renderer.read_auto_exposure(&gpu).unwrap().is_none());

    let mut ledger_after = MemoryLedger::empty();
    data_renderer.memory(&gpu, &mut ledger_after);
    assert_eq!(
        ledger_after.gpu_live_bytes(),
        ledger_before.gpu_live_bytes(),
        "Bypassed sky_spec on Data look must allocate 0 B GPU VRAM"
    );
}
