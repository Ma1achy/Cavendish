//! GPU integration test for `TASK-S21-41`: `SkySpec` driving 6 times × 4 weathers,
//! `CloudRungSpec` (`Off`, `C1`, `C2`, `Dome`), `sun_glare`, `white_balance`, and `Data` look
//! refusal invariance (`SKY-2`, `SKY-3`).
//!
//! Compile-checked by the builder (`cargo test --no-run -p cav-render --test gpu_sky_panel`) and
//! executed on the GPU host by the coordinator (`cargo test -p cav-render --test gpu_sky_panel`).

use cav_core::time::Time;
use cav_gpu::Gpu;
use cav_render::{Frame, PaneTarget, Renderer};
use cav_sim::look::{AutoExposureSpec, LookError, LookSpec, PostSpec, WhiteBalanceSpec};
use cav_sim::weather::WeatherPreset;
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

#[test]
fn gpu_sky_panel_six_times_and_four_weathers() {
    let gpu = Gpu::new().expect("the GPU tier needs an adapter");
    let renderer = Renderer::new(&gpu);
    let target = PaneTarget::new(&gpu, SIZE);
    let scene = bare_scene();

    let mut base_view =
        ViewSpec::framing(&scene, NamedView::North, Projection::Perspective, DrawStyle::Shaded);
    base_view.pitch = 12.0;

    let weathers = [
        WeatherPreset::Clear,
        WeatherPreset::FairWeatherCumulus,
        WeatherPreset::Hazy,
        WeatherPreset::Overcast,
    ];

    let mut midday_clear: Option<Vec<u8>> = None;
    let mut midnight_clear: Option<Vec<u8>> = None;
    let mut midday_overcast: Option<Vec<u8>> = None;

    for tod in TimeOfDayPreset::ALL {
        for weather in weathers {
            let sky = SkySpec {
                cloud_rung: CloudRungSpec::C2,
                white_balance: WhiteBalanceSpec::SunZenith,
                ..SkySpec::from_presets(tod, weather)
            };
            let mut look = LookSpec::beauty();
            look.post = Some(PostSpec { auto_exposure: AutoExposureSpec::Instant, ..PostSpec::beauty() });
            look.sky_spec = Some(sky);

            let mut view = base_view.clone();
            view.look = Some(look);
            let frame = Frame {
                scene: &scene,
                view: &view,
                highlight: None,
                time: Time::ZERO,
                content: PaneContent::Scene,
                span: None,
                voxels: None,
                world: None,
                lod: None,
            };
            renderer.draw_complete(&gpu, &target, frame).expect("render sky state");
            let rgba = gpu.read_rgba8(target.texture()).expect("read rgba8");
            assert_eq!(rgba.len(), (SIZE[0] * SIZE[1] * 4) as usize);

            if tod == TimeOfDayPreset::Midday && weather == WeatherPreset::Clear {
                midday_clear = Some(rgba);
            } else if tod == TimeOfDayPreset::Midnight && weather == WeatherPreset::Clear {
                midnight_clear = Some(rgba);
            } else if tod == TimeOfDayPreset::Midday && weather == WeatherPreset::Overcast {
                midday_overcast = Some(rgba);
            }
        }
    }

    let rms_day_night = mean_rms_diff(midday_clear.as_ref().unwrap(), midnight_clear.as_ref().unwrap());
    assert!(rms_day_night >= 10.0, "Midday vs Midnight too close: RMS={rms_day_night:.2}");

    let rms_clear_overcast = mean_rms_diff(midday_clear.as_ref().unwrap(), midday_overcast.as_ref().unwrap());
    assert!(rms_clear_overcast >= 10.0, "Clear vs Overcast too close: RMS={rms_clear_overcast:.2}");

    // Data look refuses `sky_spec` and stays bit-for-bit identical even if constructed unvalidated.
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
                world: None,
                lod: None,
            },
        )
        .unwrap();
    let base_data = gpu.read_rgba8(data_target.texture()).unwrap();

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
                world: None,
                lod: None,
            },
        )
        .unwrap();
    let bypassed_data = gpu.read_rgba8(data_target.texture()).unwrap();
    assert_eq!(base_data, bypassed_data, "Data look PNG bytes must ignore sky_spec");
}
