//! TASK-S11-08: the signal model is matter alone. A scene that carries noise (`array.noise`, a
//! tower's `noise`) must give the model, its phases and its background, the bits it gives with
//! the noise taken out; the noise is the data's and Σ's.

use cav_infer::likelihood::{Family, Height, Model};
use cav_infer::report::{Preset, Towers, walker_scene};
use cav_sim::noise::{NoiseSpec, Psd};

/// Criterion, written first: for the 60 s walker scene on AION-10 with a white and a 1/f noise
/// on the array and a Lorentzian on tower 2, the model's phase at the truth, its readout times and its
/// background are bit for bit those of the scene without noise. Control: the scene's own read
/// (`cav_sim::read::signal`) does carry the noise, so the equality is not vacuous.
#[test]
fn the_model_leaves_the_noise_out() {
    let plain = walker_scene(Preset::Aion10, Towers::Five, 60.0);
    let mut noisy = plain.clone();
    noisy.array.noise = Some(NoiseSpec {
        seed: 1,
        white: Some(1.0e-4),
        colour: vec![Psd::Power { amplitude: 1.0e-5, exponent: 1.0, f_low: Some(1.0e-3), f_high: Some(0.2) }],
        ..NoiseSpec::default()
    });
    noisy.array.tower_noise.insert(
        2,
        NoiseSpec {
            seed: 2,
            colour: vec![Psd::Lorentzian { sigma: 1.0e-4, tau: 10.0 }],
            ..NoiseSpec::default()
        },
    );
    let family = Family::StraightTrack { z: Height::Fixed(1.0) };
    let theta = [75.0, 0.0, 8.0, 1.0, 0.0];
    let (a, b) = (Model::new(&plain, family, 30.0).unwrap(), Model::new(&noisy, family, 30.0).unwrap());
    let bits = |v: Vec<f64>| v.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    assert_eq!(bits(a.phase(&theta).unwrap()), bits(b.phase(&theta).unwrap()));
    assert_eq!(a.background().map(<[f64]>::to_vec), b.background().map(<[f64]>::to_vec));
    assert_eq!(a.readout_times(), b.readout_times());
    let read = |scene: &cav_sim::SceneSpec| cav_sim::read::signal(scene).unwrap().gradiometer;
    assert_ne!(bits(read(&plain)), bits(read(&noisy)), "control: the scene's own read carries the noise");
}
