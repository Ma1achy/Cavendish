//! TASK-S11-08: what the noise costs per shot, by kind (`docs/slices/S11.md` §5). It measures and
//! prints; it gates only on the values being finite and the same on two runs (a time is the
//! machine's and a test that fails on one is a flake: the profiler's rule).
//!
//! `cargo test --release -p cav-sim --test noise_cost -- --nocapture` for release figures.

use cav_core::time::Time;
use cav_sim::noise::{Drift, NoiseSpec, Psd, TowerNoise};
use std::time::Instant;

fn per_shot(name: &str, spec: &NoiseSpec, shots: u64) -> f64 {
    let tower = TowerNoise::compile(0, spec, 1.46, 1.46).unwrap();
    let run = || {
        let mut sweep = tower.sweep();
        let mut sum = 0.0;
        for k in 0..shots {
            sum += tower.phase_with(&mut sweep, k, Time::from_periods(k as i64, 1.46));
        }
        sum
    };
    let start = Instant::now();
    let sum = run();
    let ns = start.elapsed().as_secs_f64() * 1.0e9 / shots as f64;
    assert!(sum.is_finite() && sum.to_bits() == run().to_bits(), "{name}: finite and repeatable");
    println!("noise cost: {name:<28} {:>3} terms {ns:>9.1} ns/shot", tower.terms());
    ns
}

#[test]
fn slow_noise_cost_by_kind() {
    let shots = 200_000;
    per_shot("white", &NoiseSpec { white: Some(1.0e-4), ..NoiseSpec::default() }, shots);
    per_shot(
        "Lorentzian tau 20 s",
        &NoiseSpec { colour: vec![Psd::Lorentzian { sigma: 1.0e-4, tau: 20.0 }], ..NoiseSpec::default() },
        shots,
    );
    per_shot(
        "random walk",
        &NoiseSpec {
            colour: vec![Psd::Power { amplitude: 1.0e-5, exponent: 2.0, f_low: None, f_high: None }],
            ..NoiseSpec::default()
        },
        shots,
    );
    per_shot(
        "1/f, 1e-6..0.3 Hz",
        &NoiseSpec {
            colour: vec![Psd::Power {
                amplitude: 1.0e-4,
                exponent: 1.0,
                f_low: Some(1.0e-6),
                f_high: Some(0.3),
            }],
            ..NoiseSpec::default()
        },
        shots / 4,
    );
    per_shot(
        "line + drift",
        &NoiseSpec {
            colour: vec![Psd::Line { amplitude: 1.0e-4, frequency: 0.0137 }],
            drift: Some(Drift { scale: 1.0e-4, law: cav_sim::live::TimeFunction::Constant }),
            ..NoiseSpec::default()
        },
        shots,
    );
}
