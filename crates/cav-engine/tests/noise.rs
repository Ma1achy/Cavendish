//! TASK-S11-08: the engine's assembly of the noise channel. The engine sums the kept contributions
//! itself, so the noise must be put on there too, and editing it must recompute no body. Criteria
//! are written in each doc comment before anything was measured; each test has a control arm.

use std::time::Duration;

use cav_engine::{Command, Engine};
use cav_sim::channels::Part;
use cav_sim::{SceneSpec, dev, read};
use serde_json::json;

const LONG: Duration = Duration::from_secs(60);

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn scene() -> SceneSpec {
    let mut scene = dev::superposition();
    scene.duration = 12.0;
    scene
}

fn noise() -> serde_json::Value {
    json!({"seed": 4, "white": 1.0e-4, "colour": [{"Lorentzian": {"sigma": 2.0e-4, "tau": 5.0}}]})
}

/// The engine's signal is the cold read's, noise channel and phase, bit for bit.
fn agrees_with_a_cold_read(engine: &mut Engine, what: &str) -> std::sync::Arc<read::Signal> {
    assert!(engine.settle(LONG), "{what}: the signal arrives");
    let kept = std::sync::Arc::clone(engine.signal().1.expect("a refined signal"));
    let cold = read::signal(engine.spec()).unwrap();
    assert_eq!(bits(&kept.part(Part::Noise)), bits(&cold.part(Part::Noise)), "{what}: noise");
    assert_eq!(bits(&kept.gradiometer), bits(&cold.gradiometer), "{what}: gradiometer");
    kept
}

/// Criterion, written first: after a settled signal, setting `array.noise` through a command puts
/// the noise on the engine's signal, which equals the cold read's bit for bit (the noise channel
/// not zero: a check on zeros would pass an engine that forgot it); editing the noise's white
/// level and giving one tower its own spec recompute **no body** (`contributions_computed`
/// unchanged) and again equal the cold read; removing the noise gives back the signal that was
/// there before it, bit for bit. Control: editing a body's mass does recompute (the counter moves
/// by one), so the counter can see a recomputation.
#[test]
fn the_engine_puts_noise_on_the_signal_and_recomputes_no_body() {
    let mut engine = Engine::new();
    engine.apply(Command::load(scene())).unwrap();
    let plain = agrees_with_a_cold_read(&mut engine, "plain");
    let computed = engine.contributions_computed();
    assert!(plain.part(Part::Noise).iter().all(|v| *v == 0.0));

    engine.apply(Command::set("array.noise", noise())).unwrap();
    let first = agrees_with_a_cold_read(&mut engine, "noise set");
    assert!(first.part(Part::Noise).iter().any(|v| *v != 0.0), "the noise is on the signal");
    assert_eq!(engine.contributions_computed(), computed, "noise is no body's contribution");
    assert_eq!(bits(&first.part(Part::Targets)), bits(&plain.part(Part::Targets)), "the matter is as it was");

    engine.apply(Command::set("array.noise.white", json!(3.0e-4))).unwrap();
    let louder = agrees_with_a_cold_read(&mut engine, "white level edited");
    assert_eq!(engine.contributions_computed(), computed);
    assert_ne!(bits(&louder.part(Part::Noise)), bits(&first.part(Part::Noise)));

    engine.apply(Command::set("array.towers[1].noise", json!({"seed": 9, "white": 1.0e-4}))).unwrap();
    let own = agrees_with_a_cold_read(&mut engine, "one tower's own noise");
    assert_eq!(engine.contributions_computed(), computed);
    for tower in [0, 2, 3, 4] {
        let range = own.starts[tower]..own.starts[tower + 1];
        assert_eq!(
            bits(&own.part(Part::Noise)[range.clone()]),
            bits(&louder.part(Part::Noise)[range]),
            "tower {tower}"
        );
    }
    let range = own.starts[1]..own.starts[2];
    assert_ne!(
        bits(&own.part(Part::Noise)[range.clone()]),
        bits(&louder.part(Part::Noise)[range]),
        "tower 1"
    );

    engine.apply(Command::set("array.noise", serde_json::Value::Null)).unwrap();
    engine.apply(Command::set("array.towers[1].noise", serde_json::Value::Null)).unwrap();
    let back = agrees_with_a_cold_read(&mut engine, "noise removed");
    assert_eq!(bits(&back.gradiometer), bits(&plain.gradiometer));
    assert_eq!(engine.contributions_computed(), computed);

    // Control: a body's mass is part of its key.
    engine.apply(Command::set("bodies[1].mass", json!(7.0))).unwrap();
    agrees_with_a_cold_read(&mut engine, "heavier body");
    assert_eq!(engine.contributions_computed(), computed + 1, "the heavier body, and not the other");
}
