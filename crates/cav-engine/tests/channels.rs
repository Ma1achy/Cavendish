//! TASK-S11-11: the engine's assembly of the signal's channels (`docs/slices/S11.md` §2, N6). The
//! engine sums the kept contributions itself (`Forward::assemble`), not through `read::signal`, so
//! the channels and the tone must be put on there too. Each criterion is written in its doc
//! comment before anything was measured; every test has a control arm.

use std::time::Duration;

use cav_engine::{Command, Engine};
use cav_sim::channels::Part;
use cav_sim::{SceneSpec, SourceChannel, dev, read};
use serde_json::json;

const LONG: Duration = Duration::from_secs(60);

fn bits(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn tone() -> serde_json::Value {
    json!({"Tone": {"amplitude": 0.003, "frequency": 0.0137, "phase": 0.3, "towers": {"List": [0, 2]}}})
}

/// The engine's signal and the scene as it is, read cold: the same four channels, bit for bit.
fn agrees_with_a_cold_read(engine: &mut Engine, what: &str) -> std::sync::Arc<read::Signal> {
    assert!(engine.settle(LONG), "{what}: the signal arrives");
    let kept = std::sync::Arc::clone(engine.signal().1.expect("a refined signal"));
    let cold = read::signal(engine.spec()).unwrap();
    for (name, own, theirs) in [
        ("targets", &kept.part(Part::Targets)[..], &cold.part(Part::Targets)[..]),
        ("ambient", &kept.part(Part::Ambient)[..], &cold.part(Part::Ambient)[..]),
        ("uldm", &kept.part(Part::Uldm)[..], &cold.part(Part::Uldm)[..]),
        ("noise", &kept.part(Part::Noise)[..], &cold.part(Part::Noise)[..]),
        ("gradiometer", &kept.gradiometer[..], &cold.gradiometer[..]),
    ] {
        assert_eq!(bits(own), bits(theirs), "{what}: {name}");
    }
    kept
}

fn scene() -> SceneSpec {
    let mut scene = dev::superposition();
    scene.duration = 12.0;
    scene
}

/// Criterion, written first: a tone inserted and a body declared ambient, both through commands
/// (`add injections`, `set bodies[1].channel`), give a signal whose `targets`, `ambient`, `uldm`,
/// `noise` and `gradiometer` are, bit for bit, those of `read::signal` of the same scene; the
/// ambient channel and the tone are not zero (the control: a check on zeros would pass a
/// mutated engine); and the exported bundle holds them: `channel.npy` equals the four channels and
/// `signal.npy` equals their sum, bit for bit.
#[test]
fn the_engine_assembles_the_channels_and_the_tone() {
    let mut engine = Engine::new();
    engine.apply(Command::load(scene())).unwrap();
    let plain = agrees_with_a_cold_read(&mut engine, "plain");
    assert!(
        plain.part(Part::Ambient).iter().all(|v| *v == 0.0)
            && plain.part(Part::Uldm).iter().all(|v| *v == 0.0)
    );

    engine.apply(Command::Insert { path: "injections".into(), index: None, value: tone() }).unwrap();
    engine.apply(Command::set("bodies[1].channel", json!("Ambient"))).unwrap();
    assert_eq!(engine.spec().bodies[1].channel, SourceChannel::Ambient);
    let kept = agrees_with_a_cold_read(&mut engine, "tone and ambient body");
    assert!(kept.part(Part::Uldm).iter().any(|v| *v != 0.0), "the tone is on the signal");
    assert!(kept.part(Part::Ambient).iter().any(|v| *v != 0.0), "the ambient body is in its channel");
    assert!(
        bits(&kept.part(Part::Targets)) != bits(&plain.part(Part::Targets)),
        "the ambient body left the targets: they are not what they were"
    );

    // The bundle the engine writes holds the same.
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/tmp/channels/engine");
    let _ = std::fs::remove_dir_all(&dir);
    engine.run_line(&format!("export bundle \"{}\"", dir.display())).unwrap();
    let (shape, parts) =
        cav_core::npy::parse(&std::fs::read(dir.join("channel.npy")).unwrap()).unwrap().into_f64().unwrap();
    let (_, whole) =
        cav_core::npy::parse(&std::fs::read(dir.join("signal.npy")).unwrap()).unwrap().into_f64().unwrap();
    let (most, towers) = (kept.most(), kept.towers);
    assert_eq!(shape, [most, towers, 4]);
    for k in 0..most {
        for d in 0..towers {
            let (cell, at) = (k * towers + d, kept.starts[d] + k);
            let found = [0, 1, 2, 3].map(|c| parts[cell * 4 + c].to_bits());
            let held = [
                kept.part(Part::Targets)[at],
                kept.part(Part::Ambient)[at],
                kept.part(Part::Uldm)[at],
                kept.part(Part::Noise)[at],
            ]
            .map(f64::to_bits);
            assert_eq!(found, held, "shot {k} of tower {d}");
            assert_eq!(whole[cell].to_bits(), kept.gradiometer[at].to_bits());
        }
    }
}

/// Criterion, written first: after a settled signal, editing only the tone's amplitude changes
/// `uldm` and recomputes no body's contribution (`contributions_computed` unchanged); editing only
/// a body's `channel` moves its phase between `targets` and `ambient` and recomputes none
/// either (a body's key does not hold its channel); in both cases the signal is the cold read's,
/// bit for bit. Control: editing a body's mass does recompute that body (the counter moves by one),
/// so the counter can see a recomputation.
#[test]
fn an_injection_or_a_channel_edit_recomputes_no_body() {
    let mut engine = Engine::new();
    engine.apply(Command::load(scene())).unwrap();
    assert!(engine.settle(LONG), "initial load settles");
    assert_eq!(engine.contributions_computed(), 2, "two bodies, two contributions");
    engine.apply(Command::Insert { path: "injections".into(), index: None, value: tone() }).unwrap();
    let first = agrees_with_a_cold_read(&mut engine, "first");
    let computed = engine.contributions_computed();
    assert_eq!(computed, 2, "inserting a tone after settling recomputes no body");

    engine.apply(Command::set("injections[0].Tone.amplitude", json!(0.005))).unwrap();
    let louder = agrees_with_a_cold_read(&mut engine, "louder tone");
    assert_eq!(engine.contributions_computed(), computed, "a tone is no body's contribution");
    assert_ne!(bits(&louder.part(Part::Uldm)), bits(&first.part(Part::Uldm)), "the tone changed");
    assert_eq!(bits(&louder.part(Part::Targets)), bits(&first.part(Part::Targets)), "and the matter did not");

    engine.apply(Command::set("bodies[0].channel", json!("Ambient"))).unwrap();
    let moved = agrees_with_a_cold_read(&mut engine, "body 0 ambient");
    assert_eq!(engine.contributions_computed(), computed, "a channel is no part of a body's key");
    assert_ne!(bits(&moved.part(Part::Ambient)), bits(&louder.part(Part::Ambient)), "body 0 is ambient now");
    assert_ne!(bits(&moved.part(Part::Targets)), bits(&louder.part(Part::Targets)), "and no longer a target");

    // Control: a body's mass is part of its key.
    engine.apply(Command::set("bodies[1].mass", json!(7.0))).unwrap();
    agrees_with_a_cold_read(&mut engine, "heavier body");
    assert_eq!(engine.contributions_computed(), computed + 1, "the heavier body, and not the other");
}
