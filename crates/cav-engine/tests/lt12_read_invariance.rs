//! `LT-12` (`TASK-S25-61`, `docs/research/lod-transitions.md` §6, §10.6): the gravity read of a
//! tower is bit-for-bit invariant across LOD cut switches (`use_cut = true` at `τ = 1 px`,
//! `cut_error_px = 4.0`, and `use_cut = false` clipmap). Paired control: perturbing world mass
//! changes read bits.

use cav_engine::{Command, Engine};

const LONG: std::time::Duration = std::time::Duration::from_secs(300);

fn settled_bits(mut spec: cav_sim::SceneSpec, use_cut: bool) -> Vec<u64> {
    let mut engine = Engine::new();
    engine.set_cut(use_cut);
    engine.set_patience(LONG);
    // Keep one body off or leave full town: read_world walks the world octree only.
    spec.bodies.clear();
    engine.apply(Command::load(spec)).unwrap();
    assert!(engine.settle(LONG), "signal settled");
    let (_, sig) = engine.signal();
    let sig = sig.expect("a signal");
    assert!(!sig.gradiometer.is_empty(), "town has tower shots");
    sig.lower.iter().chain(&sig.upper).chain(&sig.gradiometer).map(|v| v.to_bits()).collect()
}

fn differing_bits(a: &[u64], b: &[u64]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

#[test]
fn lt12_read_is_bitwise_identical_across_cut_settings() {
    let base = cav_sim::dev::cut_down(&cav_sim::dev::town(), 40.0);
    let cut_1px = settled_bits(base.clone(), true);

    let mut four_px = base.clone();
    four_px.world.as_mut().unwrap().lod.cut_error_px = Some(4.0);
    let cut_4px = settled_bits(four_px, true);

    let clipmap = settled_bits(base.clone(), false);

    assert_eq!(differing_bits(&cut_1px, &cut_4px), 0, "4 px cut changed tower signal bits");
    assert_eq!(differing_bits(&cut_1px, &clipmap), 0, "clipmap mode changed tower signal bits");

    // Control: perturbing material density changes signal bits.
    let mut perturbed = base;
    perturbed.world.as_mut().unwrap().materials[0].density *= 1.01;
    let changed = settled_bits(perturbed, true);
    assert!(
        differing_bits(&cut_1px, &changed) > 0,
        "control: density perturbation must change tower signal bits"
    );
}

cav_validate::case! {
    test: validation_lt12_read_unchanged_by_cut,
    name: "world.lt12_read_unchanged",
    subsystem: "world",
    slice: "S25",
    reference: Exact,
    against: "LT-12 tower lower, upper and gradiometer f64 values differing in any bit between τ=1px cut, 4px cut and clipmap",
    unit: Count,
    tolerance: 0.0,
    measure: {
        let base = cav_sim::dev::cut_down(&cav_sim::dev::town(), 40.0);
        let cut_1px = settled_bits(base.clone(), true);
        let mut four_px = base.clone();
        four_px.world.as_mut().unwrap().lod.cut_error_px = Some(4.0);
        let cut_4px = settled_bits(four_px, true);
        let clipmap = settled_bits(base, false);
        cav_validate::Measured::Error((differing_bits(&cut_1px, &cut_4px) + differing_bits(&cut_1px, &clipmap)) as f64)
    },
}
