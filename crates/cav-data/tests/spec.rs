//! The spec's text and its bounds (TASK-S11-13, `docs/slices/S11.md` §3.1 rows X1 and X2).
//!
//! **Criterion, written first.** The example `docs/datasets/pass-masses.dataset.ron` parses, builds
//! windows, and survives a round trip through RON and through JSON unchanged. Every bound of §3.1
//! (scenes, windows of a long run, vary rows, choices, name length, shard windows, window length,
//! the guard, the split fractions) is refused one past its edge with the field named, and accepted
//! at the edge. A leaking input in the spec's `fields` is refused when the dataset is checked.
//! Control: a spec with every value one inside its edge is accepted, so the refusals are the bounds'
//! and not the spec's.

use cav_core::time::Time;
use cav_data::law::{Law, Literal};
use cav_data::spec::{
    DatasetSpec, Extent, MAX_CHOICES, MAX_DATASET_SCENES, MAX_LONG_WINDOWS, MAX_SHARD_WINDOWS, MAX_VARY,
    Source, Vary,
};
use cav_data::{Dataset, SpecError};

fn example() -> DatasetSpec {
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/datasets/pass-masses.dataset.ron");
    DatasetSpec::from_ron(&std::fs::read_to_string(path).unwrap()).unwrap()
}

#[test]
fn the_example_spec_builds_and_round_trips() {
    let spec = example();
    assert_eq!(DatasetSpec::from_ron(&spec.to_ron()).unwrap(), spec, "RON round trip");
    assert_eq!(DatasetSpec::from_json(&spec.to_json()).unwrap(), spec, "JSON round trip");
    let d = Dataset::new(spec).unwrap();
    assert_eq!(d.windows(), 200);
    let built = d.build(0..6);
    assert_eq!(built.windows.len(), 6, "{:?}", built.ledger.counts);
    // The same spec built again is the same windows, to the digest.
    let again = d.build(0..6);
    for ((a, _), (b, _)) in built.windows.iter().zip(&again.windows) {
        assert_eq!(a.arrays.digest(), b.arrays.digest());
    }
    // And a change of the root seed is a different dataset (the digest sees it).
    let mut other = example();
    other.root_seed += 1;
    let other = Dataset::new(other).unwrap().build(0..1);
    assert_ne!(other.windows[0].0.arrays.digest(), built.windows[0].0.arrays.digest());
    // A misspelt field of the file is refused in words (the format has no unknown fields).
    let text = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/datasets/pass-masses.dataset.ron"),
    )
    .unwrap()
    .replace("root_seed", "root_sed");
    assert!(matches!(DatasetSpec::from_ron(&text), Err(SpecError::Parse(_))));
}

fn scenes(count: u64, vary: Vec<Vary>) -> DatasetSpec {
    let mut s = example();
    s.source = Source::Scenes { scene: "pass".into(), vary, count };
    s
}

fn field_of(e: &SpecError) -> String {
    match e {
        SpecError::Invalid { field, .. } => field.clone(),
        SpecError::TooMany { what, .. } => (*what).to_owned(),
        other => format!("{other:?}"),
    }
}

#[test]
fn every_bound_is_refused_one_past_its_edge() {
    // X1: scenes.
    assert!(scenes(MAX_DATASET_SCENES, vec![]).check_shape().is_ok());
    assert_eq!(field_of(&scenes(MAX_DATASET_SCENES + 1, vec![]).check_shape().unwrap_err()), "scenes");
    assert!(scenes(0, vec![]).check_shape().is_err());
    // X1: windows of a long run.
    let mut long = example();
    long.source = Source::Long {
        scene: "pass".into(),
        from: Time::ZERO,
        to: Time::from_seconds(1e6),
        windows: MAX_LONG_WINDOWS,
        guard: 6.0,
    };
    assert!(long.check_shape().is_ok());
    if let Source::Long { windows, .. } = &mut long.source {
        *windows += 1;
    }
    assert_eq!(field_of(&long.check_shape().unwrap_err()), "windows");
    // The guard is at least one window.
    let mut guarded = example();
    guarded.source = Source::Long {
        scene: "pass".into(),
        from: Time::ZERO,
        to: Time::from_seconds(1e6),
        windows: 5,
        guard: 5.9,
    };
    assert_eq!(field_of(&guarded.check_shape().unwrap_err()), "source.guard");
    // X2: vary rows (distinct paths), and the edge.
    let row = |n: usize| Vary {
        path: format!("array.towers[{n}].position[0]"),
        law: Law::Uniform { low: 0.0, high: 1.0 },
    };
    assert!(scenes(1, (0..MAX_VARY).map(row).collect()).check_shape().is_ok());
    assert_eq!(
        field_of(&scenes(1, (0..=MAX_VARY).map(row).collect()).check_shape().unwrap_err()),
        "vary rows"
    );
    // A path varied twice.
    assert!(scenes(1, vec![row(0), row(0)]).check_shape().is_err());
    // X2: choices.
    let choice = |n: usize| Vary {
        path: "bodies[0].mass".into(),
        law: Law::Choice { values: vec![Literal::Number(1.0); n], weights: None },
    };
    assert!(scenes(1, vec![choice(MAX_CHOICES)]).check_shape().is_ok());
    assert!(scenes(1, vec![choice(MAX_CHOICES + 1)]).check_shape().is_err());
    assert!(scenes(1, vec![choice(0)]).check_shape().is_err());
    // X2: the name.
    let mut named = example();
    named.name = "n".repeat(128);
    assert!(named.check_shape().is_ok());
    named.name.push('n');
    assert_eq!(field_of(&named.check_shape().unwrap_err()), "name");
    // X4: shard windows.
    let mut shard = example();
    shard.shard.windows = MAX_SHARD_WINDOWS;
    assert!(shard.check_shape().is_ok());
    shard.shard.windows += 1;
    assert!(shard.check_shape().is_err());
    // The window: seconds above 0 and at most 1e12; shots from 1.
    let mut window = example();
    for bad in [0.0, -1.0, f64::NAN, 1.0e12 * 2.0] {
        window.window.length = Extent::Seconds(bad);
        assert!(window.check_shape().is_err(), "{bad}");
    }
    window.window.length = Extent::Shots(0);
    assert!(window.check_shape().is_err());
    window.window.length = Extent::Shots(3);
    assert!(window.check_shape().is_ok());
    // The split's fractions sum under 1.
    let mut split = example();
    split.split.val = 0.5;
    split.split.test = 0.5;
    assert_eq!(field_of(&split.check_shape().unwrap_err()), "split");
    // Control: all of it one inside the edge is accepted.
    assert!(Dataset::new(example()).is_ok());
}

#[test]
fn a_leaking_input_in_the_spec_is_refused_unless_a_reason_is_given() {
    let mut s = example();
    s.fields.inputs.push("tracks.position@ref".into());
    match Dataset::new(s.clone()) {
        Err(SpecError::Fields(cav_data::fields::DatasetError::LeakingField { field, .. })) => {
            assert_eq!(field, "tracks.position@ref")
        }
        other => panic!("expected a leak, got {other:?}"),
    }
    s.fields.allow_leak = Some("the oracle baseline is given the true position".into());
    let d = Dataset::new(s).unwrap();
    assert_eq!(d.selection.allow_leak.as_deref(), Some("the oracle baseline is given the true position"));
    // A misspelt field names its nearest.
    let mut s = example();
    s.fields.inputs = vec!["phse".into()];
    match Dataset::new(s) {
        Err(SpecError::Fields(cav_data::fields::DatasetError::UnknownField { nearest, .. })) => {
            assert_eq!(nearest, "phase")
        }
        other => panic!("expected an unknown field, got {other:?}"),
    }
}
