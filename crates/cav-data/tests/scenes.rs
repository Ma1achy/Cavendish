//! D1, D3, D8: scene k is keyed, anything can vary, a failed scene is a ledger entry
//! (TASK-S11-13, `docs/slices/S11.md` §3 rows D1, D3, D8).
//!
//! **D1, criterion written first.** Scenes 0…999 of a spec with six laws are the same bytes
//! (scene JSON and drawn values) whether the dataset has 1,000 or 10,000 scenes, whether they are
//! made forwards or backwards, and on 1, 2 and 8 threads. Changing one law's parameters changes
//! that path's value only: every other drawn value keeps its bits, and the two scenes differ at
//! that path and nowhere else. Control: draws from one sequential generator (what a naive builder
//! does) differ between the two orders, which the same comparison catches.
//!
//! **D3, criterion.** Every numeric, flag and plain-choice leaf of a scene with every kind of part
//! that `cav set` accepts a new value for can be varied, and is: the drawn value is at the path in
//! scene 0. A draw outside the path's bounds is a ledger entry naming the path, the value and the
//! bound. Control: a law on a path that does not exist is refused when the spec is checked, naming
//! the nearest path.
//!
//! **D8, criterion.** 1,000 scenes with exactly 37 planted failures (an out-of-bounds draw, a body
//! through a tower's arm, a scene the spec refuses) build 963 windows and a ledger of 37 entries,
//! each with its stage, source and code, equal to the failures an independent predicate on the
//! draws names. Control: a build that raises a failure as an error stops at the first one and
//! misses the count.

#![allow(clippy::result_large_err)]

use cav_data::law::{Law, Literal};
use cav_data::spec::{
    DatasetSpec, Extent, FieldsSpec, NoiseSpec, Reference, ShardSpec, Source, SplitSpec, StoreSpec, Vary,
    WindowSpec,
};
use cav_data::{Dataset, SpecError};
use cav_sim::paths::{self, Kind};

fn spec(scene: &str, vary: Vec<(&str, Law)>, count: u64, root_seed: u64) -> DatasetSpec {
    DatasetSpec {
        name: "test".into(),
        root_seed,
        source: Source::Scenes {
            scene: scene.into(),
            vary: vary.into_iter().map(|(path, law)| Vary { path: path.into(), law }).collect(),
            count,
        },
        window: WindowSpec { length: Extent::Seconds(6.0), reference: Reference::Centre },
        fields: FieldsSpec::default(),
        noise: NoiseSpec::default(),
        store: StoreSpec::default(),
        split: SplitSpec::default(),
        shard: ShardSpec::default(),
    }
}

fn six_laws() -> Vec<(&'static str, Law)> {
    vec![
        ("bodies[0].mass", Law::Uniform { low: 5.0, high: 50.0 }),
        ("bodies[0].motion.Pass.speed", Law::LogUniform { low: 1.0, high: 4.0 }),
        ("bodies[0].motion.Pass.from[0]", Law::Normal { mean: 10.0, sd: 2.0, low: 5.0, high: 15.0 }),
        ("array.towers[1].position[0]", Law::Uniform { low: 3.0, high: 5.0 }),
        ("array.instrument.kicks", Law::IntUniform { low: 500, high: 1500 }),
        (
            "array.schedule.loss",
            Law::Choice {
                values: vec![Literal::Number(0.0), Literal::Number(0.1)],
                weights: Some(vec![0.7, 0.3]),
            },
        ),
    ]
}

fn scene_bytes(d: &Dataset, k: u64) -> (String, String) {
    let made = d.scene(k).unwrap_or_else(|e| panic!("scene {k}: {}", e.message));
    (made.spec.to_json(), serde_json::to_string(&made.draws).unwrap())
}

#[test]
fn scene_k_does_not_depend_on_the_count() {
    let small = Dataset::new(spec("pass", six_laws(), 1_000, 11)).unwrap();
    let large = Dataset::new(spec("pass", six_laws(), 10_000, 11)).unwrap();
    let forwards: Vec<_> = (0..1000).map(|k| scene_bytes(&small, k)).collect();
    // The count.
    let bigger: Vec<_> = (0..1000).map(|k| scene_bytes(&large, k)).collect();
    assert_eq!(forwards, bigger, "scene k must not depend on how many scenes there are");
    // The order.
    let mut backwards: Vec<_> = (0..1000).rev().map(|k| scene_bytes(&small, k)).collect();
    backwards.reverse();
    assert_eq!(forwards, backwards, "scene k must not depend on the order scenes are made in");
    // The threads: 1, 2 and 8, each taking its share by index modulo.
    for threads in [1_u64, 2, 8] {
        let mut made = vec![None; 1000];
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    let small = &small;
                    scope.spawn(move || {
                        (0..1000)
                            .filter(|k| k % threads == t)
                            .map(|k| (k, scene_bytes(small, k)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for h in handles {
                for (k, b) in h.join().unwrap() {
                    made[k as usize] = Some(b);
                }
            }
        });
        let made: Vec<_> = made.into_iter().map(Option::unwrap).collect();
        assert_eq!(forwards, made, "scene k must not depend on the thread count ({threads})");
    }
    // The draws vary at all: a constant would pass everything above.
    let masses: std::collections::BTreeSet<String> =
        (0..1000).map(|k| small.scene(k).unwrap().draws[0].1.to_string()).collect();
    assert!(masses.len() > 990, "{} distinct masses in 1000 scenes", masses.len());
}

#[test]
fn changing_one_law_changes_that_path_only() {
    let base = Dataset::new(spec("pass", six_laws(), 200, 11)).unwrap();
    let mut changed_laws = six_laws();
    changed_laws[1].1 = Law::LogUniform { low: 1.0, high: 8.0 };
    let changed = Dataset::new(spec("pass", changed_laws, 200, 11)).unwrap();
    let mut moved = 0;
    for k in 0..200 {
        let (a, b) = (base.scene(k).unwrap(), changed.scene(k).unwrap());
        for ((path, x), (_, y)) in a.draws.iter().zip(&b.draws) {
            if path == "bodies[0].motion.Pass.speed" {
                moved += usize::from(x != y);
            } else {
                assert_eq!(x, y, "scene {k}: `{path}` moved with another path's law");
            }
        }
        // And in the scene itself: the one path differs, and no other.
        let (va, vb) = (a.spec.to_value(), b.spec.to_value());
        let diff = paths::leaves(&a.spec, "", 10_000).unwrap();
        for e in diff.into_iter().filter(|e| e.kind.is_leaf()) {
            let same = paths::get(&va, &e.path).unwrap() == paths::get(&vb, &e.path).unwrap();
            assert!(same || e.path == "bodies[0].motion.Pass.speed", "scene {k}: `{}` differs", e.path);
        }
    }
    assert!(moved > 150, "the changed law moved its path in {moved} of 200 scenes");
}

/// The control of D1: one generator advanced by every scene made. Its scene 5 depends on how many
/// scenes were made before it, which the same comparison as above sees.
#[test]
fn a_sequential_generator_would_depend_on_the_order() {
    // Scene k of a builder that draws from one generator advanced by every scene made before it.
    fn scene_values(order: &[u64]) -> std::collections::BTreeMap<u64, f64> {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        order
            .iter()
            .map(|&k| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                (k, (z ^ (z >> 31)) as f64 / u64::MAX as f64)
            })
            .collect()
    }
    let forwards: Vec<u64> = (0..10).collect();
    let backwards: Vec<u64> = (0..10).rev().collect();
    let (a, b) = (scene_values(&forwards), scene_values(&backwards));
    let differing = a.iter().filter(|(k, v)| b[k] != **v).count();
    assert!(differing >= 9, "scene k differs with the order in {differing} of 10 scenes");
    // And with the count: scene 5 of a run of 6 and of a run of 10 (same order) agree, but scene 5
    // of the run that skips scene 2 does not.
    let skipping: Vec<u64> = vec![0, 1, 3, 4, 5];
    assert_ne!(scene_values(&forwards)[&5], scene_values(&skipping)[&5]);
}

#[test]
fn a_law_on_a_path_that_does_not_exist_is_refused_naming_the_nearest() {
    let wrong = spec("pass", vec![("bodies[0].mas", Law::Uniform { low: 1.0, high: 2.0 })], 10, 1);
    match Dataset::new(wrong) {
        Err(SpecError::UnknownPath { path, nearest, others }) => {
            assert_eq!(path, "bodies[0].mas");
            assert_eq!(nearest, "bodies[0].mass");
            assert!(!others.is_empty());
        }
        other => panic!("expected UnknownPath, got {other:?}"),
    }
    // Control: the right spelling is accepted.
    assert!(
        Dataset::new(spec("pass", vec![("bodies[0].mass", Law::Uniform { low: 1.0, high: 2.0 })], 10, 1))
            .is_ok()
    );
}

#[test]
fn a_draw_outside_the_bounds_is_a_ledger_entry() {
    let d = Dataset::new(spec(
        "pass",
        vec![("bodies[0].mass", Law::Uniform { low: 2.0e12, high: 3.0e12 })],
        3,
        1,
    ))
    .unwrap();
    let e = d.scene(0).unwrap_err();
    assert_eq!((e.stage.name(), e.code, e.subject.as_str()), ("vary", "out_of_bounds", "bodies[0].mass"));
    assert!(e.value.as_deref().is_some_and(|v| v.contains('e') || v.len() > 10), "the value: {:?}", e.value);
    assert_eq!(e.bound.as_deref(), Some("at most 1000000000000 kg"));
    // A negative mass: the exclusive minimum.
    let d =
        Dataset::new(spec("pass", vec![("bodies[0].mass", Law::Uniform { low: -2.0, high: -1.0 })], 3, 1))
            .unwrap();
    assert_eq!(d.scene(1).unwrap_err().bound.as_deref(), Some("above 0 kg"));
}

/// Every part of a scene that is a number, a flag or a plain choice.
fn everything() -> cav_sim::SceneSpec {
    let mut spec = cav_sim::dev::oscillator_zoo();
    spec.bodies.extend(cav_sim::dev::pass().bodies);
    let mut flash = cav_sim::dev::flash().bodies;
    flash[0].label = "flash".into();
    spec.bodies.extend(flash);
    spec.bodies.extend(cav_sim::dev::scaffold().bodies.into_iter().take(2));
    spec.world = cav_sim::dev::world_box().world;
    // Every kind of motion, each as the whole motion of a body, and every kind of orientation on
    // the first four bodies.
    let first = spec.bodies[0].label.clone();
    for kind in cav_sim::Motion::KINDS.into_iter().skip(1) {
        let Some(mut motion) = cav_sim::Motion::starter(kind, [1.0, 2.0, 3.0]) else { continue };
        if let cav_sim::Motion::In { frame, .. } = &mut motion {
            frame.clone_from(&first);
        }
        spec.bodies.push(cav_sim::BodySpec::moving(&format!("a {}", kind.to_lowercase()), 1.0, motion));
    }
    for (n, kind) in cav_sim::Orientation::KINDS.into_iter().enumerate() {
        spec.bodies[n].orientation = cav_sim::Orientation::starter(kind);
    }
    spec
}

#[test]
fn vary_reaches_every_path() {
    let scene = everything();
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let file = dir.join("everything.ron");
    std::fs::write(&file, scene.to_ron()).unwrap();
    // The leaves, and a vector's components as paths of their own (`position[0]`).
    let mut leaves = Vec::new();
    for e in paths::leaves(&scene, "", 100_000).unwrap() {
        if let Kind::Vector(n) = e.kind {
            for i in 0..n {
                leaves.push(paths::entry(&scene, &format!("{}[{i}]", e.path)).unwrap());
            }
        } else {
            leaves.push(e);
        }
    }
    let root = scene.to_value();
    let (mut tried, mut skipped, mut failed) = (0, 0, Vec::new());
    for e in &leaves {
        // A new value `cav set` accepts, for a number, a flag or a plain choice.
        let value = paths::get(&root, &e.path).unwrap().clone();
        let candidates: Vec<serde_json::Value> = match (&e.kind, &value) {
            (Kind::Number, serde_json::Value::Number(n)) => {
                let x = n.as_f64().unwrap();
                [x * 1.01 + 1e-3, x - (x.abs() * 0.01 + 1e-3), x + 1.0, x - 1.0]
                    .into_iter()
                    .map(|v| serde_json::json!(v))
                    .collect()
            }
            (Kind::Integer, serde_json::Value::Number(n)) => {
                let x = n.as_i64().unwrap_or(0);
                vec![serde_json::json!(x + 1), serde_json::json!(x - 1)]
            }
            (Kind::Flag, serde_json::Value::Bool(b)) => vec![serde_json::json!(!b)],
            (Kind::Choice(names), serde_json::Value::String(s)) => {
                names.iter().filter(|n| *n != s).map(|n| serde_json::json!(n)).collect()
            }
            _ => continue,
        };
        let Some(accepted) = candidates.into_iter().find(|v| scene.edited(&e.path, v).is_ok()) else {
            skipped += 1;
            continue;
        };
        let law = match &accepted {
            serde_json::Value::Number(n) if n.is_i64() => {
                let v = n.as_i64().unwrap();
                Law::IntUniform { low: v, high: v }
            }
            serde_json::Value::Number(n) => {
                Law::Uniform { low: n.as_f64().unwrap(), high: n.as_f64().unwrap().next_up() }
            }
            serde_json::Value::Bool(b) => Law::Fixed(Literal::Flag(*b)),
            serde_json::Value::String(s) => Law::Fixed(Literal::Text(s.clone())),
            _ => unreachable!(),
        };
        tried += 1;
        let result = Dataset::new(spec(file.to_str().unwrap(), vec![(e.path.as_str(), law)], 1, 3))
            .map_err(|e| e.to_string())
            .and_then(|d| {
                let made = d.scene(0).map_err(|e| e.message)?;
                let got = paths::get(&made.spec.to_value(), &e.path)?.clone();
                let near = |a: &serde_json::Value, b: &serde_json::Value| match (a.as_f64(), b.as_f64()) {
                    (Some(x), Some(y)) => (x - y).abs() <= y.abs() * 1e-12 + 1e-300,
                    _ => a == b,
                };
                if near(&got, &accepted) {
                    Ok(())
                } else {
                    Err(format!("the scene holds {got}, not {accepted}"))
                }
            });
        if let Err(why) = result {
            failed.push(format!("{}: {why}", e.path));
        }
    }
    assert!(
        failed.is_empty(),
        "paths that could not be varied ({} of {tried}): {:#?}",
        failed.len(),
        &failed[..failed.len().min(10)]
    );
    assert!(tried > 250, "only {tried} paths were tried ({skipped} skipped): the scene is too small a test");
    println!(
        "vary_reaches_every_path: {tried} paths varied, {skipped} that `cav set` takes no neighbouring value for"
    );
}

// ======================================= D8 =======================================

/// The three planted failure kinds, as the draws of scene `k` say them (an independent predicate:
/// it reads the law's draw, not the scene's result).
fn planted(root: u64, k: u64) -> Option<&'static str> {
    let seed = cav_data::scene_seed(root, k);
    let mass = d8_laws()[0].1.draw(seed, 0).unwrap().as_f64().unwrap();
    let from = d8_laws()[1].1.draw(seed, 1).unwrap().as_f64().unwrap();
    let appears = d8_laws()[2].1.draw(seed, 2).unwrap().as_f64().unwrap();
    let vanishes = d8_laws()[3].1.draw(seed, 3).unwrap().as_f64().unwrap();
    if mass <= 0.0 {
        Some("out_of_bounds")
    } else if appears >= vanishes {
        Some("invalid_scene")
    } else if from == 0.0 {
        // The resting body is on tower 1's axis, in the atoms' path: the read refuses.
        Some("through_the_arm")
    } else {
        None
    }
}

fn d8_laws() -> Vec<(&'static str, Law)> {
    vec![
        ("bodies[0].mass", Law::Uniform { low: -0.4, high: 99.0 }),
        (
            "bodies[1].motion.Static.position[0]",
            Law::Choice {
                values: vec![Literal::Number(10.0), Literal::Number(0.0)],
                weights: Some(vec![0.97, 0.03]),
            },
        ),
        ("bodies[0].appears", Law::Uniform { low: 0.0, high: 2.0 }),
        ("bodies[0].vanishes", Law::Uniform { low: 0.2, high: 100.0 }),
    ]
}

#[test]
fn a_failed_scene_is_a_ledger_entry() {
    // The smallest root seed with exactly 37 planted failures, at least 8 of each kind.
    let (root, kinds) = (0..100_000_u64)
        .find_map(|root| {
            let mut counts = [0usize; 3];
            for k in 0..1000 {
                match planted(root, k) {
                    Some("out_of_bounds") => counts[0] += 1,
                    Some("invalid_scene") => counts[1] += 1,
                    Some("through_the_arm") => counts[2] += 1,
                    _ => {}
                }
            }
            (counts.iter().sum::<usize>() == 37 && counts.iter().all(|c| *c >= 8)).then_some((root, counts))
        })
        .expect("a root seed with 37 planted failures exists in the first 100,000");
    // The scene: `pass`, and a second body at rest at (10, 0, 5); the planted law puts that one at
    // x = 0, on tower 1's axis, in the atoms' path.
    let mut at_rest = cav_sim::dev::pass();
    at_rest.bodies.push(cav_sim::BodySpec::moving(
        "rest",
        5.0,
        cav_sim::Motion::Static { position: [10.0, 0.0, 5.0] },
    ));
    let file = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("at-rest.ron");
    std::fs::write(&file, at_rest.to_ron()).unwrap();
    let mut s = spec(file.to_str().unwrap(), d8_laws(), 1000, root);
    s.window.length = Extent::Seconds(2.0);
    let d = Dataset::new(s).unwrap();
    let built = d.build(0..1000);
    let expected: Vec<(u64, &str)> = (0..1000).filter_map(|k| planted(root, k).map(|c| (k, c))).collect();
    assert_eq!(expected.len(), 37);
    assert_eq!(
        built.windows.len() + built.ledger.total() as usize,
        1000,
        "every scene is built or in the ledger"
    );
    assert_eq!(built.ledger.total(), 37, "ledger: {:?}", built.ledger.counts);
    assert_eq!(built.windows.len(), 963);
    // Each entry is at the scene the predicate names, with a stage, a source and a code.
    assert_eq!(
        built.ledger.entries.iter().map(|e| e.index).collect::<Vec<_>>(),
        expected.iter().map(|(k, _)| *k).collect::<Vec<_>>()
    );
    for (entry, (_, kind)) in built.ledger.entries.iter().zip(&expected) {
        assert!(!entry.subject.is_empty() && !entry.message.is_empty(), "{entry:?}");
        match *kind {
            "out_of_bounds" => assert_eq!(
                (entry.stage.name(), entry.code, entry.subject.as_str()),
                ("vary", "out_of_bounds", "bodies[0].mass")
            ),
            "invalid_scene" => assert_eq!((entry.stage.name(), entry.code), ("scene", "invalid_scene")),
            _ => assert_eq!(entry.stage.name(), "read", "a body on the atoms' path: {entry:?}"),
        }
    }
    println!(
        "D8 root seed {root}: out of bounds / invalid / through the arm = {kinds:?}; codes {:?}",
        built.ledger.counts
    );

    // Control: a build that raises a failure as an error stops at the first and misses the count.
    let stopped = (0..1000_u64).try_fold(0_usize, |built, k| d.window(k).map(|_| built + 1)).unwrap_err();
    assert_eq!(stopped.index, expected[0].0);
    assert!(
        expected[0].0 < 962,
        "the first failure comes before the last scene, so the count would be short"
    );
}

/// **Review finding 2.** `scene_seed` must be injective in k, so no scene repeats in a dataset (a
/// repeated scene would be trained on and tested on without a failure anywhere). Criterion, written
/// first: the first 10⁴ seeds are pairwise distinct, and so are the hashes of the scenes they draw.
/// Mutant killed: `scene_seed` with `k % 997` (scene 997 becomes scene 0). The control is that very
/// aliasing, run through the same checker, which must report duplicates.
#[test]
fn scene_seeds_and_scenes_are_pairwise_distinct() {
    use std::collections::HashSet;
    let distinct = |seeds: &[u64]| seeds.iter().collect::<HashSet<_>>().len();
    let seeds: Vec<u64> = (0..10_000).map(|k| cav_data::scene_seed(11, k)).collect();
    assert_eq!(distinct(&seeds), 10_000, "every scene has its own seed");
    let d = Dataset::new(spec("pass", six_laws(), 10_000, 11)).unwrap();
    let hashes: HashSet<String> = (0..10_000).map(|k| d.scene(k).unwrap().hash).collect();
    assert_eq!(hashes.len(), 10_000, "every scene differs from every other");
    // Control: the aliased seed (`k % 997`) is caught by the same count.
    let aliased: Vec<u64> = (0..10_000).map(|k| cav_data::scene_seed(11, k % 997)).collect();
    assert!(distinct(&aliased) < 10_000, "the checker sees an aliased seed");
}
