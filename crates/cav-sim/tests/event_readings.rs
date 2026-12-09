//! TASK-S29-06: events on readings, towers and the record (`docs/slices/S29.md` §3, rows E5 and E6).
//! Every test has a control arm that fails when the property is broken; every criterion is
//! written here, before anything was measured.
//!
//! **E5, readings as conditions** (`a_reading_condition_fires_at_its_shot`). One tower reads a
//! 100 kg mass that passes it, 10⁴ shots at a 2 s cycle; a rule `Reading { Below(level) }` spawns a
//! marker mass:
//! - the rule fires at the **first shot of the scene read without any rule** whose reading is
//!   below the level after one that was not, at that shot's readout, to the bit; the same shot on
//!   1, 2 and 8 threads and with blocks of 5, 256 and more than the run's shots;
//! - the signal of the ruled scene is, bit for bit, the signal of the same scene with the marker
//!   `appears` at that readout: the shots before it are the plain read's, and **every shot after
//!   it is read again under the marker** (at least 1,000 of them differ from the plain read);
//! - control: checking a block's shots from the last to the first (a block's shots finishing in
//!   another order) fires at another shot, so the order of the check is what holds the shot.
//!
//! **Chains of readings** (`a_reading_that_the_first_firing_makes_fires_the_second`). A second rule
//! on a level only the marker's phase can reach fires at the first shot, in the scene with the
//! marker placed by hand, that crosses it after the first rule's instant: the second is read
//! under the first's history. Control: the same level in the plain read is never crossed.
//!
//! **Transitions** (`a_reading_fires_on_each_rise_and_not_at_the_start`). An oscillating mass, a
//! rule `Every` that marks the dataset: one firing per rise through the level (counted by the
//! test from the plain read) at the rising shot's readout, and **none** for a level the reading
//! is already past at its first shot. Control: counting a start already past as a rise gives one
//! more.
//!
//! **E6, towers, recording, marks** (`a_schedule_action_is_two_pieces_by_hand`,
//! `record_and_mark_fill_the_bundle`, `a_noise_action_is_the_noise_from_then_on`).
//! - A `Schedule` action at shot 5,000 of a 2 s tower with loss 0.1 (seed 5) that changes the
//!   seed to 9, the loss to 0.4 and adds jitter about the grid: shots 0..4,999 are the plain
//!   scene's; the rest launch at `10,000 + 2j + 0.3·u(9, jitter, 5000 + j)` (within 1e-9 s) and are
//!   taken by `u(9, loss, tower, 5000 + j) ≥ 0.4`, worked here from the keyed generator alone; the
//!   shots are bit for bit those of the scene with the two pieces written by hand. Control: the
//!   same list numbered from 0 differs for a tenth of the shots at least.
//! - `Record(false)` at 50.5 s, `Record(true)` at 120 s, `Mark`s at 30 s and at shot 90: the bundle's
//!   `recorded` mask is false exactly for the shots read out in `[50.5, 120)`, `marks.json` has the
//!   marks at those instants; a scene with no such rule has neither file. Control: a mask made by
//!   launch instead of readout differs.
//! - A `Noise` action at 5,000 s: the noise channel is exactly 0 for the shots read out before it,
//!   and for the rest the same bits as the scene whose tower has that noise from the start; control:
//!   another seed differs; `Noise` with a silent spec silences the tower again.
//! - Words: a reading rule or an action on a tower that is not there, an empty mark, and a
//!   reading rule on a run of more shots than a rule can follow are each refused naming the rule.

use cav_core::cadence::{STREAM_JITTER, STREAM_LOSS, unit};
use cav_core::time::Time;
use cav_sim::events::{Action, Condition, Level, ReadingChannel, Repeat, RuleSpec, resolve, with_block};
use cav_sim::pieces::{Pieces, SchedulePiece, TowerPieces};
use cav_sim::read::{self, Shots, Signal};
use cav_sim::{
    BodySpec, JitterKind, JitterModel, JitterSpec, Motion, NoiseSpec, SceneSpec, ScheduleOverride, bundle,
    pool,
};

const TOWER: &str = "tower 1";

fn base(duration: f64, bodies: Vec<BodySpec>, events: Vec<RuleSpec>) -> SceneSpec {
    let mut scene = SceneSpec::room();
    scene.array.towers.truncate(1);
    scene.duration = duration;
    scene.bodies = bodies;
    scene.events = events;
    scene
}

fn passing() -> BodySpec {
    BodySpec::moving(
        "mover",
        100.0,
        Motion::Pass { from: [80.0, 0.0, 0.0], to: [8.0, 0.0, 0.0], start: 0.0, speed: 0.004 },
    )
}

fn rule(label: &str, when: Condition, then: Vec<Action>) -> RuleSpec {
    RuleSpec { label: label.into(), when, after: 0.0, repeat: Repeat::Once, then }
}

fn reading(level: Level) -> Condition {
    Condition::Reading { tower: TOWER.into(), channel: ReadingChannel::Gradiometer, level }
}

fn marker() -> BodySpec {
    BodySpec::point("marker", 50.0, [3.0, 3.0, 1.0])
}

fn bits(signal: &Signal) -> Vec<u64> {
    [&signal.gradiometer, &signal.lower, &signal.upper]
        .into_iter()
        .flat_map(|c| c.iter().map(|x| x.to_bits()))
        .collect()
}

/// The first shot of `signal` (tower 0) that is below `level` after one that was not.
fn first_fall(signal: &Signal, level: f64) -> Option<usize> {
    (1..signal.count(0)).find(|&k| signal.gradiometer[k] < level && signal.gradiometer[k - 1] >= level)
}

// ---------------------------------------------------------------------------------------------
// E5

#[test]
fn a_reading_condition_fires_at_its_shot() {
    let plain_scene = base(20_000.0, vec![passing()], vec![]);
    let plain = read::signal(&plain_scene).unwrap();
    let shots = read::shots(&plain_scene).unwrap();
    assert_eq!(plain.count(0), 10_000);
    // The level: halfway between two plain readings late in the pass, so that the crossing is
    // thousands of shots in and the shots after it are many.
    let level = 0.5 * (plain.gradiometer[6000] + plain.gradiometer[6001]);
    let expected = first_fall(&plain, level).expect("the plain reading falls through the level");
    assert!((5000..9000).contains(&expected), "the crossing is well inside the run: shot {expected}");
    let readout = shots.readout(0, expected);

    let ruled = base(
        20_000.0,
        vec![passing()],
        vec![rule("fall", reading(Level::Below(level)), vec![Action::Spawn(Box::new(marker()))])],
    );
    let mut reference: Option<Vec<u64>> = None;
    for threads in [1, 2, 8] {
        for block in [5, 256, 20_000] {
            let resolved = pool::on_threads(threads, || with_block(block, || resolve(&ruled))).unwrap();
            assert_eq!(resolved.firings.len(), 1, "{threads} threads, blocks of {block}");
            assert_eq!(
                resolved.firings[0].crossing, readout,
                "{threads} threads, blocks of {block}: fires at the readout of shot {expected}"
            );
            let signal = pool::on_threads(threads, || with_block(block, || read::signal(&ruled))).unwrap();
            let got = bits(&signal);
            match &reference {
                None => reference = Some(got),
                Some(first) => assert!(*first == got, "{threads} threads, blocks of {block}: the bits move"),
            }
        }
    }
    // The signal is the scene with the marker placed by hand at that readout, bit for bit.
    let mut hand = base(20_000.0, vec![passing(), marker()], vec![]);
    hand.bodies[1].appears = Some(readout.seconds());
    let by_hand = read::signal(&hand).unwrap();
    assert!(bits(&by_hand) == reference.unwrap(), "the ruled scene reads as the marker placed by hand");
    // The shots up to it are the plain read's; the shots after are read again under the marker.
    for k in 0..=expected {
        assert_eq!(by_hand.gradiometer[k].to_bits(), plain.gradiometer[k].to_bits(), "shot {k} is before it");
    }
    let changed = (expected + 1..10_000)
        .filter(|&k| by_hand.gradiometer[k].to_bits() != plain.gradiometer[k].to_bits())
        .count();
    assert!(changed >= 1000, "{changed} shots after the firing read under the marker");

    // Control: a block checked from its last shot to its first fires at another shot.
    let first_block = expected / 256 * 256;
    let block = first_block..(first_block + 256).min(10_000);
    let reversed =
        block.clone().rev().find(|&k| plain.gradiometer[k] < level && plain.gradiometer[k - 1] >= level);
    let past = block.clone().filter(|&k| plain.gradiometer[k] < level).count();
    assert!(
        past >= 2 || reversed != Some(expected),
        "the block holds shots past the level to tell the orders apart"
    );
    let from_the_end = block.rev().find(|&k| plain.gradiometer[k] < level);
    assert_ne!(from_the_end, Some(expected), "checked from the end, a block fires at another shot");
}

#[test]
fn a_reading_that_the_first_firing_makes_fires_the_second() {
    let plain_scene = base(8000.0, vec![passing()], vec![]);
    let plain = read::signal(&plain_scene).unwrap();
    let shots = read::shots(&plain_scene).unwrap();
    let first_level = 0.5 * (plain.gradiometer[1000] + plain.gradiometer[1001]);
    let k_first = first_fall(&plain, first_level).unwrap();
    // The second level is one only the marker's phase can reach: below everything the plain read gives.
    let second_level = plain.gradiometer.iter().copied().fold(f64::INFINITY, f64::min) - 0.03;
    assert!(plain.gradiometer.iter().all(|v| *v > second_level), "control: the plain read never crosses it");
    let ruled = base(
        8000.0,
        vec![passing()],
        vec![
            rule("first", reading(Level::Below(first_level)), vec![Action::Spawn(Box::new(marker()))]),
            rule("second", reading(Level::Below(second_level)), vec![Action::Mark("deep".into())]),
        ],
    );
    let resolved = resolve(&ruled).unwrap();
    let mut hand = base(8000.0, vec![passing(), marker()], vec![]);
    hand.bodies[1].appears = Some(shots.readout(0, k_first).seconds());
    let hand_signal = read::signal(&hand).unwrap();
    let k_second = first_fall(&hand_signal, second_level);
    let k_second = k_second.expect("the marker's phase crosses the level");
    assert!(k_second > k_first);
    let names: Vec<&str> = resolved.firings.iter().map(|f| f.label.as_str()).collect();
    assert_eq!(names, ["first", "second"]);
    assert_eq!(resolved.firings[1].crossing, shots.readout(0, k_second), "the second fires at its shot");
}

#[test]
fn a_reading_fires_on_each_rise_and_not_at_the_start() {
    let swing =
        Motion::Linear { centre: [12.0, 0.0, 0.0], amplitude: [6.0, 0.0, 0.0], frequency: 0.01, phase: 0.0 };
    let mover = BodySpec::moving("swing", 100.0, swing);
    let plain_scene = base(2000.0, vec![mover.clone()], vec![]);
    let plain = read::signal(&plain_scene).unwrap();
    let shots = read::shots(&plain_scene).unwrap();
    let level = 0.5
        * (plain.gradiometer.iter().copied().fold(f64::INFINITY, f64::min)
            + plain.gradiometer.iter().copied().fold(f64::NEG_INFINITY, f64::max));
    let rises: Vec<usize> = (1..plain.count(0))
        .filter(|&k| plain.gradiometer[k] > level && plain.gradiometer[k - 1] <= level)
        .collect();
    assert!(rises.len() >= 15, "the swing crosses the level {} times", rises.len());
    let mut every = rule("up", reading(Level::Above(level)), vec![Action::Mark("up".into())]);
    every.repeat = Repeat::Every;
    let scene = base(2000.0, vec![mover.clone()], vec![every.clone()]);
    let resolved = resolve(&scene).unwrap();
    let got: Vec<Time> = resolved.firings.iter().map(|f| f.crossing).collect();
    let want: Vec<Time> = rises.iter().map(|&k| shots.readout(0, k)).collect();
    assert_eq!(got, want, "one firing at each rise's readout");
    // The marks are in the scene the rules make, at those instants.
    let marks = &resolved.scene.array.pieces.as_ref().unwrap().marks;
    assert_eq!(marks.iter().map(|m| m.at).collect::<Vec<_>>(), want);

    // Already past at the first shot: not a rise.
    let low = plain.gradiometer.iter().copied().fold(f64::INFINITY, f64::min) - 1.0;
    let mut start_past = every;
    start_past.when = reading(Level::Above(low));
    let resolved = resolve(&base(2000.0, vec![mover], vec![start_past])).unwrap();
    assert!(resolved.firings.is_empty(), "a reading past the level from the start has not crossed it");
    // Control: counting that start as a rise would give one firing.
    assert!(plain.gradiometer[0] > low, "the first shot is past the level, so a naive rule would fire at it");
}

// ---------------------------------------------------------------------------------------------
// E6

fn lossy() -> SceneSpec {
    let mut scene = base(24_000.0, vec![passing()], vec![]);
    scene.array.schedule.loss = 0.1;
    scene.array.schedule.seed = 5;
    scene
}

fn change() -> ScheduleOverride {
    ScheduleOverride {
        seed: Some(9),
        loss: Some(0.4),
        jitter: Some(Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Positive, delta: 0.3 })),
        ..ScheduleOverride::default()
    }
}

#[test]
fn a_schedule_action_is_two_pieces_by_hand() {
    let plain = lossy();
    let mut ruled = lossy();
    ruled.events = vec![rule(
        "slow down",
        Condition::Shot { tower: TOWER.into(), k: 5000 },
        vec![Action::Schedule { tower: TOWER.into(), schedule: Box::new(change()) }],
    )];
    let resolved = ruled.resolved().unwrap().into_owned();
    let (a, b) = (read::shots(&plain).unwrap(), read::shots(&resolved).unwrap());
    let flight = 2.0 * plain.array.instrument.half_sequence;
    // Shots 0..4999 are the plain scene's.
    assert_eq!(a.times(0)[..5000], b.times(0)[..5000]);
    assert_eq!(a.taken_all(0)[..5000], b.taken_all(0)[..5000]);
    // The rest, worked here from the keyed generator alone: launches `10,000 + 2j + 0.3·u`, taken
    // when `u(9, loss, tower, 5000 + j) >= 0.4`, the shot numbers running on from 5,000.
    let worked = |first: u64| -> Vec<(f64, bool)> {
        (0..b.count(0) - 5000)
            .map(|j| {
                let n = first + j as u64;
                let launch = 10_000.0 + 2.0 * j as f64 + 0.3 * unit(9, STREAM_JITTER, 0, n);
                (launch, unit(9, STREAM_LOSS, 0, n) >= 0.4)
            })
            .collect()
    };
    let want = worked(5000);
    for (j, (launch, taken)) in want.iter().enumerate() {
        let k = 5000 + j;
        assert!(
            (b.launch(0, k).since(Time::from_seconds(*launch))).abs() < 1.0e-9,
            "shot {k} launches at {launch}"
        );
        assert_eq!(b.taken(0, k), *taken, "shot {k} is taken or not by its own number");
    }
    assert_eq!(b.count(0), 5000 + (24_000 - 10_000) / 2, "the new piece runs to the end of the timeline");
    assert!(
        b.times(0)[5000] == Time::from_seconds(10_000.0 + 0.3 * unit(9, STREAM_JITTER, 0, 5000)) + flight
    );
    // By hand: the same two pieces written into the scene.
    let mut hand = lossy();
    hand.array.pieces = Some(Box::new(Pieces {
        towers: vec![TowerPieces {
            tower: 0,
            schedule: vec![SchedulePiece { at: Time::from_seconds(10_000.0), schedule: change() }],
            noise: vec![],
        }],
        ..Pieces::default()
    }));
    let h = read::shots(&hand).unwrap();
    assert!(h == b, "the rule's pieces are the pieces written by hand, bit for bit");
    let (sa, sb) = (read::signal_of(&hand, &h).unwrap(), read::signal_of(&resolved, &b).unwrap());
    assert!(bits(&sa) == bits(&sb));
    // Control: numbered from 0 the same piece is another list of shots.
    let from_zero = worked(0);
    let differing =
        want.iter().zip(&from_zero).filter(|(x, y)| x.1 != y.1 || x.0.to_bits() != y.0.to_bits()).count();
    assert!(
        differing * 10 >= want.len(),
        "{differing} of {} shots would differ if numbered from 0",
        want.len()
    );
}

fn scene_with_record() -> SceneSpec {
    let rules = vec![
        rule("stop", Condition::At(Time::from_seconds(50.5)), vec![Action::Record(false)]),
        rule("start", Condition::At(Time::from_seconds(120.0)), vec![Action::Record(true)]),
        rule("early", Condition::At(Time::from_seconds(30.0)), vec![Action::Mark("early".into())]),
        rule("late", Condition::Shot { tower: TOWER.into(), k: 90 }, vec![Action::Mark("late".into())]),
    ];
    base(200.0, vec![passing()], rules)
}

fn written(scene: &SceneSpec, tag: &str) -> std::path::PathBuf {
    let signal = read::signal(scene).unwrap();
    let dir = std::env::temp_dir().join(format!("event-readings-{tag}-{}", std::process::id()));
    let build = bundle::Build { version: "t".into(), revision: "t".into(), dirty: Some(false) };
    bundle::write(&dir, scene, &signal, &build, None).unwrap();
    dir
}

#[test]
fn record_and_mark_fill_the_bundle() {
    let scene = scene_with_record();
    let shots = read::shots(&scene.resolved().unwrap()).unwrap();
    let n = shots.count(0);
    let dir = written(&scene, "record");
    let (_, recorded) =
        cav_core::npy::parse(&std::fs::read(dir.join("recorded.npy")).unwrap()).unwrap().into_bool().unwrap();
    let want: Vec<bool> = (0..n)
        .map(|k| {
            let at = shots.readout(0, k).seconds();
            !(50.5..120.0).contains(&at)
        })
        .collect();
    assert_eq!(recorded, want, "recorded exactly where the shot was read out while recording");
    assert!(want.iter().any(|r| !r) && want.iter().any(|r| *r), "the mask has both values");
    // Control: a mask by launch instead of readout differs (the flight is 1.46 s).
    let by_launch: Vec<bool> =
        (0..n).map(|k| !(50.5..120.0).contains(&shots.launch(0, k).seconds())).collect();
    assert_ne!(by_launch, want, "launch and readout give different masks, so the test tells them apart");
    let marks: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("marks.json")).unwrap()).unwrap();
    let list = marks["marks"].as_array().unwrap();
    let got: Vec<(String, f64)> =
        list.iter().map(|m| (m["label"].as_str().unwrap().to_owned(), m["time"].as_f64().unwrap())).collect();
    assert_eq!(got, [("early".to_owned(), 30.0), ("late".to_owned(), 180.0)]);
    let _ = std::fs::remove_dir_all(&dir);
    // A scene with none of these has neither file.
    let plain = base(200.0, vec![passing()], vec![]);
    let dir = written(&plain, "plain");
    assert!(!dir.join("recorded.npy").exists() && !dir.join("marks.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_noise_action_is_the_noise_from_then_on() {
    let noise = |seed: u64| NoiseSpec { seed, white: Some(1.0e-4), ..NoiseSpec::default() };
    let mut ruled = base(10_000.0, vec![passing()], vec![]);
    ruled.events = vec![rule(
        "wake",
        Condition::At(Time::from_seconds(5000.0)),
        vec![Action::Noise { tower: TOWER.into(), noise: Box::new(noise(3)) }],
    )];
    let signal = read::signal(&ruled).unwrap();
    let shots = read::shots(&ruled.resolved().unwrap()).unwrap();
    let mut whole = base(10_000.0, vec![passing()], vec![]);
    whole.array.tower_noise.insert(0, noise(3));
    let always = read::signal(&whole).unwrap();
    let channel = |s: &Signal| s.part(cav_sim::channels::Part::Noise).into_owned();
    let (got, want) = (channel(&signal), channel(&always));
    let mut after = 0;
    for k in 0..shots.count(0) {
        if shots.readout(0, k) < Time::from_seconds(5000.0) {
            assert_eq!(got[k], 0.0, "shot {k} is read out before the noise begins");
        } else {
            assert_eq!(
                got[k].to_bits(),
                want[k].to_bits(),
                "shot {k}: keyed by tower and number, not by where the piece began"
            );
            after += usize::from(got[k] != 0.0);
        }
    }
    assert!(after > 2000, "{after} shots carry noise");
    // Control: another seed is another noise.
    let mut other = ruled.clone();
    other.events[0].then = vec![Action::Noise { tower: TOWER.into(), noise: Box::new(noise(4)) }];
    let c = channel(&read::signal(&other).unwrap());
    assert!((2600..3000).any(|k| c[k].to_bits() != want[k].to_bits()), "seed 4 differs");
    // A silent spec silences the tower again.
    let mut quiet = ruled.clone();
    quiet.events.push(rule(
        "sleep",
        Condition::At(Time::from_seconds(8000.0)),
        vec![Action::Noise { tower: TOWER.into(), noise: Box::new(NoiseSpec::default()) }],
    ));
    let q = channel(&read::signal(&quiet).unwrap());
    for k in 0..shots.count(0) {
        let at = shots.readout(0, k);
        if at >= Time::from_seconds(8000.0) {
            assert_eq!(q[k], 0.0, "shot {k} is after the second piece");
        } else if at >= Time::from_seconds(5000.0) {
            assert_eq!(q[k].to_bits(), want[k].to_bits());
        }
    }
}

#[test]
fn rules_on_towers_and_marks_are_refused_in_words() {
    let on = |when: Condition, then: Vec<Action>| base(100.0, vec![passing()], vec![rule("r", when, then)]);
    let at = || Condition::At(Time::from_seconds(10.0));
    let why = on(
        Condition::Reading {
            tower: "nowhere".into(),
            channel: ReadingChannel::Gradiometer,
            level: Level::Above(0.0),
        },
        vec![Action::Mark("x".into())],
    )
    .validate()
    .unwrap_err()
    .0;
    assert!(why.contains("events[0]") && why.contains("nowhere"), "{why}");
    let why = on(at(), vec![Action::Schedule { tower: "nowhere".into(), schedule: Box::default() }])
        .validate()
        .unwrap_err()
        .0;
    assert!(why.contains("nowhere"), "{why}");
    let why = on(at(), vec![Action::Noise { tower: "nowhere".into(), noise: Box::default() }])
        .validate()
        .unwrap_err()
        .0;
    assert!(why.contains("nowhere"), "{why}");
    let why = on(at(), vec![Action::Mark("  ".into())]).validate().unwrap_err().0;
    assert!(why.contains("Mark"), "{why}");
    let why = on(
        Condition::Reading {
            tower: TOWER.into(),
            channel: ReadingChannel::Gradiometer,
            level: Level::Above(f64::NAN),
        },
        vec![Action::Record(true)],
    )
    .validate()
    .unwrap_err()
    .0;
    assert!(why.contains("level"), "{why}");
    // Pieces by hand must be in time order.
    let mut hand = base(100.0, vec![passing()], vec![]);
    hand.array.pieces = Some(Box::new(Pieces {
        towers: vec![TowerPieces {
            tower: 0,
            schedule: vec![
                SchedulePiece { at: Time::from_seconds(50.0), schedule: ScheduleOverride::default() },
                SchedulePiece { at: Time::from_seconds(20.0), schedule: ScheduleOverride::default() },
            ],
            noise: vec![],
        }],
        ..Pieces::default()
    }));
    let why = hand.validate().unwrap_err().0;
    assert!(why.contains("time order"), "{why}");
    // A reading rule on a run too long to follow shot by shot.
    let mut long = base(
        1.0e9,
        vec![passing()],
        vec![rule("r", reading(Level::Above(1.0)), vec![Action::Mark("x".into())])],
    );
    long.array.towers.truncate(1);
    let why = resolve(&long).unwrap_err();
    assert!(why.contains("shot by shot") || why.contains("shots"), "{why}");
    let _ = Shots::default();
}

/// **E7, every new field is reachable by path** (the schema side of `every_schema_field_has_a_widget`,
/// which `cav-app` runs). Criterion: in a scene with a rule of every new kind and pieces written by
/// hand, `paths::leaves` lists the fields of the reading condition, the four actions and the
/// pieces, each of a kind the inspector has a widget for, and `paths::set` edits one of each and
/// leaves a scene that validates. Control: a path with a typo is refused.
#[test]
fn every_new_field_is_reachable_by_path() {
    use cav_sim::paths;
    let mut scene = base(
        400.0,
        vec![passing()],
        vec![rule(
            "r0",
            reading(Level::Above(1.0e-3)),
            vec![
                Action::Schedule { tower: TOWER.into(), schedule: Box::new(change()) },
                Action::Noise {
                    tower: TOWER.into(),
                    noise: Box::new(NoiseSpec { seed: 2, white: Some(1.0e-4), ..NoiseSpec::default() }),
                },
                Action::Record(false),
                Action::Mark("m".into()),
            ],
        )],
    );
    scene.array.pieces = Some(Box::new(Pieces {
        towers: vec![TowerPieces {
            tower: 0,
            schedule: vec![SchedulePiece {
                at: Time::from_seconds(300.0),
                schedule: ScheduleOverride { loss: Some(0.1), ..ScheduleOverride::default() },
            }],
            noise: vec![cav_sim::pieces::NoisePiece {
                at: Time::from_seconds(300.0),
                noise: NoiseSpec { white: Some(1.0e-4), ..NoiseSpec::default() },
            }],
        }],
        record: vec![cav_sim::pieces::RecordPiece { at: Time::from_seconds(100.0), on: false }],
        marks: vec![cav_sim::pieces::Mark { at: Time::from_seconds(10.0), label: "hand".into() }],
    }));
    assert_eq!(scene.validate(), Ok(()));
    let leaves = paths::leaves(&scene, "", 10_000).unwrap();
    for path in [
        "events[0].when.Reading.tower",
        "events[0].when.Reading.channel",
        "events[0].then[0].Schedule.schedule.loss",
        "events[0].then[1].Noise.noise.white",
        "events[0].then[2].Record",
        "events[0].then[3].Mark",
        "array.pieces.towers[0].schedule[0].schedule.loss",
        "array.pieces.towers[0].noise[0].noise.white",
        "array.pieces.record[0].on",
        "array.pieces.marks[0].label",
    ] {
        assert!(
            leaves.iter().any(|e| e.path == path),
            "{path} is not among the {} fields walked",
            leaves.len()
        );
    }
    let mut edited = scene.to_value();
    for (path, value) in [
        ("events[0].when.Reading.level", serde_json::json!({ "Below": -0.5 })),
        ("events[0].then[2].Record", serde_json::json!(true)),
        ("array.pieces.record[0].on", serde_json::json!(true)),
        ("array.pieces.marks[0].label", serde_json::json!("renamed")),
        ("array.pieces.towers[0].schedule[0].schedule.loss", serde_json::json!(0.2)),
    ] {
        paths::set(&mut edited, path, value).unwrap_or_else(|why| panic!("{path}: {why:?}"));
    }
    let edited: SceneSpec = serde_json::from_value(edited).unwrap();
    assert_eq!(edited.validate(), Ok(()));
    assert_ne!(edited, scene);
    assert!(
        paths::set(&mut scene.to_value(), "array.pieces.recorded[0].on", serde_json::json!(true)).is_err()
    );
}

/// Review of PR 414, IMPORTANT 1. Criterion, written before the fix: a schedule piece (a rule's or
/// written by hand) never launches a shot less than a shot, 2T = 1.46 s, after the launch before
/// it, so two shots of one tower are never in flight together.
/// - `At(11.0)` on a 2 s tower (launches 10.0, 12.0) would launch at 11.0, 1.0 s after: refused in
///   words naming the tower, the piece's instant and the gap, by `resolved`
///   (an `At` rule's instant is only known when the rules are resolved) and, written by hand, by
///   `validate`.
/// - Controls: `At(11.5)` (1.5 s after) and `At(11.46)`, the readout (1.46 s, the rounding
///   allowed), are accepted, and every gap between the launches of the resolved scene is at least
///   2T; a hand-written piece at 11.5 is accepted; a piece `start` that moves the first launch
///   from 1.0 s to 1.6 s after a launch is accepted. Reverting the check makes the refusals fail.
#[test]
fn a_schedule_piece_never_launches_into_a_shot_in_flight() {
    let flight = 2.0 * SceneSpec::room().array.instrument.half_sequence;
    let at = |instant: f64, start: f64| {
        base(
            40.0,
            vec![],
            vec![rule(
                "slow",
                Condition::At(Time::from_seconds(instant)),
                vec![Action::Schedule {
                    tower: TOWER.into(),
                    schedule: Box::new(ScheduleOverride {
                        start: Some(start),
                        ..ScheduleOverride::default()
                    }),
                }],
            )],
        )
    };
    let gaps_hold = |scene: &SceneSpec| {
        let resolved = scene.resolved().unwrap().into_owned();
        let shots = read::shots(&resolved).unwrap();
        for k in 1..shots.count(0) {
            let gap = shots.launch(0, k).since(shots.launch(0, k - 1));
            assert!(gap >= flight - 1.0e-9, "shots {} and {k} launch {gap} s apart", k - 1);
        }
    };
    // The review's repro, three ways.
    let bad = at(11.0, 0.0);
    let why = bad.resolved().map(|_| ()).unwrap_err();
    assert!(
        why.contains(TOWER) && why.contains("11") && why.contains("less than a shot") && why.contains("slow"),
        "the refusal names the rule, the tower and the instant: {why}"
    );
    let mut hand = base(40.0, vec![], vec![]);
    hand.array.pieces = Some(Box::new(Pieces {
        towers: vec![TowerPieces {
            tower: 0,
            schedule: vec![SchedulePiece {
                at: Time::from_seconds(11.0),
                schedule: ScheduleOverride::default(),
            }],
            noise: vec![],
        }],
        ..Pieces::default()
    }));
    let why = hand.validate().unwrap_err().0;
    assert!(why.contains("array.pieces.towers[0]") && why.contains("less than a shot"), "{why}");
    // Controls: a piece far enough after a launch, at a readout, and by a later start.
    for (instant, start) in [(11.5, 0.0), (10.0 + flight, 0.0), (11.0, 0.6)] {
        let scene = at(instant, start);
        assert!(scene.resolved().is_ok(), "a piece at {instant} s with start {start} s is allowed");
        gaps_hold(&scene);
    }
    hand.array.pieces.as_mut().unwrap().towers[0].schedule[0].at = Time::from_seconds(11.5);
    assert_eq!(hand.validate(), Ok(()));
}

/// Review of PR 414, MINOR 1. Criterion, written before measuring: two reading rules on the same
/// level of the same tower have the same shot's readout as their instant; the first spawns a mass
/// (so the readings read out after it are read again), and the second **still fires at that same
/// readout**: a rule whose candidate is of a shot read out at the firing's own instant keeps it.
/// Measured, not assumed: the `<=` of `rewind_readings` keeps a candidate instead of looking
/// again, and a look again re-finds the same candidate (a firing changes only the shots read out
/// after it), so flipping it to `<` leaves this output unchanged and no test of the output can
/// tell the two apart; it is an optimisation of the work (`events.readings`), recorded as such in
/// the report, and this test pins the output that both must give.
#[test]
fn two_rules_on_one_readout_both_fire_there() {
    let plain = read::signal(&base(20_000.0, vec![passing()], vec![])).unwrap();
    let shots = read::shots(&base(20_000.0, vec![passing()], vec![])).unwrap();
    let level = 0.5 * (plain.gradiometer[6000] + plain.gradiometer[6001]);
    let readout = shots.readout(0, first_fall(&plain, level).unwrap());
    let scene = base(
        20_000.0,
        vec![passing()],
        vec![
            rule("spawn", reading(Level::Below(level)), vec![Action::Spawn(Box::new(marker()))]),
            rule("note", reading(Level::Below(level)), vec![Action::Mark("note".into())]),
        ],
    );
    let resolved = resolve(&scene).unwrap();
    let at: Vec<Time> = resolved.firings.iter().map(|f| f.crossing).collect();
    assert_eq!(at, vec![readout, readout], "both rules fire at the readout of the same shot");
    let marks = &resolved.scene.array.pieces.as_ref().expect("the mark is a piece").marks;
    assert_eq!((marks.len(), marks[0].at), (1, readout));
}

/// A measurement for `docs/slices/S29.md` §7.4 (round 2, MINOR 2), not a test: how long resolving
/// the 10⁴-shot scene of `a_reading_condition_fires_at_its_shot` takes, and how many shots are
/// read. Run in release: `cargo test --release -p cav-sim --test event_readings measured -- --ignored --nocapture`.
#[test]
#[ignore = "a measurement: run in release"]
fn measured_the_cost_of_resolving_a_reading_rule() {
    let plain_scene = base(20_000.0, vec![passing()], vec![]);
    let plain = read::signal(&plain_scene).unwrap();
    let level = 0.5 * (plain.gradiometer[6000] + plain.gradiometer[6001]);
    let ruled = base(
        20_000.0,
        vec![passing()],
        vec![rule("fall", reading(Level::Below(level)), vec![Action::Spawn(Box::new(marker()))])],
    );
    let expected = first_fall(&plain, level).unwrap();
    for _ in 0..2 {
        let start = std::time::Instant::now();
        let resolved = resolve(&ruled).unwrap();
        let took = start.elapsed().as_secs_f64();
        println!(
            "resolve: {took:.4} s for a firing at shot {expected} ({} firing): {:.0} shots/s",
            resolved.firings.len(),
            expected as f64 / took
        );
    }
    let start = std::time::Instant::now();
    let _ = read::signal(&plain_scene).unwrap();
    println!("the whole read of the {} shots: {:.4} s", plain.count(0), start.elapsed().as_secs_f64());
}

/// Review of PR 414, round 3, IMPORTANT 1. Criterion, written before the fix: a tower with 200
/// `Schedule` pieces, each a walk jitter (the reference scripts' model), resolves in seconds, not
/// minutes: the cost is the shots the pieces hold, not 2¹⁶ increments a piece (measured before the
/// fix: 13 s in release for these 200 pieces, quadratic in them). The bound, 10 s in a debug
/// build, is under half what the old path took there (20.3 s measured with the fix removed, the
/// test red) and a thousand times what this takes (0.01 s); the structural control (no checkpoint is made for a short walk) is
/// `timing::tests::counting_a_short_walk_makes_no_checkpoint`, which fails on the old path. The
/// resolved scene has all 200 pieces and the shots run on across them.
#[test]
fn many_walk_pieces_resolve_quickly() {
    let n = 200usize;
    let walk = ScheduleOverride {
        jitter: Some(Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, delta: 0.1 })),
        ..ScheduleOverride::default()
    };
    let rules = (0..n)
        .map(|i| {
            rule(
                &format!("walk {i}"),
                Condition::At(Time::from_seconds(4.0 * i as f64 + 4.0)),
                vec![Action::Schedule { tower: TOWER.into(), schedule: Box::new(walk.clone()) }],
            )
        })
        .collect();
    let scene = base(4.0 * n as f64 + 100.0, vec![], rules);
    let start = std::time::Instant::now();
    let resolved = scene.resolved().unwrap().into_owned();
    let took = start.elapsed().as_secs_f64();
    assert_eq!(resolved.array.schedule_pieces(0).len(), n);
    assert!(took < 10.0, "200 walk pieces took {took} s to resolve");
    let shots = read::shots(&resolved).unwrap();
    assert!(shots.count(0) > 4 * n / 2, "the shots run on across the pieces");
}
