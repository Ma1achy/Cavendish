//! TASK-S6-11: each tower its own schedule (`docs/slices/S29.md` rows S1, S2, S3).
//!
//! Criteria, written before anything was measured:
//!
//! - **S1** `a_tower_s_own_schedule_equal_to_the_array_s_changes_nothing`: with every field of
//!   [`ScheduleOverride`] set, on every tower, to the array's value, the shots (times, taken flags,
//!   numbers), every channel and every `.npy` file of the bundle are the same bits as with no
//!   override at all; for a plain, a grid-jittered and a walk-jittered array schedule, each with gaps,
//!   two windows, loss, a start, an end and a count. Control: the seed of one tower plus one changes
//!   that tower's shots and no other's.
//! - **S2** `towers_take_exactly_their_own_shots`: five towers with cycles 1.46, 2, 2, 3 and 5 s,
//!   counts 100, 1000, none, 7 and 0, with starts and ends apart, take exactly the shots worked by
//!   hand here (the launches are whole numbers of seconds, or `k · 1.46` rounded once; the count
//!   is exact). Every field of the schedule (start, end, count, jitter, alternate, gaps, window, windows,
//!   loss, seed) set on one tower of a scene whose array schedule has them all changes that tower's
//!   shots and no other's, bit for bit. Control: with the count left out a tower overruns its count
//!   (so the count is what held it to its seven).
//! - **S3** `bundles_carry_each_tower_s_own_shots`: a bundle of that scene has `mask`, `detector_time`,
//!   `time_span` and `time_offset` of shape `(T_max, D)` with `T_max` the longest tower's count; each
//!   tower's column holds exactly its shots (its own readouts, spans and offsets rebuilding every
//!   `Time`), and the cells past its count hold the padding: mask false, span 0, time and offset NaN.
//!   Control: the same scene without its schedules has 1,000 shots for tower 3, not its 7.

use cav_core::time::Time;
use cav_sim::read::{self, Shots};
use cav_sim::spec::{GapSpec, JitterKind, JitterModel, JitterSpec, WindowSpec};
use cav_sim::{InstrumentOverride, SceneSpec, ScheduleOverride, ScheduleSpec, bundle, dev};

/// The comb scene (five towers, the array's cycle 2 s, 2T = 1.46 s) with this array schedule.
fn scene_with(schedule: ScheduleSpec, duration: f64) -> SceneSpec {
    let mut scene = dev::comb();
    scene.duration = duration;
    scene.array.schedule = schedule;
    scene
}

/// A schedule with every part on: gaps, two windows, loss, a start, an end and a count, and this jitter.
fn rich(jitter: Option<JitterSpec>) -> ScheduleSpec {
    ScheduleSpec {
        jitter,
        alternate: None,
        gaps: Some(GapSpec { on: 7, period: 8 }),
        window: Some(WindowSpec { start: 0.0, length: 70.0, period: 100.0 }),
        windows: vec![WindowSpec { start: 80.0, length: 15.0, period: 100.0 }],
        loss: 0.1,
        seed: 5,
        start: 3.0,
        end: Some(260.0),
        count: Some(110),
    }
}

/// Every field of the override set to `schedule`'s value.
fn every_field(schedule: &ScheduleSpec) -> ScheduleOverride {
    ScheduleOverride {
        jitter: Some(schedule.jitter),
        alternate: Some(schedule.alternate),
        gaps: Some(schedule.gaps),
        window: Some(schedule.window),
        windows: Some(schedule.windows.clone()),
        loss: Some(schedule.loss),
        seed: Some(schedule.seed),
        start: Some(schedule.start),
        end: Some(schedule.end),
        count: Some(schedule.count),
    }
}

/// Every file of a bundle written for `scene` and `signal`, by name, in a fresh directory.
fn bundle_files(scene: &SceneSpec, signal: &read::Signal, tag: &str) -> Vec<(String, Vec<u8>)> {
    let dir = std::env::temp_dir().join(format!("tower-schedules-{tag}-{}", std::process::id()));
    let build = bundle::Build { version: "t".into(), revision: "t".into(), dirty: Some(false) };
    bundle::write(&dir, scene, signal, &build, None).unwrap();
    let mut files: Vec<(String, Vec<u8>)> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (entry.file_name().to_string_lossy().into_owned(), std::fs::read(entry.path()).unwrap())
        })
        .collect();
    files.sort();
    let _ = std::fs::remove_dir_all(&dir);
    files
}

/// The numbers of a `.npy` file's data section (no header), as the file's own type says.
fn npy_data(files: &[(String, Vec<u8>)], name: &str) -> Vec<u8> {
    let bytes = &files.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("no {name}")).1;
    bytes[bytes.iter().position(|b| *b == b'\n').unwrap() + 1..].to_vec()
}

fn same_shots(a: &Shots, b: &Shots, tower: usize) -> bool {
    a.times(tower) == b.times(tower)
        && a.taken_all(tower) == b.taken_all(tower)
        && a.first[tower] == b.first[tower]
}

#[test]
fn a_tower_s_own_schedule_equal_to_the_array_s_changes_nothing() {
    let grid = JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta: 0.25 };
    let walk = JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, delta: 0.3 };
    for (name, jitter) in [("plain", None), ("grid", Some(grid)), ("walk", Some(walk))] {
        let array = rich(jitter);
        let base = scene_with(array.clone(), 400.0);
        let mut own = base.clone();
        for tower in &mut own.array.towers {
            tower.schedule = Some(every_field(&array));
        }
        assert_eq!(own.validate(), Ok(()), "{name}");
        let (a, b) = (read::shots(&base).unwrap(), read::shots(&own).unwrap());
        for tower in 0..5 {
            assert!(a.count(tower) > 20, "{name}: tower {tower} has shots to compare");
            assert!(same_shots(&a, &b, tower), "{name}: tower {tower}");
        }
        let (sa, sb) = (read::signal_of(&base, &a).unwrap(), read::signal_of(&own, &b).unwrap());
        for tower in 0..5 {
            for channel in [cav_core::forward::Channel::Gradiometer, cav_core::forward::Channel::Lower] {
                let (x, y) = (sa.channel(tower, channel), sb.channel(tower, channel));
                assert!(x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()), "{name}: tower {tower}");
            }
        }
        let (fa, fb) = (bundle_files(&base, &sa, "a"), bundle_files(&own, &sb, "b"));
        for ((na, da), (nb, db)) in fa.iter().zip(&fb) {
            assert_eq!(na, nb);
            // The scene file and the manifest (which names it) carry the override; every number does not.
            if na.ends_with(".npy") {
                assert!(da == db, "{name}: {na} differs");
            }
        }
        // Control: the seed of one tower plus one changes that tower's shots, and no other's.
        // (Jitter and loss are both keyed by it, so a plain schedule has loss to show it.)
        let mut other = own.clone();
        other.array.towers[2].schedule.as_mut().unwrap().seed = Some(array.seed + 1);
        let c = read::shots(&other).unwrap();
        assert!(!same_shots(&a, &c, 2), "{name}: tower 2's seed moved nothing");
        for tower in [0, 1, 3, 4] {
            assert!(same_shots(&a, &c, tower), "{name}: tower {tower} moved with tower 2's seed");
        }
    }
}

/// The five towers of S2's first arm: cycle, start, end, count of each.
const FIVE: [(f64, f64, Option<f64>, Option<u64>); 5] = [
    (1.46, 0.0, None, Some(100)),
    (2.0, 10.0, None, Some(1000)),
    (2.0, 0.0, Some(1001.0), None),
    (3.0, 100.5, None, Some(7)),
    (5.0, 0.0, None, Some(0)),
];

fn five_towers() -> SceneSpec {
    let mut scene = scene_with(ScheduleSpec::default(), 3000.0);
    for (tower, (cycle, start, end, count)) in scene.array.towers.iter_mut().zip(FIVE) {
        tower.instrument = Some(InstrumentOverride { cycle: Some(cycle), ..InstrumentOverride::default() });
        tower.schedule = Some(ScheduleOverride {
            start: Some(start),
            end: Some(end),
            count: Some(count),
            ..ScheduleOverride::default()
        });
    }
    scene
}

#[test]
fn towers_take_exactly_their_own_shots() {
    let scene = five_towers();
    assert_eq!(scene.validate(), Ok(()));
    let shots = read::shots(&scene).unwrap();
    // The lists worked by hand: how many each tower has, and every launch.
    let counts = [100, 1000, 501, 7, 0];
    for (tower, (cycle, start, _, _)) in FIVE.iter().enumerate() {
        assert_eq!(shots.count(tower), counts[tower], "tower {tower}");
        let flight = shots.flight(tower);
        for k in 0..counts[tower] {
            // Whole seconds for every tower but the first, whose launches are `k · 1.46` rounded once.
            let launch = Time::from_seconds(start + k as f64 * cycle);
            assert_eq!(shots.readout(tower, k), launch + flight, "tower {tower} shot {k}");
            assert!(shots.taken(tower, k), "tower {tower} shot {k} is taken: there are no gaps or loss");
        }
        assert_eq!(shots.first[tower], 0);
    }
    // The tower with an end and no count: its last launch is before 1001 s and the next is not.
    assert_eq!(shots.readout(2, 500), Time::from_seconds(1000.0) + shots.flight(2));
    // Control: with the count left out, the tower with seven shots overruns (3000 s at 3 s from 100.5 s).
    let mut loose = scene.clone();
    loose.array.towers[3].schedule.as_mut().unwrap().count = None;
    assert_eq!(read::shots(&loose).unwrap().count(3), 967, "the count is what held the tower to its seven");
}

#[test]
fn every_part_of_a_schedule_is_a_tower_s_own() {
    // The array has every part on; tower 2's schedule changes one at a time, and only tower 2 moves.
    let array = rich(Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta: 0.25 }));
    let base = scene_with(ScheduleSpec { end: None, count: None, ..array }, 1000.0);
    let before = read::shots(&base).unwrap();
    let edits: [(&str, ScheduleOverride); 10] = [
        ("start", ScheduleOverride { start: Some(11.0), ..Default::default() }),
        ("end", ScheduleOverride { end: Some(Some(500.0)), ..Default::default() }),
        ("count", ScheduleOverride { count: Some(Some(40)), ..Default::default() }),
        ("jitter", ScheduleOverride { jitter: Some(None), ..Default::default() }),
        ("alternate", ScheduleOverride { alternate: Some(Some(2.5)), ..Default::default() }),
        ("gaps", ScheduleOverride { gaps: Some(Some(GapSpec { on: 1, period: 2 })), ..Default::default() }),
        (
            "window",
            ScheduleOverride {
                window: Some(Some(WindowSpec { start: 10.0, length: 20.0, period: 100.0 })),
                ..Default::default()
            },
        ),
        ("windows", ScheduleOverride { windows: Some(Vec::new()), ..Default::default() }),
        ("loss", ScheduleOverride { loss: Some(0.4), ..Default::default() }),
        ("seed", ScheduleOverride { seed: Some(6), ..Default::default() }),
    ];
    for (name, edit) in edits {
        let mut scene = base.clone();
        scene.array.towers[2].schedule = Some(edit);
        assert_eq!(scene.validate(), Ok(()), "{name}");
        let after = read::shots(&scene).unwrap();
        assert!(!same_shots(&before, &after, 2), "{name}: tower 2 did not change");
        for tower in [0, 1, 3, 4] {
            assert!(same_shots(&before, &after, tower), "{name}: tower {tower} changed");
        }
    }
    // Control: an override that says nothing changes nothing, tower 2 included.
    let mut scene = base.clone();
    scene.array.towers[2].schedule = Some(ScheduleOverride::default());
    let after = read::shots(&scene).unwrap();
    assert!((0..5).all(|tower| same_shots(&before, &after, tower)));
}

#[test]
fn bundles_carry_each_tower_s_own_shots() {
    let scene = five_towers();
    let shots = read::shots(&scene).unwrap();
    let signal = read::signal_of(&scene, &shots).unwrap();
    let files = bundle_files(&scene, &signal, "ragged");
    let (most, towers) = (1000, 5);
    assert_eq!(shots.most(), most);
    let ints = |name: &str| -> Vec<i64> {
        npy_data(&files, &format!("{name}.npy"))
            .chunks(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let floats = |name: &str| -> Vec<f64> {
        npy_data(&files, &format!("{name}.npy"))
            .chunks(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    };
    let (spans, offsets, seconds) = (ints("time_span"), floats("time_offset"), floats("detector_time"));
    let mask = npy_data(&files, "mask.npy");
    for vector in [spans.len(), offsets.len(), seconds.len(), mask.len()] {
        assert_eq!(vector, most * towers);
    }
    let counts = [100, 1000, 501, 7, 0];
    for (tower, &expected) in counts.iter().enumerate() {
        let mut held = 0;
        for k in 0..most {
            let at = k * towers + tower;
            if k < expected {
                let want = shots.readout(tower, k);
                assert_eq!(mask[at], 1, "tower {tower} shot {k} is in the mask");
                assert_eq!(Time::new(spans[at], offsets[at]), want, "tower {tower} shot {k}");
                assert_eq!(seconds[at].to_bits(), want.seconds().to_bits());
                held += 1;
            } else {
                assert_eq!(mask[at], 0, "tower {tower} shot {k} is padding");
                assert!(spans[at] == 0 && offsets[at].is_nan() && seconds[at].is_nan(), "({k}, {tower})");
            }
        }
        assert_eq!(held, expected, "tower {tower}");
    }
    // Control: with no schedules of their own tower 3 has 1,000 shots, not its 7.
    let mut plain = scene.clone();
    for tower in &mut plain.array.towers {
        tower.schedule = None;
    }
    assert_eq!(
        read::shots(&plain).unwrap().count(3),
        1000,
        "without its count tower 3 runs the whole 3000 s"
    );
}

#[test]
fn a_tower_s_prediction_names_its_own_lines() {
    use cav_sim::schedule::{predict, predict_tower, predict_towers};
    // Two towers on one array: a plain one and one with gaps and a window of its own.
    let mut scene = scene_with(ScheduleSpec::default(), 2000.0);
    scene.array.towers[1].schedule = Some(ScheduleOverride {
        gaps: Some(Some(GapSpec { on: 3, period: 4 })),
        windows: Some(vec![WindowSpec { start: 0.0, length: 500.0, period: 1000.0 }]),
        ..Default::default()
    });
    let array = predict(&scene).unwrap();
    let all = predict_towers(&scene).unwrap();
    assert_eq!(all.len(), 5);
    // A tower that overrides nothing has the array's lines.
    assert_eq!(all[0].lines, array.lines);
    assert_eq!(all[0].kept.len(), 1);
    // The tower with gaps and a window names them, which the array's does not.
    let own = predict_tower(&scene, 1).unwrap();
    assert!(own.lines.iter().any(|line| line.what.contains("planned gaps")));
    assert!(own.lines.iter().any(|line| line.what.contains("repeating window")));
    assert!(!array.lines.iter().any(|line| line.what.contains("planned gaps")));
    // Control: its shots are fewer than the array's, by the gaps and the window it names (a quarter off, a half off).
    assert!(own.kept[0] < all[0].kept[0], "{} against {}", own.kept[0], all[0].kept[0]);
    assert!(predict_tower(&scene, 9).is_err());
}

#[test]
fn schedules_are_files_and_refusals_in_words() {
    // An override round-trips through a scene file, the fields it leaves out staying out, and a
    // field set to null staying null (which is not the same as a field left out).
    let mut scene = scene_with(
        ScheduleSpec {
            jitter: Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Positive, delta: 0.1 }),
            ..ScheduleSpec::default()
        },
        100.0,
    );
    scene.array.towers[0].schedule =
        Some(ScheduleOverride { jitter: Some(None), count: Some(Some(5)), ..Default::default() });
    let text = scene.to_ron();
    let back = SceneSpec::from_ron(&text).unwrap();
    assert_eq!(back, scene);
    let tower = back.array.towers[0].schedule.as_ref().unwrap();
    assert_eq!(tower.jitter, Some(None), "null is no jitter, not the array's");
    assert_eq!(tower.loss, None, "a field left out is the array's");
    assert_eq!(back.array.schedule_of(0).jitter, None);
    assert_eq!(back.array.schedule_of(1).jitter, scene.array.schedule.jitter);
    // Control: a scene with no override on any tower writes none (its bytes are what they were).
    let plain = scene_with(ScheduleSpec::default(), 100.0);
    assert!(!plain.to_ron().contains("schedule: Some"));
    // Refusals, naming the tower's own path.
    let mut bad = scene.clone();
    bad.array.towers[3].schedule = Some(ScheduleOverride { loss: Some(1.5), ..Default::default() });
    assert!(bad.validate().unwrap_err().to_string().contains("array.towers[3].schedule.loss"));
    let mut bad = scene.clone();
    bad.array.towers[3].schedule =
        Some(ScheduleOverride { start: Some(50.0), end: Some(Some(40.0)), ..Default::default() });
    assert!(bad.validate().unwrap_err().to_string().contains("array.towers[3].schedule.end"));
    let mut bad = scene.clone();
    bad.array.towers[3].schedule = Some(ScheduleOverride {
        windows: Some(vec![WindowSpec { start: 0.0, length: 1.0, period: 2.0 }; 17]),
        ..Default::default()
    });
    assert!(bad.validate().unwrap_err().to_string().contains("windows"));
    // An alternate cycle shorter than the shot is refused for that tower, with its path.
    let mut bad = scene.clone();
    bad.array.towers[1].schedule =
        Some(ScheduleOverride { alternate: Some(Some(1.0)), ..Default::default() });
    assert!(bad.validate().unwrap_err().to_string().contains("array.towers[1].schedule.alternate"));
}

/// Review of PR 376, IMPORTANT 1. Criterion, written before measuring: a walk-jittered schedule with a count
/// of 10 on a timeline of 1e10 s (more shots than a walk can be summed to) has exactly 10 shots, the same
/// launches as the first ten of the same walk on a short timeline, and costs 10 additions, not a scan of the
/// run (under 2 s). Control: without the count the same scene is refused in words. Mutant: `counted()` not
/// stopping at the cap (the `min` applied afterwards only) refuses the scene with the count too.
#[test]
fn a_walk_with_a_count_is_not_summed_past_it() {
    let walk = Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Symmetric, delta: 0.1 });
    let long = scene_with(
        ScheduleSpec { jitter: walk, count: Some(10), seed: 4, ..ScheduleSpec::default() },
        1.0e10,
    );
    assert_eq!(long.validate(), Ok(()));
    let started = std::time::Instant::now();
    let shots = read::shots(&long).unwrap();
    assert!(started.elapsed().as_secs_f64() < 2.0);
    let short = scene_with(ScheduleSpec { jitter: walk, seed: 4, ..ScheduleSpec::default() }, 100.0);
    let reference = read::shots(&short).unwrap();
    for tower in 0..5 {
        assert_eq!(shots.count(tower), 10);
        assert_eq!(shots.times(tower), &reference.times(tower)[..10], "tower {tower}");
    }
    // Control: no count, and the run is too long to sum.
    let uncapped = scene_with(ScheduleSpec { jitter: walk, seed: 4, ..ScheduleSpec::default() }, 1.0e10);
    assert!(read::shots(&uncapped).is_err(), "control: without the count the run has too many shots");
    // A count past one checkpoint and under the run's end is exact too, and 0 is no shots.
    let mut more = long.clone();
    more.array.schedule.count = Some(70_000);
    more.duration = 1.0e6;
    assert_eq!(read::shots(&more).unwrap().count(0), 70_000);
    more.array.schedule.count = Some(0);
    assert_eq!(read::shots(&more).unwrap().count(0), 0);
}

/// Review of PR 376, MINOR 1. Criterion, written before measuring: a one-tower scene whose tower flies the array's
/// cycle and 2T but has its own start and count has a bundle whose nominal `time.npy` is the array's readouts
/// (the array's 50 shots from 1.46 s), not the tower's (20 shots from 51.46 s). Control: the bundle's own column of
/// that tower is the tower's. Mutant: deleting `schedule_of(d) == schedule` from `bundle.rs` takes the tower's 20.
#[test]
fn the_nominal_clock_is_the_array_s_not_a_tower_s() {
    let mut scene = scene_with(ScheduleSpec::default(), 100.0);
    scene.array.towers.truncate(1);
    scene.array.towers[0].schedule =
        Some(ScheduleOverride { start: Some(50.0), count: Some(Some(20)), ..Default::default() });
    let shots = read::shots(&scene).unwrap();
    assert_eq!(shots.count(0), 20);
    let signal = read::signal_of(&scene, &shots).unwrap();
    let files = bundle_files(&scene, &signal, "nominal");
    let times: Vec<f64> =
        npy_data(&files, "time.npy").chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    assert_eq!(times.len(), 50, "the array's own 50 shots, not the tower's 20");
    assert_eq!(times[0], 1.46);
    let own: Vec<f64> = npy_data(&files, "detector_time.npy")
        .chunks(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(own.len(), 20);
    assert_eq!(own[0], 51.46, "control: the tower's own column starts at its own start");
}

/// Review of PR 376, MINOR 4. Criterion, written before measuring: a schedule equal to the array's but not in its
/// bits (`start: -0.0`) is a clock of its own (the read keys clocks by bits) and gives the array's shots to the
/// bit; control: a start of 1e-3 s moves them. (The test cannot see the clock count, only that a distinct clock
/// keeps the bits; the key by bits is `read::build`'s, noted there.)
#[test]
fn a_distinct_clock_of_an_equal_schedule_gives_the_same_bits() {
    let array = rich(Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta: 0.25 }));
    let array = ScheduleSpec { start: 0.0, ..array };
    let base = scene_with(array, 400.0);
    let mut negative = base.clone();
    negative.array.towers[1].schedule = Some(ScheduleOverride { start: Some(-0.0), ..Default::default() });
    let (a, b) = (read::shots(&base).unwrap(), read::shots(&negative).unwrap());
    assert!((0..5).all(|tower| same_shots(&a, &b, tower)));
    let mut moved = base.clone();
    moved.array.towers[1].schedule = Some(ScheduleOverride { start: Some(1.0e-3), ..Default::default() });
    assert!(!same_shots(&a, &read::shots(&moved).unwrap(), 1), "control");
}
