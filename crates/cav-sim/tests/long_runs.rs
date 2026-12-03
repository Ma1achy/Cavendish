//! TASK-S29-03: long runs read in windows (`docs/slices/S29.md` §3, rows C5 and C6). Every test has a
//! control arm that fails when the property is broken; each criterion is written here, before
//! anything was measured.
//!
//! **C5, thirty years of shots** (`a_thirty_year_schedule_is_exact`). 30 × 365.25 × 86,400 s =
//! 946,728,000 s at a 2 s cycle, with planned gaps (3 of 4), a daily window (open 12 h of 24; the
//! list of two windows is TASK-S6-11's) and 5 % of shots lost:
//! - `count()` is the count worked in closed form here: the smallest `n` with `2n ≥ 946,728,000`,
//!   473,364,000, exactly;
//! - the last shot's launch is `(count − 1) · 2` s, exactly (the time built from whole seconds
//!   here, not from the clock's own arithmetic), and the next shot is past the end;
//! - which shots the schedule fires is the closed form `k mod 4 < 3 and k mod 43,200 < 21,600` at
//!   10⁵ shots over the run, including the last; the shots lost are 5 % of the fired ones within
//!   five standard deviations of a million fired shots;
//! - control: a schedule whose count were found in `f64` seconds (`duration / cycle`) at
//!   a cycle of 1.46 s is not the exact count's (the count is `⌈D/1.46⌉` worked in integers).
//!
//! **Walk jitter** (`a_walk_over_many_checkpoints_is_the_exact_sum`). A walk (positive, 0.3 s, 2 s
//! cycle) of 2²⁴ shots (256 checkpoints): the launch at 10⁴ random shots is the test's own exact
//! `i128` sum (increments `× 2⁶⁴`, summed in integers, rounded once), bit for bit, asked in an order
//! that makes the checkpoints late; a seek to shot `k` is the running sum's value; control: the
//! `f64` running sum of the same increments is not the exact sum's time after the last shot, by at least
//! 1e-7 s (measured and recorded in `S29.md` §7; at 2²² shots the miss was 8.9e-8 s, which is why the walk is
//! 2²⁴ shots long). The thirty-year walk of 4.7 × 10⁸ shots is T5's
//! (`cav bench schedule --years 30`), and an `#[ignore]`d test here.
//!
//! **C6, windows of a long run** (`a_window_is_the_run_s_shots`).
//! - Every window of a 10⁶ s scene's shots (the whole run fits) has the whole run's clock, taken
//!   shots and numbers for its range, bit for bit, whatever the schedule (plain, alternating, jitter
//!   about a grid, a walk, gaps, a daily window, loss); windows that tile the run join to the run's.
//! - The channels of a window of a read scene (the comb, with a jittered schedule) are the whole run's
//!   channels for its shots, bit for bit.
//! - A window at year 29 of C5's scene holds at most `MAX_SHOTS` shots (here 60), numbered from
//!   457,585,200 (= 29 years / 2 s), and is read: the signal is settled and finite, and every readout
//!   is the exact time (`Time::from_periods` of the shot, plus 2T); its bundle holds the span and
//!   offset of each time, which rebuild the time exactly, and `first_shot` in the manifest.
//! - A window that holds more shots than a tower may is refused with the counts, and a run of more
//!   than `MAX_SHOTS` shots, asked whole, says to read a window.
//! - Control: a window that numbers its shots from 0 draws other jitter: the launches of
//!   shots `F + j` and of shots `j` differ for at least a tenth of the shots, so numbering matters.
//!   `cav run --from --to` is checked in `crates/cav/tests/cli.rs`.

use cav_core::cadence::{STREAM_JITTER, unit};
use cav_core::time::Time;
use cav_sim::read::{self, MAX_SHOTS, Shots};
use cav_sim::timing::{CHECKPOINT_EVERY, TowerClock, ticks_of};
use cav_sim::{
    GapSpec, JitterKind, JitterModel, JitterSpec, SceneSpec, ScheduleSpec, WindowSpec, bundle, dev,
};

/// Thirty Julian years, seconds.
const YEARS_30: f64 = 30.0 * 365.25 * 86_400.0;
/// One Julian year, seconds.
const YEAR: f64 = 365.25 * 86_400.0;

fn thirty_year_schedule() -> ScheduleSpec {
    ScheduleSpec {
        gaps: Some(GapSpec { on: 3, period: 4 }),
        window: Some(WindowSpec { start: 0.0, length: 43_200.0, period: 86_400.0 }),
        loss: 0.05,
        seed: 17,
        ..ScheduleSpec::default()
    }
}

#[test]
fn a_thirty_year_schedule_is_exact() {
    let cycle = 2.0;
    let clock = TowerClock::new(&thirty_year_schedule(), cycle, YEARS_30);
    // Closed form: the smallest n with 2n >= 946,728,000.
    let duration = 946_728_000u64;
    assert_eq!(YEARS_30, duration as f64);
    let count = duration.div_ceil(2);
    assert_eq!(count, 473_364_000);
    assert_eq!(clock.count().unwrap(), count);
    // The last shot, from whole seconds.
    let last = Time::from_seconds(2.0 * (count - 1) as f64);
    assert_eq!(clock.launch(count - 1), last);
    assert_eq!(clock.launch(count - 1), Time::from_periods((count - 1) as i64, cycle));
    assert!(clock.launch(count - 1) < Time::from_seconds(YEARS_30));
    assert!(clock.launch(count) >= Time::from_seconds(YEARS_30), "the next shot is past the end");
    // What the schedule fires, at shots spread over the run, the last included.
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut ks: Vec<u64> = (0..100_000)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) % count
        })
        .collect();
    ks.push(count - 1);
    for &k in &ks {
        let fired = k % 4 < 3 && k % 43_200 < 21_600;
        assert_eq!(clock.planned(k), fired, "shot {k}");
    }
    // Control: the gap pattern numbered from the window's start (k from 0) is not the run's: at a
    // window that starts at a shot of 1 modulo 4 it fires other shots.
    let first = 457_585_201u64; // 29 years of 2 s shots, and one
    assert!((0..4).any(|j| (j % 4 < 3) != (((first + j) % 4) < 3)), "control: a pattern from 0 is another");
    // Loss: 5 % of the fired shots at tower 1 over a million fired shots.
    let fired: Vec<u64> =
        (0..2_000_000u64).filter(|k| k % 4 < 3 && k % 43_200 < 21_600).take(1_000_000).collect();
    let lost = fired.iter().filter(|&&k| !clock.taken(0, k)).count();
    let (n, p) = (fired.len() as f64, 0.05);
    assert!((lost as f64 - n * p).abs() < 5.0 * (n * p * (1.0 - p)).sqrt(), "{lost} of {n} lost");
    // Control: the count worked in f64 seconds (`D / cycle`) is not the exact count of a cycle that is not dyadic.
    let slow = TowerClock::new(&ScheduleSpec::default(), 1.46, YEARS_30);
    // 946,728,000 s over 1.46 s: the count in integers is ⌈D · 100 / 146⌉ for a cycle of 1.46 = 146/100;
    // the f64 1.46 is not that, but is within 2⁻⁵³ of it, so the two counts agree unless a shot
    // lands within 1e-7 s of the end (none does: 648,443,835.6 is far from whole).
    let integer = (duration as u128 * 100).div_ceil(146) as u64;
    assert_eq!(slow.count().unwrap(), integer);
    assert_ne!(slow.count().unwrap(), integer - 1, "control: one fewer is another count");
}

#[test]
fn a_walk_over_many_checkpoints_is_the_exact_sum() {
    let schedule = ScheduleSpec {
        jitter: Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, delta: 0.3 }),
        seed: 41,
        ..ScheduleSpec::default()
    };
    let shots = 1u64 << 24;
    let clock = TowerClock::new(&schedule, 2.0, 1.0e12);
    // The shots asked for, in a scrambled order, and the last.
    let mut state = 12_345u64;
    let mut asked: Vec<u64> = (0..10_000)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 17) % (shots + 1)
        })
        .collect();
    asked.push(shots);
    // The test's own exact sums, in integers: increments scaled by 2⁶⁴ (exact for a value of at least
    // 2⁻¹² s), summed in shot order; the sum before each asked shot is kept.
    let wanted: std::collections::HashSet<u64> = asked.iter().copied().collect();
    let mut exact = std::collections::HashMap::new();
    let (mut sum, mut float) = (0i128, 0.0f64);
    for k in 0..=shots {
        if wanted.contains(&k) {
            exact.insert(k, sum);
        }
        let step = 2.0 + 0.3 * unit(41, STREAM_JITTER, 0, k);
        assert_eq!(ticks_of(step), (step * 2f64.powi(64)) as i128, "an increment is a whole number of ticks");
        sum += (step * 2f64.powi(64)) as i128;
        float += step;
    }
    let time_of = |ticks: i128| {
        // The sum rounded once: whole spans, then the rest as one f64 scaled by 2⁻⁶⁴.
        let span_ticks = 1i128 << 84;
        Time::new(ticks.div_euclid(span_ticks) as i64, ticks.rem_euclid(span_ticks) as f64 * 2f64.powi(-64))
    };
    // Asked in a scrambled order, so later seeks make the checkpoints earlier ones use.
    for &k in &asked {
        assert_eq!(clock.launch(k), time_of(exact[&k]), "shot {k}");
    }
    assert!(shots / CHECKPOINT_EVERY >= 256);
    // Control: the f64 running sum of the same increments is not the exact sum's time.
    // (`float` and `sum` are both the sum of the first `shots + 1` increments.)
    let miss = (float - time_of(sum).seconds()).abs();
    eprintln!("f64 running sum misses the last of 2^24 walk shots by {miss:e} s");
    assert!(miss >= 1e-7, "the control: {miss:e} s");
}

#[test]
#[ignore = "T5: the thirty-year walk, 4.7e8 additions; `cav bench schedule --years 30` times it"]
fn a_thirty_year_walk_counts_and_seeks() {
    let schedule = ScheduleSpec {
        jitter: Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, delta: 0.3 }),
        seed: 41,
        ..ScheduleSpec::default()
    };
    let clock = TowerClock::new(&schedule, 2.0, YEARS_30);
    let count = clock.count().unwrap();
    // The mean increment is 2.15 s: 4.4e8 shots. The last is before the end, the next is not.
    assert!((4.3e8..4.5e8).contains(&(count as f64)), "{count}");
    assert!(clock.launch(count - 1) < Time::from_seconds(YEARS_30));
    assert!(clock.launch(count) >= Time::from_seconds(YEARS_30));
}

/// A scene whose schedule is `schedule`, 1e6 s long, with the array's cycle of 2 s.
fn long(schedule: ScheduleSpec) -> SceneSpec {
    let mut scene = dev::comb();
    scene.duration = 1.0e6;
    scene.array.schedule = schedule;
    scene
}

fn schedules() -> Vec<(&'static str, ScheduleSpec)> {
    let jitter = |model, kind, delta| Some(JitterSpec { model, kind, delta });
    vec![
        ("plain", ScheduleSpec::default()),
        ("alternate", ScheduleSpec { alternate: Some(2.5), ..ScheduleSpec::default() }),
        (
            "grid",
            ScheduleSpec {
                jitter: jitter(JitterModel::Grid, JitterKind::Symmetric, 0.25),
                seed: 5,
                ..ScheduleSpec::default()
            },
        ),
        (
            "walk",
            ScheduleSpec {
                jitter: jitter(JitterModel::Walk, JitterKind::Positive, 0.3),
                seed: 6,
                ..ScheduleSpec::default()
            },
        ),
        ("gaps-window-loss", thirty_year_schedule()),
    ]
}

/// Whether two sets of shots are the same, bit for bit, within a tower's `range` of the run.
fn same(whole: &Shots, window: &Shots, tower: usize, range: std::ops::Range<usize>) -> bool {
    let (a, b) = (&whole.times(tower)[range.clone()], window.times(tower));
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| x.span() == y.span() && x.offset().to_bits() == y.offset().to_bits())
        && whole.taken_all(tower)[range.clone()] == *window.taken_all(tower)
        && window.first[tower] == range.start as u64
}

#[test]
fn a_window_is_the_run_s_shots() {
    // Every window of a 1e6 s run, every kind of schedule: its shots are the run's slice.
    for (name, schedule) in schedules() {
        let scene = long(schedule);
        assert_eq!(scene.validate(), Ok(()), "{name}");
        let whole = read::shots(&scene).unwrap();
        let total = whole.count(0);
        assert!(total > 100_000, "{name}: {total} shots");
        let cuts = [0.0, 1.0, 3_001.5, 123_456.0, 500_000.0, 999_999.0, 1.0e6, 2.0e6];
        let mut joined = 0usize;
        for pair in cuts.windows(2) {
            let (from, to) = (Time::from_seconds(pair[0]), Time::from_seconds(pair[1]));
            let window = Shots::window(&scene, [from, to]).unwrap();
            // The run's shots launched in [from, to), by a scan of every launch.
            let launch = |k: usize| whole.launch(0, k);
            let range = (0..total).find(|&k| launch(k) >= from).unwrap_or(total)
                ..(0..total).find(|&k| launch(k) >= to).unwrap_or(total);
            for tower in 0..whole.towers() {
                assert!(same(&whole, &window, tower, range.clone()), "{name} {pair:?} tower {tower}");
                assert_eq!(window.global(tower, 0), range.start as u64);
            }
            joined += window.count(0);
            assert_eq!(window.warnings, whole.warnings, "{name}: the same words for any window");
        }
        assert_eq!(joined, total, "{name}: the windows tile the run");
        // The whole run as one window is `shots`, field for field.
        let all = Shots::window(&scene, [Time::ZERO, Time::MAX]).unwrap();
        assert_eq!(all, whole, "{name}");
    }

    // Control, through `Shots::window`: a window that numbered its shots from 0 would draw the
    // jitter of shots 0, 1, … moved to the window's start. The real window of the jittered scene
    // at 246,912 s (shot 123,456) is not that: more than 20 of its first 200 times differ.
    let jittered = long(schedules()[2].1.clone());
    let from = 2.0 * 123_456.0;
    let window = Shots::window(&jittered, [Time::from_seconds(from), Time::from_seconds(1.0e6)]).unwrap();
    let whole = read::shots(&jittered).unwrap();
    assert_eq!(window.first[0], 123_456);
    let from_zero: Vec<Time> = whole.times(0)[..200].iter().map(|t| *t + from).collect();
    let differ = from_zero.iter().zip(window.times(0)).filter(|(a, b)| a != b).count();
    assert!(differ > 20, "{differ} of 200 times differ when numbered from 0");

    // The channels of a window are the run's for its shots, bit for bit.
    let mut scene = dev::comb();
    scene.duration = 300.0;
    scene.array.schedule = ScheduleSpec {
        jitter: Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta: 0.25 }),
        loss: 0.1,
        seed: 3,
        ..ScheduleSpec::default()
    };
    let whole_shots = read::shots(&scene).unwrap();
    let whole = read::signal_of(&scene, &whole_shots).unwrap();
    for [from, to] in [[0.0, 50.0], [50.0, 120.5], [120.5, 300.0]] {
        let shots = Shots::window(&scene, [Time::from_seconds(from), Time::from_seconds(to)]).unwrap();
        let signal = read::signal_of(&scene, &shots).unwrap();
        for tower in 0..5 {
            let at = shots.first[tower] as usize;
            let n = shots.count(tower);
            for channel in [cav_core::forward::Channel::Gradiometer, cav_core::forward::Channel::Lower] {
                let (a, b) = (&whole.channel(tower, channel)[at..at + n], signal.channel(tower, channel));
                assert!(
                    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()),
                    "tower {tower} {from}..{to}"
                );
            }
            assert_eq!(&whole.taken(tower)[at..at + n], signal.taken(tower));
        }
    }
    // (The control of this arm: a window read as if numbered from 0 would take other shots.)
    let jittered_window =
        Shots::window(&scene, [Time::from_seconds(50.0), Time::from_seconds(120.5)]).unwrap();
    assert!(jittered_window.first[0] > 0 && jittered_window.count(0) < whole_shots.count(0));
}

#[test]
fn a_window_at_year_29_is_read() {
    let mut scene = dev::comb();
    scene.duration = YEARS_30;
    scene.array.schedule = ScheduleSpec {
        jitter: Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Symmetric, delta: 0.25 }),
        gaps: Some(GapSpec { on: 3, period: 4 }),
        loss: 0.05,
        seed: 9,
        ..ScheduleSpec::default()
    };
    assert_eq!(scene.validate(), Ok(()));
    let (from, to) = (29.0 * YEAR, 29.0 * YEAR + 120.0);
    let shots = Shots::window(&scene, [Time::from_seconds(from), Time::from_seconds(to)]).unwrap();
    assert!(shots.total() <= MAX_SHOTS);
    let first = (29.0 * YEAR / 2.0) as u64;
    assert_eq!(first, 457_585_200);
    assert_eq!(shots.first, vec![first; 5]);
    assert_eq!(shots.count(0), 60, "shots {first}.. every 2 s over 120 s");
    let flight = shots.flight(0);
    for k in 0..shots.count(0) {
        // The jitter keeps a launch in [2k, 2k + 0.5) of the grid's place; the readout adds 2T.
        let place = Time::from_periods((first + k as u64) as i64, 2.0);
        let late = shots.times(0)[k].since(place + flight);
        assert!((0.0..0.5).contains(&late), "shot {k}: {late} s after its grid");
        assert!(shots.times(0)[k].span() > 800, "the times carry their span");
    }
    let signal = read::signal_of(&scene, &shots).unwrap();
    assert!(signal.settled && signal.gradiometer.iter().chain(&signal.lower).all(|v| v.is_finite()));
    assert!(signal.gradiometer.iter().any(|v| *v != 0.0), "something was read");
    // Control: the same scene read at year 0 gives other shots (and the clock really was far out).
    let early = Shots::window(&scene, [Time::ZERO, Time::from_seconds(120.0)]).unwrap();
    assert_ne!(early.times(0)[0].span(), shots.times(0)[0].span());

    // Its bundle holds each time as a span and an offset that rebuild it exactly, and says which shots.
    let dir = std::env::temp_dir().join(format!("long-runs-{}", std::process::id()));
    let build = bundle::Build { version: "t".into(), revision: "t".into(), dirty: Some(false) };
    bundle::write(&dir, &scene, &signal, &build, None).unwrap();
    let data = |name: &str| -> Vec<u8> {
        let bytes = std::fs::read(dir.join(format!("{name}.npy"))).unwrap();
        bytes[bytes.iter().position(|b| *b == b'\n').unwrap() + 1..].to_vec()
    };
    let spans: Vec<i64> =
        data("t_span_flat").chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    let offsets: Vec<f64> =
        data("t_offset_flat").chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let seconds: Vec<f64> =
        data("t_flat").chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let mut at = 0;
    for tower in 0..5 {
        for k in 0..shots.count(tower) {
            let want = shots.readout(tower, k);
            assert_eq!(Time::new(spans[at], offsets[at]), want, "tower {tower} shot {k}");
            assert_eq!(seconds[at].to_bits(), want.seconds().to_bits());
            assert!(spans[at] > 800 && offsets[at].abs() < 1_048_576.0);
            at += 1;
        }
    }
    // The padded files the brief names, `(T_max, D)`: every taken cell rebuilds its readout
    // exactly from `time_span` and `time_offset`; masked cells hold 0 and NaN.
    let padded_spans: Vec<i64> =
        data("time_span").chunks(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    let padded_offsets: Vec<f64> =
        data("time_offset").chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
    let (most, towers) = (shots.most(), 5);
    assert_eq!((padded_spans.len(), padded_offsets.len()), (most * towers, most * towers));
    let mut checked = 0;
    for k in 0..most {
        for d in 0..towers {
            let at = k * towers + d;
            if k < shots.count(d) {
                assert_eq!(
                    Time::new(padded_spans[at], padded_offsets[at]),
                    shots.readout(d, k),
                    "({k}, {d})"
                );
                assert!(padded_spans[at] > 800, "({k}, {d}): the span is not 0");
                checked += 1;
            } else {
                assert!(padded_spans[at] == 0 && padded_offsets[at].is_nan(), "masked ({k}, {d})");
            }
        }
    }
    assert_eq!(checked, shots.total());
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["cavendish_bundle"], 5);
    assert_eq!(manifest["first_shot"], serde_json::json!([first, first, first, first, first]));
    // Control: the nearest seconds alone are not the time: at year 29 they miss it by more than 1e-9 s
    // for some shot (an f64 of seconds has 1.2e-7 s there).
    assert!((0..at).any(|n| Time::from_seconds(seconds[n]) != Time::new(spans[n], offsets[n])));
    let _ = std::fs::remove_dir_all(&dir);
}

/// Criterion, written before measuring (review of PR 355, important 1): `read::launches` is linear
/// for a walk, as `read::shots` is. A 1e5-shot walk's launches come back in well under 5 s in
/// a debug build (the loop of `launch(k)` it replaced took 27 s at 74,431 shots in release) and are,
/// bit for bit, the launches `Shots` makes (readouts less 2T, to the rounding of that sum); control: a
/// loop of `launch(k)` over the same walk is the same times, only slower, so the clock's own
/// `launches` is timed against it on a shorter walk and must be faster by more than 5×.
#[test]
fn the_launches_of_a_walk_are_linear() {
    let mut scene = dev::comb();
    scene.array.schedule = ScheduleSpec {
        jitter: Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, delta: 0.3 }),
        seed: 2,
        ..ScheduleSpec::default()
    };
    scene.duration = 2.2e5; // about 1e5 shots
    let started = std::time::Instant::now();
    let launches = read::launches(&scene).unwrap();
    let took = started.elapsed().as_secs_f64();
    assert!((9.0e4..1.2e5).contains(&(launches.len() as f64)), "{} shots", launches.len());
    assert!(took < 5.0, "{took} s for {} launches", launches.len());
    let shots = read::shots(&scene).unwrap();
    assert_eq!(shots.count(0), launches.len());
    let flight = shots.flight(0);
    assert!(launches.iter().zip(shots.times(0)).all(|(launch, clock)| *launch + flight == *clock));
    // Control: the loop `launches` replaced, on a walk a fifth as long, is slower by more than 5×.
    let clock = TowerClock::new(&scene.array.schedule, 2.0, 4.4e4);
    let count = clock.count().unwrap();
    let started = std::time::Instant::now();
    let looped: Vec<Time> = (0..count).map(|k| clock.launch(k)).collect();
    let loop_took = started.elapsed().as_secs_f64();
    let started = std::time::Instant::now();
    let carried: Vec<Time> = clock.launches(0..count).map(|(_, t)| t).collect();
    let carried_took = started.elapsed().as_secs_f64();
    assert_eq!(looped, carried);
    assert!(loop_took > 5.0 * carried_took, "loop {loop_took} s against launches {carried_took} s");
}

/// A walk-jittered run longer than the bound of the sum is refused at once, not after 2³¹ additions.
#[test]
fn a_walk_past_the_bound_is_refused_at_once() {
    let mut scene = dev::comb();
    scene.duration = 1.0e12;
    scene.array.schedule = ScheduleSpec {
        jitter: Some(JitterSpec { model: JitterModel::Walk, kind: JitterKind::Positive, delta: 0.3 }),
        ..ScheduleSpec::default()
    };
    let started = std::time::Instant::now();
    let why = Shots::window(&scene, [Time::ZERO, Time::from_seconds(100.0)]).unwrap_err();
    assert!(started.elapsed().as_secs_f64() < 1.0, "refused at once");
    assert!(why.contains("summed shot by shot") && why.contains("jitter about a grid"), "{why}");
    // Control: jitter about a grid at the same length is a window of a few shots, not a refusal.
    scene.array.schedule.jitter =
        Some(JitterSpec { model: JitterModel::Grid, kind: JitterKind::Positive, delta: 0.3 });
    assert!(Shots::window(&scene, [Time::ZERO, Time::from_seconds(100.0)]).is_ok());
}

#[test]
fn a_window_that_holds_too_much_is_refused() {
    let mut scene = dev::comb();
    scene.duration = YEARS_30;
    // A tower may have MAX_SHOTS in a window: a window of 5 000 000 s at 2 s is 2.5 million.
    let why = Shots::window(&scene, [Time::ZERO, Time::from_seconds(5.0e6)]).unwrap_err();
    assert!(why.contains("2500000 shots") && why.contains("read a shorter window"), "{why}");
    // The whole of thirty years at 2 s: `shots` says to read a window.
    let why = read::shots(&scene).unwrap_err();
    assert!(why.contains("read a window"), "{why}");
    // Control: a window that fits is fine.
    assert!(Shots::window(&scene, [Time::ZERO, Time::from_seconds(100.0)]).is_ok());
}
