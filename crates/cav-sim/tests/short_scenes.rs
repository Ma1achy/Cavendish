//! TASK-S6-12, row C1 (`docs/slices/S29.md` §3): below a span, nothing moves.
//!
//! Criteria, written before measuring:
//! - for every library scene that is fast to read and has **no periodic motion and no orientation**
//!   (a `Static` or `Pass` body, or no body): the scene file's bytes, every channel's bits, the
//!   readout times, the ledger's estimate, and the bytes of the bundle's `.npy` files are those
//!   of S6's build at `origin/main` e6ee6cf..a61bf93 (`tests/fixtures/c1-s6.txt`, made there by
//!   the ignored test `c1_write_the_fixture`, never regenerated from this code);
//! - a scene **with** a periodic motion or an orientation may move, because every phase is now
//!   reduced in turns and placed by the portable trig (`docs/slices/S29.md` §7): its gradiometer is
//!   within 1e-12 of its peak of S6's, and its schedule (times) is the same to the bit;
//! - every scene's file and schedule (readout times, offsets, flights, shots taken), periodic or
//!   not, to the bit against `tests/fixtures/c1-s6-times.txt` (made at a61bf93 by the ignored
//!   `c1_write_the_times`, in TASK-S6-12's review);
//! - the scene text is hashed with LF line ends: the `ron` crate ends lines with CR LF on
//!   Windows; no channel, time or `.npy` byte differs between Linux and Windows (measured in the
//!   review on Windows against this Linux-made fixture, and against S6's build run on Windows);
//! - controls: the design not taken, readout times rounded to 1 ns, moves a shot and fails the
//!   line; one bit of a stored hash is a difference; a gradiometer moved by 1e-9 of the peak
//!   leaves the bound; the fixture does name both kinds, and both are not empty.
//!
//! The S6 journal's replay is `cav-engine`'s `tests/journal.rs` (`an_s6_journal_replays`).

use std::fmt::Write as _;

use cav_sim::bundle::{self, Build};
use cav_sim::read;
use cav_sim::{Orientation, SceneSpec};

/// Every dev and library scene fast enough for a quick test: all but `scaffold` (30 s in a debug
/// build), `town` (3.4 s) and `planet` (2 s), which their own tests read, and `periodic-laws`,
/// which S6 did not have (C8 holds it). `plane` was in it until TASK-S25-06 (the near leaves split
/// for the flight) changed its read on purpose, after S6: with that split's budget set to zero it
/// is S6's bits again (measured in TASK-S6-12's review), so it left this list, not its fixture
/// line's meaning. The first 16 lines of the fixture were made on Linux, the
/// rest on Windows, both at a61bf93.
const SCENES: [&str; 28] = [
    "room",
    "void",
    "infinite-floor",
    "point",
    "pass",
    "comb",
    "oscillator-zoo",
    "superposition",
    "mirror-pair",
    "switch-on",
    "flash",
    "time-reversal",
    "staggered",
    "cadence-lab",
    "mixed-array",
    "no-towers",
    "cut-cells",
    "exact-solids",
    "folded-comb",
    "hollow-sphere",
    "platonic-row",
    "precision-far",
    "ring-orbit",
    "sphere",
    "stress-1e10",
    "through-the-tower",
    "unit-cube",
    "world-box",
];

fn periodic(scene: &SceneSpec) -> bool {
    scene.bodies.iter().any(|b| b.motion.frequency(9.81).is_some() || b.orientation.is_some())
        || scene.bodies.iter().any(|b| matches!(b.orientation, Some(Orientation::Fixed { .. })))
}

fn fnv(bytes: &[u8], mut h: u64) -> u64 {
    for b in bytes {
        h = (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// The signal's clock as seconds: a short scene's times are all under a span (so `Time` is its
/// bare `f64`, which the fixtures hash), and the test says so.
fn seconds(signal: &read::Signal) -> Vec<f64> {
    signal
        .clock
        .iter()
        .map(|t| {
            assert_eq!(t.span(), 0, "a short scene's clock is under a span");
            t.seconds()
        })
        .collect()
}

/// One line: `name kind hash [gradiometer values]`.
fn line(name: &str) -> String {
    let scene = cav_sim::load(name).unwrap();
    let signal = read::signal(&scene).unwrap();
    line_of(name, &scene, &signal)
}

/// [`line`] for a given signal of the scene.
fn line_of(name: &str, scene: &SceneSpec, signal: &read::Signal) -> String {
    // The `ron` crate's pretty printer ends a line with "\r\n" on Windows and "\n" elsewhere
    // (`PrettyConfig::new`); the fixture was made on Linux, so the text is hashed with "\n".
    let mut h = fnv(scene.to_ron().replace("\r\n", "\n").as_bytes(), 0xcbf2_9ce4_8422_2325);
    for v in signal.lower.iter().chain(&signal.upper).chain(&signal.gradiometer).chain(&seconds(signal)) {
        h = fnv(&v.to_bits().to_le_bytes(), h);
    }
    h = fnv(&signal.estimate.to_bits().to_le_bytes(), h);
    let dir = std::env::temp_dir().join(format!("c1-{name}-{}", std::process::id()));
    let build = Build { version: "c1".into(), revision: "c1".into(), dirty: Some(false) };
    let files = bundle::write(&dir, scene, signal, &build, None).unwrap_or_default();
    // S29 C1 and TASK-S11-11: the bundle's bytes are S6's but for what versions 5 and 6 add:
    // the spans and offsets of the times (`time_span`, `time_offset`, `t_span_flat`, `t_offset_flat`,
    // checked apart below) and `channel.npy` (held by `channels.rs` and the bundle's own test).
    const ADDED: [&str; 5] = ["time_span", "time_offset", "t_span_flat", "t_offset_flat", "channel"];
    let added = |f: &&std::path::PathBuf| ADDED.iter().any(|n| f.file_stem().is_some_and(|s| s == *n));
    let mut names: Vec<_> =
        files.iter().filter(|f| f.extension().is_some_and(|e| e == "npy") && !added(f)).collect();
    names.sort();
    for f in names {
        h = fnv(&std::fs::read(f).unwrap(), h);
    }
    // The data of an `.npy` file follows the header's newline.
    let data = |name: &str| -> Vec<u8> {
        let bytes = std::fs::read(dir.join(format!("{name}.npy"))).unwrap();
        bytes[bytes.iter().position(|b| *b == b'\n').unwrap() + 1..].to_vec()
    };
    if !files.is_empty() {
        assert!(data("time_span").iter().all(|b| *b == 0), "{name}: a short scene's spans are 0");
        assert!(data("t_span_flat").iter().all(|b| *b == 0), "{name}: a short scene's flat spans are 0");
        assert_eq!(data("time_offset"), data("detector_time"), "{name}: under a span the offset is the time");
        assert_eq!(data("t_offset_flat"), data("t_flat"), "{name}");
    }
    let _ = std::fs::remove_dir_all(&dir);
    let mut out = format!("{name} {} {h:016x}", if periodic(scene) { "bounded" } else { "bits" });
    if periodic(scene) {
        for v in &signal.gradiometer {
            let _ = write!(out, " {:e}", v);
        }
    }
    out
}

/// A scene's schedule and file, apart from its channels: `name hash` over the scene's text (with
/// "\n" line ends), every readout time, offset, flight and taken shot. For the scenes whose
/// channels may move by a few ulps, so that their times and file are still held to the bit.
fn schedule_line(name: &str) -> String {
    let scene = cav_sim::load(name).unwrap();
    schedule_line_of(name, &scene, &read::signal(&scene).unwrap())
}

/// [`schedule_line`] for a given signal of the scene.
fn schedule_line_of(name: &str, scene: &SceneSpec, signal: &read::Signal) -> String {
    let mut h = fnv(scene.to_ron().replace("\r\n", "\n").as_bytes(), 0xcbf2_9ce4_8422_2325);
    for v in seconds(signal).iter().chain(&signal.offsets).chain(&signal.flights) {
        h = fnv(&v.to_bits().to_le_bytes(), h);
    }
    for taken in &signal.valid {
        h = fnv(&[u8::from(*taken)], h);
    }
    format!("{name} {h:016x}")
}

/// The scenes whose schedule S29 changed **on purpose**, and the restated criterion for them
/// (TASK-S29-03, V1: "walk-jittered, alternating and grid-jittered schedules move their last
/// bits": the launch is the exact value rounded once, where S6 rounded at every addition). A
/// scene with the plain schedule is not here, and is held to S6's bits above.
///
/// Criterion, written first, for each: the scene's file, offsets, flights and which shots are taken
/// are S6's to the bit (`fixtures/c1-s29-restated.txt`, made at S6's build); every readout time is
/// within the running sum's own rounding, (k + 2) · 2⁻⁵² of its value or 1, of the generator S6
/// used (`cav_core::cadence::walk_times`, which rounds at every addition); and the time of a
/// perturbed shot (by 1e-9 s) is caught. The fixture `c1-s6-times.txt` is untouched, and its line
/// for these scenes is not compared.
const RESTATED: [&str; 1] = ["cadence-lab"];

/// The scene's file, offsets, flights and taken shots, not its times: the part of a restated
/// scene's schedule that does not move.
fn restated_line_of(name: &str, scene: &SceneSpec, signal: &read::Signal) -> String {
    let mut h = fnv(scene.to_ron().replace("\r\n", "\n").as_bytes(), 0xcbf2_9ce4_8422_2325);
    for v in signal.offsets.iter().chain(&signal.flights) {
        h = fnv(&v.to_bits().to_le_bytes(), h);
    }
    for taken in &signal.valid {
        h = fnv(&[u8::from(*taken)], h);
    }
    format!("{name} {h:016x}")
}

/// Writes the restated fixture; run at S6's build, never here: `CAV_C1_RESTATED=path cargo test -p
/// cav-sim --test short_scenes c1_write_the_restated -- --ignored`.
#[test]
#[ignore = "made once, at S6's build"]
fn c1_write_the_restated() {
    let path = std::env::var("CAV_C1_RESTATED").expect("CAV_C1_RESTATED names the file");
    let text: Vec<String> = RESTATED
        .iter()
        .map(|name| {
            let scene = cav_sim::load(name).unwrap();
            restated_line_of(name, &scene, &read::signal(&scene).unwrap())
        })
        .collect();
    std::fs::write(path, text.join("\n") + "\n").unwrap();
}

/// Writes the schedule fixture; run at S6's build, never here: `CAV_C1_TIMES=path cargo test -p
/// cav-sim --test short_scenes c1_write_the_times -- --ignored`.
#[test]
#[ignore = "made once, at S6's build"]
fn c1_write_the_times() {
    let path = std::env::var("CAV_C1_TIMES").expect("CAV_C1_TIMES names the file");
    let text: Vec<String> = SCENES.iter().map(|n| schedule_line(n)).collect();
    std::fs::write(path, text.join("\n") + "\n").unwrap();
}

/// Writes the fixture; run at S6's build, never here: `CAV_C1_FIXTURE=path cargo test -p cav-sim
/// --test short_scenes c1_write_the_fixture -- --ignored`.
#[test]
#[ignore = "made once, at S6's build"]
fn c1_write_the_fixture() {
    let path = std::env::var("CAV_C1_FIXTURE").expect("CAV_C1_FIXTURE names the file");
    let text: Vec<String> = SCENES.iter().map(|n| line(n)).collect();
    std::fs::write(path, text.join("\n") + "\n").unwrap();
}

/// Whether `now` holds to `frozen`: by the bit for a scene of no periodic motion, within 1e-12 of
/// the peak otherwise. The distance as a fraction of the peak (0 for bits), or why not.
fn holds(frozen: &str, now: &str) -> Result<f64, String> {
    let (f, n): (Vec<&str>, Vec<&str>) = (frozen.split(' ').collect(), now.split(' ').collect());
    if f[..2] != n[..2] {
        return Err(format!("{}: kind", f[0]));
    }
    if f[1] == "bits" {
        return if f[2] == n[2] {
            Ok(0.0)
        } else {
            Err(format!("{}: a scene with no periodic motion changed a bit", f[0]))
        };
    }
    let parse = |w: &[&str]| w.iter().map(|v| v.parse::<f64>().unwrap()).collect::<Vec<_>>();
    let (a, b) = (parse(&f[3..]), parse(&n[3..]));
    if a.len() != b.len() {
        return Err(format!("{}: length", f[0]));
    }
    let peak = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let d = a.iter().zip(&b).fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
    let rel = if peak > 0.0 { d / peak } else { d };
    if rel <= 1e-12 { Ok(rel) } else { Err(format!("{}: {rel:e} of the peak", f[0])) }
}

#[test]
fn short_scenes_keep_their_bits() {
    let fixture = include_str!("fixtures/c1-s6.txt");
    // Each scene read once (the reads are most of the test's time).
    let read: std::collections::HashMap<&str, (SceneSpec, read::Signal)> = SCENES
        .iter()
        .map(|&name| {
            let scene = cav_sim::load(name).unwrap();
            let signal = read::signal(&scene).unwrap();
            (name, (scene, signal))
        })
        .collect();
    let (mut exact, mut bounded, mut worst, mut worst_name) = (0, 0, 0.0f64, "");
    for frozen in fixture.lines().filter(|l| !l.starts_with('#')) {
        let name = frozen.split(' ').next().unwrap();
        let (scene, signal) = &read[name];
        let rel = holds(frozen, &line_of(name, scene, signal)).unwrap_or_else(|why| panic!("{why}"));
        if rel > worst {
            (worst, worst_name) = (rel, name);
        }
        if frozen.contains(" bits ") { exact += 1 } else { bounded += 1 }
    }
    eprintln!(
        "C1: {exact} scenes to the bit, {bounded} within a bound, worst {worst:e} of the peak ({worst_name})"
    );
    assert_eq!(exact + bounded, SCENES.len(), "the fixture names every scene");
    assert!(exact >= 6 && bounded >= 3, "the fixture holds both kinds");
    // Controls: a hash with one bit changed, and a gradiometer moved by 1e-9 of its peak, are found.
    let bits = fixture.lines().find(|l| l.contains(" bits ")).unwrap();
    let mut moved: Vec<String> = bits.split(' ').map(str::to_owned).collect();
    moved[2] = format!("{:016x}", u64::from_str_radix(&moved[2], 16).unwrap() ^ 1);
    assert!(holds(bits, &moved.join(" ")).is_err());
    let bounded_line = fixture.lines().find(|l| l.contains(" bounded ")).unwrap();
    let mut words: Vec<String> = bounded_line.split(' ').map(str::to_owned).collect();
    let peak = words[3..].iter().fold(0.0f64, |m, v| m.max(v.parse::<f64>().unwrap().abs()));
    let first: f64 = words[3].parse().unwrap();
    words[3] = format!("{:e}", first + 1e-9 * peak);
    assert!(holds(bounded_line, &words.join(" ")).is_err());

    // Every scene's file and schedule (readout times, offsets, flights, shots taken) to the bit,
    // the bounded scenes' too (`fixtures/c1-s6-times.txt`, made at S6's build).
    let times = include_str!("fixtures/c1-s6-times.txt");
    let mut scheduled = 0;
    for frozen in times.lines().filter(|l| !l.starts_with('#')) {
        let name = frozen.split(' ').next().unwrap();
        let (scene, signal) = &read[name];
        if RESTATED.contains(&name) {
            scheduled += 1;
            continue;
        }
        assert_eq!(
            schedule_line_of(name, scene, signal),
            frozen,
            "{name}: the schedule or the scene file moved"
        );
        scheduled += 1;
    }
    assert_eq!(scheduled, SCENES.len(), "the schedule fixture names every scene");

    // The restated scenes: S6's file, offsets, flights and taken shots, and times within the rounding bound.
    let restated = include_str!("fixtures/c1-s29-restated.txt");
    for frozen in restated.lines().filter(|l| !l.starts_with('#')) {
        let name = frozen.split(' ').next().unwrap();
        let (scene, signal) = &read[name];
        assert_eq!(
            restated_line_of(name, scene, signal),
            frozen,
            "{name}: the file, offsets or taken shots moved"
        );
        let cycle = scene.array.instrument.cycle;
        let jitter = scene.array.schedule.jitter.expect("a restated scene has jitter");
        assert_eq!(jitter.model, cav_sim::JitterModel::Walk, "the test's reference is the walk");
        let symmetric = jitter.kind == cav_sim::JitterKind::Symmetric;
        let count = signal.count(0);
        let reference =
            cav_core::cadence::walk_times(count, cycle, jitter.delta, symmetric, scene.array.schedule.seed);
        let within = |times: &[f64]| {
            times.iter().zip(&reference).enumerate().all(|(k, (ours, old))| {
                let old = old + signal.flights[0];
                (ours - old).abs() <= (k + 2) as f64 * f64::EPSILON * old.abs().max(1.0)
            })
        };
        let mut ours = seconds(signal)[..count].to_vec();
        assert!(within(&ours), "{name}: a time is further from S6's generator than its rounding");
        ours[count / 2] += 1e-9;
        assert!(!within(&ours), "{name}: control: a moved shot is caught");
    }

    // Control, the design not taken (S29 C1: times as whole nanoseconds). Every readout time of
    // the library's short scenes is a whole number of nanoseconds except a jittered cadence's
    // (`cadence-lab`, measured: 4,645 of 4,650); its clock rounded to 1 ns is no longer the
    // schedule the fixture holds, so a 1 ns tick would have moved some shot.
    let mut caught = Vec::new();
    for frozen in times.lines().filter(|l| !l.starts_with('#')) {
        let name = frozen.split(' ').next().unwrap();
        let (scene, signal) = &read[name];
        let mut signal = signal.clone();
        let before = seconds(&signal);
        for t in &mut signal.clock {
            *t = cav_core::time::Time::from_seconds((t.seconds() * 1e9).round() / 1e9);
        }
        let moved = before.iter().zip(seconds(&signal)).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        if moved > 0 {
            assert_ne!(schedule_line_of(name, scene, &signal), frozen, "{name}: a moved shot is caught");
            caught.push(format!("{name} ({moved} of {} shots)", before.len()));
        }
    }
    eprintln!("C1 control: times rounded to 1 ns move {caught:?}");
    assert!(!caught.is_empty(), "a 1 ns clock moves some shot of some scene");
}
