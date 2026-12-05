//! D2: a dataset's window is `cav run --from --to`, bit for bit (TASK-S11-13,
//! `docs/slices/S11.md` §3 row D2).
//!
//! **Criterion, written before measuring.** For 50 windows of three families (varied `pass`
//! scenes; a jittered, lossy `staggered` scene; a 30-year run), the dataset's window `i` is made
//! from nothing but the spec and `i`; its scene is written to a file and run with
//! `cav run <file> --from <a> --to <b>` (the built binary, the console's commands, the engine's
//! forward store: not the library call the dataset makes). Then every array the bundle holds that
//! the window holds too is the same bits: `signal` = `shots.phase`, `channel` = the four channels,
//! `time_span` and `time_offset` = `shots.time_span` and `readout_time` (NaN in the padding),
//! `valid` = `shots.mask`. The scene read back from the file is the scene made.
//!
//! **Control.** A window whose shot numbering restarts at 0 (a short run started at the window's
//! time) draws other jitter: on the walk-jittered `cadence-lab`, more than 20 of its shot times
//! differ from the run's, so the comparison above would fail for it.

use std::path::{Path, PathBuf};
use std::process::Command;

use cav_core::time::Time;
use cav_data::spec::{
    DatasetSpec, Extent, FieldsSpec, NoiseSpec, Reference, ShardSpec, Source, SplitSpec, StoreSpec, Vary,
    WindowSpec,
};
use cav_data::{Dataset, law::Law};
use cav_sim::read::Shots;

fn out_dir(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn spec(scene: &str, vary: Vec<(&str, Law)>, count: u64, length: f64, source: Option<Source>) -> DatasetSpec {
    DatasetSpec {
        name: "d2".into(),
        root_seed: 21,
        source: source.unwrap_or(Source::Scenes {
            scene: scene.into(),
            vary: vary.into_iter().map(|(path, law)| Vary { path: path.into(), law }).collect(),
            count,
        }),
        window: WindowSpec { length: Extent::Seconds(length), reference: Reference::Centre },
        fields: FieldsSpec::default(),
        noise: NoiseSpec::default(),
        store: StoreSpec::default(),
        split: SplitSpec::default(),
        shard: ShardSpec::default(),
    }
}

fn f64s(path: &Path) -> Vec<f64> {
    cav_core::npy::parse(&std::fs::read(path).unwrap()).unwrap().into_f64().unwrap().1
}

fn bools(path: &Path) -> Vec<bool> {
    cav_core::npy::parse(&std::fs::read(path).unwrap()).unwrap().into_bool().unwrap().1
}

fn i64s(path: &Path) -> Vec<i64> {
    let bytes = std::fs::read(path).unwrap();
    let header = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    bytes[10 + header..].chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn same_f64(name: &str, ours: &[f64], theirs: &[f64], what: &str) {
    assert_eq!(ours.len(), theirs.len(), "{what}: {name}: length");
    for (i, (a, b)) in ours.iter().zip(theirs).enumerate() {
        assert!(
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
            "{what}: {name}[{i}]: {a:e} vs {b:e}"
        );
    }
}

/// Runs window `i` of `d` through the binary and compares. Returns the shots compared.
fn compare(d: &Dataset, i: u64, dir: &Path, what: &str) -> usize {
    let w = d.window(i).unwrap_or_else(|e| panic!("{what}: window {i}: {}", e.message));
    let made = d.scene(if matches!(d.spec.source, Source::Long { .. }) { 0 } else { i }).unwrap();
    let file = dir.join(format!("scene-{i}.ron"));
    std::fs::write(&file, made.spec.to_ron()).unwrap();
    assert_eq!(
        cav_sim::load(file.to_str().unwrap()).unwrap(),
        made.spec,
        "{what}: the scene file is the scene made"
    );
    let out = dir.join(format!("run-{i}"));
    let [from, to] = w.interval;
    let done = Command::new(env!("CARGO_BIN_EXE_cav"))
        .args(["run", file.to_str().unwrap(), "--out", out.to_str().unwrap(), "--from"])
        .arg(format!("{}", from.seconds()))
        .arg("--to")
        .arg(format!("{}", to.seconds()))
        .output()
        .expect("cav runs");
    assert!(done.status.success(), "{what}: cav run: {}", String::from_utf8_lossy(&done.stderr));
    // The window's arrays are [T, D]; the bundle's are (T_max, D) of the same window.
    let phase = w.arrays.f64("shots.phase");
    same_f64("signal", phase, &f64s(&out.join("signal.npy")), what);
    let channel = f64s(&out.join("channel.npy"));
    let (towers, rows) = (made.spec.array.towers.len(), phase.len() / made.spec.array.towers.len());
    for (n, name) in ["targets", "ambient", "uldm", "noise"].into_iter().enumerate() {
        let theirs: Vec<f64> = (0..rows * towers).map(|c| channel[c * 4 + n]).collect();
        same_f64(name, w.arrays.f64(&format!("shots.channel.{name}")), &theirs, what);
    }
    same_f64("time_offset", w.arrays.f64("shots.readout_time"), &f64s(&out.join("time_offset.npy")), what);
    let cav_data::window::Data::I64(span) = &w.arrays.get("shots.time_span").unwrap().data else { panic!() };
    assert_eq!(span, &i64s(&out.join("time_span.npy")), "{what}: time_span");
    let cav_data::window::Data::Bool(mask) = &w.arrays.get("shots.mask").unwrap().data else { panic!() };
    assert_eq!(mask, &bools(&out.join("valid.npy")), "{what}: valid = mask");
    rows * towers
}

#[test]
fn a_dataset_window_is_cav_run() {
    let mut total = 0;
    let mut windows = 0;
    // 1: varied `pass` scenes, windows started at varied times.
    let dir = out_dir("d2-pass");
    let d = Dataset::new(spec(
        "pass",
        vec![
            ("bodies[0].mass", Law::Uniform { low: 5.0, high: 50.0 }),
            ("bodies[0].motion.Pass.speed", Law::LogUniform { low: 1.0, high: 4.0 }),
            ("window.start", Law::Uniform { low: 0.0, high: 6.0 }),
        ],
        20,
        6.0,
        None,
    ))
    .unwrap();
    for i in 0..20 {
        total += compare(&d, i, &dir, "pass");
        windows += 1;
    }
    // 2: `staggered` (five clocks), with loss and a seed each scene.
    let dir = out_dir("d2-staggered");
    let d = Dataset::new(spec(
        "staggered",
        vec![
            ("array.schedule.loss", Law::Uniform { low: 0.0, high: 0.3 }),
            ("window.start", Law::Uniform { low: 0.0, high: 20.0 }),
        ],
        15,
        12.0,
        None,
    ))
    .unwrap();
    for i in 0..15 {
        total += compare(&d, i, &dir, "staggered");
        windows += 1;
    }
    // 3: a 30-year run, windows at keyed starts on the 2⁻¹⁰ s grid.
    let dir = out_dir("d2-long");
    let mut long = cav_sim::dev::pass();
    long.duration = 946_728_000.0;
    long.bodies[0].motion = cav_sim::Motion::Static { position: [10.0, 0.0, 5.0] };
    let scene = dir.join("thirty-years.ron");
    std::fs::write(&scene, long.to_ron()).unwrap();
    let d = Dataset::new(spec(
        "",
        Vec::new(),
        1,
        20.0,
        Some(Source::Long {
            scene: scene.to_str().unwrap().into(),
            from: Time::ZERO,
            to: Time::from_seconds(946_728_000.0),
            windows: 15,
            guard: 40.0,
        }),
    ))
    .unwrap();
    let mut latest = 0.0_f64;
    for i in 0..15 {
        latest = latest.max(d.window(i).unwrap().interval[0].seconds());
        total += compare(&d, i, &dir, "long");
        windows += 1;
    }
    assert!(latest > 1.0e8, "the long windows reach into the run ({latest:e} s)");
    assert_eq!(windows, 50);
    println!("D2: {windows} windows, {total} cells equal to `cav run --from --to` bit for bit");
}

/// The control: numbering restarted at 0 draws other jitter.
#[test]
fn a_window_whose_numbering_restarts_draws_other_jitter() {
    let scene = cav_sim::load("cadence-lab").unwrap();
    let (from, length) = (20.0, 40.0);
    let run = Shots::window(&scene, [Time::from_seconds(from), Time::from_seconds(from + length)]).unwrap();
    assert!(run.first.iter().all(|first| *first > 0));
    let naive = Shots::window(&scene, [Time::ZERO, Time::from_seconds(length)]).unwrap();
    let shifted: Vec<f64> = naive.clock.iter().map(|t| t.seconds() + from).collect();
    let real: Vec<f64> = run.clock.iter().map(|t| t.seconds()).collect();
    let n = shifted.len().min(real.len());
    let differing = (0..n).filter(|&k| shifted[k].to_bits() != real[k].to_bits()).count();
    assert!(differing > 20, "restarting at shot 0 changes {differing} of {n} shot times");
}
