//! TASK-S6-13, row L6: a live body is thrown the same way from every surface. Every test has a
//! control arm that fails when the property is broken; the criterion is written here first.
//!
//! **Criterion.** `spawn sphere at 2 0 3 v 0 0 4 spin 0 0 1` at the playhead 2.5 s, from
//! - the console (`Engine::run_line`, which is what the panel's console box and MCP's `command`
//!   tool call: `run_script`),
//! - a `Command::Insert` of `cav_sim::live::spawn`'s spec (what the panel's Place tool sends),
//! - the command line (`cav spawn … --time 2.5 --out file`, the saved scene read back),
//!
//! gives the same body, byte for byte as JSON, one journal entry and one undo each; and are refused
//! in words: a live body with an `orientation`, a step that is not a power of two, a tower, a
//! command that says too little. Control: the same line with another velocity gives other bytes.

use std::process::Command;

use cav_core::time::Time;
use cav_engine::{Command as Edit, Engine};

const LINE: &str = "spawn sphere at 2 0 3 v 0 0 4 spin 0 0 1";

fn at_the_playhead() -> Engine {
    let mut engine = Engine::new();
    engine.run_line("load void").unwrap();
    engine.apply(Edit::Seek(Time::from_seconds(2.5))).unwrap();
    engine
}

fn thrown(engine: &Engine) -> String {
    serde_json::to_string(engine.spec().bodies.last().expect("a body")).unwrap()
}

#[test]
fn spawn_from_every_surface() {
    // The console: one journal entry, one undo.
    let mut console = at_the_playhead();
    let (journal, bodies) = (console.journal().len(), console.spec().bodies.len());
    console.run_line(LINE).unwrap();
    assert_eq!((console.journal().len(), console.spec().bodies.len()), (journal + 1, bodies + 1));
    let expected = thrown(&console);
    let body = console.spec().bodies.last().unwrap();
    let live = body.motion.as_live().expect("a live body");
    assert_eq!(live.at, Time::from_seconds(2.5));
    assert_eq!(
        (live.state.position, live.state.velocity, live.state.spin),
        ([2.0, 0.0, 3.0], [0.0, 0.0, 4.0], [0.0, 0.0, 1.0])
    );
    assert_eq!(body.appears, Some(2.5), "it is there from the instant it is thrown");
    assert!(body.orientation.is_none() && console.spec().validate().is_ok());
    console.run_line("undo").unwrap();
    assert_eq!(console.spec().bodies.len(), bodies, "one undo takes it out");

    // MCP's `command` tool is `run_script`: the same line, the same bytes.
    let mut script = at_the_playhead();
    script.run_script(LINE).unwrap();
    assert_eq!(thrown(&script), expected);

    // The panel's Place tool: an `Insert` of the shared spec.
    let mut panel = at_the_playhead();
    let (list, value) = cav_sim::live::spawn(
        panel.spec(),
        "sphere",
        [2.0, 0.0, 3.0],
        [0.0, 0.0, 4.0],
        [0.0, 0.0, 1.0],
        Time::from_seconds(2.5),
    )
    .unwrap();
    let journal = panel.journal().len();
    panel.apply(Edit::Insert { path: list.to_owned(), index: None, value }).unwrap();
    assert_eq!(panel.journal().len(), journal + 1);
    assert_eq!(thrown(&panel), expected);

    // The command line.
    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("spawn-from-the-command-line.ron");
    let _ = std::fs::remove_file(&file);
    let out = Command::new(env!("CARGO_BIN_EXE_cav"))
        .args([
            "spawn",
            "void",
            "sphere at 2 0 3 v 0 0 4 spin 0 0 1",
            "--time",
            "2.5",
            "--out",
            file.to_str().unwrap(),
        ])
        .output()
        .expect("cav runs");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let saved = cav_sim::SceneSpec::from_ron(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!(serde_json::to_string(saved.bodies.last().unwrap()).unwrap(), expected);

    // Control: another velocity is another body.
    let mut other = at_the_playhead();
    other.run_line("spawn sphere at 2 0 3 v 0 0 5 spin 0 0 1").unwrap();
    assert_ne!(thrown(&other), expected);
}

#[test]
fn a_spawn_that_cannot_be_is_refused_in_words() {
    let mut engine = at_the_playhead();
    let before = (engine.spec().clone(), engine.journal().len());
    for (line, word) in [
        ("spawn tower at 0 0 0", "not a body"),
        ("spawn sphere at 2 0", "spawn"),
        ("spawn sphere sideways 1 2 3", "spawn"),
        ("spawn sphere at 2 0 3 at 1 1 1", "spawn"),
        ("spawn teapot at 2 0 3", "starters"),
    ] {
        let why = engine.run_line(line).unwrap_err();
        assert!(why.contains(word), "{line}: {why}");
    }
    // A live body with an orientation, and a step that is not a power of two: the checks that
    // every edit passes through.
    engine.run_line(LINE).unwrap();
    let n = engine.spec().bodies.len() - 1;
    let why = engine
        .run_line(&format!("set bodies[{n}].orientation {{\"Spin\": {{\"axis\": [0, 0, 1], \"frequency\": 0.25, \"phase\": 0, \"pivot\": [0, 0, 0]}}}}"))
        .unwrap_err();
    assert!(why.contains("orientation"), "{why}");
    let why = engine.run_line(&format!("set bodies[{n}].motion.Live.step 0.01")).unwrap_err();
    assert!(why.contains("power of two"), "{why}");
    assert_eq!(engine.spec().bodies.len(), before.0.bodies.len() + 1, "the refusals changed nothing");
    // Control: a step that is a power of two is accepted.
    engine.run_line(&format!("set bodies[{n}].motion.Live.step 0.0625")).unwrap();
}

/// **L5, replay from the log.** Criterion (written before it was measured): two live bodies thrown
/// from the console (one a closed-form flight, one on a spring with drag and a periodic force),
/// the playhead moved, an edit made and undone: the journal replayed in a fresh engine gives the
/// same digest, writes the same journal bytes, and the scene's signal (every channel and
/// estimate) is the same bits. Control: replaying the journal with one velocity changed by one
/// unit in the last place gives other bits.
#[test]
fn a_live_scene_replays_bit_for_bit() {
    let mut engine = Engine::new();
    engine.run_line("load void").unwrap();
    engine.apply(Edit::Seek(Time::from_seconds(1.0))).unwrap();
    engine.run_line("spawn sphere at 2 0 3 v 0.3 0 4").unwrap();
    engine.apply(Edit::Seek(Time::from_seconds(2.0))).unwrap();
    engine.run_line("spawn sphere at 2.5 0 2 v 0 0.2 0").unwrap();
    let n = engine.spec().bodies.len() - 1;
    engine
        .run_line(&format!(
            "set bodies[{n}].motion.Live.law {{\"drag\": {{\"Linear\": {{\"b\": 0.05}}}}, \"springs\": [{{\"to\": {{\"Point\": {{\"position\": [2.0, 0.0, 4.0]}}}}, \"stiffness\": 12.0, \"rest\": 1.0, \"damping\": 0.1}}], \"forces\": [{{\"vector\": [0.0, 0.0, 0.5], \"law\": {{\"Periodic\": {{\"frequency\": 0.4, \"phase\": 10.0}}}}}}]}}"
        ))
        .unwrap();
    engine.run_line("set duration 30").unwrap();
    engine.run_line("set duration 40").unwrap();
    engine.run_line("undo").unwrap();
    let signal_of = |engine: &Engine| {
        let signal = cav_sim::read::signal(engine.spec()).unwrap();
        let mut bits: Vec<u64> = Vec::new();
        for channel in [&signal.lower, &signal.upper, &signal.gradiometer] {
            bits.extend(channel.iter().map(|x| x.to_bits()));
        }
        bits.push(signal.estimate.to_bits());
        bits
    };
    let (digest, bits) = (engine.digest(), signal_of(&engine));
    assert!(bits.len() > 30 && signal_has_a_live_line(&engine), "a signal with a live body in it");
    let replayed = Engine::replay(engine.journal()).unwrap();
    assert_eq!(replayed.digest(), digest);
    assert_eq!(cav_engine::journal::write(replayed.journal()), cav_engine::journal::write(engine.journal()));
    assert_eq!(signal_of(&replayed), bits, "the signal, bit for bit");
    // Control: one bit of one velocity.
    let mut other = engine.journal().to_vec();
    let nudged = other.iter_mut().find_map(|c| match c {
        Edit::Insert { value, .. } if value["motion"]["Live"]["state"]["velocity"][2] == 4.0 => Some(value),
        _ => None,
    });
    let value = nudged.expect("the first spawn is in the journal");
    value["motion"]["Live"]["state"]["velocity"][2] =
        serde_json::json!(f64::from_bits(4.0_f64.to_bits() + 1));
    let changed = Engine::replay(&other).unwrap();
    assert_ne!(signal_of(&changed), bits, "a one-bit change of a throw shows in the signal");
}

fn signal_has_a_live_line(engine: &Engine) -> bool {
    engine.spec().bodies.iter().filter(|b| b.motion.as_live().is_some()).count() == 2
}
