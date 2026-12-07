//! TASK-S7-09, row U1 (`docs/slices/S7.md` §3): `contact` is set from the command line as from the
//! console, the panel and MCP (the engine's faces are in `crates/cav-engine/tests/dynamics.rs`, MCP's
//! in `mcp.rs`). Every test has a control arm that fails when the property is broken.
//!
//! **Criterion.** `cav spawn void "box at 0 0 3 v 1 0 0 contact" --time 1 --out f.ron` and
//! `cav set f.ron bodies[0].contact {}` on the same body thrown without `contact` save the same body
//! (as JSON) as the console's `spawn box at 0 0 3 v 1 0 0 contact` at the playhead 1 s. `cav set` of
//! `restitution` 1.5 fails with a message naming `restitution` and leaves the file's bytes alone.
//! Control: `contact analytic` is another body.

use std::process::Command;

use cav_core::time::Time;
use cav_engine::{Command as Edit, Engine};

fn cav(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_cav")).args(args).output().expect("cav runs")
}

fn body_of(file: &std::path::Path) -> String {
    let saved = cav_sim::SceneSpec::from_ron(&std::fs::read_to_string(file).unwrap()).unwrap();
    serde_json::to_string(saved.bodies.last().unwrap()).unwrap()
}

#[test]
fn contact_from_the_command_line_is_the_consoles() {
    let mut console = Engine::new();
    console.run_line("load void").unwrap();
    console.apply(Edit::Seek(Time::from_seconds(1.0))).unwrap();
    console.run_line("spawn box at 0 0 3 v 1 0 0 contact").unwrap();
    let expected = serde_json::to_string(console.spec().bodies.last().unwrap()).unwrap();

    let dir = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    std::fs::create_dir_all(&dir).unwrap();
    let (spawned, set, analytic) =
        (dir.join("contact-spawned.ron"), dir.join("contact-set.ron"), dir.join("contact-analytic.ron"));
    for file in [&spawned, &set, &analytic] {
        let _ = std::fs::remove_file(file);
    }
    let run = |args: &[&str]| {
        let out = cav(args);
        assert!(out.status.success(), "{args:?}: {}", String::from_utf8_lossy(&out.stderr));
    };
    run(&[
        "spawn",
        "void",
        "box at 0 0 3 v 1 0 0 contact",
        "--time",
        "1",
        "--out",
        spawned.to_str().unwrap(),
    ]);
    assert_eq!(body_of(&spawned), expected);

    // The same body thrown without `contact`, then given it by `cav set`.
    run(&["spawn", "void", "box at 0 0 3 v 1 0 0", "--time", "1", "--out", set.to_str().unwrap()]);
    run(&["set", set.to_str().unwrap(), "bodies[0].contact", "{}"]);
    assert_eq!(body_of(&set), expected);

    // Control: `analytic` is another body.
    run(&[
        "spawn",
        "void",
        "box at 0 0 3 v 1 0 0 contact analytic",
        "--time",
        "1",
        "--out",
        analytic.to_str().unwrap(),
    ]);
    assert_ne!(body_of(&analytic), expected);

    // A value out of range is refused naming the field, and the file is as it was.
    let before = std::fs::read(&set).unwrap();
    let out = cav(&["set", set.to_str().unwrap(), "bodies[0].contact.restitution", "1.5"]);
    assert!(!out.status.success());
    let said = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(said.contains("restitution"), "{said}");
    assert_eq!(std::fs::read(&set).unwrap(), before, "a refusal leaves the file alone");
    // Control: the edge of the range is taken.
    run(&["set", set.to_str().unwrap(), "bodies[0].contact.restitution", "1"]);
    assert_ne!(std::fs::read(&set).unwrap(), before);
}
