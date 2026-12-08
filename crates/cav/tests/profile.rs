//! `cav profile`, run as a person or a script would run it: the exit codes of
//! `docs/research/profiler.md` §6.1 (one test each), the files a run writes, and the last line
//! of stdout. Tests with `gpu_` in their names need the local adapter and belong to
//! `cargo xtask gpu`.

use std::path::PathBuf;
use std::process::{Command, Output};

fn cav(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_cav")).args(args).output().expect("cav runs")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).replace("\r\n", "\n")
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A fresh directory under the test's temporary directory.
fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("profile-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A script of console statements the exec script plays.
fn exec_file(dir: &std::path::Path) -> PathBuf {
    let file = dir.join("script.cav");
    std::fs::write(&file, "scenes; ls\n").unwrap();
    file
}

fn last_line(output: &Output) -> String {
    stdout(output).lines().last().unwrap_or_default().to_owned()
}

/// **Exit 0: it ran.** Criterion: a read with no budget exits 0, writes `trace.json`,
/// `summary.json` and `summary.txt` of at most 40 lines, and its last line of stdout is the verdict
/// ending `rc=0` and equal to the summary's. Control: a path that is not there is not a profile.
#[test]
fn exit_0_a_run_writes_its_three_files_and_ends_on_the_verdict() {
    let dir = scratch("ok");
    let out = cav(&[
        "profile",
        "run",
        "world-box",
        "--script",
        "read",
        "--tower",
        "1",
        "--tolerance",
        "1e-2",
        "--out",
        dir.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0), "{}", stderr(&out));
    let verdict = last_line(&out);
    assert!(verdict.starts_with("PROFILE ok scene=world-box script=read wall="), "{verdict}");
    assert!(verdict.ends_with("rc=0"), "{verdict}");
    let summary: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("summary.json")).unwrap()).unwrap();
    assert_eq!(summary["schema"], "cav-profile/1");
    assert_eq!(summary["verdict"]["text"].as_str(), Some(verdict.as_str()));
    let text = std::fs::read_to_string(dir.join("summary.txt")).unwrap();
    assert!(text.lines().count() <= 40 && text.starts_with("PROFILE ok"), "{text}");
    let trace: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("trace.json")).unwrap()).unwrap();
    assert!(trace["traceEvents"].as_array().unwrap().iter().any(|e| e["name"] == "read.tower"));
    // The work counters of a read are in the summary and exact: the read's leaves are counted.
    let counters = summary["counters"].as_array().unwrap();
    assert!(counters.iter().any(|c| c["name"] == "read.nodes_visited" && c["class"] == "work"));
    // `show` reads it back: the same text, the same verdict.
    let shown = cav(&["profile", "show", dir.join("summary.json").to_str().unwrap()]);
    assert_eq!(shown.status.code(), Some(0), "{}", stderr(&shown));
    assert_eq!(stdout(&shown), text);
    let json = cav(&["profile", "show", dir.join("summary.json").to_str().unwrap(), "--json"]);
    assert!(stdout(&json).contains("\"cav-profile/1\""));
    let one = cav(&["profile", "show", dir.join("summary.json").to_str().unwrap(), "--span", "read.tower"]);
    assert!(stdout(&one).starts_with("read.tower"), "{}", stdout(&one));
    // Control: a span that did not run is refused, naming the ones that did.
    let none = cav(&["profile", "show", dir.join("summary.json").to_str().unwrap(), "--span", "no.such"]);
    assert_eq!(none.status.code(), Some(1));
    assert!(stderr(&none).contains("no span `no.such`") && stderr(&none).contains("read.tower"));
}

/// **Exit 2: an enforced budget was exceeded.** Criterion: `--budget-s 0.000001` on a script that
/// draws no frames exits 2 with the word `over-budget` and `rc=2` last; the same run with a budget
/// of an hour exits 0. Control: the second arm, and a run with no budget at all (0).
#[test]
fn exit_2_an_enforced_budget_is_exceeded_and_only_then() {
    let dir = scratch("budget");
    let file = exec_file(&dir);
    let script = format!("exec:{}", file.display());
    let run = |extra: &[&str]| {
        let mut args =
            vec!["profile", "run", "world-box", "--script", script.as_str(), "--out", dir.to_str().unwrap()];
        args.extend_from_slice(extra);
        cav(&args)
    };
    let over = run(&["--budget-s", "0.000001"]);
    assert_eq!(over.status.code(), Some(2), "{}", stderr(&over));
    let verdict = last_line(&over);
    assert!(verdict.starts_with("PROFILE over-budget ") && verdict.ends_with("rc=2"), "{verdict}");
    assert!(verdict.contains("(enforced)"), "{verdict}");
    // The summary is written all the same: 2 is a verdict, not a failure.
    assert!(dir.join("summary.json").exists());
    let met = run(&["--budget-s", "3600"]);
    assert_eq!(met.status.code(), Some(0), "{}", stderr(&met));
    assert!(last_line(&met).ends_with("rc=0"));
    assert_eq!(run(&[]).status.code(), Some(0));
}

/// **Exit 1: an error, and no summary.** Criterion: a scene that does not exist, a script that is
/// not one, an option that is not one, and a missing script file each exit 1 with the reason on
/// stderr and nothing on stdout that looks like a verdict. Control: the good command exits 0.
#[test]
fn exit_1_a_mistake_is_an_error_with_the_reason_and_no_verdict() {
    let dir = scratch("errors");
    let out = dir.to_str().unwrap();
    let file = exec_file(&dir);
    let good = format!("exec:{}", file.display());
    let cases: [(&[&str], &str); 5] = [
        (
            &["profile", "run", "no-such-scene", "--script", "read", "--tower", "1", "--out", out],
            "no-such-scene",
        ),
        (
            &["profile", "run", "world-box", "--script", "dance", "--out", out],
            "flythrough, read, bake or exec:<file>",
        ),
        (&["profile", "run", "world-box", "--script", "read", "--colour", "red", "--out", out], "--colour"),
        (
            &["profile", "run", "world-box", "--script", "exec:/no/such/file.cav", "--out", out],
            "/no/such/file.cav",
        ),
        (&["profile", "run", "world-box", "--script", "read", "--drain", "--out", out], "--drain is for"),
    ];
    for (args, reason) in cases {
        let o = cav(args);
        assert_eq!(o.status.code(), Some(1), "{args:?}: {}", stderr(&o));
        assert!(stderr(&o).contains(reason), "{args:?}: {}", stderr(&o));
        assert!(!stdout(&o).contains("PROFILE "), "{args:?}: no verdict on an error");
    }
    assert_eq!(cav(&["profile", "run", "world-box", "--script", &good, "--out", out]).status.code(), Some(0));
    let nothing = cav(&["profile"]);
    assert_eq!(nothing.status.code(), Some(1));
    let later = cav(&["profile", "compare"]);
    assert_eq!(later.status.code(), Some(1));
    assert!(stderr(&later).contains("compare needs --a"), "{}", stderr(&later));
}

/// **A hostile size is refused before anything runs (review of PR 381).** Criterion: `--size
/// 100000x100000` and `--max-frame-ms nan` exit 1 naming the option, with no output directory
/// written. Control: `--size 640x360` is accepted by the parser (the run then stops at the missing
/// scene, which is a different message).
#[test]
fn a_hostile_size_or_frame_limit_is_refused_at_the_binary() {
    let dir = scratch("hostile");
    let out = dir.join("never");
    let out = out.to_str().unwrap();
    for (flag, value) in
        [("--size", "100000x100000"), ("--size", "0x0"), ("--max-frame-ms", "nan"), ("--max-frame-ms", "-5")]
    {
        let o = cav(&["profile", "run", "world-box", "--script", "flythrough", flag, value, "--out", out]);
        assert_eq!(o.status.code(), Some(1), "{flag} {value}");
        assert!(stderr(&o).contains(flag), "{flag} {value}: {}", stderr(&o));
    }
    assert!(!std::path::Path::new(out).exists(), "nothing was run, so nothing was written");
    let ok = cav(&["profile", "run", "no-such-scene", "--script", "read", "--size", "640x360", "--out", out]);
    assert_eq!(ok.status.code(), Some(1));
    assert!(!stderr(&ok).contains("--size"), "{}", stderr(&ok));
}

/// **A script that fails keeps its trace (review of PR 381).** Criterion: a read of a scene that
/// does not exist exits 1, writes no `summary.json`, and leaves `trace.partial.json` (valid JSON
/// with a `traceEvents` array), named in the error. Control: the run that succeeds writes
/// `trace.json` and `summary.json` and no partial file.
#[test]
fn a_failed_script_leaves_a_partial_trace_and_no_summary() {
    let dir = scratch("partial");
    let out = dir.to_str().unwrap();
    let bad = cav(&["profile", "run", "no-such-scene", "--script", "read", "--tower", "1", "--out", out]);
    assert_eq!(bad.status.code(), Some(1));
    assert!(!dir.join("summary.json").exists());
    assert!(stderr(&bad).contains("trace.partial.json"), "{}", stderr(&bad));
    let text = std::fs::read_to_string(dir.join("trace.partial.json")).expect("the partial trace is kept");
    let trace: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert!(trace["traceEvents"].is_array());

    let good_dir = scratch("partial-control");
    let good = cav(&[
        "profile",
        "run",
        "world-box",
        "--script",
        "read",
        "--tower",
        "1",
        "--tolerance",
        "1e-2",
        "--out",
        good_dir.to_str().unwrap(),
    ]);
    assert_eq!(good.status.code(), Some(0), "{}", stderr(&good));
    assert!(good_dir.join("summary.json").exists() && good_dir.join("trace.json").exists());
    assert!(!good_dir.join("trace.partial.json").exists());
}

/// The schema printed by the binary is the committed file, and a summary from a different schema
/// version is refused by `show`. Control: the committed file is not empty.
#[test]
fn the_schema_command_prints_the_committed_file_and_show_refuses_another_version() {
    let committed = std::fs::read_to_string(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../docs/profile/schema-1.json"),
    )
    .unwrap()
    .replace("\r\n", "\n");
    assert!(committed.len() > 1000);
    assert_eq!(stdout(&cav(&["profile", "schema"])), committed);
    let dir = scratch("schema");
    let file = dir.join("summary.json");
    std::fs::write(&file, "{\"schema\": \"cav-profile/2\"}").unwrap();
    let o = cav(&["profile", "show", file.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(1));
    assert!(stderr(&o).contains("cav-profile/2") && stderr(&o).contains("cav-profile/1"));
}
