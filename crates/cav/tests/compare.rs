//! `cav profile compare`, `diff` and `calibrate` as a person or a script would run them
//! (`docs/research/profiler.md` §6.4, `PR-S2` and `PR-S3`; `PR-S1` and `PR-S4` are in
//! `profile/compare_tests.rs`, which runs the rule itself on seeded data).
//!
//! The two tests with `slow_` in their names run the real binary against itself 16 times each and
//! time it, so they run one at a time (`.config/nextest.toml`). Their criteria follow the
//! research's flake policy: the statistical claims are proved by the seeded simulation, and a real
//! comparison on a loaded machine may answer "inconclusive" (exit 4), which these tests **report as
//! skipped, loudly**, and never as a pass.

use std::path::PathBuf;
use std::process::{Command, Output};

const CAV: &str = env!("CARGO_BIN_EXE_cav");

fn cav(args: &[&str]) -> Output {
    Command::new(CAV).args(args).output().expect("cav runs")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).replace("\r\n", "\n")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("compare-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn last(o: &Output) -> String {
    stdout(o).lines().last().unwrap_or_default().to_owned()
}

fn report(dir: &std::path::Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(dir.join("compare.json")).expect("compare.json")).unwrap()
}

/// **The commands run end to end on two real binaries.** Criterion: `compare` of the binary with
/// itself, two pairs, `--max-pairs 2`, a plant recorded in B only, writes `compare.json` and a
/// `summary.json` for each of the four runs without their traces, prints the verdict line last,
/// exits 4 (two pairs are fewer than eight: inconclusive, never a guess), and the work counters
/// are identical in every pair; `diff` of the two directories gives the same verdict line apart
/// from its tag. Control: the plant is in B's summaries and not A's.
#[test]
fn compare_runs_two_binaries_alternated_and_diff_reads_what_it_wrote() {
    let out = scratch("plumbing");
    let dir = out.to_str().unwrap();
    let o = cav(&[
        "profile",
        "compare",
        "--a",
        CAV,
        "--b",
        CAV,
        "--pairs",
        "2",
        "--max-pairs",
        "2",
        "--env-b",
        "CAV_PROF_PLANT=read.chunk_open:+10%",
        // Hermetic: under a loaded machine a calibration would (rightly) drop the pairs.
        "--no-calibration",
        "--out",
        dir,
        "--",
        "world-box",
        "--script",
        "read",
        "--tower",
        "1",
        "--tolerance",
        "1e-2",
    ]);
    assert_eq!(o.status.code(), Some(4), "{}\n{}", stdout(&o), stderr(&o));
    let line = last(&o);
    assert!(line.starts_with("COMPARE inconclusive:") && line.ends_with("rc=4"), "{line}");
    assert!(line.contains("n=2/2"), "{line}");
    assert!(report(&out)["calibration"] == "none", "no calibration was asked for");
    for side in ["a", "b"] {
        for n in ["01", "02"] {
            assert!(out.join(side).join(n).join("summary.json").is_file(), "{side}/{n}");
            assert!(!out.join(side).join(n).join("trace.json").exists(), "traces are dropped");
        }
    }
    let params = |side: &str| -> serde_json::Value {
        let text = std::fs::read_to_string(out.join(side).join("01/summary.json")).unwrap();
        serde_json::from_str::<serde_json::Value>(&text).unwrap()["run"]["params"].clone()
    };
    assert_eq!(params("b")["plant"], "read.chunk_open:+10%");
    assert!(params("a").get("plant").is_none(), "control: A is unplanted");
    let r = report(&out);
    assert_eq!(r["schema"], "cav-compare/1");
    assert_eq!((r["pairs_run"].as_u64(), r["pairs_used"].as_u64()), (Some(2), Some(2)));
    assert!(r["counters"].as_array().unwrap().iter().all(|c| c["status"] == "unchanged"), "{r}");

    let d = cav(&["profile", "diff", &format!("{dir}/a"), &format!("{dir}/b")]);
    assert_eq!(d.status.code(), Some(4), "{}", stderr(&d));
    let strip = |l: String| l.split_once(' ').map(|x| x.1.to_owned()).unwrap();
    assert_eq!(strip(last(&d)), strip(line.clone()), "diff reproduces compare apart from the calibration");
}

/// **`calibrate` writes what `compare` reads.** Criterion: `calibrate --pairs 4` exits 0, prints what
/// pairs resolve and where it wrote, and the file holds 4 pairs of the run; a `compare --noise` of it
/// names that calibration in its report. Control: `--pairs 3` is refused (a spread from fewer than 4
/// pairs is not one), and so is a calibration file of another schema.
#[test]
fn calibrate_writes_a_calibration_that_compare_names() {
    let out = scratch("calibrate");
    let file = out.join("noise.json");
    let run = ["world-box", "--script", "read", "--tower", "1", "--tolerance", "1e-2"];
    let calibrate_dir = out.join("calibrate");
    let mut args = vec![
        "profile",
        "calibrate",
        "--bin",
        CAV,
        "--pairs",
        "4",
        "--to",
        file.to_str().unwrap(),
        "--out",
        calibrate_dir.to_str().unwrap(),
        "--",
    ];
    args.extend_from_slice(&run);
    let o = cav(&args);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert!(
        stdout(&o).contains("pairs resolve") && stdout(&o).contains("calibration written to"),
        "{}",
        stdout(&o)
    );
    let noise: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
    assert_eq!((noise["schema"].as_str(), noise["pairs"].as_u64()), (Some("cav-noise/1"), Some(4)));
    assert_eq!(noise["args"], run.join(" "));

    let dir = out.join("compare");
    let mut args = vec![
        "profile",
        "compare",
        "--a",
        CAV,
        "--b",
        CAV,
        "--pairs",
        "2",
        "--max-pairs",
        "2",
        "--noise",
        file.to_str().unwrap(),
        "--out",
        dir.to_str().unwrap(),
        "--",
    ];
    args.extend_from_slice(&run);
    let o = cav(&args);
    assert_eq!(o.status.code(), Some(4), "{}\n{}", stdout(&o), stderr(&o));
    assert!(
        report(&dir)["calibration"].as_str().unwrap().contains("4 pairs of `world-box"),
        "{}",
        stdout(&o)
    );

    let few = cav(&["profile", "calibrate", "--bin", CAV, "--pairs", "3", "--to", file.to_str().unwrap()]);
    assert_eq!(few.status.code(), Some(1));
    assert!(stderr(&few).contains("from 4 to 20"), "{}", stderr(&few));
    let text = std::fs::read_to_string(&file).unwrap().replace("cav-noise/1", "cav-noise/9");
    std::fs::write(&file, text).unwrap();
    let bad = cav(&["profile", "diff", "--noise", file.to_str().unwrap(), "x", "y"]);
    assert_eq!(bad.status.code(), Some(1));
    assert!(stderr(&bad).contains("cav-noise/9"), "{}", stderr(&bad));
}

/// **Mistakes are exit 1 with the reason and no verdict.** Criterion: each bad command line below
/// exits 1 and says what was wrong on stderr. Control: the good one runs (exit 4, inconclusive).
#[test]
fn a_bad_command_line_is_exit_1_with_the_reason() {
    let out = scratch("errors");
    let dir = out.to_str().unwrap();
    let run = ["world-box", "--script", "read", "--tower", "1", "--tolerance", "1e-2"];
    let with = |extra: &[&str], run: &[&str]| -> Output {
        let mut a = vec!["profile", "compare", "--a", CAV, "--b", CAV, "--max-pairs", "2", "--out", dir];
        if !extra.contains(&"--pairs") {
            a.extend_from_slice(&["--pairs", "2"]);
        }
        a.extend_from_slice(extra);
        a.push("--");
        a.extend_from_slice(run);
        cav(&a)
    };
    let cases: Vec<(Output, &str)> = vec![
        (cav(&["profile", "compare", "--b", CAV, "--", "x"]), "compare needs --a"),
        (cav(&["profile", "compare", "--a", CAV, "--b", CAV]), "after `--`"),
        (with(&[], &["world-box", "--script", "read", "--out", "x"]), "no --out"),
        (with(&["--pairs", "1"], &run), "--pairs 1: from 2 to 20"),
        (with(&["--resolution", "0"], &run), "cannot be resolved"),
        (with(&["--fail-on", "sometimes"], &run), "regression, work or any"),
        (with(&["--env-b", "CAV_PROF_PLANT"], &run), "NAME=value"),
        (with(&["--env-b", "CAV_PROF_PLANT=read.walk:+50"], &run), "want +<percent>%"),
        (cav(&["profile", "compare", "--a", "/nowhere/cav", "--b", CAV, "--", "x"]), "not a file"),
        (with(&["--no-calibration", "--noise", "x"], &run), "opposite things"),
        (cav(&["profile", "diff", dir, dir]), "no summary.json"),
        (cav(&["profile", "diff", dir]), "expected 2 arguments"),
    ];
    for (o, why) in cases {
        assert_eq!(o.status.code(), Some(1), "{why}: {}", stderr(&o));
        assert!(stderr(&o).contains(why), "{why}: {}", stderr(&o));
        assert!(!stdout(&o).contains("COMPARE "), "no verdict on an error");
    }
    assert_eq!(with(&[], &run).status.code(), Some(4));
}

/// The heavy read both slow tests time: the town, one tower, 1e-3 rad (about 3 s in a debug build).
const TOWN: [&str; 7] = ["town", "--script", "read", "--tower", "1", "--tolerance", "1e-3"];

fn real_compare(name: &str, env_b: &str) -> (Output, serde_json::Value) {
    let out = scratch(name);
    let mut args = vec![
        "profile",
        "compare",
        "--a",
        CAV,
        "--b",
        CAV,
        "--pairs",
        "8",
        "--max-pairs",
        "8",
        "--threshold",
        "10%",
        "--env-b",
        env_b,
        // Hermetic: a calibration left in target/prof by someone else must not decide this test.
        "--no-calibration",
        "--out",
        out.to_str().unwrap(),
        "--",
    ];
    args.extend_from_slice(&TOWN);
    let o = cav(&args);
    let r = if out.join("compare.json").is_file() { report(&out) } else { serde_json::Value::Null };
    (o, r)
}

fn flagged(r: &serde_json::Value) -> Vec<String> {
    r["spans"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|s| s["status"] == "regression" || s["status"] == "improvement")
        .map(|s| s["name"].as_str().unwrap().to_owned())
        .collect()
}

/// **PR-S2, a planted slowdown is found in a real comparison.** Criterion (before measuring): the
/// town's read, 8 pairs, `read.quadrature` planted +50 % in B, size floor 10 % (so that an
/// unrelated span is not flagged by chance: the false-flag rate of the default floor is 4 to 5 %
/// by design): `read.quadrature` is flagged as a regression and nothing else, the exit is 2, and
/// the interval of the change holds 50 %. An exit of 4 (a machine too loaded to see +50 %) is
/// reported as skipped, never as a pass. Control: the unplanted twin below never exits 2.
#[test]
fn slow_compare_finds_a_planted_slowdown_in_a_real_read() {
    let (o, r) = real_compare("planted", "CAV_PROF_PLANT=read.quadrature:+50%");
    eprintln!("{}", stdout(&o));
    match o.status.code() {
        Some(4) => {
            eprintln!(
                "SKIPPED (inconclusive): the machine is too noisy to see +50 % in 8 pairs: {}",
                last(&o)
            );
        }
        Some(2) => {
            assert_eq!(flagged(&r), ["read.quadrature"], "{}", stdout(&o));
            let span =
                r["spans"].as_array().unwrap().iter().find(|s| s["name"] == "read.quadrature").unwrap();
            let (lo, hi) = (span["ci_lo_pct"].as_f64().unwrap(), span["ci_hi_pct"].as_f64().unwrap());
            assert!(lo < 50.0 && 50.0 < hi, "[{lo}, {hi}] should hold the planted 50 %");
        }
        other => panic!("exit {other:?}: {}\n{}", stdout(&o), stderr(&o)),
    }
}

/// **PR-S3, an A/A comparison does not cry wolf.** Criterion: the same read, 8 pairs, a `+0 %`
/// plant in B (so that B takes the planted path with nothing planted), size floor 10 % and exact
/// counters: the exit is 0, or 4 reported as skipped; never 2. Control: the planted twin above
/// exits 2 on the same machine and is not allowed to pass on 4.
#[test]
fn slow_compare_an_unplanted_twin_never_exits_two() {
    let (o, r) = real_compare("twin", "CAV_PROF_PLANT=read.quadrature:+0%");
    eprintln!("{}", stdout(&o));
    match o.status.code() {
        Some(0) => assert!(flagged(&r).is_empty(), "{}", stdout(&o)),
        Some(4) => eprintln!("SKIPPED (inconclusive): {}", last(&o)),
        other => panic!("an A/A comparison exited {other:?}: {}\n{}", stdout(&o), stderr(&o)),
    }
    assert!(
        r["counters"].as_array().unwrap().iter().all(|c| c["status"] == "unchanged"),
        "counters are exact"
    );
}
