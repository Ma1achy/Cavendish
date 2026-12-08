//! The command lines of `cav profile compare`, `diff` and `calibrate`: arguments in, the
//! comparison of `compare.rs` out, and the files written (`docs/extending/profiling.md`).

use std::path::PathBuf;

use super::compare::{self, FailOn, Report, Rule};
use super::noise::{self, Noise};
use super::pairs::{self, Job, Side};
use crate::args::Args;

/// The usage text of the three commands.
pub const USAGE: &str = "\
  profile compare --a <cav> --b <cav> [--pairs 12] [--max-pairs 20] [--resolution 5%] [--threshold 2%]
                  [--fail-on regression|work|any] [--noise target/prof/noise.json] [--env-a K=V,..]
                  [--env-b K=V,..] [--no-calibration] [--keep-traces] [--out target/prof/compare]
                  -- <the run's arguments>
                                 alternates two binaries over pairs of the same run (fewer than 8 usable pairs can only be
                                 inconclusive for time; counters still speak) (A,B then B,A, ..),
                                 adds four pairs at a time while the hottest spans' resolution is worse
                                 than --resolution, and judges by one rule (paired t on log ratios,
                                 Benjamini-Hochberg over at most 20 spans, a size floor); writes
                                 compare.json and each run's summary under --out. Exit 0 nothing to stop
                                 for, 2 a span slower or a work counter up, 4 inconclusive, 3 (only with
                                 --fail-on any) an improvement, 1 an error
  profile diff <a> <b> [--threshold 2%] [--resolution 5%] [--fail-on regression|work|any]
               [--noise <file>] [--json]
                                 the same rule over runs already made: each side is a summary.json, a
                                 run's directory or a directory of runs (in pair order, as compare writes
                                 them under <out>/a and <out>/b)
  profile calibrate [--bin <cav>] [--pairs 10] [--to target/prof/noise.json] [--out target/prof/calibrate]
                    [-- <the run's arguments>]
                                 A against A: this machine's noise floor, load and canary, stored for
                                 compare (default run: world-box --script read --tower 1 --tolerance 1e-2)";

/// The run `calibrate` times when none is given: small, deterministic and frame-less.
const CALIBRATE_RUN: [&str; 7] = ["world-box", "--script", "read", "--tower", "1", "--tolerance", "1e-2"];

/// A percentage given as `5%` or `5`: the fraction (0.05).
fn percent(name: &str, text: &str) -> Result<f64, String> {
    let n: f64 = text
        .strip_suffix('%')
        .unwrap_or(text)
        .parse()
        .map_err(|_| format!("--{name} {text}: a percentage such as 5%"))?;
    if !(n.is_finite() && (0.0..1000.0).contains(&n)) {
        return Err(format!("--{name} {text}: a percentage from 0 to 1000"));
    }
    Ok(n / 100.0)
}

fn count(
    args: &mut Args,
    name: &str,
    default: usize,
    range: std::ops::RangeInclusive<usize>,
) -> Result<usize, String> {
    let Some(text) = args.option(name) else { return Ok(default) };
    let n: usize = text.parse().map_err(|_| format!("--{name} {text}: a count"))?;
    if !range.contains(&n) {
        return Err(format!("--{name} {n}: from {} to {}", range.start(), range.end()));
    }
    Ok(n)
}

/// Splits `words` at the first `--`: before, the command's own; after, the run's arguments.
fn split_run(words: &[String]) -> (&[String], &[String]) {
    words.iter().position(|w| w == "--").map_or((words, &[][..]), |at| (&words[..at], &words[at + 1..]))
}

fn rule_from(args: &mut Args) -> Result<Rule, String> {
    let mut rule = Rule::default();
    if let Some(t) = args.option("threshold") {
        rule.threshold = percent("threshold", &t)?;
    }
    if let Some(t) = args.option("resolution") {
        rule.resolution = percent("resolution", &t)?;
        if rule.resolution == 0.0 {
            return Err("--resolution 0: a change of nothing cannot be resolved".into());
        }
    }
    Ok(rule)
}

fn fail_on(args: &mut Args) -> Result<FailOn, String> {
    args.option("fail-on").map_or(Ok(FailOn::Regression), |s| FailOn::parse(&s))
}

/// The calibration `--noise` names, or the default file when it is there.
fn noise_for(args: &mut Args, explicit_only: bool) -> Result<Option<Noise>, String> {
    match args.option("noise") {
        Some(file) => Noise::read(&file).map(Some),
        None if explicit_only => Ok(None),
        None => Ok(std::path::Path::new(noise::DEFAULT_FILE)
            .is_file()
            .then(|| Noise::read(noise::DEFAULT_FILE))
            .transpose()?),
    }
}

fn write_report(dir: &std::path::Path, report: &Report) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let file = dir.join("compare.json");
    let text = serde_json::to_string_pretty(report).map_err(|e| e.to_string())?;
    std::fs::write(&file, text + "\n").map_err(|e| format!("{}: {e}", file.display()))
}

/// `cav profile compare`: returns the exit code.
///
/// # Errors
/// A bad command line, a run that fails (exit 1).
pub fn compare(rest: &[String]) -> Result<i32, String> {
    let (own, run_args) = split_run(rest);
    let mut args = Args::parse_with_flags(
        own,
        &[
            "a",
            "b",
            "pairs",
            "max-pairs",
            "resolution",
            "threshold",
            "fail-on",
            "noise",
            "env-a",
            "env-b",
            "out",
        ],
        &["keep-traces", "no-calibration"],
    )?;
    let keep_traces = args.flag("keep-traces");
    let no_calibration = args.flag("no-calibration");
    let a = args.option("a").ok_or("compare needs --a <cav binary>")?;
    let b = args.option("b").ok_or("compare needs --b <cav binary>")?;
    let pairs_asked = count(&mut args, "pairs", 12, 2..=20)?;
    let max_pairs = count(&mut args, "max-pairs", 20, 2..=20)?.max(pairs_asked);
    let rule = rule_from(&mut args)?;
    let fail = fail_on(&mut args)?;
    let noise = if no_calibration && args.option("noise").is_none() {
        None
    } else if no_calibration {
        return Err("--no-calibration and --noise say opposite things".into());
    } else {
        noise_for(&mut args, false)?
    };
    let env_a = args.option("env-a").map(|s| pairs::parse_env(&s)).transpose()?.unwrap_or_default();
    let env_b = args.option("env-b").map(|s| pairs::parse_env(&s)).transpose()?.unwrap_or_default();
    let out = PathBuf::from(args.option("out").unwrap_or_else(|| "target/prof/compare".to_owned()));
    args.finish(0)?;
    if run_args.is_empty() {
        return Err("compare needs the run's arguments after `--`, e.g. `-- world-box --script read`".into());
    }
    if run_args.iter().any(|w| w == "--out" || w.starts_with("--out=")) {
        return Err("the run's arguments take no --out: compare puts each run under its own --out".into());
    }
    for bin in [&a, &b] {
        if !std::path::Path::new(bin).is_file() {
            return Err(format!("{bin}: not a file"));
        }
    }
    let job = Job {
        a: Side { bin: PathBuf::from(a), env: env_a },
        b: Side { bin: PathBuf::from(b), env: env_b },
        run_args: run_args.to_vec(),
        out: out.clone(),
        keep_traces,
    };
    pairs::clear(&out)?;
    match &noise {
        Some(n) => {
            let said = n.predicted_mde_pct(pairs_asked, &rule).map_or_else(
                || "no prediction".to_owned(),
                |m| format!("{pairs_asked} pairs should resolve about {m:.1}%"),
            );
            eprintln!("calibration {}: {said}", n.describe());
        }
        None => eprintln!(
            "no calibration ({}): pairs cannot be dropped for load; run `cav profile calibrate`",
            noise::DEFAULT_FILE
        ),
    }
    let mut done: Vec<(super::model::Summary, super::model::Summary)> = Vec::new();
    let mut target = pairs_asked;
    let report = loop {
        while done.len() < target {
            let i = done.len();
            let pair = pairs::run_pair(&job, i)?;
            eprintln!("pair {}/{target}: A {:.2} s, B {:.2} s", i + 1, pair.0.run.wall_s, pair.1.run.wall_s);
            done.push(pair);
        }
        let report = compare::analyse("compare", &done, noise.as_ref(), &rule, fail);
        if compare::wants_more_pairs(&report, max_pairs) {
            target = (done.len() + 4).min(max_pairs);
            eprintln!(
                "resolution not reached ({}): four more pairs",
                report.mde_pct.map_or_else(|| "?".to_owned(), |m| format!("{m:.1}%"))
            );
            continue;
        }
        break report;
    };
    write_report(&out, &report)?;
    print!("{}", compare::render(&report));
    Ok(report.verdict.exit)
}

/// `cav profile diff`: returns the exit code.
///
/// # Errors
/// A bad command line, a side with no summary, sides that are not the same work (exit 1).
pub fn diff(rest: &[String]) -> Result<i32, String> {
    let mut args = Args::parse_with_flags(rest, &["threshold", "resolution", "fail-on", "noise"], &["json"])?;
    let json = args.flag("json");
    let rule = rule_from(&mut args)?;
    let fail = fail_on(&mut args)?;
    // A diff reads only a calibration it is told to: its answer must not depend on a file in
    // `target/` that the reader of the command line cannot see.
    let noise = noise_for(&mut args, true)?;
    let [a, b]: [String; 2] = args.finish(2)?.try_into().map_err(|_| "diff takes two paths")?;
    let pairs = compare::pair_up(compare::read_side(&a)?, compare::read_side(&b)?)?;
    let report = compare::analyse("diff", &pairs, noise.as_ref(), &rule, fail);
    if json {
        println!("{}", serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?);
        println!("{}", report.verdict.text);
    } else {
        print!("{}", compare::render(&report));
    }
    Ok(report.verdict.exit)
}

/// `cav profile calibrate`: returns the exit code (0 when it ran).
///
/// # Errors
/// A bad command line, a run that fails (exit 1).
pub fn calibrate(rest: &[String]) -> Result<i32, String> {
    let (own, run_args) = split_run(rest);
    let mut args = Args::parse(own, &["bin", "pairs", "to", "out"])?;
    let bin = match args.option("bin") {
        Some(b) => PathBuf::from(b),
        None => std::env::current_exe().map_err(|e| e.to_string())?,
    };
    let pairs_asked = count(&mut args, "pairs", 10, 4..=20)?;
    let to = args.option("to").unwrap_or_else(|| noise::DEFAULT_FILE.to_owned());
    let out = PathBuf::from(args.option("out").unwrap_or_else(|| "target/prof/calibrate".to_owned()));
    args.finish(0)?;
    let run_args: Vec<String> = if run_args.is_empty() {
        CALIBRATE_RUN.iter().map(|s| (*s).to_owned()).collect()
    } else {
        run_args.to_vec()
    };
    let side = Side { bin, env: Vec::new() };
    let job =
        Job { a: side.clone(), b: side, run_args: run_args.clone(), out: out.clone(), keep_traces: false };
    pairs::clear(&out)?;
    let mut done = Vec::new();
    for i in 0..pairs_asked {
        let pair = pairs::run_pair(&job, i)?;
        eprintln!("pair {}/{pairs_asked}: {:.2} s, {:.2} s", i + 1, pair.0.run.wall_s, pair.1.run.wall_s);
        done.push(pair);
    }
    let rule = Rule::default();
    let noise = Noise::from_pairs(&run_args.join(" "), &done, &rule);
    noise.write(&to)?;
    let report = compare::analyse("calibrate", &done, None, &rule, FailOn::Regression);
    print!("{}", noise::render(&noise, &report, &rule));
    println!("calibration written to {to}");
    Ok(0)
}
