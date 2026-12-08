//! `cav profile`: run a script under the profiler and read what it found
//! (`docs/research/profiler.md` §6, `docs/extending/profiling.md`).
//!
//! * `cav profile run <scene> --script flythrough|read|bake|exec:<file> [options]` writes
//!   `trace.json` (Perfetto), `summary.json` (`cav-profile/1`) and `summary.txt` into `--out`, and
//!   prints a one-line verdict last; exit 0 ran, 2 an enforced budget was exceeded, 1 an error.
//! * `cav profile show <summary.json> [--top N] [--json] [--span <name>]` reads a summary back.
//! * `cav profile schema` prints the JSON Schema of `cav-profile/1` (the committed copy is
//!   `docs/profile/schema-1.json`).
//!
//! * `cav profile compare --a <cav> --b <cav> -- <run>` alternates two builds over pairs of the same
//!   run and judges them by one rule; `diff <a> <b>` applies the rule to runs already made;
//!   `calibrate` times a build against itself to find the machine's noise floor
//!   (`compare.rs`, `noise.rs`, `commands.rs`; `TASK-S25-40`).

pub mod analysis;
pub mod collect;
pub mod commands;
pub mod compare;
pub mod load;
pub mod model;
pub mod noise;
pub mod pairs;
pub mod run;
pub mod stats;
pub mod summary;
pub mod text;
pub mod trace;

#[cfg(test)]
mod compare_tests;
#[cfg(test)]
mod tests;

use crate::args::Args;
use model::Summary;

/// The usage text of `cav profile`.
pub const USAGE: &str = "\
  profile run <scene> --script flythrough|read|bake|exec:<file> [--frames 600] [--size 1280x720]
              [--speed 15] [--cache <dir>] [--read off|beside] [--drain] [--tower n] [--tolerance t]
              [--threads n] [--detail] [--budget-ms ms] [--budget-s s] [--out target/prof/run]
                                 run a script under the profiler: trace.json (Perfetto),
                                 summary.json (cav-profile/1) and summary.txt (40 lines) in --out; the
                                 last line is a one-line verdict. Exit 0 ran, 2 an enforced budget
                                 (--budget-ms for frames, --budget-s for the scripts that draw none)
                                 was exceeded, 1 an error
  profile show <summary.json> [--top 8] [--json] [--span <name>]
                                 a summary as text (or --json), or one span in full
  profile schema                 the JSON Schema of cav-profile/1";

/// Runs `cav profile …`; returns the process's exit code.
///
/// # Errors
/// A bad command line or a failed run: exit code 1, the message on stderr.
pub fn main(rest: &[String]) -> Result<i32, String> {
    let Some((sub, rest)) = rest.split_first() else {
        return Err(format!(
            "profile takes run, show, schema, compare, diff or calibrate:\n{USAGE}\n{}",
            commands::USAGE
        ));
    };
    match sub.as_str() {
        "run" => {
            let (asked, threads) = run::parse(rest)?;
            if let Some(count) = threads.filter(|c| std::env::var("CAV_THREADS").ok() != Some(c.to_string()))
            {
                return rerun_on(rest, count);
            }
            let summary = run::run(&asked)?;
            let text = text::render(&summary);
            // The verdict is the first line of the text and the last line printed.
            for line in text.lines().skip(1) {
                println!("{line}");
            }
            println!("{}", summary.verdict.text);
            Ok(summary.verdict.exit)
        }
        "show" => {
            show(rest)?;
            Ok(0)
        }
        "schema" => {
            Args::parse(rest, &[])?.finish(0)?;
            print!("{}", schema_text());
            Ok(0)
        }
        "compare" => commands::compare(rest),
        "diff" => commands::diff(rest),
        "calibrate" => commands::calibrate(rest),
        other => {
            Err(format!("`{other}` is not a profile command: run, show, schema, compare, diff or calibrate"))
        }
    }
}

/// The JSON Schema of [`Summary`] as the committed file holds it.
#[must_use]
pub fn schema_text() -> String {
    let schema = schemars::schema_for!(Summary);
    serde_json::to_string_pretty(&schema).unwrap_or_default() + "\n"
}

/// `--threads n`: the same command in a fresh process with `CAV_THREADS` set (the pool takes its
/// thread count from it once), its exit code passed on.
fn rerun_on(rest: &[String], count: usize) -> Result<i32, String> {
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut words: Vec<String> = Vec::new();
    let mut skip = false;
    for w in rest {
        if skip {
            skip = false;
        } else if w == "--threads" {
            skip = true;
        } else if !w.starts_with("--threads=") {
            words.push(w.clone());
        }
    }
    let status = std::process::Command::new(me)
        .args(["profile", "run"])
        .args(&words)
        .env("CAV_THREADS", count.to_string())
        .status()
        .map_err(|e| e.to_string())?;
    Ok(status.code().unwrap_or(1))
}

fn read_summary(file: &str) -> Result<Summary, String> {
    let text = std::fs::read_to_string(file).map_err(|e| format!("{file}: {e}"))?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{file}: {e}"))?;
    match value.get("schema").and_then(|s| s.as_str()) {
        Some(model::SCHEMA) => {}
        Some(other) => {
            return Err(format!("{file}: schema `{other}`, but this build reads `{}`", model::SCHEMA));
        }
        None => return Err(format!("{file}: not a profile summary (no `schema`)")),
    }
    serde_json::from_value(value).map_err(|e| format!("{file}: {e}"))
}

fn show(rest: &[String]) -> Result<(), String> {
    let mut args = Args::parse_with_flags(rest, &["top", "span"], &["json"])?;
    let json = args.flag("json");
    let top = args.option("top");
    let span = args.option("span");
    let [file]: [String; 1] = args.finish(1)?.try_into().map_err(|_| "show takes one summary.json")?;
    let mut summary = read_summary(&file)?;
    if let Some(n) = top {
        let n: usize = n.parse().map_err(|_| format!("--top {n}: a count"))?;
        summary.spans.truncate(n);
    }
    if let Some(name) = span {
        let text = text::render_span(&summary, &name)
            .ok_or_else(|| format!("no span `{name}` in {file}; the spans are {}", names(&summary)))?;
        print!("{text}");
    } else if json {
        println!("{}", serde_json::to_string_pretty(&summary).map_err(|e| e.to_string())?);
    } else {
        print!("{}", text::render(&summary));
    }
    Ok(())
}

fn names(s: &Summary) -> String {
    s.spans.iter().take(12).map(|x| x.name.as_str()).collect::<Vec<_>>().join(", ")
}
