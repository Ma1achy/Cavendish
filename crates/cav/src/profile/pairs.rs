//! Running two builds in alternation: the processes behind `cav profile compare` and `calibrate`.
//!
//! One run is `<binary> profile run <the run's arguments> --out <dir>`; the pair `i` is A then B
//! when `i` is even and B then A when it is odd (`docs/research/profiler.md` §6.4: so slow drift
//! falls on both). A run's `trace.json` is dropped once its summary is read (a comparison of 24
//! runs would otherwise leave gigabytes), unless the caller keeps them.

use std::path::{Path, PathBuf};
use std::process::Command;

use super::model::Summary;

/// One side of a comparison: a binary and the environment it runs under.
#[derive(Clone, Debug)]
pub struct Side {
    /// The `cav` binary.
    pub bin: PathBuf,
    /// Environment variables set for its runs (`CAV_PROF_PLANT=read.walk:+50%`).
    pub env: Vec<(String, String)>,
}

/// What to run, and where it goes.
#[derive(Clone, Debug)]
pub struct Job {
    /// Build A.
    pub a: Side,
    /// Build B.
    pub b: Side,
    /// The arguments of `cav profile run`, without `--out`.
    pub run_args: Vec<String>,
    /// The directory holding `a/NN/` and `b/NN/`.
    pub out: PathBuf,
    /// Whether to keep each run's `trace.json`.
    pub keep_traces: bool,
}

/// Parses `K=V,K=V` (the `--env-a` and `--env-b` options) into pairs.
///
/// # Errors
/// An entry with no `=` or an empty name.
pub fn parse_env(spec: &str) -> Result<Vec<(String, String)>, String> {
    spec.split(',')
        .filter(|e| !e.is_empty())
        .map(|e| {
            let (k, v) = e.split_once('=').ok_or_else(|| format!("`{e}`: want NAME=value"))?;
            if k.is_empty() {
                return Err(format!("`{e}`: the name is empty"));
            }
            Ok((k.to_owned(), v.to_owned()))
        })
        .collect()
}

/// Runs one profile and reads its summary.
///
/// # Errors
/// The process cannot start, exits with anything but 0 or 2 (2 is a budget the run was given
/// itself; its summary is still good), or leaves no readable summary.
pub fn run_one(side: &Side, run_args: &[String], dir: &Path, keep_trace: bool) -> Result<Summary, String> {
    let _ = std::fs::remove_dir_all(dir);
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let mut command = Command::new(&side.bin);
    command.args(["profile", "run"]).args(run_args).arg("--out").arg(dir);
    for (k, v) in &side.env {
        command.env(k, v);
    }
    let output = command.output().map_err(|e| format!("{}: {e}", side.bin.display()))?;
    match output.status.code() {
        Some(0 | 2) => {}
        other => {
            return Err(format!(
                "{} profile run {}: exit {}: {}",
                side.bin.display(),
                run_args.join(" "),
                other.map_or_else(|| "none".to_owned(), |c| c.to_string()),
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
    }
    let summary = super::read_summary(&dir.join("summary.json").to_string_lossy())?;
    if !keep_trace {
        let _ = std::fs::remove_file(dir.join("trace.json"));
    }
    Ok(summary)
}

/// One of the two builds in a pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Which {
    /// The first build (`--a`).
    A,
    /// The second build (`--b`).
    B,
}

/// The order pair `i` (from 0) runs its two builds in: A then B for even `i`, B then A for odd,
/// so that slow drift (thermal, boost clocks, another process) falls on both builds alike.
#[must_use]
pub fn pair_order(i: usize) -> [Which; 2] {
    if i.is_multiple_of(2) { [Which::A, Which::B] } else { [Which::B, Which::A] }
}

/// Runs pair `i` by calling `run` for each build in [`pair_order`]; returns `(A's, B's)` whatever
/// the order they ran in.
///
/// # Errors
/// Either run failed.
pub fn run_pair_with(
    i: usize,
    run: &mut dyn FnMut(Which) -> Result<Summary, String>,
) -> Result<(Summary, Summary), String> {
    let [first, _] = pair_order(i);
    let one = run(first)?;
    let other = run(if first == Which::A { Which::B } else { Which::A })?;
    Ok(if first == Which::A { (one, other) } else { (other, one) })
}

/// Runs pair `i` (from 0): A then B for even `i`, B then A for odd.
///
/// # Errors
/// Either run failed ([`run_one`]).
pub fn run_pair(job: &Job, i: usize) -> Result<(Summary, Summary), String> {
    let dir = |side: &str| job.out.join(side).join(format!("{:02}", i + 1));
    run_pair_with(i, &mut |which| match which {
        Which::A => run_one(&job.a, &job.run_args, &dir("a"), job.keep_traces),
        Which::B => run_one(&job.b, &job.run_args, &dir("b"), job.keep_traces),
    })
}

/// Clears the two directories a comparison writes into (`a` and `b` under `out`), so that a
/// summary left by an earlier comparison is never read as this one's.
///
/// # Errors
/// A directory that cannot be removed.
pub fn clear(out: &Path) -> Result<(), String> {
    for side in ["a", "b"] {
        let dir = out.join(side);
        if dir.exists() {
            std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
    }
    Ok(())
}
