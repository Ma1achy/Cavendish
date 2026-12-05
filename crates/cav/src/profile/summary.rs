//! Puts a run's pieces together into the [`Summary`], and writes the one-line verdict with its
//! exit code (`docs/research/profiler.md` §6.1).
//!
//! **Exit codes, written so that `set -e` scripts behave**: `0` means nothing to stop for,
//! whatever the verdict word says; `2` means an *enforced* budget was exceeded; `1` is an error
//! (bad arguments, a scene that does not load) and writes no summary. A frame budget is enforced
//! only when `--budget-ms` is given, and is exceeded when more than 1 % of the frames are over it
//! (the 99th percentile is over the budget); a wall budget (`--budget-s`, for the scripts that draw
//! no frames) when the script took longer.

use std::collections::BTreeMap;

use cav_prof::scripts::ScriptMode;

use super::analysis::{Capture, Settings, analyse};
use super::model::{Build, GpuInfo, Host, Load, Run, SCHEMA, Summary, TraceInfo, Verdict};

/// The frame budget when none is asked for: 60 frames a second.
pub const DEFAULT_BUDGET_MS: f64 = 1000.0 / 60.0;

/// The share of frames over an enforced budget above which the run exits 2.
pub const BUDGET_OVERRUN_FRACTION: f64 = 0.01;

/// What a run knows about itself, apart from what it captured.
#[derive(Clone, Debug)]
pub struct RunInfo {
    /// The command line.
    pub command: String,
    /// The scene.
    pub scene: String,
    /// The script.
    pub script: ScriptMode,
    /// Its parameters.
    pub params: BTreeMap<String, String>,
    /// When it started, seconds since the Unix epoch.
    pub started_unix_s: u64,
    /// Its wall time, seconds.
    pub wall_s: f64,
    /// Threads the read's pool used.
    pub threads_used: u32,
    /// `--budget-ms`, enforced when given.
    pub budget_ms: Option<f64>,
    /// `--budget-s`, the wall budget of the frameless scripts, enforced when given.
    pub budget_s: Option<f64>,
    /// The binary.
    pub build: Build,
    /// The processor's name.
    pub cpu: String,
    /// Logical cores.
    pub cores: u32,
    /// The graphics adapter, for a frame script.
    pub gpu: Option<GpuInfo>,
    /// The load around the run.
    pub load: Load,
    /// The trace file's outcome.
    pub trace: TraceInfo,
}

/// Builds the summary of a run.
#[must_use]
pub fn build_summary(cap: &Capture, info: &RunInfo) -> Summary {
    let settings = Settings {
        script: info.script,
        threads_used: info.threads_used,
        budget_ms: info.budget_ms.unwrap_or(DEFAULT_BUDGET_MS),
        budget_enforced: info.budget_ms.is_some(),
    };
    let a = analyse(cap, &settings);
    let mut params = info.params.clone();
    if let Some(s) = info.budget_s {
        params.insert("budget_s".into(), format!("{s}"));
    }
    let mut summary = Summary {
        schema: SCHEMA.to_owned(),
        build: info.build.clone(),
        host: Host {
            cpu: info.cpu.clone(),
            cores: info.cores,
            threads_used: info.threads_used,
            gpu: info.gpu.clone(),
            load: info.load.clone(),
        },
        run: Run {
            command: info.command.clone(),
            scene: info.scene.clone(),
            script: info.script.as_str().to_owned(),
            params,
            tags: cap.tags.clone(),
            started_unix_s: info.started_unix_s,
            wall_s: info.wall_s,
        },
        frames: a.frames,
        spans: a.spans,
        counters: a.counters,
        gauges: a.gauges,
        trace: info.trace.clone(),
        hotspots: a.hotspots,
        slow_frames: a.slow_frames,
        verdict: Verdict { text: String::new(), word: String::new(), exit: 0 },
    };
    summary.verdict = verdict_of(&summary, info.budget_s);
    summary
}

/// The verdict of a finished summary.
#[must_use]
pub fn verdict_of(s: &Summary, budget_s: Option<f64>) -> Verdict {
    let f = &s.frames;
    let exceeded = if f.n > 0 {
        f.budget_enforced && f.over_budget.fraction > BUDGET_OVERRUN_FRACTION
    } else {
        budget_s.is_some_and(|b| s.run.wall_s > b)
    };
    let (word, exit) = if exceeded { ("over-budget", 2) } else { ("ok", 0) };
    let top = s.spans.first().map_or_else(String::new, |t| format!(" top={}:{:.0}%self", t.name, t.self_pct));
    let body = if f.n > 0 {
        format!(
            "frames={} p50={:.2}ms p99={:.1}ms budget={:.1}ms({}) over={}({:.1}%) bound={}{top}",
            f.n,
            f.p50_ms,
            f.p99_ms,
            f.budget_ms,
            if f.budget_enforced { "enforced" } else { "info" },
            f.over_budget.n,
            100.0 * f.over_budget.fraction,
            f.bound
        )
    } else {
        let budget = budget_s.map_or_else(String::new, |b| format!(" budget={b}s(enforced)"));
        format!("wall={:.2}s{budget}{top}", s.run.wall_s)
    };
    Verdict {
        text: format!("PROFILE {word} scene={} script={} {body} rc={exit}", s.run.scene, s.run.script),
        word: word.to_owned(),
        exit,
    }
}
