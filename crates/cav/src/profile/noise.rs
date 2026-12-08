//! `cav profile calibrate`: this machine's noise floor and load baseline
//! (`docs/research/profiler.md` §6.4).
//!
//! A calibration is an A/A comparison: one binary against itself over alternated pairs. What it
//! stores (`target/prof/noise.json`, schema `cav-noise/1`) is what a later `compare` needs before
//! it starts and while it judges:
//!
//! * the spread of each span's log ratio between two identical runs, so that `compare` can say what
//!   a given number of pairs will resolve ("at 12 pairs this machine sees 4.6 %") and so that a run
//!   on a loaded machine prints a larger number and does not pretend;
//! * the background load's median, and the canary's mean and spread, against which a pair that ran
//!   on a busier or a slower machine is dropped.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::compare::{self, FailOn, Report, Rule};
use super::model::Summary;
use super::stats;

/// The calibration file's schema version string.
pub const SCHEMA: &str = "cav-noise/1";

/// Where `calibrate` writes and `compare` looks by default.
pub const DEFAULT_FILE: &str = "target/prof/noise.json";

/// One span's spread between identical runs.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NoiseSpan {
    /// The span's name.
    pub name: String,
    /// Its share of the run's self time, percent.
    pub share_pct: f64,
    /// Mean self time per frame (per run for frameless scripts), milliseconds.
    pub ms: f64,
    /// The standard deviation of the pairs' log ratio between two identical runs, percent.
    pub sd_pct: f64,
}

/// A machine's noise floor and load baseline.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Noise {
    /// Always [`SCHEMA`].
    pub schema: String,
    /// The run's arguments (`<scene> --script …`) the calibration timed.
    pub args: String,
    /// The processor's name.
    pub cpu: String,
    /// Pairs run.
    pub pairs: usize,
    /// When it was made, seconds since the Unix epoch.
    pub created_unix_s: u64,
    /// The median of the runs' mean background load (0 to 1), when the platform says.
    pub load_median: Option<f64>,
    /// The largest of them.
    pub load_max: Option<f64>,
    /// The mean canary time over all runs, milliseconds.
    pub canary_ms: f64,
    /// The canary's sample standard deviation over all runs, milliseconds.
    pub canary_sd_ms: f64,
    /// Each span's spread, hottest first.
    pub spans: Vec<NoiseSpan>,
    /// Spans flagged by the rule in this A/A comparison (expected: none, or one run in twenty).
    pub false_flags: usize,
}

impl Noise {
    /// Builds a calibration from the A/A pairs (the same binary twice per pair).
    #[must_use]
    pub fn from_pairs(args: &str, pairs: &[(Summary, Summary)], rule: &Rule) -> Self {
        let report = compare::analyse("calibrate", pairs, None, rule, FailOn::Regression);
        let runs: Vec<&Summary> = pairs.iter().flat_map(|(a, b)| [a, b]).collect();
        let canaries: Vec<f64> =
            runs.iter().map(|s| 0.5 * (s.host.load.canary_ms + s.host.load.canary_after_ms)).collect();
        let loads: Vec<f64> = runs.iter().filter_map(|s| s.host.load.during_mean).collect();
        let (canary_ms, canary_sd_ms) = if canaries.len() >= 2 {
            stats::mean_sd(&canaries)
        } else {
            (canaries.first().copied().unwrap_or(0.0), 0.0)
        };
        Self {
            schema: SCHEMA.to_owned(),
            args: args.to_owned(),
            cpu: runs.first().map(|s| s.host.cpu.clone()).unwrap_or_default(),
            pairs: pairs.len(),
            created_unix_s: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            load_median: (!loads.is_empty()).then(|| stats::median(&loads)),
            load_max: loads.iter().copied().reduce(f64::max),
            canary_ms,
            canary_sd_ms,
            spans: report
                .spans
                .iter()
                .map(|s| NoiseSpan {
                    name: s.name.clone(),
                    share_pct: s.share_pct,
                    ms: s.a_ms,
                    sd_pct: s.sd_pct,
                })
                .collect(),
            false_flags: report
                .spans
                .iter()
                .filter(|s| {
                    s.status == compare::Status::Regression || s.status == compare::Status::Improvement
                })
                .count(),
        }
    }

    /// One line: what the calibration was.
    #[must_use]
    pub fn describe(&self) -> String {
        format!(
            "{} pairs of `{}`, load median {}, canary {:.2} ± {:.2} ms",
            self.pairs,
            self.args,
            self.load_median.map_or_else(|| "?".to_owned(), |l| format!("{:.0} %", 100.0 * l)),
            self.canary_ms,
            self.canary_sd_ms
        )
    }

    /// What `pairs` pairs would resolve on this machine: the largest minimum detectable effect, as
    /// a percentage, among the three hottest spans (the rule's own formula with the spread this
    /// calibration saw). `None` when the calibration has no spans or fewer than two pairs are asked.
    #[must_use]
    pub fn predicted_mde_pct(&self, pairs: usize, rule: &Rule) -> Option<f64> {
        if pairs < 2 || self.spans.is_empty() {
            return None;
        }
        let m = self.spans.len().min(rule.max_spans) as f64;
        let df = (pairs - 1) as f64;
        let k = stats::t_quantile(1.0 - rule.alpha / (2.0 * m), df) + stats::t_quantile(0.9, df);
        self.spans
            .iter()
            .take(3)
            .map(|s| 100.0 * ((k * (s.sd_pct / 100.0) / (pairs as f64).sqrt()).exp() - 1.0))
            .reduce(f64::max)
    }

    /// Reads a calibration file.
    ///
    /// # Errors
    /// The file is not there, is not JSON of this shape, or is another schema version.
    pub fn read(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let noise: Self = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        if noise.schema != SCHEMA {
            return Err(format!("{path}: schema `{}`, but this build reads `{SCHEMA}`", noise.schema));
        }
        Ok(noise)
    }

    /// Writes the calibration, making the directory.
    ///
    /// # Errors
    /// The file cannot be written.
    pub fn write(&self, path: &str) -> Result<(), String> {
        if let Some(dir) = std::path::Path::new(path).parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        }
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text + "\n").map_err(|e| format!("{path}: {e}"))
    }
}

/// The calibration report as text, for `calibrate`'s stdout.
#[must_use]
pub fn render(noise: &Noise, report: &Report, rule: &Rule) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "calibration: {}", noise.describe());
    let _ = writeln!(out, "  span                       share    ms   spread (σ of a pair's log ratio)");
    for s in noise.spans.iter().take(10) {
        let _ = writeln!(out, "  {:<24} {:>6.1}% {:>7.3}   {:.2}%", s.name, s.share_pct, s.ms, s.sd_pct);
    }
    for pairs in [8, 12, 16, 20] {
        if let Some(mde) = noise.predicted_mde_pct(pairs, rule) {
            let _ = writeln!(out, "  {pairs} pairs resolve {mde:.1}% on the three hottest spans");
        }
    }
    let _ = writeln!(
        out,
        "  A/A through the rule: {} flagged of {} tested (nothing is expected; one run in twenty may)",
        noise.false_flags, report.tested
    );
    out
}
