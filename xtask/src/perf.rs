//! `cargo xtask perf`: the regression tier of the profiler (`docs/research/profiler.md` §9,
//! `TASK-S25-43`).
//!
//! A short fixed set of cases is run under `cav profile run` (and one under the leak cycle's test),
//! and what they measured is held to `docs/perf/baseline.json`:
//!
//! * **Work counters** (`work.*` of a script that makes them deterministic) must equal the baseline's
//!   exactly, unless the baseline names a tolerance for that counter. A change is a change in what
//!   the code does: intended (refresh the baseline in the same pull request, with a line saying
//!   why) or a bug. This fails on **any** machine.
//! * **Leaks**: the eight-cycle leak detector's test (`PR-M2a`, with its planted-leak controls)
//!   passes. This fails on any machine.
//! * **Times** (frame p50 and p99, wall time of a script) are recorded in `docs/perf/history.jsonl`
//!   and drawn in `docs/perf/trend.svg` on every machine, and compared with the baseline's, but a
//!   slowdown is only a *warning* on the build PC. It fails only on the machine marked as the
//!   performance machine: `CAV_PERF_STRICT=1`, or a `perf-machine.ron` at the repository root
//!   whose `host: "<name>"` is this machine's name. The owner's ruling of 2 December 2026: the
//!   build PC is correctness-only; the targets are measured on a faster machine later.
//!
//! The judgement ([`judge`]) is plain data in, verdict out, so the controls (a planted counter
//! change, a planted slowdown, a hand-edited baseline) are tests that need no run. xtask has no
//! dependencies, so the files are written and read with `json.rs` and a few `format!`s.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::json::parse;

/// The baseline, relative to the repository root.
pub const BASELINE: &str = "docs/perf/baseline.json";
/// The history, one JSON object a line, appended to by every recorded run.
pub const HISTORY: &str = "docs/perf/history.jsonl";
/// The trend plot drawn from the history.
pub const TREND: &str = "docs/perf/trend.svg";
/// The file that marks a machine as the performance machine (`host: "<name>"`).
pub const MACHINE_FILE: &str = "perf-machine.ron";
/// The environment variable that makes this run strict.
pub const STRICT_VARIABLE: &str = "CAV_PERF_STRICT";
/// The baseline's schema word.
pub const BASELINE_SCHEMA: &str = "cav-perf/1";
/// The history line's schema word.
pub const HISTORY_SCHEMA: &str = "cav-perf-history/1";
/// How much slower than the baseline a time may be before it counts as a regression, as a
/// fraction (0.25 = 25 %), where the baseline names no `time_budget`. A single run on a machine
/// that is not quiet cannot tell less than this from noise; the paired, significance-ruled
/// comparison is `cav profile compare`'s (`TASK-S25-40`).
pub const DEFAULT_TIME_BUDGET: f64 = 0.25;
/// A host busier than this share of its cores during a run (0 to 1), or a speed canary slower
/// after the run than before by more than [`NOISY_CANARY_RATIO`], makes the run's times unresolved.
pub const NOISY_LOAD: f64 = 0.5;
/// See [`NOISY_LOAD`]: the canary's after-over-before ratio past which the host was disturbed.
pub const NOISY_CANARY_RATIO: f64 = 1.3;

/// How a case is run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `cav profile run` with these arguments; the summary says what it measured.
    Profile(&'static [&'static str]),
    /// The leak cycle's test, `PR-M2a` (`crates/cav-memtest`): its verdict is the gate.
    Leak,
}

/// One case of the tier.
#[derive(Clone, Copy, Debug)]
struct Case {
    /// The stable key in the baseline and the history.
    id: &'static str,
    /// Whether it needs a graphics adapter (the build PC has one; a cloud box does not).
    needs_gpu: bool,
    kind: Kind,
}

/// The cases (`docs/research/profiler.md` §9): the drained flythrough at 300 frames, the tower
/// read at tolerance 1e-2, a small bake and the leak cycle.
const CASES: &[Case] = &[
    Case {
        id: "flythrough-drain",
        needs_gpu: true,
        kind: Kind::Profile(&[
            "town",
            "--script",
            "flythrough",
            "--drain",
            "--frames",
            "300",
            "--read",
            "off",
        ]),
    },
    Case {
        id: "tower-1e-2",
        needs_gpu: false,
        kind: Kind::Profile(&["town", "--script", "read", "--tower", "1", "--tolerance", "1e-2"]),
    },
    Case { id: "bake-world-box", needs_gpu: false, kind: Kind::Profile(&["world-box", "--script", "bake"]) },
    Case { id: "leak-cycle", needs_gpu: false, kind: Kind::Leak },
];

/// What one case measured.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Measured {
    /// The deterministic work counters of the run, by name.
    pub work: BTreeMap<String, u64>,
    /// Times: `frame_p50_ms`, `frame_p99_ms` (frame scripts), `wall_s`. Compared with the baseline.
    pub times: BTreeMap<String, f64>,
    /// Figures recorded in the history and never judged (the leak slope, say).
    pub figures: BTreeMap<String, f64>,
    /// Reasons this case failed whatever the baseline says (the leak gate tripped).
    pub gate_failures: Vec<String>,
    /// Whether the host was busy during the run, so that its times cannot be told from load.
    pub noisy: bool,
}

/// The baseline of one case.
#[derive(Clone, Debug, PartialEq)]
pub struct BaseCase {
    /// The `cav profile run` arguments (or the test's name) that made it, for the reader.
    pub command: Vec<String>,
    /// The work counters, exact unless `tolerance` names one.
    pub work: BTreeMap<String, u64>,
    /// The times, seconds or milliseconds as named.
    pub times: BTreeMap<String, f64>,
    /// Per-counter relative tolerance (a fraction); absent means exact.
    pub tolerance: BTreeMap<String, f64>,
    /// How much slower than `times` counts as a regression (a fraction).
    pub time_budget: f64,
    /// The checksum of `command`, `work` and `times` as the last `--update` wrote them: a baseline
    /// edited by hand no longer matches it.
    pub digest: String,
}

/// The stored baseline.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Baseline {
    /// The commit it was recorded at.
    pub git: String,
    /// The machine it was recorded on.
    pub host: String,
    /// Its cases by id.
    pub cases: BTreeMap<String, BaseCase>,
}

/// What the judgement found for one case.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// What fails the tier.
    pub failures: Vec<String>,
    /// What is only said: slowdowns on a machine not marked as the performance machine, and
    /// times that cannot be judged because the host was busy.
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------- the judgement

/// FNV-1a 64-bit, as sixteen hex digits: a checksum against hand edits, not a security measure.
fn fnv(text: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// The digest of a case's command, work counters and times, in a fixed order.
fn digest_of(command: &[String], work: &BTreeMap<String, u64>, times: &BTreeMap<String, f64>) -> String {
    let mut text = command.join("\u{1f}");
    for (name, value) in work {
        let _ = write!(text, "\n{name}={value}");
    }
    for (name, value) in times {
        let _ = write!(text, "\n{name}~{value}");
    }
    fnv(&text)
}

impl BaseCase {
    /// A baseline case recorded from a run, with its digest.
    #[must_use]
    pub fn from_measured(command: Vec<String>, measured: &Measured, previous: Option<&BaseCase>) -> Self {
        let digest = digest_of(&command, &measured.work, &measured.times);
        Self {
            command,
            work: measured.work.clone(),
            times: measured.times.clone(),
            tolerance: previous.map(|p| p.tolerance.clone()).unwrap_or_default(),
            time_budget: previous.map_or(DEFAULT_TIME_BUDGET, |p| p.time_budget),
            digest,
        }
    }
}

/// Holds one case's measurement to its baseline.
///
/// `strict` is whether this machine is the performance machine. Fails (on every machine): no
/// baseline for the case, a baseline edited by hand (digest), a work counter that differs beyond
/// its tolerance, one that appeared or vanished, a gate (the leak test) that tripped. A time more
/// than `time_budget` over the baseline's is a failure only when `strict`; otherwise it is a
/// warning, and when the host was busy it is a warning that the time is unresolved, in both modes.
#[must_use]
pub fn judge(id: &str, base: Option<&BaseCase>, measured: &Measured, strict: bool) -> Outcome {
    let mut out = Outcome { failures: measured.gate_failures.clone(), warnings: Vec::new() };
    let Some(base) = base else {
        out.failures.push(format!(
            "{id}: no baseline stored for this case; record one with `cargo xtask perf --update --case {id}`"
        ));
        return out;
    };
    if digest_of(&base.command, &base.work, &base.times) != base.digest {
        out.failures.push(format!(
            "{id}: the baseline's counters or times were edited by hand (its digest no longer matches); \
             a baseline is refreshed with `cargo xtask perf --update --case {id}`, never by editing"
        ));
    }
    for (name, expected) in &base.work {
        let tolerance = base.tolerance.get(name).copied().unwrap_or(0.0);
        match measured.work.get(name) {
            None => out.failures.push(format!("{id}: work counter `{name}` ({expected}) was not counted")),
            Some(got) => {
                let allowed = (*expected as f64 * tolerance).floor() as u64;
                if got.abs_diff(*expected) > allowed {
                    out.failures.push(format!(
                        "{id}: work counter `{name}` is {got}, the baseline says {expected} (tolerance {allowed}): \
                         the code does different work; refresh the baseline in the same change if that is intended"
                    ));
                }
            }
        }
    }
    for name in measured.work.keys().filter(|n| !base.work.contains_key(*n)) {
        out.failures.push(format!("{id}: work counter `{name}` is new; refresh the baseline to include it"));
    }
    for (name, expected) in &base.times {
        let Some(got) = measured.times.get(name) else { continue };
        if *expected <= 0.0 || *got <= *expected * (1.0 + base.time_budget) {
            continue;
        }
        let percent = (got / expected - 1.0) * 100.0;
        let line = format!(
            "{id}: {name} is {got:.3}, {percent:+.0} % on the baseline's {expected:.3} (budget {:.0} %)",
            base.time_budget * 100.0
        );
        if measured.noisy {
            out.warnings.push(format!("{line}; the host was busy, so this is unresolved"));
        } else if strict {
            out.failures.push(format!("{line}; this is the performance machine"));
        } else {
            out.warnings.push(format!(
                "{line}; warned, not failed: this machine is not marked as the performance machine"
            ));
        }
    }
    out
}

// ---------------------------------------------------------------- the files

/// A string as a JSON literal.
fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// A finite number as JSON; a non-finite one is written as 0 (a time that was not measured).
fn num(value: f64) -> String {
    if value.is_finite() { format!("{value}") } else { "0".into() }
}

fn table<V>(map: &BTreeMap<String, V>, each: impl Fn(&V) -> String) -> String {
    let members: Vec<String> = map.iter().map(|(k, v)| format!("{}: {}", quote(k), each(v))).collect();
    format!("{{{}}}", members.join(", "))
}

impl Baseline {
    /// The baseline as the text of `baseline.json`, one case a block, in a stable order.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut out = format!(
            "{{\n  \"schema\": {},\n  \"git\": {},\n  \"host\": {},\n  \"cases\": {{\n",
            quote(BASELINE_SCHEMA),
            quote(&self.git),
            quote(&self.host)
        );
        let n = self.cases.len();
        for (i, (id, case)) in self.cases.iter().enumerate() {
            let command: Vec<String> = case.command.iter().map(|c| quote(c)).collect();
            let _ = write!(
                out,
                "    {}: {{\n      \"command\": [{}],\n      \"work\": {},\n      \"times\": {},\n      \"tolerance\": {},\n      \"time_budget\": {},\n      \"digest\": {}\n    }}{}\n",
                quote(id),
                command.join(", "),
                table(&case.work, u64::to_string),
                table(&case.times, |t| num(*t)),
                table(&case.tolerance, |t| num(*t)),
                num(case.time_budget),
                quote(&case.digest),
                if i + 1 < n { "," } else { "" }
            );
        }
        out.push_str("  }\n}\n");
        out
    }

    /// Reads the text of a `baseline.json`.
    ///
    /// # Errors
    /// Text that is not JSON, a schema word that is not [`BASELINE_SCHEMA`], or a case missing a field.
    pub fn parse(text: &str) -> Result<Self, String> {
        let json = parse(text)?;
        match json.get("schema").text() {
            Some(BASELINE_SCHEMA) => {}
            other => {
                return Err(format!(
                    "the baseline's schema is {other:?}, this xtask reads {BASELINE_SCHEMA}"
                ));
            }
        }
        let mut cases = BTreeMap::new();
        for (id, case) in json.get("cases").members() {
            let numbers = |key: &str| -> Result<BTreeMap<String, f64>, String> {
                case.get(key)
                    .members()
                    .iter()
                    .map(|(k, v)| {
                        v.number()
                            .map(|n| (k.clone(), n))
                            .ok_or_else(|| format!("{id}: {key}.{k} is not a number"))
                    })
                    .collect()
            };
            let work = numbers("work")?.into_iter().map(|(k, v)| (k, v as u64)).collect();
            let command =
                case.get("command").items().iter().filter_map(|c| c.text().map(str::to_owned)).collect();
            let digest = case.get("digest").text().ok_or_else(|| format!("{id}: no digest"))?.to_owned();
            let time_budget = case.get("time_budget").number().unwrap_or(DEFAULT_TIME_BUDGET);
            cases.insert(
                id.clone(),
                BaseCase {
                    command,
                    work,
                    times: numbers("times")?,
                    tolerance: numbers("tolerance")?,
                    time_budget,
                    digest,
                },
            );
        }
        Ok(Self {
            git: json.get("git").text().unwrap_or_default().to_owned(),
            host: json.get("host").text().unwrap_or_default().to_owned(),
            cases,
        })
    }
}

/// One line of `history.jsonl`: when, at which commit, on which machine, in which mode, with what
/// verdict, and for each case its times and figures and its three largest work counters.
#[must_use]
pub fn history_line(
    unix_s: u64,
    git: &str,
    machine: &str,
    strict: bool,
    verdict: &str,
    cases: &[(&str, &Measured)],
) -> String {
    let mut parts = Vec::new();
    for (id, m) in cases {
        let mut top: Vec<(&String, &u64)> = m.work.iter().collect();
        top.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        let top: BTreeMap<String, u64> = top.into_iter().take(3).map(|(k, v)| (k.clone(), *v)).collect();
        parts.push(format!(
            "{}: {{\"times\": {}, \"figures\": {}, \"top_work\": {}, \"noisy\": {}}}",
            quote(id),
            table(&m.times, |t| num(*t)),
            table(&m.figures, |t| num(*t)),
            table(&top, u64::to_string),
            m.noisy
        ));
    }
    format!(
        "{{\"schema\": {}, \"unix_s\": {unix_s}, \"date\": {}, \"git\": {}, \"machine\": {}, \"strict\": {strict}, \"verdict\": {}, \"cases\": {{{}}}}}",
        quote(HISTORY_SCHEMA),
        quote(&iso_date(unix_s)),
        quote(git),
        quote(machine),
        quote(verdict),
        parts.join(", ")
    )
}

/// The calendar date (UTC, `YYYY-MM-DD`) of a Unix time, by the days-from-civil inverse.
#[must_use]
pub fn iso_date(unix_s: u64) -> String {
    let days = (unix_s / 86_400) as i64 + 719_468;
    let era = days.div_euclid(146_097);
    let day_of_era = days.rem_euclid(146_097);
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_index = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_index + 2) / 5 + 1;
    let month = if month_index < 10 { month_index + 3 } else { month_index - 9 };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    format!("{year:04}-{month:02}-{day:02}")
}

// ---------------------------------------------------------------- the trend plot

/// One plotted series: `case/metric` and its values in history order (`None` where a line did not
/// have it).
type Series = BTreeMap<String, Vec<Option<f64>>>;

/// The series of a history: for each case, each time it records, as a ratio of the series' first
/// value (so that milliseconds and seconds share one axis). A line that is not valid history
/// (wrong schema, not JSON) is an error naming its number.
///
/// # Errors
/// A line that is not a history line.
pub fn series_of(history: &str) -> Result<(Series, Vec<String>), String> {
    let mut series: Series = BTreeMap::new();
    let mut labels = Vec::new();
    let lines: Vec<&str> = history.lines().filter(|l| !l.trim().is_empty()).collect();
    for (n, line) in lines.iter().enumerate() {
        let json = parse(line).map_err(|e| format!("history line {}: {e}", n + 1))?;
        if json.get("schema").text() != Some(HISTORY_SCHEMA) {
            return Err(format!("history line {}: not a {HISTORY_SCHEMA} line", n + 1));
        }
        labels.push(json.get("git").text().unwrap_or("?").to_owned());
        for (id, case) in json.get("cases").members() {
            for (metric, value) in case.get("times").members() {
                let Some(value) = value.number() else { continue };
                let column = series.entry(format!("{id}/{metric}")).or_default();
                column.resize(n, None);
                column.push(Some(value));
            }
        }
    }
    for column in series.values_mut() {
        column.resize(lines.len(), None);
    }
    Ok((series, labels))
}

/// The trend as an SVG: one polyline a series, each value over that series' first, the commits
/// along the bottom. Colours come from a palette for light and dark; there is no script.
#[must_use]
pub fn trend_svg(series: &Series, labels: &[String]) -> String {
    const W: f64 = 760.0;
    const H: f64 = 360.0;
    const LEFT: f64 = 56.0;
    const TOP: f64 = 28.0;
    const RIGHT: f64 = 190.0;
    const BOTTOM: f64 = 44.0;
    let ratios: Vec<(&String, Vec<Option<f64>>)> = series
        .iter()
        .map(|(name, values)| {
            let first = values.iter().flatten().copied().find(|v| *v > 0.0);
            let scaled = values.iter().map(|v| v.zip(first).map(|(v, f)| v / f)).collect();
            (name, scaled)
        })
        .collect();
    let top = ratios.iter().flat_map(|(_, v)| v.iter().flatten()).fold(1.25_f64, |a, b| a.max(*b));
    let bottom = ratios.iter().flat_map(|(_, v)| v.iter().flatten()).fold(0.75_f64, |a, b| a.min(*b));
    let n = labels.len().max(2);
    let x = |i: usize| LEFT + (W - LEFT - RIGHT) * i as f64 / (n - 1) as f64;
    let y = |v: f64| TOP + (H - TOP - BOTTOM) * (top - v) / (top - bottom);
    let mut out = String::new();
    let _ = write!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {W} {H}\" width=\"{W}\" height=\"{H}\" role=\"img\" \
         aria-label=\"Each recorded time as a ratio of its first value, by commit\">\n\
         <style>\n:root {{ --bg: #ffffff; --fg: #1f2328; --grid: #d0d7de; --c0: #0969da; --c1: #cf222e; --c2: #1a7f37; --c3: #8250df; --c4: #bc4c00; --c5: #0a7b83; }}\n\
         @media (prefers-color-scheme: dark) {{ :root {{ --bg: #0d1117; --fg: #e6edf3; --grid: #30363d; --c0: #58a6ff; --c1: #ff7b72; --c2: #3fb950; --c3: #bc8cff; --c4: #ffa657; --c5: #39c5cf; }} }}\n\
         text {{ font: 11px sans-serif; fill: var(--fg); }}\n</style>\n\
         <rect width=\"{W}\" height=\"{H}\" fill=\"var(--bg)\"/>\n\
         <text x=\"{LEFT}\" y=\"16\">time as a ratio of the first recorded value (1 = no change), by commit</text>\n"
    );
    for tick in [0.75, 1.0, 1.25, 1.5, 2.0, 3.0] {
        if tick >= bottom && tick <= top {
            let ty = y(tick);
            let _ = writeln!(
                out,
                "<line x1=\"{LEFT}\" x2=\"{}\" y1=\"{ty:.1}\" y2=\"{ty:.1}\" stroke=\"var(--grid)\"/><text x=\"{}\" y=\"{:.1}\" text-anchor=\"end\">{tick}</text>",
                W - RIGHT,
                LEFT - 6.0,
                ty + 4.0
            );
        }
    }
    for (i, label) in labels.iter().enumerate() {
        if i == 0 || i + 1 == labels.len() || labels.len() <= 8 {
            let _ = writeln!(
                out,
                "<text x=\"{:.1}\" y=\"{}\" text-anchor=\"middle\">{label}</text>",
                x(i),
                H - 24.0
            );
        }
    }
    for (k, (name, values)) in ratios.iter().enumerate() {
        let colour = format!("var(--c{})", k % 6);
        let points: Vec<String> = values
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.map(|v| format!("{:.1},{:.1}", x(i), y(v))))
            .collect();
        let _ = writeln!(
            out,
            "<polyline fill=\"none\" stroke=\"{colour}\" stroke-width=\"1.5\" points=\"{}\"><title>{name}</title></polyline>",
            points.join(" ")
        );
        for (i, v) in values.iter().enumerate() {
            if let Some(v) = v {
                let _ = writeln!(
                    out,
                    "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"2.5\" fill=\"{colour}\"><title>{name} {} {v:.3}</title></circle>",
                    x(i),
                    y(*v),
                    labels[i]
                );
            }
        }
        let ly = TOP + 14.0 * k as f64;
        let _ = writeln!(
            out,
            "<rect x=\"{}\" y=\"{:.1}\" width=\"10\" height=\"3\" fill=\"{colour}\"/><text x=\"{}\" y=\"{:.1}\">{name}</text>",
            W - RIGHT + 12.0,
            ly,
            W - RIGHT + 26.0,
            ly + 4.0
        );
    }
    out.push_str("</svg>\n");
    out
}

// ---------------------------------------------------------------- reading a run

/// What a `cav-profile/1` summary says that the tier keeps.
///
/// # Errors
/// A summary that is not one, or has no run time.
pub fn measured_from_summary(text: &str) -> Result<Measured, String> {
    let json = parse(text)?;
    if json.get("schema").text() != Some("cav-profile/1") {
        return Err("not a cav-profile/1 summary".into());
    }
    let mut m = Measured::default();
    for counter in json.get("counters").items() {
        if counter.get("class").text() == Some("work") {
            let (Some(name), Some(value)) = (counter.get("name").text(), counter.get("value").number())
            else {
                continue;
            };
            m.work.insert(name.to_owned(), value as u64);
        }
    }
    m.times.insert(
        "wall_s".into(),
        json.get("run").get("wall_s").number().ok_or("the summary has no run.wall_s")?,
    );
    let frames = json.get("frames");
    if frames.get("n").number().unwrap_or(0.0) > 0.0 {
        for (key, name) in [("p50_ms", "frame_p50_ms"), ("p99_ms", "frame_p99_ms")] {
            if let Some(v) = frames.get(key).number() {
                m.times.insert(name.into(), v);
            }
        }
    }
    let load = json.get("host").get("load");
    let busy = load.get("during_max").number().is_some_and(|v| v > NOISY_LOAD);
    let canary = load.get("canary_ms").number().zip(load.get("canary_after_ms").number());
    let disturbed = canary.is_some_and(|(before, after)| before > 0.0 && after / before > NOISY_CANARY_RATIO);
    m.noisy = busy || disturbed;
    Ok(m)
}

/// What the leak test printed: its two slopes, when it printed them. The test's verdict is its
/// exit status; these are only the figures worth drawing.
#[must_use]
pub fn leak_figures(output: &str) -> BTreeMap<String, f64> {
    let mut figures = BTreeMap::new();
    for (key, name) in [
        ("live_slope_bytes_per_cycle: ", "leak_live_slope_bytes_per_cycle"),
        ("unaccounted_slope_bytes_per_cycle: ", "leak_unaccounted_slope_bytes_per_cycle"),
    ] {
        // The first report printed is the clean run's; the later ones are the planted controls'.
        if let Some(at) = output.find(key) {
            let rest = &output[at + key.len()..];
            let end = rest.find(|c: char| !(c.is_ascii_digit() || "+-.eE".contains(c))).unwrap_or(rest.len());
            if let Ok(v) = rest[..end].parse::<f64>() {
                figures.insert(name.to_owned(), v);
            }
        }
    }
    figures
}

// ---------------------------------------------------------------- running

/// Whether this machine is the performance machine: `CAV_PERF_STRICT=1`, or `perf-machine.ron`
/// names it. The variable is read from `variable`, the file's text from `file`, the machine's
/// name from `host` (all passed in so that the control is a test).
#[must_use]
pub fn is_strict(variable: Option<&str>, file: Option<&str>, host: &str) -> bool {
    if variable.map(str::trim) == Some("1") {
        return true;
    }
    let Some(file) = file else { return false };
    let Some(at) = file.find("host:") else { return false };
    let rest = file[at + 5..].trim_start();
    rest.strip_prefix('"')
        .and_then(|r| r.split('"').next())
        .is_some_and(|name| !name.is_empty() && name.eq_ignore_ascii_case(host))
}

fn hostname() -> String {
    for variable in ["COMPUTERNAME", "HOSTNAME"] {
        if let Some(name) = std::env::var_os(variable).filter(|n| !n.is_empty()) {
            return name.to_string_lossy().into_owned();
        }
    }
    crate::gentle("hostname")
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn git_short(root: &Path) -> String {
    crate::gentle("git")
        .args(["rev-parse", "--short", "HEAD"])
        .current_dir(root)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map_or_else(|| "unknown".into(), |o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
}

/// What a planted fault does to a measurement, to show the tier going red without a faulty build.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Plant {
    /// One more of the largest work counter.
    Counter,
    /// Every time half as long again.
    Time,
}

/// The options of `cargo xtask perf`.
#[derive(Debug, Default)]
struct Options {
    update: bool,
    plot_only: bool,
    cpu_only: bool,
    case: Option<String>,
    plant: Option<Plant>,
}

fn parse_options(args: &[&str]) -> Result<Options, String> {
    let mut options = Options::default();
    let mut words = args.iter();
    while let Some(word) = words.next() {
        match *word {
            "--update" => options.update = true,
            "--plot" => options.plot_only = true,
            "--cpu" => options.cpu_only = true,
            "--case" => {
                let id = words.next().ok_or("--case needs a case id")?;
                if !CASES.iter().any(|c| c.id == *id) {
                    let known: Vec<&str> = CASES.iter().map(|c| c.id).collect();
                    return Err(format!("no case `{id}`; the cases are {}", known.join(", ")));
                }
                options.case = Some((*id).to_owned());
            }
            "--plant" => {
                options.plant = Some(match words.next().copied() {
                    Some("counter") => Plant::Counter,
                    Some("time") => Plant::Time,
                    other => return Err(format!("--plant takes `counter` or `time`, not {other:?}")),
                });
            }
            other => return Err(format!("unknown perf option `{other}`; see `cargo xtask help`")),
        }
    }
    if options.update && options.plant.is_some() {
        return Err("--plant shows the tier going red; it never writes a baseline (drop --update)".into());
    }
    Ok(options)
}

fn plant(m: &mut Measured, how: Plant) {
    match how {
        Plant::Counter => {
            if let Some(biggest) = m.work.iter().max_by_key(|(_, v)| **v).map(|(k, _)| k.clone()) {
                *m.work.entry(biggest).or_default() += 1;
            }
        }
        Plant::Time => {
            for t in m.times.values_mut() {
                *t *= 1.5;
            }
        }
    }
}

fn cav_exe(root: &Path) -> PathBuf {
    root.join("target").join("release").join(if cfg!(windows) { "cav.exe" } else { "cav" })
}

/// Runs one case and reads what it measured.
fn measure(root: &Path, case: &Case) -> Result<(Vec<String>, Measured), String> {
    match case.kind {
        Kind::Profile(args) => {
            let out = root.join("target").join("perf").join(case.id);
            let mut command = crate::gentle(cav_exe(root));
            command.current_dir(root).args(["profile", "run"]).args(args).arg("--out").arg(&out);
            let started = Instant::now();
            let status = command.status().map_err(|e| format!("{}: could not start cav: {e}", case.id))?;
            eprintln!("xtask: perf {}: {:.1} s ({status})", case.id, started.elapsed().as_secs_f64());
            if !status.success() {
                return Err(format!(
                    "{}: `cav profile run` failed ({status}); it needs `cav profile` (TASK-S25-37){}",
                    case.id,
                    if case.needs_gpu { " and a graphics adapter" } else { "" }
                ));
            }
            let path = out.join("summary.json");
            let text = std::fs::read_to_string(&path)
                .map_err(|e| format!("{}: {}: {e}", case.id, path.display()))?;
            let measured = measured_from_summary(&text).map_err(|e| format!("{}: {e}", case.id))?;
            let mut command: Vec<String> = vec!["profile".into(), "run".into()];
            command.extend(args.iter().map(|a| (*a).to_owned()));
            Ok((command, measured))
        }
        Kind::Leak => {
            let started = Instant::now();
            let output = crate::cargo(
                root,
                &[
                    "test",
                    "--quiet",
                    "-p",
                    "cav-memtest",
                    "--test",
                    "memory_profiler_exits",
                    "pr_m2a_eight_cycle",
                    "--",
                    "--nocapture",
                    "--test-threads=1",
                ],
            )
            .output()
            .map_err(|e| format!("{}: could not start cargo: {e}", case.id))?;
            let wall = started.elapsed().as_secs_f64();
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            eprintln!("xtask: perf {}: {wall:.1} s ({})", case.id, output.status);
            let mut measured = Measured { figures: leak_figures(&text), ..Measured::default() };
            measured.times.insert("wall_s".into(), wall);
            // A busy machine slows the cycle; the gate is the test, never the time.
            measured.noisy = true;
            if !output.status.success() {
                let tail: Vec<&str> = text.lines().rev().take(12).collect();
                measured.gate_failures.push(format!(
                    "{}: the eight-cycle leak detector (or one of its planted-leak controls) failed:\n{}",
                    case.id,
                    tail.into_iter().rev().collect::<Vec<_>>().join("\n")
                ));
            }
            Ok((
                vec![
                    "test".into(),
                    "pr_m2a_eight_cycle_leak_detector_clean_planted_and_sub_threshold_controls".into(),
                ],
                measured,
            ))
        }
    }
}

/// `cargo xtask perf [--update] [--case <id>] [--cpu] [--plot] [--plant counter|time]`.
///
/// # Errors
/// The tier's failures (each named), or a run that could not be made.
pub fn run(root: &Path, args: &[&str]) -> Result<(), String> {
    let options = parse_options(args)?;
    if options.plot_only {
        return redraw(root);
    }
    let baseline_path = root.join(BASELINE);
    let mut baseline = match std::fs::read_to_string(&baseline_path) {
        Ok(text) => Baseline::parse(&text).map_err(|e| format!("{BASELINE}: {e}"))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Baseline::default(),
        Err(e) => return Err(format!("{BASELINE}: {e}")),
    };
    let host = hostname();
    let strict = is_strict(
        std::env::var(STRICT_VARIABLE).ok().as_deref(),
        std::fs::read_to_string(root.join(MACHINE_FILE)).ok().as_deref(),
        &host,
    );
    let chosen: Vec<&Case> = CASES
        .iter()
        .filter(|c| options.case.as_deref().is_none_or(|id| id == c.id))
        .filter(|c| !(options.cpu_only && c.needs_gpu))
        .collect();
    if chosen.is_empty() {
        return Err("no case to run".into());
    }
    crate::step("build cav (release)", crate::cargo(root, &["build", "--release", "--quiet", "-p", "cav"]))?;
    let git = git_short(root);
    eprintln!(
        "xtask: perf on {host}: {} ({STRICT_VARIABLE}={}, {MACHINE_FILE} {})",
        if strict {
            "the performance machine: times fail"
        } else {
            "not the performance machine: times are recorded and warned"
        },
        std::env::var(STRICT_VARIABLE).unwrap_or_default(),
        if root.join(MACHINE_FILE).exists() { "present" } else { "absent" },
    );
    let mut results: Vec<(&'static str, Measured)> = Vec::new();
    let mut failures = Vec::new();
    let mut warnings = Vec::new();
    for case in chosen {
        let (command, mut measured) = match measure(root, case) {
            Ok(done) => done,
            Err(why) => {
                failures.push(why);
                continue;
            }
        };
        if let Some(how) = options.plant {
            plant(&mut measured, how);
        }
        if options.update {
            if !measured.gate_failures.is_empty() {
                failures.extend(measured.gate_failures.clone());
            } else {
                let fresh = BaseCase::from_measured(command, &measured, baseline.cases.get(case.id));
                baseline.cases.insert(case.id.to_owned(), fresh);
            }
        } else {
            let outcome = judge(case.id, baseline.cases.get(case.id), &measured, strict);
            failures.extend(outcome.failures);
            warnings.extend(outcome.warnings);
        }
        results.push((case.id, measured));
    }
    for line in &warnings {
        eprintln!("xtask: perf WARNING: {line}");
    }
    if options.update {
        if !failures.is_empty() {
            return Err(format!("the baseline was not written:\n{}", failures.join("\n")));
        }
        baseline.git = git.clone();
        baseline.host = host.clone();
        write_file(&baseline_path, &baseline.to_text())?;
        eprintln!(
            "xtask: perf wrote {BASELINE} ({} cases); say in the change why the baseline moved",
            baseline.cases.len()
        );
    }
    if options.plant.is_none() {
        let verdict = if !failures.is_empty() {
            "fail"
        } else if !warnings.is_empty() {
            "warn"
        } else {
            "pass"
        };
        let unix_s = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let cases: Vec<(&str, &Measured)> = results.iter().map(|(id, m)| (*id, m)).collect();
        let line = history_line(unix_s, &git, &host, strict, verdict, &cases);
        append_line(&root.join(HISTORY), &line)?;
        redraw(root)?;
    }
    if failures.is_empty() { Ok(()) } else { Err(format!("perf failed:\n{}", failures.join("\n"))) }
}

fn write_file(path: &Path, text: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

fn append_line(path: &Path, line: &str) -> Result<(), String> {
    use std::io::Write as _;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    writeln!(file, "{line}").map_err(|e| format!("{}: {e}", path.display()))
}

/// Draws `trend.svg` from `history.jsonl`.
fn redraw(root: &Path) -> Result<(), String> {
    let history = std::fs::read_to_string(root.join(HISTORY)).map_err(|e| format!("{HISTORY}: {e}"))?;
    let (series, labels) = series_of(&history)?;
    write_file(&root.join(TREND), &trend_svg(&series, &labels))?;
    eprintln!("xtask: perf drew {TREND} from {} recorded runs", labels.len());
    Ok(())
}

#[cfg(test)]
mod tests;
