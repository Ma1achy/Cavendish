//! The `cav-profile/1` summary: the types `summary.json` is written from and read back into
//! (`docs/research/profiler.md` §6.2). Everything in a file the profiler writes is one of these,
//! so the JSON Schema (`docs/profile/schema-1.json`), the text (`summary.txt`) and `cav profile
//! show` all come from the same struct and cannot disagree.
//!
//! Units: durations named `_ns` are nanoseconds, `_ms` milliseconds, `_s` seconds; a `_pct` is a
//! percentage (0 to 100); a `fraction` is 0 to 1. Times are wall-clock from the profiler's epoch
//! (the process's first span). Additions within `/1` are new *optional* fields only.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The schema's version string, the first field of every summary.
pub const SCHEMA: &str = "cav-profile/1";

/// A profile run's whole result: what `summary.json` holds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Summary {
    /// Always [`SCHEMA`] (`"cav-profile/1"`).
    pub schema: String,
    /// The binary that ran.
    pub build: Build,
    /// The machine it ran on and how busy it was.
    pub host: Host,
    /// What was run.
    pub run: Run,
    /// The frame-time distribution (zero frames for the scripts that draw none).
    pub frames: Frames,
    /// Every span that fired, by self time, heaviest first.
    pub spans: Vec<SpanEntry>,
    /// Every counter that was added to, by name.
    pub counters: Vec<CounterEntry>,
    /// Every gauge that was sampled, by name.
    pub gauges: Vec<GaugeEntry>,
    /// The trace file that was written beside this summary.
    pub trace: TraceInfo,
    /// The few spans worth looking at, chosen by the rules of `docs/research/profiler.md` §6.3.
    pub hotspots: Vec<Hotspot>,
    /// What differs in the slowest frames (§6.3 (d)).
    pub slow_frames: SlowFrames,
    /// The verdict: one line and the exit code.
    pub verdict: Verdict,
}

/// The binary that produced a summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Build {
    /// The commit (`git rev-parse --short HEAD` at run time), or `unknown`.
    pub git: String,
    /// Whether the working tree had uncommitted changes (`None` when git could not say).
    pub dirty: Option<bool>,
    /// `release` or `debug` (the compiler's `debug_assertions`).
    pub profile: String,
    /// The Cargo features of this binary that matter to a profile.
    pub features: Vec<String>,
    /// The compiler's version, when the build recorded it.
    pub rustc: String,
    /// The graphics library's version (the workspace's exact pin of `wgpu`).
    pub wgpu: String,
    /// Operating system and architecture, e.g. `windows-x86_64`.
    pub os: String,
}

/// The machine and its load.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Host {
    /// The processor's name, or `unknown`.
    pub cpu: String,
    /// Logical cores the operating system offers.
    pub cores: u32,
    /// Threads the read's pool used (`CAV_THREADS`).
    pub threads_used: u32,
    /// The graphics adapter (frame scripts only).
    pub gpu: Option<GpuInfo>,
    /// How busy the machine was (see [`Load`]).
    pub load: Load,
}

/// The graphics adapter a frame script drew on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GpuInfo {
    /// The adapter's name as its driver gives it.
    pub name: String,
    /// `Vulkan`, `Dx12`, ….
    pub backend: String,
    /// The driver's own name and version string.
    pub driver: String,
}

/// Background load around the run, and a speed canary. A comparison on a loaded machine is
/// reported as such (`docs/research/profiler.md` §6.4).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Load {
    /// What the load numbers mean: `other-processes` (the system's busy share minus this
    /// process's, Linux) or `system-total` (includes this process, Windows `typeperf`), or
    /// `unavailable`.
    pub basis: String,
    /// Busy share of all cores (0 to 1) in the half second before the run.
    pub before: Option<f64>,
    /// Mean busy share during the run (0 to 1).
    pub during_mean: Option<f64>,
    /// Largest busy share seen in one sample during the run (0 to 1).
    pub during_max: Option<f64>,
    /// How many samples `during_*` come from.
    pub samples: u32,
    /// A fixed arithmetic kernel's best time before the run, milliseconds: the same machine in the
    /// same state gives about the same number, a throttled or contended one a larger one.
    pub canary_ms: f64,
    /// The same kernel's best time after the run, milliseconds.
    pub canary_after_ms: f64,
}

/// What was run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Run {
    /// The command line, `cav profile run …`.
    pub command: String,
    /// The scene's name.
    pub scene: String,
    /// `flythrough`, `flythrough --drain`, `read`, `bake` or `exec`.
    pub script: String,
    /// The script's parameters (tolerance, tower, frames, read mode, threads, state), as text.
    pub params: BTreeMap<String, String>,
    /// The `tag!`s the run recorded.
    pub tags: BTreeMap<String, String>,
    /// When the run started, seconds since the Unix epoch.
    pub started_unix_s: u64,
    /// Wall time of the script, seconds.
    pub wall_s: f64,
}

/// The frame-time distribution of a frame script.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Frames {
    /// Frames recorded (the `frame` span's count in the trace).
    pub n: u64,
    /// The frame budget, milliseconds (16.7 unless `--budget-ms` says).
    pub budget_ms: f64,
    /// Whether the budget is enforced (`--budget-ms` given): an enforced budget that more than 1 %
    /// of frames exceed makes the run exit 2.
    pub budget_enforced: bool,
    /// A histogram of frame times.
    pub hist: Hist,
    /// Mean frame time, milliseconds.
    pub mean_ms: f64,
    /// Median frame time, milliseconds.
    pub p50_ms: f64,
    /// 90th percentile (nearest rank), milliseconds.
    pub p90_ms: f64,
    /// 99th percentile (nearest rank), milliseconds.
    pub p99_ms: f64,
    /// Longest frame, milliseconds.
    pub max_ms: f64,
    /// Frames over the budget.
    pub over_budget: OverBudget,
    /// `GPU` when the `frame.submit` span (the wait for the device) is at least half the frame's
    /// time, `CPU` when it is less, `unknown` when it never ran.
    pub bound: Bound,
    /// Frames the script was asked to fly (`--frames`); `0` for a script that draws none.
    pub asked: u64,
    /// Whether the flight stopped before `asked` because a frame took longer than
    /// `--max-frame-ms` (so `n < asked`): the numbers are of a shortened flight.
    pub stopped_early: bool,
    /// The share (0 to 1) of all instrumented self time spent in `read.*` spans.
    pub read_share: f64,
}

/// What a frame script waited on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum Bound {
    /// The `frame.submit` span is at least half the frame.
    #[serde(rename = "GPU")]
    Gpu,
    /// The `frame.submit` span is under half the frame.
    #[serde(rename = "CPU")]
    Cpu,
    /// No `frame.submit` span ran.
    #[serde(rename = "unknown")]
    Unknown,
}

impl Bound {
    /// The word written in the text and the verdict.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gpu => "GPU",
            Self::Cpu => "CPU",
            Self::Unknown => "unknown",
        }
    }
}

/// A frame-time histogram: bin `i` counts the frames with `edges_ms[i] <= ms < edges_ms[i+1]`;
/// the last bin has no upper edge.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Hist {
    /// Lower edges of the bins, milliseconds, ascending.
    pub edges_ms: Vec<f64>,
    /// Frames in each bin (same length as `edges_ms`).
    pub counts: Vec<u64>,
}

/// Frames over the budget.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OverBudget {
    /// How many.
    pub n: u64,
    /// As a fraction of all frames (0 to 1).
    pub fraction: f64,
    /// The worst few, longest first.
    pub worst: Vec<WorstFrame>,
}

/// One over-budget frame.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WorstFrame {
    /// Its number in the run (from 0).
    pub frame: u64,
    /// Its time, milliseconds.
    pub ms: f64,
    /// The span with the most self time in it on the frame's thread.
    pub top_span: String,
}

/// One span callsite's totals over the run.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpanEntry {
    /// The callsite's id in this run.
    pub id: u32,
    /// The stable `subsystem.operation` name (`docs/profile/spans.md`).
    pub name: String,
    /// The Rust module of the callsite.
    pub module: String,
    /// The source file of the callsite.
    pub file: String,
    /// The source line of the callsite.
    pub line: u32,
    /// `L0`, `L1` or `L2`.
    pub level: String,
    /// How many times it ran.
    pub count: u64,
    /// Sum of inclusive durations over all threads, nanoseconds.
    pub total_ns: u64,
    /// Sum of durations less the time in spans nested on the same thread, nanoseconds.
    pub self_ns: u64,
    /// Sum of the durations over all threads from the trace records kept (equals `total_ns` unless
    /// the trace was truncated), nanoseconds.
    pub work_ns: u64,
    /// The union of the span's intervals over all threads, nanoseconds (from the records kept).
    pub wall_ns: u64,
    /// `work_ns / wall_ns`: how many threads were inside the span on average while it was open.
    pub parallelism: Option<f64>,
    /// Self time of every instance of this span and of everything below it, on any thread
    /// (nested on the same thread or adopted by a worker), nanoseconds: the work the span set going.
    pub tree_work_ns: u64,
    /// `tree_work_ns / wall_ns`: how many threads were busy on average while the span was open.
    pub busy_threads: Option<f64>,
    /// Median duration, nanoseconds (histogram bucket, within 1 %).
    pub p50_ns: u64,
    /// 90th percentile, nanoseconds.
    pub p90_ns: u64,
    /// 99th percentile, nanoseconds.
    pub p99_ns: u64,
    /// Longest duration, nanoseconds.
    pub max_ns: u64,
    /// Self time as a percentage of all instrumented self time.
    pub self_pct: f64,
    /// Work counters per call of this span (`docs/profile/spans.md` ties each to its span).
    pub counters_per_call: BTreeMap<String, f64>,
    /// The three call paths with the most self time (names joined with ` > `).
    pub paths: Vec<PathEntry>,
}

/// One call path of a span.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PathEntry {
    /// Names from the root to the span, joined with ` > `.
    pub path: String,
    /// Self time of the span along this path, nanoseconds.
    pub self_ns: u64,
    /// Calls along this path.
    pub count: u64,
}

/// One counter's total.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CounterEntry {
    /// The counter's name.
    pub name: String,
    /// `work` (exact: identical at any thread count in this script) or `state` (statistical).
    pub class: String,
    /// The unit from the catalogue (`leaves`, `bytes`, …), empty when it has none.
    pub unit: String,
    /// The total over the run.
    pub value: u64,
}

/// One gauge's distribution.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GaugeEntry {
    /// The gauge's name.
    pub name: String,
    /// Samples taken.
    pub count: u64,
    /// Median.
    pub p50: f64,
    /// 99th percentile.
    pub p99: f64,
    /// Largest.
    pub max: f64,
}

/// The trace file written beside the summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TraceInfo {
    /// The file's name (`trace.json`), or `None` when none was written.
    pub file: Option<String>,
    /// Events written (spans, flows, gauge samples and names).
    pub events: u64,
    /// Bytes written.
    pub bytes: u64,
    /// Span events left out because the 100 MB / 1,000,000-event cap was reached.
    pub dropped: u64,
    /// Span records the profiler's own buffers lost before they reached the trace (the registry's
    /// cap or the collector's), so the summary's per-path and per-frame numbers cover fewer spans.
    pub records_lost: u64,
    /// Whether anything was left out of the trace or the per-path and per-frame analysis.
    pub truncated: bool,
}

/// One entry of the hot-spot report.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Hotspot {
    /// 1 for the first.
    pub rank: u32,
    /// `self` (≥ 3 % of self time), `many-calls` (the same, with ≥ 10,000 calls), `serial`
    /// (a parallel step that kept fewer than half the threads busy), `slow-frames`.
    pub rule: String,
    /// The span.
    pub name: String,
    /// Why it is listed, one line.
    pub why: String,
    /// Its share of all instrumented self time.
    pub self_pct: f64,
    /// Its calls.
    pub count: u64,
    /// Its heaviest call path.
    pub path: String,
    /// The callsite's file.
    pub file: String,
    /// The callsite's line.
    pub line: u32,
    /// Work counters per call.
    pub counters_per_call: BTreeMap<String, f64>,
}

/// The slow-frame differential (§6.3 (d)).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SlowFrames {
    /// `ok`, `too few frames (n)` or `slow frames not distinct: +x ms, y sigma`.
    pub status: String,
    /// How many frames were taken as the slow set.
    pub n_slow: u64,
    /// The slow set's mean frame time less the other frames', milliseconds.
    pub excess_ms: f64,
    /// 1.4826 × the median absolute deviation of the other frames' times, milliseconds.
    pub spread_ms: f64,
    /// Whether the slow frames are distinct from the rest (excess ≥ max(0.5 ms, 3 spread)).
    pub distinct: bool,
    /// The spans that explain the excess, by extra time.
    pub entries: Vec<SlowEntry>,
    /// The worst single span-frames at three times their span's median or more; never entries.
    pub isolated_hitches: Vec<Hitch>,
}

/// A span that explains the slow frames.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SlowEntry {
    /// The span (`frame` stands for the frame's own time outside any named child).
    pub name: String,
    /// Its extra self time in the slow frames over the other frames, milliseconds a frame.
    pub extra_ms: f64,
    /// `extra_ms` as a fraction of the slow frames' excess.
    pub share_of_excess: f64,
    /// In how many slow frames it was the largest contributor over its own median.
    pub slow_frames_led: u64,
}

/// One span-frame that hitched.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Hitch {
    /// The span.
    pub span: String,
    /// The frame it happened in.
    pub frame: u64,
    /// Its self time in that frame, milliseconds.
    pub ms: f64,
    /// That over the span's median time per frame.
    pub ratio_to_p50: f64,
}

/// The verdict line and its exit code.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Verdict {
    /// The whole line printed last (`PROFILE ok scene=… rc=0`).
    pub text: String,
    /// The word after `PROFILE`: `ok` or `over-budget`.
    pub word: String,
    /// The process's exit code: 0 ran, 2 an enforced budget was exceeded. (1 is an error and writes
    /// no summary.)
    pub exit: i32,
}
