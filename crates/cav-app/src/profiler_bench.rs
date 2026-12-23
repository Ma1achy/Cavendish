//! Live profiler telemetry collector, deterministic benchmark runner, and 1-click JSON export
//! (`crates/cav-app/src/profiler_bench.rs`).
//!
//! Designed for **zero steady-state overhead when idle**: when the floating Profiler & Benchmark
//! window is closed, no benchmark is running, and no load phase is being tracked, no per-frame
//! allocations or GPU ledger snapshots are performed.

use std::collections::{BTreeMap, VecDeque};

use cav_prof::memory::GpuMemoryKind;
use cav_render::gpu_time::ScopeLevel;
use cav_render::{GpuVramSnapshot, RenderFrameStats};
use egui::{Align, Button, Color32, Layout, ProgressBar, RichText, Sense, Stroke, pos2, vec2};
use serde::{Deserialize, Serialize};
use web_time::Instant;

use crate::lane::LaneStats;
use crate::panes::PaneSurface;
use crate::shell::Shell;
use crate::theme;

/// Maximum frames retained in the live rolling ring buffer while the profiler window is open.
pub const LIVE_RING_CAP: usize = 300;
/// Default number of scripted camera frames measured per scene during a benchmark run.
pub const DEFAULT_BENCH_FRAMES: usize = 180;
/// Maximum seconds to wait for streaming and auto-light to settle after a benchmark scene load.
pub const BENCH_SETTLE_TIMEOUT_S: f64 = 12.0;
/// Maximum seconds to track a user-initiated scene load before capping its settle timer.
pub const LOAD_TRACK_TIMEOUT_S: f64 = 15.0;
/// Current JSON export schema version.
pub const SCHEMA_VERSION: u32 = 1;
/// Frame time budget for 60 FPS, milliseconds.
pub const TARGET_60FPS_MS: f64 = 16.67;
/// Frame time budget for 120 FPS, milliseconds.
pub const TARGET_120FPS_MS: f64 = 8.33;

/// Default 5-scene sequence for `bench run suite`.
pub const FULL_SUITE_SCENES: [&str; 5] =
    ["sway-garden", "lighting-plaza", "tree-arboretum", "aegean-village", "alpine-valley"];

/// Complex 4-scene suite for the UI **Run Complex Suite** button.
pub const COMPLEX_SUITE_SCENES: [&str; 4] =
    ["lighting-plaza", "tree-arboretum", "aegean-village", "alpine-valley"];

/// Library scene pickers exposed in the Profiler & Benchmark window.
pub const SCENE_PICKERS: [&str; 5] =
    ["alpine-valley", "aegean-village", "lighting-plaza", "tree-arboretum", "sway-garden"];

/// Platform and browser metadata collected through the `crate::platform` seam.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlatformInfo {
    /// Target identifier (`"wasm32"` or `"native-<os>-<arch>"`).
    pub target: String,
    /// Browser `navigator.userAgent`, or `None` natively.
    pub user_agent: Option<String>,
    /// Logical CPU concurrency (`navigator.hardwareConcurrency` or `available_parallelism`).
    pub hardware_concurrency: Option<usize>,
    /// Physical-to-logical pixel ratio (`window.devicePixelRatio` or `pixels_per_point`).
    pub device_pixel_ratio: f32,
    /// UTC ISO-8601 timestamp when the report was generated.
    pub timestamp_iso: String,
}

/// Per-frame CPU subsystem phase timings in milliseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CpuPhasesSample {
    /// Engine update, camera flight/playback, and streaming/forward poll time, ms.
    pub engine_step_ms: f64,
    /// egui panels, outliner, inspector, and plot layout time, ms.
    pub ui_ms: f64,
    /// Scene/world GPU preparation time before command encoding, ms.
    pub render_prep_ms: f64,
    /// GPU command encoding and queue submission time, ms.
    pub render_submit_ms: f64,
}

/// One frame's real telemetry sample recorded when the profiler is open or a benchmark is running.
#[derive(Clone, Debug, Default)]
pub struct FrameSample {
    /// Wall-clock frame-to-frame delta (`web_time::Instant`), ms.
    pub frame_dt_ms: f64,
    /// Total `Shell::ui` CPU execution time for this frame, ms.
    pub cpu_frame_ms: f64,
    /// Per-phase CPU breakdown, ms.
    pub cpu_phases: CpuPhasesSample,
    /// GPU frame duration from `GpuTimer` (when `TIMESTAMP_QUERY` is available).
    pub gpu_frame_ms: Option<f64>,
    /// GPU pass-level timings from `GpuTimer` (`(pass_name, ms)`).
    pub gpu_passes: Vec<(&'static str, f64)>,
    /// World/render stats from the last drawn scene frame.
    pub render_stats: RenderFrameStats,
    /// Pending world streaming chunks/cuts at frame end.
    pub pending_chunks: usize,
    /// Pending automatic light-volume cells at frame end.
    pub pending_light_cells: u64,
    /// Live GPU VRAM snapshot.
    pub vram: GpuVramSnapshot,
    /// Live browser Web Worker pool counters, when running on web.
    pub workers: Option<LaneStats>,
}

/// Full percentile distribution summary for frame durations, ms.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StatSummary {
    /// Arithmetic mean, ms.
    pub mean: f64,
    /// 50th percentile (median), ms.
    pub p50: f64,
    /// 95th percentile, ms.
    pub p95: f64,
    /// 99th percentile, ms.
    pub p99: f64,
    /// Maximum observed value, ms.
    pub max: f64,
}

/// Compact distribution summary for CPU phases and GPU passes, ms.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PhaseStatSummary {
    /// Arithmetic mean, ms.
    pub mean: f64,
    /// 95th percentile, ms.
    pub p95: f64,
    /// Maximum observed value, ms.
    pub max: f64,
}

/// Frame stall counts above severity thresholds and peak stall duration.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StallSummary {
    /// Number of frames exceeding 50 ms.
    pub over_50ms: u64,
    /// Number of frames exceeding 100 ms.
    pub over_100ms: u64,
    /// Number of frames exceeding 500 ms.
    pub over_500ms: u64,
    /// Longest single frame duration observed, ms.
    pub max_stall_ms: f64,
}

/// Per-subsystem CPU phase statistics across a benchmark or live window.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct CpuPhasesSummary {
    /// Engine step, flight/playback, and streaming/forward polling.
    pub engine_step: PhaseStatSummary,
    /// egui UI panels and plot painting.
    pub ui: PhaseStatSummary,
    /// Scene/world GPU preparation.
    pub render_prep: PhaseStatSummary,
    /// GPU command encoding and queue submission.
    pub render_submit: PhaseStatSummary,
}

/// Scene load and settle timing breakdown.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LoadPhaseReport {
    /// Loaded scene name.
    pub scene: String,
    /// Synchronous `load <scene>` command execution duration, ms.
    pub load_command_ms: Option<f64>,
    /// Time from load completion to the first rendered frame, ms.
    pub time_to_first_frame_ms: Option<f64>,
    /// Time until world streaming and chunk meshing settled, ms (`None` if timed out).
    pub time_to_streaming_settled_ms: Option<f64>,
    /// Time until automatic light volume settled (`None` if unused or timed out).
    pub time_to_auto_light_settled_ms: Option<f64>,
    /// Whether load settle tracking hit its timeout cap.
    pub timed_out: bool,
    /// Worst wall-clock frame stall observed during load settlement, ms.
    pub load_max_stall_ms: f64,
    /// Load-phase frames over 50 ms.
    pub load_stalls_over_50ms: u64,
    /// Load-phase frames over 100 ms.
    pub load_stalls_over_100ms: u64,
    /// Load-phase frames over 500 ms.
    pub load_stalls_over_500ms: u64,
}

/// Final scene geometry, draw-call, and VRAM counters at the end of a run.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SceneStatsReport {
    /// Resident level-0 chunk meshes.
    pub chunks_l0: usize,
    /// Resident coarse cubic bricks.
    pub bricks_coarse: usize,
    /// Resident smooth Dual Contouring surfaces.
    pub surfaces: usize,
    /// Draw calls issued in the last drawn frame.
    pub draw_calls: u64,
    /// Level-0 mesh vertices resident on the GPU.
    pub vertices: usize,
    /// Total live GPU VRAM reported by `GpuLedger`, MiB.
    pub vram_total_mb: f64,
    /// Live GPU VRAM per `GpuMemoryKind` (`world_bricks`, `chunk_meshes`, ...), MiB.
    pub vram_by_kind_mb: BTreeMap<String, f64>,
    /// Live GPU VRAM per rendering subsystem (`world`, `light`, `shadow`, `clouds`, ...), MiB.
    pub vram_subsystems_mb: BTreeMap<String, f64>,
    /// World streaming chunks still pending at run end.
    pub pending_chunks_end: usize,
    /// Automatic light-volume cells still pending at run end.
    pub pending_light_cells_end: u64,
}

/// Browser Web Worker pool snapshot for JSON export.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerStatsReport {
    /// Total worker slots configured.
    pub workers: usize,
    /// Ready, alive worker slots.
    pub active_workers: usize,
    /// Jobs currently running on workers.
    pub in_flight_jobs: usize,
    /// Jobs waiting in worker queues.
    pub queued_jobs: usize,
    /// Cumulative completed worker jobs.
    pub completed_jobs: u64,
}

/// Execution environment metadata included in every exported JSON report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct EnvironmentReport {
    /// Platform target (`"wasm32"` or `"native-..."`).
    pub target: String,
    /// Browser user agent string, when running on web.
    pub user_agent: Option<String>,
    /// Logical hardware concurrency, when available.
    pub hardware_concurrency: Option<usize>,
    /// Viewport pixel dimensions `[width, height]`.
    pub viewport_px: [u32; 2],
    /// Device pixel ratio.
    pub dpr: f32,
    /// GPU adapter description.
    pub gpu_adapter: String,
    /// GPU backend (`Vulkan`, `Dx12`, `BrowserWebGpu`, etc.).
    pub gpu_backend: String,
    /// Build git revision stamped into `cav-engine`.
    pub build_revision: String,
    /// UTC ISO-8601 report timestamp.
    pub timestamp_iso: String,
}

/// Complete performance report for one scene run or live rolling window.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkRunReport {
    /// Scene name measured.
    pub scene: String,
    /// Number of frames included in statistics.
    pub frames_measured: usize,
    /// Total elapsed wall duration across measured frames, seconds.
    pub duration_s: f64,
    /// Mean frame rate (`1000 / frame_ms.mean`), FPS.
    pub mean_fps: f64,
    /// 1 % low frame rate (`1000 / frame_ms.p99`), FPS.
    pub p1_low_fps: f64,
    /// Minimum instantaneous frame rate (`1000 / frame_ms.max`), FPS.
    pub min_fps: f64,
    /// Wall-clock frame-to-frame delta distribution, ms.
    pub frame_ms: StatSummary,
    /// CPU frame execution time distribution, ms.
    pub cpu_frame_ms: StatSummary,
    /// Percentage of frames meeting 60 FPS (`<= 16.67 ms`).
    pub hit_60fps_pct: f64,
    /// Percentage of frames meeting 120 FPS (`<= 8.33 ms`).
    pub hit_120fps_pct: f64,
    /// Frame stall counts and peak stall duration.
    pub stalls: StallSummary,
    /// CPU phase breakdown statistics.
    pub cpu_phases_ms: CpuPhasesSummary,
    /// GPU frame duration distribution when timestamp queries are active.
    pub gpu_frame_ms: Option<StatSummary>,
    /// Per-pass GPU timing statistics when timestamp queries are active.
    pub gpu_passes_ms: BTreeMap<String, PhaseStatSummary>,
    /// Load-to-settled timing breakdown, if a scene load was tracked for this run.
    pub load_phases: Option<LoadPhaseReport>,
    /// Final world/renderer/VRAM counters.
    pub scene_stats: SceneStatsReport,
    /// Browser Web Worker pool counters, if running on web.
    pub workers: Option<WorkerStatsReport>,
    /// Whether this run achieved the 60 FPS target (`p95 <= 16.67 && mean_fps >= 60.0`).
    pub target_60fps_pass: bool,
}

/// Top-level JSON report produced by the benchmark runner or live snapshot exporter.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkReport {
    /// Report schema version (`1`).
    pub schema_version: u32,
    /// `"benchmark"` for scripted benchmark runs, `"live_snapshot"` for rolling-window exports.
    pub kind: String,
    /// Execution environment metadata.
    pub environment: EnvironmentReport,
    /// One entry per benchmarked scene (or one entry for live snapshot).
    pub runs: Vec<BenchmarkRunReport>,
    /// Whether all runs passed the 60 FPS target.
    pub target_60fps_pass: bool,
}

/// Active load-to-settled phase tracker.
#[derive(Clone, Debug)]
struct LoadTracker {
    scene: String,
    started: Instant,
    timeout_s: f64,
    load_command_ms: Option<f64>,
    first_frame_ms: Option<f64>,
    streaming_settled_ms: Option<f64>,
    auto_light_settled_ms: Option<f64>,
    saw_pending_light: bool,
    timed_out: bool,
    max_stall_ms: f64,
    over_50ms: u64,
    over_100ms: u64,
    over_500ms: u64,
    done: bool,
}

impl LoadTracker {
    fn new(scene: String, load_command_ms: Option<f64>, timeout_s: f64) -> Self {
        Self {
            scene,
            started: Instant::now(),
            timeout_s,
            load_command_ms,
            first_frame_ms: None,
            streaming_settled_ms: None,
            auto_light_settled_ms: None,
            saw_pending_light: false,
            timed_out: false,
            max_stall_ms: 0.0,
            over_50ms: 0,
            over_100ms: 0,
            over_500ms: 0,
            done: false,
        }
    }

    fn update(
        &mut self,
        frame_dt_ms: f64,
        pending_chunks: usize,
        world_incomplete: bool,
        has_pending_light: bool,
    ) {
        if self.done {
            return;
        }
        let elapsed_ms = self.started.elapsed().as_secs_f64() * 1e3;
        if self.first_frame_ms.is_none() {
            self.first_frame_ms = Some(elapsed_ms);
        }
        if frame_dt_ms.is_finite() {
            if frame_dt_ms > self.max_stall_ms {
                self.max_stall_ms = frame_dt_ms;
            }
            if frame_dt_ms > 50.0 {
                self.over_50ms += 1;
            }
            if frame_dt_ms > 100.0 {
                self.over_100ms += 1;
            }
            if frame_dt_ms > 500.0 {
                self.over_500ms += 1;
            }
        }
        if has_pending_light {
            self.saw_pending_light = true;
        } else if self.saw_pending_light && self.auto_light_settled_ms.is_none() {
            self.auto_light_settled_ms = Some(elapsed_ms);
        }
        if self.streaming_settled_ms.is_none() && pending_chunks == 0 && !world_incomplete {
            self.streaming_settled_ms = Some(elapsed_ms);
        }
        let light_settled = !self.saw_pending_light || self.auto_light_settled_ms.is_some();
        if self.streaming_settled_ms.is_some() && light_settled {
            self.done = true;
        } else if elapsed_ms >= self.timeout_s * 1e3 {
            self.timed_out = true;
            self.done = true;
        }
    }

    fn to_report(&self) -> LoadPhaseReport {
        LoadPhaseReport {
            scene: self.scene.clone(),
            load_command_ms: self.load_command_ms,
            time_to_first_frame_ms: self.first_frame_ms,
            time_to_streaming_settled_ms: self.streaming_settled_ms,
            time_to_auto_light_settled_ms: self.auto_light_settled_ms,
            timed_out: self.timed_out,
            load_max_stall_ms: self.max_stall_ms,
            load_stalls_over_50ms: self.over_50ms,
            load_stalls_over_100ms: self.over_100ms,
            load_stalls_over_500ms: self.over_500ms,
        }
    }
}

/// What scripted benchmark mode is running or requested.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BenchMode {
    /// Measure the currently active scene (optionally reloading it fresh first).
    ActiveScene {
        /// Whether to reload the active scene from the library before measuring.
        include_reload: bool,
    },
    /// Measure a single named library scene.
    SingleScene(String),
    /// Measure the 4-scene complex suite.
    ComplexSuite,
    /// Measure the 5-scene suite (`bench run suite`).
    FullSuite,
}

#[derive(Clone, Debug)]
struct SavedCamera {
    pane: usize,
    target: [f64; 3],
    yaw: f64,
    pitch: f64,
    distance: f64,
}

#[derive(Clone, Debug)]
enum BenchPhase {
    PrepareScene,
    SettlingLoad {
        tracker: LoadTracker,
    },
    Measuring {
        base_target: [f64; 3],
        base_yaw: f64,
        base_pitch: f64,
        base_distance: f64,
        orbit_radius: f64,
        frame_idx: usize,
        samples: Vec<FrameSample>,
        load_report: Option<LoadPhaseReport>,
    },
}

/// Scripted deterministic camera flythrough/orbit benchmark runner.
#[derive(Clone, Debug)]
struct BenchJob {
    queue: VecDeque<String>,
    total_scenes: usize,
    current_scene: String,
    reload_current: bool,
    frames_target: usize,
    phase: BenchPhase,
    completed_runs: Vec<BenchmarkRunReport>,
    saved_camera: Option<SavedCamera>,
}

/// Snapshot of running benchmark progress for UI status display.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchProgress {
    /// Scene currently being prepared or measured.
    pub scene: String,
    /// 1-based scene index in the queue.
    pub scene_index: usize,
    /// Total scenes queued in this benchmark run.
    pub total_scenes: usize,
    /// Current phase label (`"Settling load"`, `"Measuring"`).
    pub phase_label: &'static str,
    /// Completed frames in the current scene.
    pub frame: usize,
    /// Target frames per scene.
    pub frames_target: usize,
    /// Overall fraction in `[0.0, 1.0]`.
    pub fraction: f32,
}

#[derive(Clone, Debug, Default)]
struct LiveStatsCache {
    seq: u64,
    frame_count: usize,
    dt_stats: StatSummary,
    hit60_pct: f64,
    engine_step: PhaseStatSummary,
    ui: PhaseStatSummary,
    render_prep: PhaseStatSummary,
    render_submit: PhaseStatSummary,
}

/// Live profiler telemetry collector, load tracker, and scripted benchmark runner stored on `Shell`.
#[derive(Debug)]
pub struct ProfilerBench {
    /// Whether the floating Profiler & Benchmark window is open.
    pub open: bool,
    /// UI option: reload the active scene fresh before running **Run Active Scene**.
    pub include_fresh_reload: bool,
    /// Rolling buffer of recent frames (empty when closed & idle).
    live_frames: VecDeque<FrameSample>,
    /// Wall-clock timestamp of the previous frame, used for `frame_dt_ms`.
    last_wall_at: Option<Instant>,
    /// Engine `loads()` count last observed while active.
    last_loads_seen: Option<u64>,
    /// Active load-to-settled tracker for user-initiated scene loads while open.
    live_load: Option<LoadTracker>,
    /// Most recently completed load-phase report.
    latest_load_report: Option<LoadPhaseReport>,
    /// Active scripted benchmark job, if running.
    job: Option<BenchJob>,
    /// Latest completed benchmark report.
    latest_report: Option<BenchmarkReport>,
    /// Cached pretty-printed JSON of `latest_report`.
    latest_json: Option<String>,
    /// Transient UI confirmation message (`(message, shown_at)`).
    feedback: Option<(String, Instant)>,
    /// Cached environment info updated during `record_frame`.
    last_env: EnvironmentReport,
    /// Whether static environment metadata (`target`, `user_agent`, `hardware_concurrency`, GPU
    /// adapter/backend, `build_revision`) has been captured once.
    env_initialized: bool,
    /// Monotonic counter bumped whenever `latest_report` changes.
    report_seq: u64,
    /// Monotonic counter bumped whenever a frame sample enters `live_frames`.
    live_frame_seq: u64,
    /// Cached pretty-printed JSON for live snapshot preview (`(report_seq, live_frame_seq, json)`).
    preview_cache: Option<(u64, u64, String)>,
    /// Cached sorted percentile summaries for `live_frames` keyed by `live_frame_seq`.
    live_stats_cache: Option<LiveStatsCache>,
    /// Reusable scratch buffer for sorting live frame metrics without per-frame allocations.
    stats_scratch: Vec<f64>,
}

impl Default for ProfilerBench {
    fn default() -> Self {
        Self::new()
    }
}

impl ProfilerBench {
    /// Creates an idle [`ProfilerBench`] with zero heap allocations.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            open: false,
            include_fresh_reload: false,
            live_frames: VecDeque::new(),
            last_wall_at: None,
            last_loads_seen: None,
            live_load: None,
            latest_load_report: None,
            job: None,
            latest_report: None,
            latest_json: None,
            feedback: None,
            last_env: EnvironmentReport {
                target: String::new(),
                user_agent: None,
                hardware_concurrency: None,
                viewport_px: [0, 0],
                dpr: 1.0,
                gpu_adapter: String::new(),
                gpu_backend: String::new(),
                build_revision: String::new(),
                timestamp_iso: String::new(),
            },
            env_initialized: false,
            report_seq: 0,
            live_frame_seq: 0,
            preview_cache: None,
            live_stats_cache: None,
            stats_scratch: Vec::new(),
        }
    }

    /// Whether telemetry collection is currently active (`open` or benchmark running or load tracked).
    /// When `false`, `Shell::ui` incurs zero per-frame allocations or telemetry overhead.
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.open || self.job.is_some() || self.live_load.is_some()
    }

    /// Whether a scripted benchmark run is currently in progress.
    #[must_use]
    pub const fn is_benchmarking(&self) -> bool {
        self.job.is_some()
    }

    /// Mean `(engine_step_ms, ui_ms)` across `live_frames` (`(0.0, 0.0)` when empty).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn live_phase_means(&self) -> (f64, f64) {
        if self.live_frames.is_empty() {
            return (0.0, 0.0);
        }
        let n = self.live_frames.len() as f64;
        let engine = self.live_frames.iter().map(|s| s.cpu_phases.engine_step_ms).sum::<f64>() / n;
        let ui = self.live_frames.iter().map(|s| s.cpu_phases.ui_ms).sum::<f64>() / n;
        (engine, ui)
    }

    /// Alias for [`Self::is_benchmarking`].
    #[must_use]
    pub const fn is_running(&self) -> bool {
        self.is_benchmarking()
    }

    /// Opens or closes the floating Profiler & Benchmark window.
    pub fn set_open(&mut self, open: bool) {
        self.open = open;
        if !self.is_active() {
            self.last_wall_at = None;
        }
    }

    /// Toggles the floating Profiler & Benchmark window and returns the new open state.
    pub fn toggle(&mut self) -> bool {
        self.set_open(!self.open);
        self.open
    }

    /// Returns progress information while a benchmark run is active.
    #[must_use]
    pub fn progress(&self) -> Option<BenchProgress> {
        let job = self.job.as_ref()?;
        let completed_count = job.completed_runs.len();
        let scene_index = (completed_count + 1).min(job.total_scenes.max(1));
        let (phase_label, frame, scene_frac) = match &job.phase {
            BenchPhase::PrepareScene => ("Preparing", 0, 0.0),
            BenchPhase::SettlingLoad { .. } => ("Settling load", 0, 0.05),
            BenchPhase::Measuring { frame_idx, .. } => {
                let f = *frame_idx;
                let frac = if job.frames_target == 0 {
                    1.0
                } else {
                    0.05 + 0.95 * (f as f32 / job.frames_target as f32)
                };
                ("Measuring", f, frac)
            }
        };
        let total = job.total_scenes.max(1) as f32;
        let fraction = ((completed_count as f32 + scene_frac) / total).clamp(0.0, 1.0);
        Some(BenchProgress {
            scene: job.current_scene.clone(),
            scene_index,
            total_scenes: job.total_scenes.max(1),
            phase_label,
            frame,
            frames_target: job.frames_target,
            fraction,
        })
    }

    /// Latest completed benchmark report, if one has finished or been stopped with partial frames.
    #[must_use]
    pub const fn latest_report(&self) -> Option<&BenchmarkReport> {
        self.latest_report.as_ref()
    }

    /// Latest pretty-printed JSON report (either the completed benchmark report, or a live
    /// snapshot of the current rolling window if no benchmark has run yet).
    #[must_use]
    pub fn latest_or_live_json(&self) -> Option<String> {
        if let Some(json) = &self.latest_json {
            return Some(json.clone());
        }
        self.live_snapshot_json()
    }

    /// Builds a live snapshot [`BenchmarkReport`] from the rolling frame buffer.
    #[must_use]
    pub fn live_snapshot_report(&self) -> Option<BenchmarkReport> {
        if self.live_frames.is_empty() {
            return None;
        }
        let samples: Vec<FrameSample> = self.live_frames.iter().cloned().collect();
        let scene = self
            .live_load
            .as_ref()
            .map(|l| l.scene.clone())
            .or_else(|| self.latest_load_report.as_ref().map(|l| l.scene.clone()))
            .unwrap_or_else(|| "active".to_owned());
        let run = compute_run_report(&scene, &samples, self.latest_load_report.clone());
        let pass = run.target_60fps_pass;
        let mut environment = self.last_env.clone();
        environment.timestamp_iso = crate::platform::timestamp_iso();
        Some(BenchmarkReport {
            schema_version: SCHEMA_VERSION,
            kind: "live_snapshot".to_owned(),
            environment,
            runs: vec![run],
            target_60fps_pass: pass,
        })
    }

    /// Pretty-printed JSON of the current live rolling window (`None` if zero frames recorded).
    #[must_use]
    pub fn live_snapshot_json(&self) -> Option<String> {
        let report = self.live_snapshot_report()?;
        serde_json::to_string_pretty(&report).ok()
    }

    /// Cached pretty-printed JSON for the window's collapsible preview (rebuilt only when
    /// expanded and `report_seq`/`live_frame_seq` advance).
    pub fn cached_preview_json(&mut self) -> Option<&str> {
        if let Some(ref json) = self.latest_json {
            return Some(json.as_str());
        }
        if self.live_frames.is_empty() {
            return None;
        }
        let stale = self
            .preview_cache
            .as_ref()
            .is_none_or(|(r_seq, f_seq, _)| *r_seq != self.report_seq || *f_seq != self.live_frame_seq);
        if stale {
            let json = self.live_snapshot_json()?;
            self.preview_cache = Some((self.report_seq, self.live_frame_seq, json));
        }
        self.preview_cache.as_ref().map(|(_, _, s)| s.as_str())
    }

    fn ensure_live_stats(&mut self) -> &LiveStatsCache {
        let stale = self
            .live_stats_cache
            .as_ref()
            .is_none_or(|c| c.seq != self.live_frame_seq || c.frame_count != self.live_frames.len());
        if stale {
            let frames = &self.live_frames;
            let n = frames.len();
            self.stats_scratch.clear();
            self.stats_scratch.extend(frames.iter().map(|f| f.frame_dt_ms));
            let dt_stats = summarize_ms_in(&mut self.stats_scratch);
            let hit60_pct = if n == 0 {
                0.0
            } else {
                frames.iter().filter(|f| f.frame_dt_ms <= TARGET_60FPS_MS).count() as f64 * 100.0 / n as f64
            };
            self.stats_scratch.clear();
            self.stats_scratch.extend(frames.iter().map(|f| f.cpu_phases.engine_step_ms));
            let engine_step = summarize_phase_ms_in(&mut self.stats_scratch);
            self.stats_scratch.clear();
            self.stats_scratch.extend(frames.iter().map(|f| f.cpu_phases.ui_ms));
            let ui = summarize_phase_ms_in(&mut self.stats_scratch);
            self.stats_scratch.clear();
            self.stats_scratch.extend(frames.iter().map(|f| f.cpu_phases.render_prep_ms));
            let render_prep = summarize_phase_ms_in(&mut self.stats_scratch);
            self.stats_scratch.clear();
            self.stats_scratch.extend(frames.iter().map(|f| f.cpu_phases.render_submit_ms));
            let render_submit = summarize_phase_ms_in(&mut self.stats_scratch);
            self.live_stats_cache = Some(LiveStatsCache {
                seq: self.live_frame_seq,
                frame_count: n,
                dt_stats,
                hit60_pct,
                engine_step,
                ui,
                render_prep,
                render_submit,
            });
        }
        self.live_stats_cache.as_ref().expect("set above")
    }

    /// Starts a scripted benchmark run for `mode`, restoring any interrupted run's saved camera first.
    ///
    /// # Errors
    /// Returns an error if a named scene is not in the built-in scene library.
    pub fn start_benchmark(
        &mut self,
        mode: BenchMode,
        engine: &mut cav_engine::Engine,
    ) -> Result<String, String> {
        let active_scene = engine.spec().name.clone();
        let mut queue = VecDeque::new();
        let reload_first = match &mode {
            BenchMode::ActiveScene { include_reload } => {
                if *include_reload && !is_library_scene(&active_scene) {
                    return Err(format!(
                        "`{active_scene}` is not a built-in library scene and cannot be freshly reloaded"
                    ));
                }
                queue.push_back(active_scene);
                *include_reload
            }
            BenchMode::SingleScene(scene) => {
                if !is_library_scene(scene) {
                    return Err(format!("`{scene}` is not a named library scene"));
                }
                queue.push_back(scene.clone());
                true
            }
            BenchMode::ComplexSuite => {
                for scene in COMPLEX_SUITE_SCENES {
                    queue.push_back(scene.to_owned());
                }
                true
            }
            BenchMode::FullSuite => {
                for scene in FULL_SUITE_SCENES {
                    queue.push_back(scene.to_owned());
                }
                true
            }
        };
        let total_scenes = queue.len();
        let first = queue.pop_front().ok_or_else(|| "empty benchmark suite".to_owned())?;
        if let Some(mut prev) = self.job.take()
            && let Some(saved) = prev.saved_camera.take()
        {
            engine.preview_camera(saved.pane, saved.target, saved.yaw, saved.pitch, saved.distance);
        }
        self.live_load = None;
        self.job = Some(BenchJob {
            queue,
            total_scenes,
            current_scene: first.clone(),
            reload_current: reload_first,
            frames_target: DEFAULT_BENCH_FRAMES,
            phase: BenchPhase::PrepareScene,
            completed_runs: Vec::with_capacity(total_scenes),
            saved_camera: None,
        });
        Ok(format!("benchmark started: {first} ({total_scenes} scene(s))"))
    }

    /// Stops an active benchmark early, computing a partial summary if frames were measured.
    pub fn stop_benchmark(&mut self, engine: &mut cav_engine::Engine) -> Option<String> {
        let mut job = self.job.take()?;
        if let Some(saved) = job.saved_camera.take() {
            engine.preview_camera(saved.pane, saved.target, saved.yaw, saved.pitch, saved.distance);
        }
        if let BenchPhase::Measuring { samples, load_report, .. } = job.phase
            && !samples.is_empty()
        {
            job.completed_runs.push(compute_run_report(&job.current_scene, &samples, load_report));
        }
        if job.completed_runs.is_empty() {
            return Some("benchmark stopped before any frames were measured".to_owned());
        }
        let summary = self.finalize_report(job.completed_runs);
        Some(format!("benchmark stopped early · {summary}"))
    }

    /// Notes a synchronous `load <scene>` duration executed while the profiler was active.
    pub fn note_load_started(&mut self, scene: &str, load_command_ms: f64) {
        if !self.is_active() {
            return;
        }
        // When a benchmark job itself triggered the load, it creates its own LoadTracker inside step_before_draw.
        if self.job.is_some() {
            return;
        }
        self.live_load =
            Some(LoadTracker::new(scene.to_owned(), Some(load_command_ms), LOAD_TRACK_TIMEOUT_S));
    }

    fn finalize_report(&mut self, runs: Vec<BenchmarkRunReport>) -> String {
        let target_60fps_pass = !runs.is_empty() && runs.iter().all(|r| r.target_60fps_pass);
        let mut environment = self.last_env.clone();
        environment.timestamp_iso = crate::platform::timestamp_iso();
        let report = BenchmarkReport {
            schema_version: SCHEMA_VERSION,
            kind: "benchmark".to_owned(),
            environment,
            runs,
            target_60fps_pass,
        };
        let summary = report
            .runs
            .iter()
            .map(|r| {
                format!(
                    "{}: {:.1} FPS (p95 {:.2} ms, {})",
                    r.scene,
                    r.mean_fps,
                    r.frame_ms.p95,
                    if r.target_60fps_pass { "PASS" } else { "OVER" }
                )
            })
            .collect::<Vec<_>>()
            .join(" | ");
        self.latest_json = serde_json::to_string_pretty(&report).ok();
        self.latest_report = Some(report);
        self.report_seq = self.report_seq.wrapping_add(1);
        self.preview_cache = None;
        summary
    }
}

/// Checks whether `name` is one of the built-in library scene names.
#[must_use]
pub fn is_library_scene(name: &str) -> bool {
    cav_sim::LIBRARY.iter().any(|s| s.name == name)
}

/// Computes percentile statistics from a slice of durations (ms). Non-finite/negative values are
/// ignored; an empty input returns all zeros.
#[must_use]
pub fn summarize_ms(values: &[f64]) -> StatSummary {
    let mut buf = values.to_vec();
    summarize_ms_in(&mut buf)
}

fn summarize_ms_in(values: &mut Vec<f64>) -> StatSummary {
    values.retain(|v| v.is_finite() && *v >= 0.0);
    if values.is_empty() {
        return StatSummary::default();
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    StatSummary {
        mean,
        p50: sorted_percentile(values, 0.50),
        p95: sorted_percentile(values, 0.95),
        p99: sorted_percentile(values, 0.99),
        max: values[n - 1],
    }
}

/// Computes `{ mean, p95, max }` from a slice of phase durations (ms).
#[must_use]
pub fn summarize_phase_ms(values: &[f64]) -> PhaseStatSummary {
    let s = summarize_ms(values);
    PhaseStatSummary { mean: s.mean, p95: s.p95, max: s.max }
}

fn summarize_phase_ms_in(values: &mut Vec<f64>) -> PhaseStatSummary {
    let s = summarize_ms_in(values);
    PhaseStatSummary { mean: s.mean, p95: s.p95, max: s.max }
}

fn sorted_percentile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    let rank = ((q.clamp(0.0, 1.0) * n as f64).ceil() as usize).saturating_sub(1).min(n - 1);
    sorted[rank]
}

/// Computes a complete [`BenchmarkRunReport`] from a slice of [`FrameSample`]s.
#[must_use]
pub fn compute_run_report(
    scene: &str,
    samples: &[FrameSample],
    load_phases: Option<LoadPhaseReport>,
) -> BenchmarkRunReport {
    let frame_dts: Vec<f64> =
        samples.iter().map(|s| s.frame_dt_ms).filter(|v| v.is_finite() && *v >= 0.0).collect();
    let cpu_frames: Vec<f64> =
        samples.iter().map(|s| s.cpu_frame_ms).filter(|v| v.is_finite() && *v >= 0.0).collect();
    let frames_measured = frame_dts.len();
    let duration_s = frame_dts.iter().sum::<f64>() / 1000.0;
    let frame_ms = summarize_ms(&frame_dts);
    let cpu_frame_ms = summarize_ms(&cpu_frames);

    let mean_fps = if frame_ms.mean > 0.0 { 1000.0 / frame_ms.mean } else { 0.0 };
    let p1_low_fps = if frame_ms.p99 > 0.0 { 1000.0 / frame_ms.p99 } else { 0.0 };
    let min_fps = if frame_ms.max > 0.0 { 1000.0 / frame_ms.max } else { 0.0 };

    let (hit_60fps_pct, hit_120fps_pct) = if frames_measured == 0 {
        (0.0, 0.0)
    } else {
        let hit60 = frame_dts.iter().filter(|&&ms| ms <= TARGET_60FPS_MS).count() as f64;
        let hit120 = frame_dts.iter().filter(|&&ms| ms <= TARGET_120FPS_MS).count() as f64;
        let n = frames_measured as f64;
        (hit60 * 100.0 / n, hit120 * 100.0 / n)
    };

    let stalls = StallSummary {
        over_50ms: frame_dts.iter().filter(|&&ms| ms > 50.0).count() as u64,
        over_100ms: frame_dts.iter().filter(|&&ms| ms > 100.0).count() as u64,
        over_500ms: frame_dts.iter().filter(|&&ms| ms > 500.0).count() as u64,
        max_stall_ms: frame_ms.max,
    };

    let engine_steps: Vec<f64> = samples.iter().map(|s| s.cpu_phases.engine_step_ms).collect();
    let uis: Vec<f64> = samples.iter().map(|s| s.cpu_phases.ui_ms).collect();
    let preps: Vec<f64> = samples.iter().map(|s| s.cpu_phases.render_prep_ms).collect();
    let submits: Vec<f64> = samples.iter().map(|s| s.cpu_phases.render_submit_ms).collect();
    let cpu_phases_ms = CpuPhasesSummary {
        engine_step: summarize_phase_ms(&engine_steps),
        ui: summarize_phase_ms(&uis),
        render_prep: summarize_phase_ms(&preps),
        render_submit: summarize_phase_ms(&submits),
    };

    let gpu_totals: Vec<f64> = samples.iter().filter_map(|s| s.gpu_frame_ms).collect();
    let gpu_frame_ms = (!gpu_totals.is_empty()).then(|| summarize_ms(&gpu_totals));

    let mut pass_buckets: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    for sample in samples {
        for &(name, ms) in &sample.gpu_passes {
            pass_buckets.entry(name).or_default().push(ms);
        }
    }
    let gpu_passes_ms =
        pass_buckets.into_iter().map(|(k, vals)| (k.to_owned(), summarize_phase_ms(&vals))).collect();

    let last = samples.last();
    let scene_stats = last.map_or_else(SceneStatsReport::default, build_scene_stats_report);
    let workers = last.and_then(|s| s.workers).map(|w| WorkerStatsReport {
        workers: w.workers,
        active_workers: w.active_workers,
        in_flight_jobs: w.in_flight_jobs,
        queued_jobs: w.queued_jobs,
        completed_jobs: w.completed_jobs,
    });

    let target_60fps_pass = frames_measured > 0 && frame_ms.p95 <= TARGET_60FPS_MS && mean_fps >= 60.0;

    BenchmarkRunReport {
        scene: scene.to_owned(),
        frames_measured,
        duration_s,
        mean_fps,
        p1_low_fps,
        min_fps,
        frame_ms,
        cpu_frame_ms,
        hit_60fps_pct,
        hit_120fps_pct,
        stalls,
        cpu_phases_ms,
        gpu_frame_ms,
        gpu_passes_ms,
        load_phases,
        scene_stats,
        workers,
        target_60fps_pass,
    }
}

fn bytes_to_mb(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn build_scene_stats_report(sample: &FrameSample) -> SceneStatsReport {
    let mut vram_by_kind_mb = BTreeMap::new();
    for kind in GpuMemoryKind::ALL {
        vram_by_kind_mb.insert(kind.as_str().to_owned(), bytes_to_mb(sample.vram.by_kind[kind.index()]));
    }
    let mut vram_subsystems_mb = BTreeMap::new();
    vram_subsystems_mb.insert("world".to_owned(), bytes_to_mb(sample.vram.world_bytes));
    vram_subsystems_mb.insert("light".to_owned(), bytes_to_mb(sample.vram.light_bytes));
    vram_subsystems_mb.insert("shadow".to_owned(), bytes_to_mb(sample.vram.shadow_bytes));
    vram_subsystems_mb.insert("clouds".to_owned(), bytes_to_mb(sample.vram.clouds_bytes));
    vram_subsystems_mb.insert("haze".to_owned(), bytes_to_mb(sample.vram.haze_bytes));
    vram_subsystems_mb.insert("rain".to_owned(), bytes_to_mb(sample.vram.rain_bytes));
    vram_subsystems_mb.insert("fluid_vis".to_owned(), bytes_to_mb(sample.vram.fluid_vis_bytes));

    SceneStatsReport {
        chunks_l0: sample.render_stats.chunks_l0,
        bricks_coarse: sample.render_stats.bricks_coarse,
        surfaces: sample.render_stats.surfaces,
        draw_calls: sample.render_stats.draw_calls,
        vertices: sample.render_stats.vertices,
        vram_total_mb: bytes_to_mb(sample.vram.total_bytes),
        vram_by_kind_mb,
        vram_subsystems_mb,
        pending_chunks_end: sample.pending_chunks,
        pending_light_cells_end: sample.pending_light_cells,
    }
}

/// Computes a smooth deterministic orbit + pan + close/far zoom pose for benchmark frame
/// `frame_idx` of `total_frames`.
#[must_use]
pub fn bench_camera_pose(
    base_target: [f64; 3],
    base_yaw: f64,
    base_pitch: f64,
    base_distance: f64,
    orbit_radius: f64,
    frame_idx: usize,
    total_frames: usize,
) -> ([f64; 3], f64, f64, f64) {
    let s = frame_idx as f64 / total_frames.max(1) as f64;
    let angle = std::f64::consts::TAU * s;
    let yaw = base_yaw + 360.0 * s;
    let pitch = (base_pitch + 12.0 * (angle * 2.0).sin()).clamp(-80.0, 80.0);
    let distance = (base_distance * (1.0 - 0.35 * (angle * 2.0).sin())).max(2.0);
    let pan_scale = orbit_radius.clamp(1.0, 120.0) * 0.15;
    let target = [
        base_target[0] + pan_scale * angle.sin(),
        base_target[1] + pan_scale * 0.7 * (angle * 2.0).cos(),
        base_target[2],
    ];
    (target, yaw, pitch, distance)
}

fn scene_orbit_baseline(shell: &Shell) -> ([f64; 3], f64, f64, f64, f64) {
    let pane = shell.engine.active_pane();
    let view = shell.engine.view(pane);
    let (centre, radius) = crate::camera::bounds_of(shell.engine.spec(), None, shell.engine.time().seconds());
    let radius = if radius.is_finite() && radius > 0.5 { radius } else { 10.0 };
    (
        view.target,
        view.yaw,
        view.pitch,
        view.distance.max(2.0),
        radius.max(centre[0].hypot(centre[1]) * 0.1 + 4.0),
    )
}

/// Advances the benchmark state machine prior to drawing the frame.
pub(crate) fn step_before_draw(shell: &mut Shell, ctx: &egui::Context, surface: &dyn PaneSurface) {
    if !shell.profiler.is_active() {
        return;
    }
    if shell.profiler.job.is_some() {
        ctx.request_repaint();
    }

    // Detect user-initiated loads while the profiler window is open.
    let loads = shell.engine.loads();
    if shell.profiler.job.is_none()
        && shell.profiler.last_loads_seen.is_some_and(|prev| prev != loads)
        && shell.profiler.live_load.is_none()
    {
        let scene = shell.engine.spec().name.clone();
        shell.profiler.live_load = Some(LoadTracker::new(scene, None, LOAD_TRACK_TIMEOUT_S));
    }
    shell.profiler.last_loads_seen = Some(loads);

    let Some(mut job) = shell.profiler.job.take() else {
        return;
    };

    match &mut job.phase {
        BenchPhase::PrepareScene => {
            if job.reload_current {
                let cmd = format!("load {}", job.current_scene);
                let started = Instant::now();
                let res = shell.engine.run_line(&cmd);
                let load_ms = started.elapsed().as_secs_f64() * 1e3;
                match res {
                    Ok(_) => {
                        shell.untitled = false;
                        shell.world_pick = None;
                        job.phase = BenchPhase::SettlingLoad {
                            tracker: LoadTracker::new(
                                job.current_scene.clone(),
                                Some(load_ms),
                                BENCH_SETTLE_TIMEOUT_S,
                            ),
                        };
                    }
                    Err(why) => {
                        if let Some(saved) = job.saved_camera.take() {
                            shell.engine.preview_camera(
                                saved.pane,
                                saved.target,
                                saved.yaw,
                                saved.pitch,
                                saved.distance,
                            );
                        }
                        let msg = format!("bench `{}` failed: {why}", job.current_scene);
                        shell.engine.note(cav_engine::Level::Error, cav_engine::Subsystem::App, msg.clone());
                        if !job.completed_runs.is_empty() {
                            let summary =
                                shell.profiler.finalize_report(std::mem::take(&mut job.completed_runs));
                            shell.profiler.feedback = Some((
                                format!(
                                    "bench `{}` failed ({why}); partial report saved ({summary})",
                                    job.current_scene
                                ),
                                Instant::now(),
                            ));
                        } else {
                            shell.profiler.feedback = Some((msg, Instant::now()));
                        }
                        shell.console_open = true;
                        return;
                    }
                }
            } else {
                let pane = shell.engine.active_pane();
                let view = shell.engine.view(pane);
                job.saved_camera = Some(SavedCamera {
                    pane,
                    target: view.target,
                    yaw: view.yaw,
                    pitch: view.pitch,
                    distance: view.distance,
                });
                let (base_target, base_yaw, base_pitch, base_distance, orbit_radius) =
                    scene_orbit_baseline(shell);
                job.phase = BenchPhase::Measuring {
                    base_target,
                    base_yaw,
                    base_pitch,
                    base_distance,
                    orbit_radius,
                    frame_idx: 0,
                    samples: Vec::with_capacity(job.frames_target),
                    load_report: None,
                };
            }
        }
        BenchPhase::SettlingLoad { tracker } => {
            let pending_chunks = shell.engine.streaming().pending();
            let world_incomplete = surface.world_incomplete() || surface.has_pending_rig_builds();
            let has_pending_light = surface.has_pending_light_volume();
            if tracker.done || (pending_chunks == 0 && !world_incomplete && !has_pending_light) {
                let load_report = tracker.to_report();
                shell.profiler.latest_load_report = Some(load_report.clone());
                let pane = shell.engine.active_pane();
                let view = shell.engine.view(pane);
                job.saved_camera = Some(SavedCamera {
                    pane,
                    target: view.target,
                    yaw: view.yaw,
                    pitch: view.pitch,
                    distance: view.distance,
                });
                let (base_target, base_yaw, base_pitch, base_distance, orbit_radius) =
                    scene_orbit_baseline(shell);
                job.phase = BenchPhase::Measuring {
                    base_target,
                    base_yaw,
                    base_pitch,
                    base_distance,
                    orbit_radius,
                    frame_idx: 0,
                    samples: Vec::with_capacity(job.frames_target),
                    load_report: Some(load_report),
                };
            }
        }
        BenchPhase::Measuring { .. } => {}
    }

    if let BenchPhase::Measuring {
        base_target,
        base_yaw,
        base_pitch,
        base_distance,
        orbit_radius,
        frame_idx,
        ..
    } = &job.phase
    {
        let pane = shell.engine.active_pane();
        let (target, yaw, pitch, distance) = bench_camera_pose(
            *base_target,
            *base_yaw,
            *base_pitch,
            *base_distance,
            *orbit_radius,
            *frame_idx,
            job.frames_target,
        );
        shell.engine.preview_camera(pane, target, yaw, pitch, distance);
    }

    shell.profiler.job = Some(job);
}

/// Records the completed frame's telemetry sample and advances active load/benchmark state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_after_frame(
    shell: &mut Shell,
    ctx: &egui::Context,
    surface: &dyn PaneSurface,
    cpu_frame_ms: f64,
    engine_step_ms: f64,
    ui_total_ms: f64,
    frame_dt_override_ms: Option<f64>,
) {
    if !shell.profiler.is_active() {
        return;
    }

    let now = Instant::now();
    let frame_dt_ms = frame_dt_override_ms.unwrap_or_else(|| {
        shell.profiler.last_wall_at.map_or(cpu_frame_ms, |prev| now.duration_since(prev).as_secs_f64() * 1e3)
    });
    shell.profiler.last_wall_at = Some(now);

    let (render_prep_ms, render_submit_ms) = surface.frame_phase_ms();
    let ui_ms = (ui_total_ms - render_prep_ms - render_submit_ms).max(0.0);

    let gpu_timing = surface.gpu_timing();
    let gpu_frame_ms = gpu_timing.as_ref().map(|t| t.frame_ms);
    let gpu_passes = gpu_timing
        .map(|t| {
            t.scopes.into_iter().filter(|s| s.level == ScopeLevel::Pass).map(|s| (s.name, s.ms)).collect()
        })
        .unwrap_or_default();

    let render_stats = surface.render_stats().unwrap_or_default();
    let pending_chunks = shell.engine.streaming().pending();
    let world_incomplete = surface.world_incomplete() || surface.has_pending_rig_builds();
    let has_pending_light = surface.has_pending_light_volume();
    let pending_light_cells = surface.pending_light_volume_cells();
    let vram = surface.gpu_vram().unwrap_or_default();
    let workers = crate::platform::worker_pool_stats();

    refresh_environment(shell, ctx, surface);

    let sample = FrameSample {
        frame_dt_ms,
        cpu_frame_ms,
        cpu_phases: CpuPhasesSample { engine_step_ms, ui_ms, render_prep_ms, render_submit_ms },
        gpu_frame_ms,
        gpu_passes,
        render_stats,
        pending_chunks,
        pending_light_cells,
        vram,
        workers,
    };

    if shell.profiler.open {
        if shell.profiler.live_frames.len() >= LIVE_RING_CAP {
            shell.profiler.live_frames.pop_front();
        }
        shell.profiler.live_frames.push_back(sample.clone());
        shell.profiler.live_frame_seq = shell.profiler.live_frame_seq.wrapping_add(1);
    }

    if let Some(tracker) = shell.profiler.live_load.as_mut() {
        tracker.update(frame_dt_ms, pending_chunks, world_incomplete, has_pending_light);
        if tracker.done {
            shell.profiler.latest_load_report = Some(tracker.to_report());
            shell.profiler.live_load = None;
        }
    }

    let Some(mut job) = shell.profiler.job.take() else {
        return;
    };

    let mut finished_summary: Option<String> = None;
    match &mut job.phase {
        BenchPhase::PrepareScene => {}
        BenchPhase::SettlingLoad { tracker } => {
            tracker.update(frame_dt_ms, pending_chunks, world_incomplete, has_pending_light);
        }
        BenchPhase::Measuring { frame_idx, samples, load_report, .. } => {
            samples.push(sample);
            *frame_idx += 1;
            if *frame_idx >= job.frames_target {
                if let Some(saved) = job.saved_camera.take() {
                    shell.engine.preview_camera(
                        saved.pane,
                        saved.target,
                        saved.yaw,
                        saved.pitch,
                        saved.distance,
                    );
                }
                let run = compute_run_report(&job.current_scene, samples, load_report.take());
                job.completed_runs.push(run);
                if let Some(next_scene) = job.queue.pop_front() {
                    job.current_scene = next_scene;
                    job.reload_current = true;
                    job.phase = BenchPhase::PrepareScene;
                } else {
                    finished_summary =
                        Some(shell.profiler.finalize_report(std::mem::take(&mut job.completed_runs)));
                }
            }
        }
    }

    if let Some(summary) = finished_summary {
        shell.engine.note(
            cav_engine::Level::Info,
            cav_engine::Subsystem::App,
            format!("bench complete · {summary}"),
        );
    } else {
        shell.profiler.job = Some(job);
    }
}

fn refresh_environment(shell: &mut Shell, ctx: &egui::Context, surface: &dyn PaneSurface) {
    if !shell.profiler.env_initialized {
        let info = crate::platform::environment_info(ctx);
        let (gpu_adapter, gpu_backend) = surface.gpu_adapter_info().unwrap_or_else(|| {
            (shell.adapter.clone().unwrap_or_else(|| "none (NoSurface)".to_owned()), "none".to_owned())
        });
        shell.profiler.last_env.target = info.target;
        shell.profiler.last_env.user_agent = info.user_agent;
        shell.profiler.last_env.hardware_concurrency = info.hardware_concurrency;
        shell.profiler.last_env.dpr = info.device_pixel_ratio;
        shell.profiler.last_env.gpu_adapter = gpu_adapter;
        shell.profiler.last_env.gpu_backend = gpu_backend;
        shell.profiler.last_env.build_revision = cav_engine::build().revision.to_owned();
        shell.profiler.env_initialized = true;
    }
    let screen = ctx.content_rect().size();
    let dpr = crate::platform::device_pixel_ratio(ctx);
    let dpr = if dpr.is_finite() && dpr > 0.0 { dpr } else { ctx.pixels_per_point() };
    let viewport_px = [(screen.x * dpr).round().max(1.0) as u32, (screen.y * dpr).round().max(1.0) as u32];
    if (dpr - shell.profiler.last_env.dpr).abs() > f32::EPSILON {
        shell.profiler.last_env.dpr = dpr;
    }
    if viewport_px != shell.profiler.last_env.viewport_px {
        shell.profiler.last_env.viewport_px = viewport_px;
    }
}

/// Runs `bench ...` and `profiler ...` console commands on `shell`.
pub(crate) fn run_command(shell: &mut Shell, line: &str) -> Result<String, String> {
    let mut words = line.split_whitespace();
    let cmd = words.next().unwrap_or_default();
    let rest: Vec<&str> = words.collect();
    match (cmd, rest.as_slice()) {
        ("profiler", []) | ("bench", []) => {
            let open = shell.profiler.toggle();
            Ok(if open { "profiler opened".to_owned() } else { "profiler closed".to_owned() })
        }
        ("profiler", _) => Err("`profiler` takes no arguments".to_owned()),
        ("bench", ["open"]) => {
            shell.profiler.set_open(true);
            Ok("profiler opened".to_owned())
        }
        ("bench", ["close"]) => {
            shell.profiler.set_open(false);
            Ok("profiler closed".to_owned())
        }
        ("bench", ["run"]) => {
            let msg = shell
                .profiler
                .start_benchmark(BenchMode::ActiveScene { include_reload: false }, &mut shell.engine)?;
            shell.profiler.set_open(true);
            Ok(msg)
        }
        ("bench", ["run", "suite"]) => {
            let msg = shell.profiler.start_benchmark(BenchMode::FullSuite, &mut shell.engine)?;
            shell.profiler.set_open(true);
            Ok(msg)
        }
        ("bench", ["run", scene]) => {
            let msg = shell
                .profiler
                .start_benchmark(BenchMode::SingleScene((*scene).to_owned()), &mut shell.engine)?;
            shell.profiler.set_open(true);
            Ok(msg)
        }
        ("bench", ["stop"]) => {
            let msg = shell
                .profiler
                .stop_benchmark(&mut shell.engine)
                .unwrap_or_else(|| "no benchmark is running".to_owned());
            shell.engine.note(cav_engine::Level::Info, cav_engine::Subsystem::App, msg.clone());
            Ok(msg)
        }
        ("bench", ["json"]) => {
            let json = shell.profiler.latest_or_live_json().ok_or_else(|| {
                "no benchmark or live profiler telemetry recorded yet (`bench` or `bench run` first)"
                    .to_owned()
            })?;
            shell.engine.note(cav_engine::Level::Info, cav_engine::Subsystem::App, json.clone());
            shell.console_open = true;
            Ok(json)
        }
        _ => Err(format!("`{line}`: bench <run [scene|suite]|stop|json>")),
    }
}

/// Draws the floating **Profiler & Benchmark** window when `shell.profiler.open` is true.
pub(crate) fn draw_window(shell: &mut Shell, ctx: &egui::Context) {
    if !shell.profiler.open {
        return;
    }
    let mut open = shell.profiler.open;
    let room = ctx.content_rect();
    let default_w = (room.width() - 48.0).clamp(360.0, 560.0);
    let max_h = (room.height() - 96.0).max(260.0);

    let resp = egui::Window::new("Profiler & Benchmark")
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .default_width(default_w)
        .max_height(max_h)
        .show(ctx, |ui| {
            egui::ScrollArea::vertical().id_salt("profiler_bench_scroll").show(ui, |ui| {
                draw_live_header(shell, ui);
                ui.separator();
                draw_sparkline(shell, ui);
                ui.separator();
                draw_benchmark_controls(shell, ui);
                ui.separator();
                draw_export_bar(shell, ctx, ui);
                ui.separator();
                draw_subsystems(shell, ui);
            });
        });
    if let Some(inner) = resp {
        shell.layout.buttons.push(("profiler/window".to_owned(), inner.response.rect));
    }

    shell.profiler.set_open(open);
}

fn draw_live_header(shell: &mut Shell, ui: &mut egui::Ui) {
    let cache = shell.profiler.ensure_live_stats();
    let stats = &cache.dt_stats;
    let fps = if stats.mean > 0.0 { 1000.0 / stats.mean } else { 0.0 };
    let hit60 = cache.hit60_pct;
    let frame_count = cache.frame_count;
    let fps_colour = if fps >= 59.5 {
        Color32::from_rgb(0x66, 0xc8, 0x7a)
    } else if fps >= 30.0 {
        theme::WARN
    } else {
        theme::ERROR
    };

    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(format!("{fps:.1} FPS")).monospace().strong().size(15.0).color(fps_colour));
        ui.separator();
        ui.label(
            RichText::new(format!(
                "mean {:.1} · p50 {:.1} · p95 {:.1} · max {:.1} ms",
                stats.mean, stats.p50, stats.p95, stats.max
            ))
            .monospace()
            .size(theme::SMALL_PT),
        );
        ui.separator();
        ui.label(
            RichText::new(format!("60fps {hit60:.0}% ({frame_count}f)"))
                .monospace()
                .size(theme::SMALL_PT)
                .color(theme::WEAK),
        );
    });
}

fn draw_sparkline(shell: &Shell, ui: &mut egui::Ui) {
    let height = 68.0;
    let width = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(vec2(width, height), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 3.0, theme::BACKGROUND);

    let max_scale_ms = shell
        .profiler
        .live_frames
        .iter()
        .map(|f| f.frame_dt_ms)
        .filter(|v| v.is_finite())
        .fold(33.34_f64, f64::max)
        .min(200.0);

    // 16.67 ms = 60 FPS reference line
    let y60 = rect.bottom() - ((TARGET_60FPS_MS / max_scale_ms) as f32).clamp(0.0, 1.0) * rect.height();
    painter.hline(rect.x_range(), y60, Stroke::new(1.0, Color32::from_rgb(0x4a, 0x8a, 0x5c)));
    painter.text(
        pos2(rect.left() + 4.0, (y60 - 11.0).max(rect.top() + 2.0)),
        egui::Align2::LEFT_TOP,
        "16.7 ms (60 FPS)",
        egui::FontId::monospace(9.5),
        Color32::from_rgb(0x7a, 0xc4, 0x8c),
    );

    let frames = &shell.profiler.live_frames;
    if frames.is_empty() {
        return;
    }
    let count = frames.len().min(LIVE_RING_CAP);
    let skip = frames.len().saturating_sub(count);
    let bar_w = (rect.width() / count as f32).max(1.0);
    let start_x = rect.right() - count as f32 * bar_w;
    for (idx, sample) in frames.iter().skip(skip).enumerate() {
        if !sample.frame_dt_ms.is_finite() || sample.frame_dt_ms < 0.0 {
            continue;
        }
        let h_frac = (sample.frame_dt_ms / max_scale_ms).clamp(0.02, 1.0) as f32;
        let bar_h = h_frac * (rect.height() - 2.0);
        let x = start_x + idx as f32 * bar_w;
        let bar_rect = egui::Rect::from_min_max(
            pos2(x, rect.bottom() - bar_h),
            pos2((x + bar_w - 0.5).max(x + 0.5), rect.bottom()),
        );
        let colour = if sample.frame_dt_ms <= TARGET_60FPS_MS {
            Color32::from_rgb(0x4c, 0xaf, 0x6a)
        } else if sample.frame_dt_ms <= 50.0 {
            theme::WARN
        } else {
            theme::ERROR
        };
        painter.rect_filled(bar_rect, 0.0, colour);
    }
}

fn draw_subsystems(shell: &mut Shell, ui: &mut egui::Ui) {
    let cache = shell.profiler.ensure_live_stats().clone();
    let last = shell.profiler.live_frames.back();
    let engine_mean = &cache.engine_step;
    let ui_mean = &cache.ui;
    let prep_mean = &cache.render_prep;
    let sub_mean = &cache.render_submit;

    let cpu_heading = ui.label(RichText::new("CPU Subsystems").strong().size(theme::BODY_PT));
    shell.layout.buttons.push(("profiler/cpu_subsystems".to_owned(), cpu_heading.rect));
    egui::Grid::new("prof_cpu_grid").num_columns(3).spacing([14.0, 2.0]).show(ui, |ui| {
        ui.label(RichText::new("Phase").size(theme::SMALL_PT).color(theme::WEAK));
        ui.label(RichText::new("Last").size(theme::SMALL_PT).color(theme::WEAK));
        ui.label(RichText::new("Mean / p95").size(theme::SMALL_PT).color(theme::WEAK));
        ui.end_row();
        for (name, cur, agg) in [
            ("engine_step", last.map_or(0.0, |s| s.cpu_phases.engine_step_ms), &engine_mean),
            ("ui", last.map_or(0.0, |s| s.cpu_phases.ui_ms), &ui_mean),
            ("render_prep", last.map_or(0.0, |s| s.cpu_phases.render_prep_ms), &prep_mean),
            ("render_submit", last.map_or(0.0, |s| s.cpu_phases.render_submit_ms), &sub_mean),
        ] {
            ui.label(RichText::new(name).monospace().size(theme::SMALL_PT));
            ui.label(RichText::new(format!("{cur:.2} ms")).monospace().size(theme::SMALL_PT));
            ui.label(
                RichText::new(format!("{:.2} / {:.2} ms", agg.mean, agg.p95))
                    .monospace()
                    .size(theme::SMALL_PT)
                    .color(theme::WEAK),
            );
            ui.end_row();
        }
    });

    ui.add_space(4.0);
    if let Some(sample) = last {
        let rs = &sample.render_stats;
        ui.label(RichText::new("Scene, GPU & VRAM").strong().size(theme::BODY_PT));
        ui.label(
            RichText::new(format!(
                "chunks_l0 {} · bricks {} · surfaces {} · draws {} · verts {}",
                rs.chunks_l0, rs.bricks_coarse, rs.surfaces, rs.draw_calls, rs.vertices
            ))
            .monospace()
            .size(theme::SMALL_PT),
        );
        ui.label(
            RichText::new(format!(
                "streaming pending {} · auto_light pending {} · upload {:.1} KiB",
                sample.pending_chunks,
                sample.pending_light_cells,
                rs.bytes_uploaded as f64 / 1024.0
            ))
            .monospace()
            .size(theme::SMALL_PT)
            .color(theme::WEAK),
        );
        ui.label(
            RichText::new(format!(
                "VRAM total {:.1} MiB (world {:.1} · light {:.1} · shadow {:.1} · clouds {:.1})",
                bytes_to_mb(sample.vram.total_bytes),
                bytes_to_mb(sample.vram.world_bytes),
                bytes_to_mb(sample.vram.light_bytes),
                bytes_to_mb(sample.vram.shadow_bytes),
                bytes_to_mb(sample.vram.clouds_bytes),
            ))
            .monospace()
            .size(theme::SMALL_PT),
        );

        if let Some(gpu_ms) = sample.gpu_frame_ms {
            let mut sorted_passes = sample.gpu_passes.clone();
            sorted_passes.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let top_text = if sorted_passes.is_empty() {
                "no pass scopes".to_owned()
            } else {
                const TOP_PASSES: usize = 4;
                let mut text = sorted_passes
                    .iter()
                    .take(TOP_PASSES)
                    .map(|(name, ms)| format!("{} {ms:.2}", name.trim_start_matches("gpu.")))
                    .collect::<Vec<_>>()
                    .join(" · ");
                if sorted_passes.len() > TOP_PASSES {
                    text.push_str(&format!(" · +{} more", sorted_passes.len() - TOP_PASSES));
                }
                text
            };
            ui.label(
                RichText::new(format!("GPU frame {gpu_ms:.2} ms (top: {top_text})"))
                    .monospace()
                    .size(theme::SMALL_PT)
                    .color(theme::GOLD),
            );
            if !sorted_passes.is_empty() {
                egui::CollapsingHeader::new(
                    RichText::new(format!("All GPU passes ({})", sorted_passes.len()))
                        .size(theme::SMALL_PT)
                        .color(theme::WEAK),
                )
                .id_salt("prof_gpu_passes_all")
                .default_open(false)
                .show(ui, |ui| {
                    egui::Grid::new("prof_gpu_passes_grid").num_columns(4).spacing([10.0, 2.0]).show(
                        ui,
                        |ui| {
                            for pair in sorted_passes.chunks(2) {
                                for (name, ms) in pair {
                                    ui.label(
                                        RichText::new(name.trim_start_matches("gpu."))
                                            .monospace()
                                            .size(theme::SMALL_PT)
                                            .color(theme::WEAK),
                                    );
                                    ui.label(
                                        RichText::new(format!("{ms:.2} ms"))
                                            .monospace()
                                            .size(theme::SMALL_PT),
                                    );
                                }
                                ui.end_row();
                            }
                        },
                    );
                });
            }
        }
        if let Some(w) = sample.workers {
            ui.label(
                RichText::new(format!(
                    "Web Workers: {}/{} ready · in-flight {} · queued {} · done {}",
                    w.active_workers, w.workers, w.in_flight_jobs, w.queued_jobs, w.completed_jobs
                ))
                .monospace()
                .size(theme::SMALL_PT)
                .color(theme::WEAK),
            );
        }
    }

    if let Some(load) = &shell.profiler.latest_load_report {
        ui.add_space(4.0);
        ui.label(
            RichText::new(format!(
                "Last load `{}`: cmd {} · 1st frame {} · stream {} · light {} · max stall {:.1} ms",
                load.scene,
                fmt_opt_ms(load.load_command_ms),
                fmt_opt_ms(load.time_to_first_frame_ms),
                fmt_opt_ms(load.time_to_streaming_settled_ms),
                fmt_opt_ms(load.time_to_auto_light_settled_ms),
                load.load_max_stall_ms
            ))
            .monospace()
            .size(theme::SMALL_PT)
            .color(theme::WEAK),
        );
    }
}

fn fmt_opt_ms(val: Option<f64>) -> String {
    val.map_or_else(|| "n/a".to_owned(), |ms| format!("{ms:.0} ms"))
}

fn draw_benchmark_controls(shell: &mut Shell, ui: &mut egui::Ui) {
    ui.label(RichText::new("Deterministic Benchmark Runner").strong().size(theme::BODY_PT));
    let running = shell.profiler.is_running();

    ui.horizontal_wrapped(|ui| {
        let run_active = ui
            .add_enabled(!running, Button::new("Run Active Scene"))
            .on_hover_text("180 frames of deterministic camera orbit + pan + zoom on the active scene");
        shell.layout.buttons.push(("profiler/run_active".to_owned(), run_active.rect));
        if run_active.clicked() {
            let reload = shell.profiler.include_fresh_reload;
            if let Err(why) = shell
                .profiler
                .start_benchmark(BenchMode::ActiveScene { include_reload: reload }, &mut shell.engine)
            {
                shell.profiler.feedback = Some((why, Instant::now()));
            }
        }
        let run_suite = ui.add_enabled(!running, Button::new("Run Complex Suite")).on_hover_text(
            "Loads and benchmarks lighting-plaza, tree-arboretum, aegean-village, alpine-valley",
        );
        shell.layout.buttons.push(("profiler/run_suite".to_owned(), run_suite.rect));
        if run_suite.clicked() {
            let _ = shell.profiler.start_benchmark(BenchMode::ComplexSuite, &mut shell.engine);
        }
        let stop_btn = ui.add_enabled(running, Button::new("Stop"));
        shell.layout.buttons.push(("profiler/stop".to_owned(), stop_btn.rect));
        if stop_btn.clicked()
            && let Some(msg) = shell.profiler.stop_benchmark(&mut shell.engine)
        {
            shell.profiler.feedback = Some((msg, Instant::now()));
        }
        ui.checkbox(&mut shell.profiler.include_fresh_reload, "Include fresh reload");
    });

    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("Scene:").size(theme::SMALL_PT).color(theme::WEAK));
        for scene in SCENE_PICKERS {
            if ui.add_enabled(!running, Button::new(RichText::new(scene).size(theme::SMALL_PT))).clicked() {
                let _ = shell
                    .profiler
                    .start_benchmark(BenchMode::SingleScene(scene.to_owned()), &mut shell.engine);
            }
        }
    });

    if let Some(prog) = shell.profiler.progress() {
        let text = format!(
            "[{}/{}] {} · {} ({}/{})",
            prog.scene_index, prog.total_scenes, prog.scene, prog.phase_label, prog.frame, prog.frames_target
        );
        ui.add(ProgressBar::new(prog.fraction).text(text).desired_width(ui.available_width()));
    } else if let Some(report) = &shell.profiler.latest_report {
        for run in &report.runs {
            let badge = if run.target_60fps_pass { "PASS" } else { "OVER" };
            let col = if run.target_60fps_pass { Color32::from_rgb(0x66, 0xc8, 0x7a) } else { theme::WARN };
            ui.label(
                RichText::new(format!(
                    "[{badge}] {} · {:.1} FPS (p1 {:.1}) · p95 {:.2} ms · 60fps {:.0}% · stalls >50ms: {}",
                    run.scene,
                    run.mean_fps,
                    run.p1_low_fps,
                    run.frame_ms.p95,
                    run.hit_60fps_pct,
                    run.stalls.over_50ms
                ))
                .monospace()
                .size(theme::SMALL_PT)
                .color(col),
            );
        }
    }
}

fn draw_export_bar(shell: &mut Shell, ctx: &egui::Context, ui: &mut egui::Ui) {
    let has_json = shell.profiler.latest_report.is_some() || !shell.profiler.live_frames.is_empty();
    let scene_slug = shell
        .profiler
        .latest_report
        .as_ref()
        .map(|r| {
            if r.runs.len() > 1 {
                "suite".to_owned()
            } else {
                r.runs.first().map_or_else(|| shell.engine.spec().name.clone(), |run| run.scene.clone())
            }
        })
        .unwrap_or_else(|| shell.engine.spec().name.clone());

    ui.horizontal(|ui| {
        let copy_btn = ui
            .add_enabled(has_json, Button::new("Copy JSON"))
            .on_hover_text("Copy the benchmark (or live snapshot) JSON report to the clipboard");
        shell.layout.buttons.push(("profiler/copy_json".to_owned(), copy_btn.rect));
        if copy_btn.clicked()
            && let Some(json) = shell.profiler.latest_or_live_json()
        {
            match crate::platform::copy_text_to_clipboard(ctx, &json) {
                Ok(()) => {
                    let kb = json.len() as f64 / 1024.0;
                    shell.profiler.feedback = Some((format!("Copied JSON ({kb:.1} KB)!"), Instant::now()));
                }
                Err(why) => {
                    shell.profiler.feedback = Some((format!("Copy failed: {why}"), Instant::now()));
                }
            }
        }

        let download_btn = ui
            .add_enabled(has_json, Button::new("Download JSON"))
            .on_hover_text("Download cavendish-benchmark-<scene>.json");
        shell.layout.buttons.push(("profiler/download_json".to_owned(), download_btn.rect));
        if download_btn.clicked()
            && let Some(json) = shell.profiler.latest_or_live_json()
        {
            let filename = format!("cavendish-benchmark-{scene_slug}.json");
            match crate::platform::download_json_file(&filename, &json) {
                Ok(msg) => {
                    shell.profiler.feedback = Some((msg, Instant::now()));
                }
                Err(why) => {
                    shell.profiler.feedback = Some((format!("Download failed: {why}"), Instant::now()));
                }
            }
        }

        if let Some((msg, at)) = &shell.profiler.feedback {
            if at.elapsed().as_secs_f64() < 5.0 {
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.label(RichText::new(msg).size(theme::SMALL_PT).color(theme::GOLD));
                });
            } else {
                shell.profiler.feedback = None;
            }
        }
    });

    if has_json {
        egui::CollapsingHeader::new("JSON Summary Preview").default_open(false).show(ui, |ui| {
            if let Some(json) = shell.profiler.cached_preview_json() {
                egui::ScrollArea::vertical().id_salt("prof_json_preview").max_height(180.0).show(ui, |ui| {
                    ui.add(
                        egui::Label::new(
                            RichText::new(json).monospace().size(theme::SMALL_PT).color(theme::WEAK),
                        )
                        .wrap(),
                    );
                });
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::headless::{context, run_frames};
    use crate::panes::NoSurface;

    #[test]
    fn percentile_and_60fps_hit_rate_math_is_exact_and_safe_on_empty() {
        // Empty and non-finite inputs must never panic or produce NaN.
        let empty = summarize_ms(&[]);
        assert_eq!(empty, StatSummary::default());
        let empty_run = compute_run_report("void", &[], None);
        assert_eq!(empty_run.frames_measured, 0);
        assert_eq!(empty_run.mean_fps, 0.0);
        assert_eq!(empty_run.hit_60fps_pct, 0.0);
        assert!(!empty_run.target_60fps_pass);

        let non_finite = summarize_ms(&[f64::NAN, f64::INFINITY, -5.0]);
        assert_eq!(non_finite, StatSummary::default());

        // Exact percentiles on 1..=100 ms.
        let seq: Vec<f64> = (1..=100).map(f64::from).collect();
        let summary = summarize_ms(&seq);
        assert!((summary.mean - 50.5).abs() < 1e-12);
        assert_eq!(summary.p50, 50.0);
        assert_eq!(summary.p95, 95.0);
        assert_eq!(summary.p99, 99.0);
        assert_eq!(summary.max, 100.0);

        // Stall buckets, 60/120 FPS hit rates, and pass/fail verdicts.
        let dts = [
            4.0, 8.0, 8.33, 10.0, 16.0, 16.67, // 6 frames <= 16.67 ms (3 <= 8.33 ms)
            20.0, 55.0, 120.0, 550.0, // 4 frames > 16.67 ms; stalls: >50=3, >100=2, >500=1
        ];
        let samples: Vec<FrameSample> = dts
            .iter()
            .map(|&dt| FrameSample {
                frame_dt_ms: dt,
                cpu_frame_ms: dt * 0.5,
                cpu_phases: CpuPhasesSample {
                    engine_step_ms: 1.0,
                    ui_ms: 1.5,
                    render_prep_ms: 2.0,
                    render_submit_ms: 1.0,
                },
                ..Default::default()
            })
            .collect();
        let run = compute_run_report("room", &samples, None);
        assert_eq!(run.frames_measured, 10);
        assert!((run.hit_60fps_pct - 60.0).abs() < 1e-9);
        assert!((run.hit_120fps_pct - 30.0).abs() < 1e-9);
        assert_eq!(run.stalls.over_50ms, 3);
        assert_eq!(run.stalls.over_100ms, 2);
        assert_eq!(run.stalls.over_500ms, 1);
        assert_eq!(run.stalls.max_stall_ms, 550.0);
        assert!(!run.target_60fps_pass);

        // Passing control: 20 frames at 10.0 ms -> 100 FPS, p95 = 10.0 ms <= 16.67 ms.
        let fast: Vec<FrameSample> = (0..20)
            .map(|_| FrameSample { frame_dt_ms: 10.0, cpu_frame_ms: 5.0, ..Default::default() })
            .collect();
        let pass_run = compute_run_report("room", &fast, None);
        assert!(pass_run.target_60fps_pass);
        assert!((pass_run.mean_fps - 100.0).abs() < 1e-9);
        assert!((pass_run.hit_60fps_pct - 100.0).abs() < 1e-9);
    }

    #[test]
    fn json_report_schema_and_round_trip_preserve_all_fields() {
        let mut vram = GpuVramSnapshot {
            total_bytes: 32 * 1024 * 1024,
            world_bytes: 16 * 1024 * 1024,
            light_bytes: 4 * 1024 * 1024,
            ..Default::default()
        };
        vram.by_kind[GpuMemoryKind::ChunkMeshes.index()] = 16 * 1024 * 1024;

        let sample = FrameSample {
            frame_dt_ms: 12.5,
            cpu_frame_ms: 4.2,
            cpu_phases: CpuPhasesSample {
                engine_step_ms: 1.1,
                ui_ms: 0.9,
                render_prep_ms: 1.4,
                render_submit_ms: 0.8,
            },
            gpu_frame_ms: Some(9.5),
            gpu_passes: vec![("gpu.cull", 0.7), ("gpu.scene", 7.2)],
            render_stats: RenderFrameStats {
                chunks_l0: 42,
                bricks_coarse: 18,
                surfaces: 6,
                vertices: 120_000,
                draw_calls: 24,
                indirect_draws: 12,
                chunks_drawn: 36,
                bricks_marched: 12,
                pending_light_cells: 0,
                bytes_uploaded: 65_536,
                prep_ms: 1.4,
                submit_ms: 0.8,
            },
            pending_chunks: 0,
            pending_light_cells: 0,
            vram,
            workers: Some(LaneStats {
                workers: 4,
                active_workers: 4,
                in_flight_jobs: 1,
                queued_jobs: 0,
                completed_jobs: 15,
            }),
        };

        let load_phase = LoadPhaseReport {
            scene: "alpine-valley".to_owned(),
            load_command_ms: Some(45.0),
            time_to_first_frame_ms: Some(62.0),
            time_to_streaming_settled_ms: Some(420.0),
            time_to_auto_light_settled_ms: Some(810.0),
            timed_out: false,
            load_max_stall_ms: 34.0,
            load_stalls_over_50ms: 0,
            load_stalls_over_100ms: 0,
            load_stalls_over_500ms: 0,
        };
        let run = compute_run_report("alpine-valley", &[sample.clone(), sample], Some(load_phase));
        let report = BenchmarkReport {
            schema_version: SCHEMA_VERSION,
            kind: "benchmark".to_owned(),
            environment: EnvironmentReport {
                target: "wasm32".to_owned(),
                user_agent: Some("TestBrowser/1.0".to_owned()),
                hardware_concurrency: Some(8),
                viewport_px: [1440, 900],
                dpr: 1.0,
                gpu_adapter: "TestGPU".to_owned(),
                gpu_backend: "BrowserWebGpu".to_owned(),
                build_revision: "deadbeef".to_owned(),
                timestamp_iso: "2026-12-22T00:00:00Z".to_owned(),
            },
            runs: vec![run.clone()],
            target_60fps_pass: run.target_60fps_pass,
        };

        let json = serde_json::to_string_pretty(&report).expect("serialize benchmark report");
        let val: serde_json::Value = serde_json::from_str(&json).expect("valid JSON value");
        assert_eq!(val["schema_version"], SCHEMA_VERSION);
        assert!(val["environment"].is_object());
        assert_eq!(val["runs"].as_array().map(Vec::len), Some(1));
        assert!(val["runs"][0]["frame_ms"].is_object());
        assert!(val["runs"][0]["cpu_phases_ms"].is_object());
        assert!(val["runs"][0]["scene_stats"].is_object());
        assert!(val["runs"][0]["target_60fps_pass"].is_boolean());
        assert_eq!(val["runs"][0]["scene_stats"]["chunks_l0"], 42);
        assert_eq!(val["runs"][0]["scene_stats"]["surfaces"], 6);
        assert_eq!(val["runs"][0]["workers"]["workers"], 4);

        let round_trip: BenchmarkReport = serde_json::from_str(&json).expect("round-trip deserialize");
        assert_eq!(round_trip, report);
    }

    #[test]
    fn bench_console_commands_and_ui_complete_with_zero_journal_edits() {
        let mut shell = Shell::new();
        assert!(!shell.profiler.is_active(), "idle profiler starts inactive");
        assert!(!shell.profiler.open);

        // `bench` and `profiler` toggle the window without touching the engine journal.
        shell.run("bench").unwrap();
        assert!(shell.profiler.open);
        assert_eq!(shell.engine.journal().len(), 0);
        shell.run("bench").unwrap();
        assert!(!shell.profiler.open);
        assert_eq!(shell.engine.journal().len(), 0);

        shell.run("profiler").unwrap();
        assert!(shell.profiler.open);

        // `bench run` starts scripted run on active scene (`room`) and finishes after 180 frames.
        let ctx = context();
        let mut clock = 0.0;
        let size = [1280, 720];
        shell.run("bench run").unwrap();
        assert!(shell.profiler.is_running());

        for _ in 0..DEFAULT_BENCH_FRAMES {
            run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new()]);
        }
        assert!(!shell.profiler.is_running(), "benchmark completes after DEFAULT_BENCH_FRAMES");
        assert_eq!(shell.engine.journal().len(), 0, "active-scene benchmark makes zero journal edits");

        let report = shell.profiler.latest_report().expect("benchmark produced a report");
        assert_eq!(report.runs.len(), 1);
        assert_eq!(report.runs[0].scene, "room");
        assert_eq!(report.runs[0].frames_measured, DEFAULT_BENCH_FRAMES);

        let json = shell.run("bench json").expect("bench json returns valid JSON");
        let parsed: BenchmarkReport =
            serde_json::from_str(&json).expect("bench json is valid BenchmarkReport");
        assert_eq!(parsed.schema_version, SCHEMA_VERSION);
        assert_eq!(parsed.runs[0].frames_measured, DEFAULT_BENCH_FRAMES);

        // `bench stop` halts an active run early and computes a partial summary.
        shell.run("bench run").unwrap();
        assert!(shell.profiler.is_running());
        for _ in 0..15 {
            run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new()]);
        }
        let stopped_msg = shell.run("bench stop").unwrap();
        assert!(stopped_msg.contains("stopped early"), "{stopped_msg}");
        assert!(!shell.profiler.is_running());
        let partial = shell.profiler.latest_report().expect("partial report after early stop");
        assert_eq!(partial.runs[0].frames_measured, 15);
        assert_eq!(shell.engine.journal().len(), 0, "bench stop leaves journal untouched");

        // Clicking the footer ms readout toggles the Profiler & Benchmark window.
        shell.profiler.set_open(false);
        shell.frame_ms = Some(16.6);
        run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new()]);
        let btn_rect =
            shell.layout().button("profiler").expect("footer ms pill registered as profiler button");
        run_frames(
            &ctx,
            &mut shell,
            &mut NoSurface,
            size,
            &mut clock,
            vec![
                vec![egui::Event::PointerMoved(btn_rect.center())],
                vec![egui::Event::PointerButton {
                    pos: btn_rect.center(),
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: egui::Modifiers::NONE,
                }],
                vec![egui::Event::PointerButton {
                    pos: btn_rect.center(),
                    button: egui::PointerButton::Primary,
                    pressed: false,
                    modifiers: egui::Modifiers::NONE,
                }],
                vec![],
            ],
        );
        assert!(shell.profiler.open, "clicking footer ms pill opens Profiler & Benchmark");
        assert_eq!(shell.engine.journal().len(), 0);
    }

    #[test]
    fn mid_suite_failure_preserves_completed_runs_and_camera_and_env_cache_hold() {
        let mut shell = Shell::new();
        let ctx = context();
        let mut clock = 0.0;
        let size = [1280, 720];

        // Start a custom job where scene 1 succeeds (active room without reload) and scene 2 is a missing
        // library scene whose load fails in PrepareScene.
        let pane = shell.engine.active_pane();
        let (orig_yaw, orig_pitch, orig_distance) = {
            let v = shell.engine.view(pane);
            (v.yaw, v.pitch, v.distance)
        };
        shell.profiler.set_open(true);
        shell.profiler.job = Some(BenchJob {
            queue: VecDeque::from(["no-such-library-scene".to_owned()]),
            total_scenes: 2,
            current_scene: "room".to_owned(),
            reload_current: false,
            frames_target: 6,
            phase: BenchPhase::PrepareScene,
            completed_runs: Vec::new(),
            saved_camera: None,
        });
        assert!(shell.profiler.is_benchmarking());

        // Advance through Measuring frames of scene 1 + 1 step where scene 2 fails PrepareScene.
        for _ in 0..7 {
            run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new()]);
        }

        assert!(!shell.profiler.is_benchmarking(), "failed suite halts cleanly");
        let report = shell
            .profiler
            .latest_report()
            .expect("partial report with completed run 1 is preserved after scene 2 fails");
        assert_eq!(report.runs.len(), 1);
        assert_eq!(report.runs[0].scene, "room");
        assert_eq!(report.runs[0].frames_measured, 6);
        assert!(!report.environment.timestamp_iso.is_empty(), "timestamp populated on finalize");
        assert!(
            shell.profiler.feedback.as_ref().is_some_and(|(m, _)| m.contains("partial report saved")),
            "visible partial report feedback set: {:?}",
            shell.profiler.feedback
        );

        // Camera returned cleanly to orig_view after measuring completed.
        let after_view = shell.engine.view(pane);
        assert!((after_view.yaw - orig_yaw).abs() < 1e-9);
        assert!((after_view.pitch - orig_pitch).abs() < 1e-9);
        assert!((after_view.distance - orig_distance).abs() < 1e-9);

        // Re-entrant `bench run` while mid-flight restores the interrupted job's saved_camera cleanly.
        shell.run("bench run").unwrap();
        for _ in 0..10 {
            run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new()]);
        }
        assert!(shell.profiler.is_benchmarking());
        let mid_yaw = shell.engine.view(pane).yaw;
        assert!((mid_yaw - orig_yaw).abs() > 1e-4, "camera orbited away during benchmark");

        // Re-starting while running restores orig_view first, and live env stays cached.
        assert!(shell.profiler.env_initialized);
        shell.run("bench run").unwrap();
        let restored_yaw = shell.engine.view(pane).yaw;
        // Right after start_benchmark it was already snapped back to orig_yaw.
        assert!((restored_yaw - orig_yaw).abs() < 1e-9);

        // Preview JSON cache populates cleanly and matches cached_preview_json across frames.
        assert!(shell.profiler.cached_preview_json().is_some());
        shell.run("bench stop").unwrap();
    }

    #[test]
    fn window_places_benchmark_controls_and_export_above_subsystems() {
        let mut shell = Shell::new();
        shell.profiler.set_open(true);
        shell.profiler.live_frames.push_back(FrameSample {
            frame_dt_ms: 8.5,
            cpu_frame_ms: 3.1,
            gpu_frame_ms: Some(4.8),
            gpu_passes: vec![
                ("gpu.scene", 2.9),
                ("gpu.hiz_phase1", 0.5),
                ("gpu.hiz", 0.4),
                ("gpu.cull", 0.3),
                ("gpu.clouds", 0.7),
            ],
            ..Default::default()
        });

        let ctx = context();
        let mut clock = 0.0;
        let size = [1280, 720];
        run_frames(&ctx, &mut shell, &mut NoSurface, size, &mut clock, vec![Vec::new(), Vec::new()]);

        let win = shell.layout().button("profiler/window").expect("profiler/window rect");
        let run_active = shell.layout().button("profiler/run_active").expect("profiler/run_active rect");
        let run_suite = shell.layout().button("profiler/run_suite").expect("profiler/run_suite rect");
        let copy_json = shell.layout().button("profiler/copy_json").expect("profiler/copy_json rect");
        let download_json =
            shell.layout().button("profiler/download_json").expect("profiler/download_json rect");
        let subsystems = shell.layout().button("profiler/cpu_subsystems").expect("profiler/cpu_subsystems");

        for (label, rect) in [
            ("run_active", run_active),
            ("run_suite", run_suite),
            ("copy_json", copy_json),
            ("download_json", download_json),
        ] {
            assert!(
                win.contains_rect(rect),
                "{label} ({rect:?}) must be visible inside profiler window ({win:?}) without scrolling"
            );
            assert!(
                rect.bottom() <= subsystems.top() + 1.0,
                "{label} ({rect:?}) must sit above CPU Subsystems ({subsystems:?})"
            );
        }
    }

    #[test]
    fn live_stats_cache_matches_untracked_summaries_and_invalidates_on_seq() {
        let mut prof = ProfilerBench::new();
        for i in 1..=10 {
            prof.live_frames.push_back(FrameSample {
                frame_dt_ms: f64::from(i) * 2.0,
                cpu_phases: CpuPhasesSample {
                    engine_step_ms: f64::from(i) * 0.2,
                    ui_ms: f64::from(i) * 0.3,
                    render_prep_ms: f64::from(i) * 0.4,
                    render_submit_ms: f64::from(i) * 0.1,
                },
                ..Default::default()
            });
        }
        prof.live_frame_seq = 1;
        let cached = prof.ensure_live_stats().clone();
        let dts: Vec<f64> = prof.live_frames.iter().map(|f| f.frame_dt_ms).collect();
        let uis: Vec<f64> = prof.live_frames.iter().map(|f| f.cpu_phases.ui_ms).collect();
        assert_eq!(cached.dt_stats, summarize_ms(&dts));
        assert_eq!(cached.ui, summarize_phase_ms(&uis));

        prof.live_frames.push_back(FrameSample {
            frame_dt_ms: 40.0,
            cpu_phases: CpuPhasesSample { ui_ms: 9.0, ..Default::default() },
            ..Default::default()
        });
        prof.live_frame_seq = 2;
        let updated = prof.ensure_live_stats().clone();
        let dts2: Vec<f64> = prof.live_frames.iter().map(|f| f.frame_dt_ms).collect();
        let uis2: Vec<f64> = prof.live_frames.iter().map(|f| f.cpu_phases.ui_ms).collect();
        assert_eq!(updated.dt_stats, summarize_ms(&dts2));
        assert_eq!(updated.ui, summarize_phase_ms(&uis2));
    }
}
