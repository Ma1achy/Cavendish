//! `cav profile run`: one scene, one script, profiled, with the outputs written.
//!
//! The scripts (`docs/research/profiler.md` §6.1):
//!
//! * `flythrough` — the scripted camera over the scene's world, offscreen, as `cav bench
//!   flythrough` flies it (the gravity read beside the frame by default, `--read off` to hold it
//!   off); `--drain` empties the streaming and meshing queues before each frame, so the draw
//!   counters are exact `work.*`. Needs a GPU. The profile covers the frame loop, not the load.
//! * `read` — the world read: one tower at a tolerance (`--tower`, `--tolerance`) as `cav bench
//!   tower` reads it, or, with neither, every tower as `cav run` does (`cav bench read`).
//! * `bake` — `cav run`'s signal bake and bundle export.
//! * `exec:<file>` — the console statements in a file, run on the scene.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use cav_prof::State;
use cav_prof::scripts::ScriptMode;

use super::collect::{Collector, reset_now};
use super::load::{LoadSampler, cpu_name};
use super::model::{Build, GpuInfo, Summary, TraceInfo};
use super::summary::{RunInfo, build_summary};
use super::text;
use super::trace::{DEFAULT_LIMITS, TraceLimits, write_trace};
use crate::args::Args;
use crate::bench;

/// The `wgpu` the workspace pins (`Cargo.toml`; a test keeps the two equal).
pub const WGPU_VERSION: &str = "30.0.2";

/// The environment variable that plants a slowdown in one span (`span.name:+50%`).
pub const PLANT_ENV: &str = "CAV_PROF_PLANT";

/// The script a run plays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Script {
    /// The scripted flight; `drain` for the synchronous variant.
    Flythrough {
        /// Whether the queues are drained before each frame.
        drain: bool,
    },
    /// The world read.
    Read,
    /// The signal bake.
    Bake,
    /// The console statements in this file.
    Exec(PathBuf),
}

impl Script {
    /// The counter-rule mode of the script.
    #[must_use]
    pub fn mode(&self) -> ScriptMode {
        match self {
            Self::Flythrough { drain: true } => ScriptMode::FlythroughDrain,
            Self::Flythrough { drain: false } => ScriptMode::FlythroughAsync,
            Self::Read => ScriptMode::Read,
            Self::Bake => ScriptMode::Bake,
            Self::Exec(_) => ScriptMode::Exec,
        }
    }
}

/// What `cav profile run` was asked.
#[derive(Clone, Debug)]
pub struct RunArgs {
    /// The scene: a library name or a `.ron` file.
    pub scene: String,
    /// The script.
    pub script: Script,
    /// Frames to fly.
    pub frames: usize,
    /// Pixels, width and height.
    pub size: [u32; 2],
    /// Camera speed, metres a second.
    pub speed: f64,
    /// A world cache directory.
    pub cache: Option<PathBuf>,
    /// Whether the read runs beside the frame.
    pub read_beside: bool,
    /// The tower to read (from 1), where one is asked for.
    pub tower: Option<usize>,
    /// The tolerance of a single-tower read, radians.
    pub tolerance: Option<f64>,
    /// Record the fine `L2` spans too.
    pub detail: bool,
    /// Where the outputs go.
    pub out: PathBuf,
    /// An enforced frame budget, milliseconds.
    pub budget_ms: Option<f64>,
    /// An enforced wall budget for the scripts that draw no frames, seconds.
    pub budget_s: Option<f64>,
    /// A frame this long stops the flight, milliseconds.
    pub max_frame_ms: f64,
    /// The trace's limits.
    pub limits: TraceLimits,
    /// The command line, as the summary records it.
    pub command: String,
}

/// The options `cav profile run` takes.
pub const RUN_OPTIONS: &[&str] = &[
    "script",
    "frames",
    "size",
    "speed",
    "cache",
    "read",
    "tower",
    "tolerance",
    "out",
    "budget-ms",
    "budget-s",
    "max-frame-ms",
    "threads",
];
/// The flags `cav profile run` takes.
pub const RUN_FLAGS: &[&str] = &["detail", "drain"];

fn number<T: std::str::FromStr>(args: &mut Args, name: &str, what: &str) -> Result<Option<T>, String> {
    args.option(name).map(|t| t.parse::<T>().map_err(|_| format!("--{name} {t}: {what}"))).transpose()
}

/// Reads `cav profile run`'s arguments.
///
/// # Errors
/// A bad option, a missing scene, a script that is not one of `flythrough`, `read`, `bake`,
/// `exec:<file>`.
pub fn parse(rest: &[String]) -> Result<(RunArgs, Option<usize>), String> {
    let mut args = Args::parse_with_flags(rest, RUN_OPTIONS, RUN_FLAGS)?;
    let drain = args.flag("drain");
    let detail = args.flag("detail");
    let script = args.option("script").ok_or("run needs --script flythrough|read|bake|exec:<file>")?;
    let script = match script.as_str() {
        "flythrough" => Script::Flythrough { drain },
        "read" => Script::Read,
        "bake" => Script::Bake,
        other => match other.strip_prefix("exec:") {
            Some(file) if !file.is_empty() => Script::Exec(PathBuf::from(file)),
            _ => return Err(format!("--script {other}: flythrough, read, bake or exec:<file>")),
        },
    };
    if drain && !matches!(script, Script::Flythrough { .. }) {
        return Err("--drain is for --script flythrough".into());
    }
    let frames = number::<usize>(&mut args, "frames", "a count of frames")?.unwrap_or(600);
    if !(1..=100_000).contains(&frames) {
        return Err(format!("--frames {frames}: from 1 to 100000"));
    }
    let size = match args.option("size") {
        None => [1280, 720],
        // The bench's own parser: each side 1 to 8192, so a hostile size cannot ask the owner's
        // graphics card for a target of 100000 x 100000 pixels.
        Some(s) => crate::parse_size(&s).map_err(|e| format!("--size: {e}"))?,
    };
    let speed = number::<f64>(&mut args, "speed", "metres a second")?.unwrap_or(15.0);
    if !(speed > 0.0 && speed <= 1000.0) {
        return Err(format!("--speed {speed}: metres a second, more than 0 and at most 1000"));
    }
    let read_beside = match args.option("read").as_deref() {
        None | Some("beside") => true,
        Some("off") => false,
        Some(other) => return Err(format!("--read {other}: off (the frame alone) or beside")),
    };
    let tower = number::<usize>(&mut args, "tower", "a tower number from 1")?;
    let tolerance = number::<f64>(&mut args, "tolerance", "radians, more than 0")?;
    if tolerance.is_some_and(|t| !(t.is_finite() && t > 0.0)) {
        return Err("--tolerance: radians, more than 0".into());
    }
    let budget_ms = number::<f64>(&mut args, "budget-ms", "milliseconds, more than 0")?;
    let budget_s = number::<f64>(&mut args, "budget-s", "seconds, more than 0")?;
    if budget_ms.is_some_and(|b| !(b.is_finite() && b > 0.0))
        || budget_s.is_some_and(|b| !(b.is_finite() && b > 0.0))
    {
        return Err("--budget-ms and --budget-s: more than 0".into());
    }
    let max_frame_ms = number::<f64>(&mut args, "max-frame-ms", "milliseconds")?.unwrap_or(250.0);
    // NaN would make `ms > max_frame_ms` never true and turn off the guard that stops a frame
    // from holding the owner's desktop.
    if !(max_frame_ms.is_finite() && max_frame_ms > 0.0) {
        return Err(format!("--max-frame-ms {max_frame_ms}: milliseconds, finite and more than 0"));
    }
    if budget_ms.is_some() && !matches!(script, Script::Flythrough { .. }) {
        return Err("--budget-ms is a frame budget: it needs --script flythrough (use --budget-s)".into());
    }
    let threads = number::<usize>(&mut args, "threads", "from 1 to 64")?;
    if threads.is_some_and(|t| !(1..=64).contains(&t)) {
        return Err("--threads: from 1 to 64".into());
    }
    let cache = args.option("cache").map(PathBuf::from);
    let out = PathBuf::from(args.option("out").unwrap_or_else(|| "target/prof/run".to_owned()));
    let [scene]: [String; 1] = args.finish(1)?.try_into().map_err(|_| "run takes one scene")?;
    Ok((
        RunArgs {
            scene,
            script,
            frames,
            size,
            speed,
            cache,
            read_beside,
            tower,
            tolerance,
            detail,
            out,
            budget_ms,
            budget_s,
            max_frame_ms,
            limits: DEFAULT_LIMITS,
            command: format!("cav profile run {}", rest.join(" ")),
        },
        threads,
    ))
}

fn git(args: &[&str]) -> Option<String> {
    let out = std::process::Command::new("git").args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_owned())
}

/// The binary's description.
#[must_use]
pub fn build_info() -> Build {
    let mut features = Vec::new();
    if cfg!(feature = "prof") {
        features.push("prof".to_owned());
    }
    Build {
        git: git(&["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unknown".into()),
        dirty: git(&["status", "--porcelain"]).map(|s| !s.is_empty()),
        profile: if cfg!(debug_assertions) { "debug" } else { "release" }.into(),
        features,
        rustc: option_env!("CAV_RUSTC").unwrap_or("unknown").into(),
        wgpu: WGPU_VERSION.into(),
        os: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
    }
}

/// What a script printed and what it measured on its own.
#[derive(Default)]
struct Played {
    /// Text for the person (the bench's own lines).
    printed: String,
    /// Extra parameters to record.
    params: BTreeMap<String, String>,
    /// The graphics adapter, for a frame script.
    gpu: Option<GpuInfo>,
}

fn play(a: &RunArgs) -> Result<Played, String> {
    let mut played = Played::default();
    match &a.script {
        Script::Flythrough { drain } => {
            let gpu = cav_gpu::Gpu::new()?;
            let info = gpu.adapter.get_info();
            played.gpu = Some(GpuInfo {
                name: info.name.clone(),
                backend: format!("{:?}", info.backend),
                driver: format!("{} {}", info.driver, info.driver_info).trim().to_owned(),
            });
            drop(gpu);
            let options = bench::FlythroughOptions {
                drain: *drain,
                reset_prof_after_load: false,
                on_loaded: Some(reset_now),
            };
            let read = if a.read_beside { bench::ReadMode::Beside } else { bench::ReadMode::Off };
            let csv = bench::flythrough_with_options(
                &a.scene,
                a.frames,
                a.size,
                a.speed,
                a.cache.clone(),
                a.max_frame_ms,
                read,
                options,
            )?;
            std::fs::write(a.out.join("frames.csv"), &csv).map_err(|e| format!("frames.csv: {e}"))?;
            for line in csv.lines() {
                if let Some(rest) = line.strip_prefix("# lod:") {
                    for part in rest.split(',') {
                        let part = part.trim();
                        if let Some(v) = part.strip_prefix("tau ") {
                            played.params.insert("lod_tau_px".into(), v.trim_end_matches(" px").to_owned());
                        } else if let Some(v) = part.strip_prefix("max tau_eff ") {
                            played
                                .params
                                .insert("lod_tau_eff_px".into(), v.trim_end_matches(" px").to_owned());
                        } else if let Some(v) = part.strip_prefix("max tau_app_eff ") {
                            played
                                .params
                                .insert("lod_tau_app_eff_px".into(), v.trim_end_matches(" px").to_owned());
                        } else if let Some(v) = part.strip_prefix("max world bytes ") {
                            played.params.insert("lod_world_resident_bytes".into(), v.to_owned());
                        }
                    }
                }
            }
            played.printed = csv.lines().filter(|l| l.starts_with('#')).collect::<Vec<_>>().join("\n") + "\n";
        }
        Script::Read => {
            if a.tower.is_some() || a.tolerance.is_some() {
                let (tower, tolerance) = (a.tower.unwrap_or(1), a.tolerance.unwrap_or(1e-2));
                cav_prof::tag!("script", "read");
                let read = bench::tower_read(&a.scene, tower, tolerance)?;
                played.printed = bench::tower_text(&a.scene, tower, tolerance, &read);
                if let Some(cpu) = read.read_cpu_s {
                    played.params.insert("read_cpu_s".into(), format!("{cpu:.3}"));
                }
            } else {
                played.printed =
                    bench::read(&bench::ReadBench { scene: &a.scene, twice: false, edit: None })?;
            }
        }
        Script::Bake => {
            let dir = a.out.join("bake-bundle");
            let mut session = crate::session::Session::new();
            session.engine.set_patience(std::time::Duration::from_secs(3600));
            session.load(&a.scene)?;
            session.engine.apply(cav_engine::Command::Export {
                what: cav_engine::ExportKind::Bundle,
                to: dir.display().to_string(),
            })?;
            let (_, signal) = session.engine.signal();
            let signal = signal.ok_or("the bundle was written from no signal")?;
            played.printed = format!("bake: {} tower(s), {} shot(s)\n", signal.towers, signal.clock.len());
            // The bundle's bytes are not the profile's: keep only the profile.
            let _ = std::fs::remove_dir_all(&dir);
        }
        Script::Exec(file) => {
            let script = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
            let mut session = crate::session::Session::new();
            session.engine.set_patience(std::time::Duration::from_secs(600));
            session.load(&a.scene)?;
            for line in cav_engine::console::statements(&script) {
                let answer = session.engine.run_line(line).map_err(|e| format!("`{line}`: {e}"))?;
                played.printed.push_str(&answer);
                played.printed.push('\n');
            }
        }
    }
    Ok(played)
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Runs the script profiled and writes `trace.json`, `summary.json` and `summary.txt` into
/// `a.out`. Returns the summary (its verdict holds the exit code).
///
/// # Errors
/// When profiling is not compiled in, the script fails, or a file cannot be written.
pub fn run(a: &RunArgs) -> Result<Summary, String> {
    if !cfg!(feature = "prof") {
        return Err("this binary was built without the `prof` feature: there is nothing to profile".into());
    }
    std::fs::create_dir_all(&a.out).map_err(|e| format!("{}: {e}", a.out.display()))?;
    // A planted slowdown (`CAV_PROF_PLANT=read.walk:+50%`): a known, real difference for
    // `cav profile compare` to find (PR-S2). It is recorded in the summary's params.
    let plant = std::env::var(PLANT_ENV).ok().filter(|v| !v.is_empty());
    let planted =
        plant.as_deref().map(cav_prof::parse_plant).transpose().map_err(|e| format!("{PLANT_ENV}: {e}"))?;
    let sampler = LoadSampler::start();
    cav_prof::reset();
    cav_prof::set_state(if a.detail { State::Detail } else { State::Spans });
    if let Some((name, fraction)) = &planted {
        cav_prof::set_plant(name, *fraction);
    }
    cav_prof::tag!("scene", &a.scene);
    cav_prof::tag!("script", a.script.mode().as_str());
    let collector = Collector::start();
    let started_unix_s = unix_now();
    let started = Instant::now();
    let played = play(a);
    let wall_s = started.elapsed().as_secs_f64();
    let capture = collector.finish();
    cav_prof::set_state(State::Off);
    cav_prof::clear_plant();
    let load = sampler.finish();
    let played = match played {
        Ok(played) => played,
        Err(why) => {
            // A script that fails writes no summary (exit 1), but what it recorded before failing
            // is kept: the trace is the clue to where it went wrong.
            let partial = a.out.join("trace.partial.json");
            let kept = std::fs::File::create(&partial)
                .and_then(|f| write_trace(std::io::BufWriter::new(f), &capture, a.limits))
                .is_ok();
            return Err(if kept {
                format!("{why} (what was recorded is in {})", partial.display())
            } else {
                why
            });
        }
    };
    print!("{}", played.printed);

    let trace_path = a.out.join("trace.json");
    let file = std::fs::File::create(&trace_path).map_err(|e| format!("{}: {e}", trace_path.display()))?;
    let stats = write_trace(std::io::BufWriter::new(file), &capture, a.limits)
        .map_err(|e| format!("{}: {e}", trace_path.display()))?;
    let trace = TraceInfo {
        file: Some("trace.json".into()),
        events: stats.events,
        bytes: stats.bytes,
        dropped: stats.dropped,
        records_lost: capture.records_lost,
        truncated: stats.dropped > 0 || capture.records_lost > 0,
    };
    let mut params = played.params;
    params.insert("frames_asked".into(), a.frames.to_string());
    params.insert("state".into(), if a.detail { "detail" } else { "spans" }.into());
    if let Some(spec) = plant {
        params.insert("plant".into(), spec);
    }
    if matches!(a.script, Script::Flythrough { .. }) {
        params.insert("read_mode".into(), if a.read_beside { "beside" } else { "off" }.into());
        params.insert("size".into(), format!("{}x{}", a.size[0], a.size[1]));
        params.insert("speed".into(), a.speed.to_string());
    }
    if let Some(t) = a.tower {
        params.insert("tower".into(), t.to_string());
    }
    if let Some(t) = a.tolerance {
        params.insert("tolerance".into(), format!("{t:e}"));
    }
    let info = RunInfo {
        command: a.command.clone(),
        scene: a.scene.clone(),
        script: a.script.mode(),
        params,
        started_unix_s,
        wall_s,
        threads_used: cav_sim::read::threads() as u32,
        budget_ms: a.budget_ms,
        budget_s: a.budget_s,
        frames_asked: if matches!(a.script, Script::Flythrough { .. }) { a.frames as u64 } else { 0 },
        build: build_info(),
        cpu: cpu_name(),
        cores: std::thread::available_parallelism().map_or(1, |n| n.get() as u32),
        gpu: played.gpu,
        load,
        trace,
    };
    let summary = build_summary(&capture, &info);
    write_outputs(&a.out, &summary)?;
    Ok(summary)
}

/// Writes `summary.json` and `summary.txt` into `dir`.
///
/// # Errors
/// When a file cannot be written.
pub fn write_outputs(dir: &Path, summary: &Summary) -> Result<(), String> {
    let json = serde_json::to_string_pretty(summary).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("summary.json"), json + "\n").map_err(|e| format!("summary.json: {e}"))?;
    std::fs::write(dir.join("summary.txt"), text::render(summary)).map_err(|e| format!("summary.txt: {e}"))
}
