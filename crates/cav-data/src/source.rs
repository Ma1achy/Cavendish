//! The windows a dataset has, one by one (TASK-S11-13, `docs/slices/S11.md` §2 "Windows").
//!
//! [`Dataset::windows`] says how many windows the source makes; [`Dataset::window`] makes window
//! `i`, from nothing but the spec and `i`, so windows can be made in any order on any number of
//! threads with the same bytes (row D1). Each source decides what window `i` is:
//! - `Scenes`: scene `i` ([`Dataset::scene`]), one window at the scene's start, or at the
//!   varied `window.start`;
//! - `Long`: the one scene of the run, a window at the start keyed by
//!   `(root_seed, STREAM_DATASET_WINDOW, 0, i)` over `[from, to - length]`;
//! - `Runs`: the windows of the recorded bundles, in the bundles' order, each bundle cut in
//!   consecutive windows from its first readout.
//!
//! A scene that fails is a ledger [`Entry`] and the build goes on; so is a window the read refuses.

use std::path::Path;

use cav_core::cadence::{keyed, unit};
use cav_core::time::Time;
use serde_json::Value;

use crate::events::EventLog;
use crate::ledger::{Entry, Stage};
use crate::scene::{Dataset, Made};
use crate::spec::{STREAM_DATASET_SEED, STREAM_DATASET_WINDOW, Source, SpecError, SplitBy};
use crate::split::{self, Side, Splitter};
use crate::window::{Arrays, Column, Data, Failure, Request, read_window};

/// Long-run window starts lie on a grid of this many to the second (2¹⁰).
pub const GRID_PER_SECOND: f64 = 1024.0;

/// What a run over a range of windows made: the windows kept with their side, the ledger of those
/// that failed, and how many the long run's guard dropped.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Built {
    /// The windows kept, in window order, each with its side of the split.
    pub windows: Vec<(WindowOut, Side)>,
    /// The failures, counted by code.
    pub ledger: crate::ledger::Ledger,
    /// Windows dropped by the guard around a block edge (`SplitBy::Block` on a `Long` source).
    pub dropped: u64,
}

/// One window made, with the facts a split and a manifest need.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowOut {
    /// Its number in the dataset.
    pub index: u64,
    /// Its arrays.
    pub arrays: Arrays,
    /// The interval `[from, to)` of launch times it covers.
    pub interval: [Time; 2],
    /// `meta.scene_seed`.
    pub scene_seed: u64,
    /// `meta.scene_hash`.
    pub scene_hash: String,
    /// The unit the split keys on (scene seed, family value, or the long run's block).
    pub unit: String,
    /// The long run's block, when the source is `Long`.
    pub block: Option<i64>,
}

/// One bundle of a `Runs` source, as far as its windows need.
#[derive(Clone, Debug)]
pub(crate) struct RunInfo {
    dir: String,
    first: Time,
    windows: u64,
}

impl Dataset {
    /// How many windows the source makes before any is dropped or fails.
    #[must_use]
    pub fn windows(&self) -> u64 {
        match &self.spec.source {
            Source::Scenes { count, .. } => *count,
            Source::Long { windows, .. } => *windows,
            Source::Runs { .. } => self.runs.iter().map(|r| r.windows).sum(),
        }
    }

    /// Makes windows `range` in order, one after another: a failure is a ledger entry and the run
    /// goes on; a window the guard drops is counted. (The engine's build runs the same calls on
    /// the pool; the bytes do not depend on which.)
    #[must_use]
    pub fn build(&self, range: std::ops::Range<u64>) -> Built {
        let mut built = Built::default();
        for i in range {
            match self.window(i) {
                Ok(w) => match self.side_of(&w) {
                    Some(side) => built.windows.push((w, side)),
                    None => built.dropped += 1,
                },
                Err(entry) => built.ledger.push(entry),
            }
        }
        built
    }

    /// The scene a `Long` source reads windows from: made once, from scene 0's seed.
    fn long_scene(&self) -> Result<&Made, Entry> {
        self.long.get_or_init(|| self.scene(0)).as_ref().map_err(Clone::clone)
    }

    /// Window `i`, with no events: the run has no log of its own until S29's events are in
    /// (`crate::events`).
    ///
    /// # Errors
    /// A ledger [`Entry`]: the scene failed ([`Dataset::scene`]) or the window did not read.
    pub fn window(&self, i: u64) -> Result<WindowOut, Entry> {
        self.window_with_log(i, &EventLog::empty())
    }

    /// Window `i` with the run's events and recording.
    ///
    /// # Errors
    /// As [`Dataset::window`].
    ///
    /// # Panics
    /// When `i` is not below [`Dataset::windows`].
    pub fn window_with_log(&self, i: u64, log: &EventLog) -> Result<WindowOut, Entry> {
        assert!(i < self.windows(), "window {i} of {}", self.windows());
        match &self.spec.source {
            Source::Scenes { .. } => {
                let made = self.scene(i)?;
                let length = self.length_for(&made);
                let from = made.window_start.unwrap_or(Time::ZERO);
                let unit = made.family.clone().unwrap_or_else(|| made.seed.to_string());
                self.read(i, &made, [from, from + length], log, unit, None)
            }
            Source::Long { from, to, .. } => {
                let made = self.long_scene()?;
                let length = self.length_for(made);
                // Starts lie on a grid of 2⁻¹⁰ s: exact in an `f64` at any instant of a run of
                // decades, so a person can give the same window to `cav run --from --to`.
                let ticks = ((to.since(*from) - length).max(0.0) * GRID_PER_SECOND).floor();
                let pick = (ticks * unit(self.spec.root_seed, STREAM_DATASET_WINDOW, 0, i)).floor();
                let start = *from + pick / GRID_PER_SECOND;
                let block = split::block_of(start.since(Time::ZERO), self.spec.split.block);
                self.read(i, made, [start, start + length], log, format!("block {block}"), Some(block))
            }
            Source::Runs { .. } => self.run_window(i),
        }
    }

    fn length_for(&self, made: &Made) -> f64 {
        self.spec.window_seconds(Some(made.spec.array.instrument.cycle)).expect("checked by Dataset::new")
    }

    fn read(
        &self,
        index: u64,
        made: &Made,
        interval: [Time; 2],
        log: &EventLog,
        unit: String,
        block: Option<i64>,
    ) -> Result<WindowOut, Entry> {
        let request = Request {
            scene: &made.spec,
            window: interval,
            reference: self.spec.window.reference,
            log,
            unit_body: self.unit_body,
            scene_hash: &made.hash,
            scene_seed: made.seed,
            noise_seed: keyed(made.seed, STREAM_DATASET_SEED, 1, self.spec.noise.seed),
        };
        let arrays = read_window(&request).map_err(|f: Failure| Entry {
            index,
            stage: Stage::Read,
            subject: f.subject,
            code: f.code,
            value: None,
            bound: None,
            message: f.message,
        })?;
        Ok(WindowOut {
            index,
            arrays,
            interval,
            scene_seed: made.seed,
            scene_hash: made.hash.clone(),
            unit,
            block,
        })
    }

    /// The side of the split window `w` is on, or `None` when the guard around a long run's block
    /// edge drops it (counted by the caller). Every source but `Long` keeps every window.
    #[must_use]
    pub fn side_of(&self, w: &WindowOut) -> Option<Side> {
        let s = &self.spec.split;
        let splitter = Splitter::new(&s.salt, s.val, s.test);
        match (&s.by, w.block, &self.spec.source) {
            (SplitBy::Block, Some(_), Source::Long { guard, .. }) => {
                let (side, kept) = split::keeps(
                    &splitter,
                    s.block,
                    *guard,
                    w.interval[0].since(Time::ZERO),
                    w.interval[1].since(Time::ZERO),
                );
                kept.then_some(side)
            }
            _ => Some(splitter.side(&w.unit)),
        }
    }

    /// Makes the dataset's `Runs` source known: reads each bundle's extent.
    pub(crate) fn read_runs(spec: &crate::spec::DatasetSpec) -> Result<Vec<RunInfo>, SpecError> {
        let Source::Runs { bundles } = &spec.source else { return Ok(Vec::new()) };
        let length = spec.window_seconds(None)?;
        if length <= 0.0 {
            return Err(SpecError::Invalid {
                field: "window.length".into(),
                why:
                    "a recorded run is cut by a length in seconds, not by shots of an array it does not have"
                        .into(),
            });
        }
        bundles
            .iter()
            .map(|dir| {
                let run = BundleRun::open(dir)?;
                let (first, last) = run.extent().ok_or_else(|| SpecError::Run {
                    bundle: dir.clone(),
                    why: "it has no shot at all".into(),
                })?;
                let windows = (last.since(first) / length).floor() as u64 + 1;
                Ok(RunInfo { dir: dir.clone(), first, windows })
            })
            .collect()
    }

    fn run_window(&self, i: u64) -> Result<WindowOut, Entry> {
        let length = self.spec.window_seconds(None).expect("checked");
        let (mut left, mut found) = (i, None);
        for run in &self.runs {
            if left < run.windows {
                found = Some((run, left));
                break;
            }
            left -= run.windows;
        }
        let (run, n) = found.expect("window below the count");
        let fail = |code, message: String| Entry {
            index: i,
            stage: Stage::Read,
            subject: run.dir.clone(),
            code,
            value: None,
            bound: None,
            message,
        };
        let from = run.first + length * n as f64;
        let to = from + length;
        let bundle = BundleRun::open(&run.dir).map_err(|e| fail("read_refused", e.to_string()))?;
        let arrays =
            bundle.window([from, to], self.spec.window.reference).map_err(|why| fail("read_refused", why))?;
        let hash = bundle.hash();
        Ok(WindowOut {
            index: i,
            arrays,
            interval: [from, to],
            scene_seed: 0,
            unit: run.dir.clone(),
            scene_hash: hash,
            block: None,
        })
    }
}

// ================================ recorded runs: bundles ================================

/// A bundle `cav run` wrote, read back: only the arrays a window of the `shots` table needs.
struct BundleRun {
    dir: String,
    towers: usize,
    rows: usize,
    phase: Vec<f64>,
    channels: Vec<f64>,
    mask: Vec<bool>,
    valid: Vec<bool>,
    span: Vec<i64>,
    offset: Vec<f64>,
    estimate: Vec<f64>,
    mass: Vec<f64>,
    labels: Vec<String>,
    manifest: Value,
}

fn npy_f64(dir: &Path, name: &str) -> Result<(Vec<usize>, Vec<f64>), String> {
    let bytes = std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
    cav_core::npy::parse(&bytes).and_then(cav_core::npy::Array::into_f64).map_err(|e| format!("{name}: {e}"))
}

fn npy_bool(dir: &Path, name: &str) -> Result<Vec<bool>, String> {
    let bytes = std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
    cav_core::npy::parse(&bytes)
        .and_then(cav_core::npy::Array::into_bool)
        .map(|(_, v)| v)
        .map_err(|e| format!("{name}: {e}"))
}

/// A little-endian `i64` array of an `.npy` file (version 1 to 3 header), which `cav_core::npy`
/// does not read.
fn npy_i64(dir: &Path, name: &str) -> Result<Vec<i64>, String> {
    let bytes = std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
    let (at, len) = match bytes.get(6) {
        Some(1) if bytes.len() >= 10 => (10, usize::from(u16::from_le_bytes([bytes[8], bytes[9]]))),
        Some(2 | 3) if bytes.len() >= 12 => {
            (12, u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize)
        }
        _ => return Err(format!("{name}: not an .npy file")),
    };
    let header = std::str::from_utf8(bytes.get(at..at + len).ok_or(format!("{name}: truncated header"))?)
        .map_err(|_| format!("{name}: header is not text"))?;
    if !header.contains("<i8") {
        return Err(format!("{name}: not little-endian int64"));
    }
    let data = &bytes[at + len..];
    if data.len() % 8 != 0 {
        return Err(format!("{name}: the data is not whole 8-byte values"));
    }
    Ok(data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().expect("8 bytes"))).collect())
}

impl BundleRun {
    fn open(dir: &str) -> Result<Self, SpecError> {
        let run = |why: String| SpecError::Run { bundle: dir.to_owned(), why };
        let path = Path::new(dir);
        let text = std::fs::read_to_string(path.join("manifest.json"))
            .map_err(|e| run(format!("manifest.json: {e}")))?;
        let manifest: Value = serde_json::from_str(&text).map_err(|e| run(format!("manifest.json: {e}")))?;
        if manifest.get("cavendish_bundle").is_none() {
            return Err(run("manifest.json is not a bundle's (no `cavendish_bundle`)".into()));
        }
        let version = manifest["cavendish_bundle"].as_u64().unwrap_or(0);
        if version < 6 {
            return Err(run(format!(
                "bundle version {version}: a recorded run needs version 6 (the channels)"
            )));
        }
        let (shape, phase) = npy_f64(path, "signal.npy").map_err(&run)?;
        let [rows, towers] = shape[..] else { return Err(run("signal.npy is not (T, D)".into())) };
        let (_, channels) = npy_f64(path, "channel.npy").map_err(&run)?;
        let (_, offset) = npy_f64(path, "time_offset.npy").map_err(&run)?;
        let (_, estimate) = npy_f64(path, "error_estimate.npy").map_err(&run)?;
        let (_, mass) = npy_f64(path, "source_mass.npy").map_err(&run)?;
        let labels = (0..mass.len()).map(|n| format!("body {}", n + 1)).collect();
        Ok(Self {
            dir: dir.to_owned(),
            towers,
            rows,
            phase,
            channels,
            mask: npy_bool(path, "mask.npy").map_err(&run)?,
            valid: npy_bool(path, "valid.npy").map_err(&run)?,
            span: npy_i64(path, "time_span.npy").map_err(&run)?,
            offset,
            estimate,
            mass,
            labels,
            manifest,
        })
    }

    fn time(&self, cell: usize) -> Time {
        Time::new(self.span[cell], self.offset[cell])
    }

    /// The first and last readout of any tower.
    fn extent(&self) -> Option<(Time, Time)> {
        let mut found: Option<(Time, Time)> = None;
        for cell in (0..self.rows * self.towers).filter(|&c| self.mask[c]) {
            let t = self.time(cell);
            found =
                Some(found.map_or((t, t), |(a, b)| (if t < a { t } else { a }, if t > b { t } else { b })));
        }
        found
    }

    fn hash(&self) -> String {
        crate::scene::sha256_hex(self.manifest.to_string().as_bytes())
    }

    /// The window's shots: those of each tower read out in `[from, to)`, in the bundle's order.
    fn window(&self, [from, to]: [Time; 2], _reference: crate::spec::Reference) -> Result<Arrays, String> {
        let towers = self.towers;
        let picked: Vec<Vec<usize>> = (0..towers)
            .map(|d| {
                (0..self.rows)
                    .map(|k| k * towers + d)
                    .filter(|&c| self.mask[c] && self.time(c) >= from && self.time(c) < to)
                    .collect()
            })
            .collect();
        let rows = picked.iter().map(Vec::len).max().unwrap_or(0);
        let cells = rows * towers;
        let (mut phase, mut time) = (vec![0.0; cells], vec![f64::NAN; cells]);
        let (mut span, mut mask) = (vec![0_i64; cells], vec![false; cells]);
        let mut ledger = vec![0.0; cells];
        let mut channels = [vec![0.0; cells], vec![0.0; cells], vec![0.0; cells], vec![0.0; cells]];
        for (d, cells_of) in picked.iter().enumerate() {
            for (k, &c) in cells_of.iter().enumerate() {
                let at = k * towers + d;
                let t = self.time(c);
                (time[at], span[at]) = (t.offset(), t.span());
                mask[at] = self.valid[c];
                phase[at] = self.phase[c];
                ledger[at] = if self.valid[c] { self.estimate.get(d).copied().unwrap_or(0.0) } else { 0.0 };
                for (n, channel) in channels.iter_mut().enumerate() {
                    channel[at] = self.channels[c * 4 + n];
                }
            }
        }
        let bodies = self.mass.len();
        let shape = [rows, towers];
        let mut out = Arrays::default();
        let mut push = |name: &str, shape: &[usize], data: Data| {
            out.columns.push(Column { name: name.to_owned(), shape: shape.to_vec(), data });
        };
        let recorded: Vec<bool> = (0..cells).map(|c| time[c].is_finite()).collect();
        let [targets, ambient, uldm, noise] = channels;
        push("shots.phase", &shape, Data::F64(phase));
        push("shots.readout_time", &shape, Data::F64(time));
        push("shots.time_span", &shape, Data::I64(span));
        push("shots.mask", &shape, Data::Bool(mask));
        push("shots.recorded", &shape, Data::Bool(recorded));
        push("shots.channel.targets", &shape, Data::F64(targets));
        push("shots.channel.ambient", &shape, Data::F64(ambient));
        push("shots.channel.uldm", &shape, Data::F64(uldm));
        push("shots.channel.noise", &shape, Data::F64(noise));
        push("shots.ledger", &shape, Data::F64(ledger));
        // A recording holds no truth at each tower's readout: the bundle's tracks are on the
        // array's nominal clock. They are NaN here, as for a source absent at that time.
        push(
            "tracks.position@shot",
            &[rows, towers, bodies, 3],
            Data::F64(vec![f64::NAN; cells * bodies * 3]),
        );
        push("tracks.position@ref", &[bodies, 3], Data::F64(vec![f64::NAN; bodies * 3]));
        push("tracks.velocity@ref", &[bodies, 3], Data::F64(vec![f64::NAN; bodies * 3]));
        push("sources.mass", &[bodies], Data::F64(self.mass.clone()));
        push("sources.kind", &[bodies], Data::Text(vec!["body".into(); bodies]));
        push("sources.channel", &[bodies], Data::Text(vec!["target".into(); bodies]));
        push("sources.population", &[bodies], Data::Text(vec![String::new(); bodies]));
        push("sources.member", &[bodies], Data::I64(vec![-1; bodies]));
        push("sources.template", &[bodies], Data::Text(self.labels.clone()));
        for (name, data) in [
            ("events.kind", Data::Text(Vec::new())),
            ("events.start", Data::F64(Vec::new())),
            ("events.start_span", Data::I64(Vec::new())),
            ("events.end", Data::F64(Vec::new())),
            ("events.end_span", Data::I64(Vec::new())),
            ("events.source", Data::I64(Vec::new())),
            ("events.label", Data::Text(Vec::new())),
        ] {
            push(name, &[0], data);
        }
        push("meta.scene_hash", &[], Data::Text(vec![self.hash()]));
        push("meta.preset", &[], Data::Text(vec!["recorded".into()]));
        push("meta.scene_seed", &[], Data::U64(vec![0]));
        push("meta.noise_seed", &[], Data::U64(vec![0]));
        push("meta.window_start", &[], Data::F64(vec![from.offset()]));
        push("meta.window_span", &[], Data::I64(vec![from.span()]));
        let names: Vec<&str> = out.columns.iter().map(|c| c.name.as_str()).collect();
        crate::fields::check_columns(&names).map_err(|e| format!("{e:?}"))?;
        let _ = &self.dir;
        Ok(out)
    }
}
