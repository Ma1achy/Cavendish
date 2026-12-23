//! The debug views and counter sets as one data table (`ui/debug.ron`), and what answers them.
//!
//! Every row is a **view** (a pane overlay: `debug show <id> on|off`), a **counter set** (a query:
//! `debug dump <id>`) or a **profile** verb (`profile start|stop|status|summary|span|diff`). The
//! console, `cav debug`, the MCP tools and the window's panels all read this one table, and each
//! row's console line is a [`Request`](crate::Request) like any other, so none of them is a second
//! path into the engine.
//!
//! The engine never reads the profiler's values (a source scan in `cav-sim` holds every engine
//! crate to that, so that profiling cannot change a number). What it asks of the profiler it asks
//! through a [`DebugHost`] a client installs ([`Engine::set_debug_host`]): `cav-debug` is the one
//! that reads `cav-prof`. Without a host, views and the table work and a counter set says so.
//!
//! ## Forms and caps
//! Every answer has a JSON form (schema [`SCHEMA`], `cav-debug/1`, compact, one line) and a text
//! form of at most [`MAX_TEXT_LINES`] lines. A response never grows past its cap, and the cap is
//! stated in it: JSON carries `cap_bytes` and, when something was left out, `truncated` saying what
//! ([`cap_json`]); text ends in a line saying how much was left out ([`cap_text`]). A cap is never
//! applied silently.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use cav_sim::voxel_view::Overlay;
use cav_sim::world::lod_view::WorldOverlay;

use crate::engine::Engine;

/// The table's compiled-in text (the page has no files to read).
pub const TABLE_RON: &str = include_str!("../ui/debug.ron");

/// The counter sets by row id (`ui/debug_counters.ron`): which counters and gauges a set shows and
/// its rates. They name the profiler's counters, so they are compiled in only with `prof` and a
/// build without the profiler holds no such name (`PR-P3`).
#[cfg(feature = "prof")]
pub const COUNTERS_RON: &str = include_str!("../ui/debug_counters.ron");

/// The schema every JSON answer of this module names, and the table declares.
pub const SCHEMA: &str = "cav-debug/1";

/// The most lines a text answer of a view or a counter set has.
pub const MAX_TEXT_LINES: usize = 10;

/// The most bytes a JSON answer of a view or a counter set has, unless the caller asks for less.
pub const MAX_JSON_BYTES: usize = 8 * 1024;

/// What a pane overlay field of a view row switches (the closed set the code handles).
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub enum ViewField {
    /// `Overlay::world = Level`: the render and read cut's boxes by level.
    WorldLevel,
    /// `Overlay::leaves`.
    Leaves,
    /// `Overlay::tree`: every node coloured by depth.
    TreeDepth,
    /// `Overlay::bands`.
    Bands,
    /// `Overlay::world = Octree`: the kept octree's nodes by level.
    WorldOctree,
    /// `Overlay::audio_rays`: listener, sources, and acoustic propagation rays (`TASK-S31-11`).
    AudioRays,
    /// `Overlay::audio_probes`: world-snapped acoustic reverberation probes (`TASK-S31-11`).
    AudioProbes,
    /// `Overlay::fluid.slice.enabled`: axis-aligned 2D fluid slice (`TASK-S8-06`).
    FluidSlice,
    /// `Overlay::fluid.volume.enabled`: 3D volumetric fluid ray-marching (`TASK-S8-06`).
    FluidVolume,
    /// `Overlay::fluid.streamlines.enabled`: 3D RK4 fluid streamlines (`TASK-S8-06`).
    FluidStreamlines,
    /// `Overlay::fluid` 2D slice showing tower gravitational response weight (`TASK-S8-03`).
    FluidResponse,
    /// `Overlay::fluid` 2D slice showing signed cell phase contribution (`TASK-S8-03`).
    FluidContribution,
    /// `Overlay::fluid.free_surface`: 3D fluid free-surface mesh (`Smooth` or `Voxel`).
    FluidSurface,
    /// `Overlay::fluid.octree_grid`: adaptive `OctreeGrid` debug wireframe overlay.
    FluidOctree,
}

impl ViewField {
    /// Whether `overlay` shows this view.
    #[must_use]
    pub fn is_on(self, overlay: &Overlay) -> bool {
        match self {
            Self::WorldLevel => overlay.world == WorldOverlay::Level,
            Self::WorldOctree => overlay.world == WorldOverlay::Octree,
            Self::Leaves => overlay.leaves,
            Self::TreeDepth => overlay.tree.is_some(),
            Self::Bands => overlay.bands,
            Self::AudioRays => overlay.audio_rays,
            Self::AudioProbes => overlay.audio_probes,
            Self::FluidSlice => overlay.fluid.slice.enabled,
            Self::FluidVolume => overlay.fluid.volume.enabled,
            Self::FluidStreamlines => overlay.fluid.streamlines.enabled,
            Self::FluidResponse => {
                overlay.fluid.slice.enabled
                    && overlay.fluid.slice.field == cav_sim::fluid_vis::FluidFieldSpec::TowerResponse
            }
            Self::FluidContribution => {
                overlay.fluid.slice.enabled
                    && overlay.fluid.slice.field == cav_sim::fluid_vis::FluidFieldSpec::PhaseContribution
            }
            Self::FluidSurface => overlay.fluid.free_surface,
            Self::FluidOctree => overlay.fluid.octree_grid,
        }
    }

    /// `overlay` with this view on or off; every other part of it as it was. Switching off a view
    /// that is not the one the shared `world` field holds leaves that field alone.
    #[must_use]
    pub fn set(self, mut overlay: Overlay, on: bool) -> Overlay {
        let world_of = |word: WorldOverlay, overlay: &mut Overlay| {
            if on {
                overlay.world = word;
            } else if overlay.world == word {
                overlay.world = WorldOverlay::None;
            }
        };
        match self {
            Self::WorldLevel => world_of(WorldOverlay::Level, &mut overlay),
            Self::WorldOctree => world_of(WorldOverlay::Octree, &mut overlay),
            Self::Leaves => overlay.leaves = on,
            Self::TreeDepth => {
                overlay.tree = if on { Some(overlay.tree.unwrap_or_default()) } else { None };
            }
            Self::Bands => overlay.bands = on,
            Self::AudioRays => overlay.audio_rays = on,
            Self::AudioProbes => overlay.audio_probes = on,
            Self::FluidSlice => overlay.fluid.slice.enabled = on,
            Self::FluidVolume => overlay.fluid.volume.enabled = on,
            Self::FluidStreamlines => overlay.fluid.streamlines.enabled = on,
            Self::FluidResponse => {
                if on {
                    overlay.fluid.slice.enabled = true;
                    overlay.fluid.slice.field = cav_sim::fluid_vis::FluidFieldSpec::TowerResponse;
                } else if overlay.fluid.slice.field == cav_sim::fluid_vis::FluidFieldSpec::TowerResponse {
                    overlay.fluid.slice.enabled = false;
                }
            }
            Self::FluidContribution => {
                if on {
                    overlay.fluid.slice.enabled = true;
                    overlay.fluid.slice.field = cav_sim::fluid_vis::FluidFieldSpec::PhaseContribution;
                } else if overlay.fluid.slice.field == cav_sim::fluid_vis::FluidFieldSpec::PhaseContribution {
                    overlay.fluid.slice.enabled = false;
                }
            }
            Self::FluidSurface => overlay.fluid.free_surface = on,
            Self::FluidOctree => overlay.fluid.octree_grid = on,
        }
        overlay
    }
}

/// A quantity worked out from a counter set's readings.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub enum Rate {
    /// `part / (part + other)`, a share of 0 to 1 over the whole run: a hit rate.
    Share(String, String, String),
    /// A counter's change per second since the set was last dumped.
    PerSecond(String, String),
}

impl Rate {
    /// What the rate is called.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::Share(label, ..) | Self::PerSecond(label, _) => label,
        }
    }
}

/// A counter set: which of the profiler's counters and gauges it shows, by name prefix.
///
/// Its names come from `ui/debug_counters.ron`, which is compiled in only with `prof`; without it
/// the set is empty (the table's `Counters(())`), hence `default` on every field.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields, default)]
pub struct CounterSet {
    /// Counters whose name starts with any of these (`docs/profile/spans.md`).
    pub counters: Vec<String>,
    /// Gauges whose name starts with any of these.
    pub gauges: Vec<String>,
    /// Quantities worked out from them.
    pub rates: Vec<Rate>,
}

/// Which profiler command a profile row is.
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
pub enum ProfileVerb {
    /// `profile start`.
    Start,
    /// `profile stop`.
    Stop,
    /// `profile status`.
    Status,
    /// `profile summary`.
    Summary,
    /// `profile span`.
    Span,
    /// `profile diff`.
    Diff,
}

impl ProfileVerb {
    /// The word after `profile`.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Stop => "stop",
            Self::Status => "status",
            Self::Summary => "summary",
            Self::Span => "span",
            Self::Diff => "diff",
        }
    }
}

/// What a row is.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
pub enum Kind {
    /// A pane overlay.
    View(ViewField),
    /// A query over counters.
    Counters(CounterSet),
    /// A profiler command.
    Profile(ProfileVerb),
}

impl Kind {
    /// The word JSON gives the kind.
    #[must_use]
    pub const fn word(&self) -> &'static str {
        match self {
            Self::View(_) => "view",
            Self::Counters(_) => "counters",
            Self::Profile(_) => "profile",
        }
    }
}

/// One row of the table.
#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct Row {
    /// The stable name: `overlay.…`, `counters.…` or `profile.…`.
    pub id: String,
    /// What a menu or a panel calls it.
    pub label: String,
    /// One sentence on what it shows.
    pub about: String,
    /// What it is.
    pub kind: Kind,
    /// The console line that does it.
    pub line: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    schema: String,
    rows: Vec<Row>,
}

/// The table's rows, in file order.
///
/// # Panics
/// When the compiled-in table does not parse or does not declare [`SCHEMA`]; the tests read it.
#[must_use]
pub fn rows() -> &'static [Row] {
    static ROWS: OnceLock<Vec<Row>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let table: Table = ron::from_str(TABLE_RON).unwrap_or_else(|why| panic!("ui/debug.ron: {why}"));
        assert_eq!(table.schema, SCHEMA, "ui/debug.ron declares another schema");
        #[cfg(feature = "prof")]
        let rows = fill_counters(table.rows, COUNTERS_RON).unwrap_or_else(|why| panic!("{why}"));
        #[cfg(not(feature = "prof"))]
        let rows = table.rows;
        rows
    })
}

/// Puts each counter set of `text` (`ui/debug_counters.ron`: `(row id, set)` pairs) into the row of
/// that id.
///
/// # Errors
/// Text that does not parse, an id that is no counter row, or an id given twice.
#[cfg(feature = "prof")]
fn fill_counters(mut rows: Vec<Row>, text: &str) -> Result<Vec<Row>, String> {
    let sets: Vec<(String, CounterSet)> =
        ron::from_str(text).map_err(|why| format!("ui/debug_counters.ron: {why}"))?;
    let mut seen = Vec::new();
    for (id, set) in sets {
        if seen.contains(&id) {
            return Err(format!("ui/debug_counters.ron gives `{id}` twice"));
        }
        let Some(Row { kind: Kind::Counters(slot), .. }) = rows.iter_mut().find(|r| r.id == id) else {
            return Err(format!(
                "ui/debug_counters.ron names `{id}`, which is no counter set of ui/debug.ron"
            ));
        };
        *slot = set;
        seen.push(id);
    }
    Ok(rows)
}

/// The row named `id`.
///
/// # Errors
/// An unknown id, with the nearest ids (those sharing its first word, else all of them).
pub fn row(id: &str) -> Result<&'static Row, String> {
    rows().iter().find(|r| r.id == id).ok_or_else(|| {
        let prefix = id.split('.').next().unwrap_or(id);
        let near: Vec<&str> =
            rows().iter().map(|r| r.id.as_str()).filter(|n| n.starts_with(prefix)).collect();
        let list = if near.is_empty() { rows().iter().map(|r| r.id.as_str()).collect() } else { near };
        format!("`{id}` is not a debug row; try {}", list.join(", "))
    })
}

/// How the profiler is running, as a host reports it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Level {
    /// Counters and gauges only.
    Counters,
    /// Counters and the `L0` and `L1` spans (the default).
    Spans,
    /// Everything, `L2` spans included.
    Detail,
}

impl Level {
    /// The word `profile start` takes.
    #[must_use]
    pub fn parse(word: &str) -> Option<Self> {
        match word {
            "counters" => Some(Self::Counters),
            "spans" => Some(Self::Spans),
            "detail" => Some(Self::Detail),
            _ => None,
        }
    }
}

/// A profile command with its arguments.
#[derive(Clone, Debug, PartialEq)]
pub enum ProfileRequest {
    /// Reset and record.
    Start {
        /// What to record.
        level: Level,
        /// Stop after this many frames.
        frames: Option<u32>,
        /// Stop after this many seconds of wall time.
        seconds: Option<f64>,
    },
    /// Stop; write the summary as JSON to a file when asked.
    Stop {
        /// Where.
        save: Option<String>,
    },
    /// Whether a recording runs.
    Status {
        /// JSON in place of text.
        json: bool,
    },
    /// The last recording's summary.
    Summary {
        /// JSON in place of text.
        json: bool,
        /// How many spans the text lists (default 8).
        top: Option<usize>,
        /// The JSON's byte cap, at most the host's own.
        limit: Option<usize>,
    },
    /// One span's tree.
    Span {
        /// The span's name, as `docs/profile/spans.md` lists it.
        name: String,
        /// A frame of the ring (the slowest holding the span if absent).
        frame: Option<u64>,
        /// JSON in place of text.
        json: bool,
        /// The JSON's byte cap.
        limit: Option<usize>,
    },
    /// Two saved summaries compared.
    Diff {
        /// The first file.
        a: String,
        /// The second.
        b: String,
        /// JSON in place of text.
        json: bool,
        /// The JSON's byte cap.
        limit: Option<usize>,
    },
}

/// A counter's reading.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CounterReading {
    /// The name.
    pub name: String,
    /// `work` (exact, the same at any thread count) or `state` (depends on timing).
    pub class: String,
    /// The total since the profiler was reset.
    pub value: u64,
    /// The change since this set was last read.
    pub delta: u64,
}

/// A gauge's reading.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct GaugeReading {
    /// The name.
    pub name: String,
    /// The latest sample.
    pub last: f64,
    /// The median of the retained samples.
    pub p50: f64,
    /// The 99th percentile of the retained samples.
    pub p99: f64,
    /// The largest sample.
    pub max: f64,
}

/// What a host reads for a counter set.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Reading {
    /// The profiler's state: `off`, `counters`, `spans`, `detail` or `compiled-out`.
    pub profiler: String,
    /// Seconds since this set was last read (0 for the first time).
    pub interval_s: f64,
    /// The counters, by name.
    pub counters: Vec<CounterReading>,
    /// The gauges, by name.
    pub gauges: Vec<GaugeReading>,
}

/// What a client installs so that the engine's console, and so every interface, can reach the
/// profiler without the engine reading its values.
pub trait DebugHost: Send {
    /// The counters and gauges of `set` now.
    ///
    /// # Errors
    /// Why they cannot be read.
    fn counters(&mut self, set: &CounterSet) -> Result<Reading, String>;

    /// Runs a profile command and answers with its finished text (or JSON, when asked).
    ///
    /// # Errors
    /// Why it was refused: nothing was recording, no such span, a file that cannot be read.
    fn profile(&mut self, request: &ProfileRequest) -> Result<String, String>;
}

/// The host of an engine nothing has installed one in: a counter set and a profile command are
/// refused in words, `profile status` says there is no profiler.
#[derive(Debug, Default)]
pub struct Unattached;

impl DebugHost for Unattached {
    fn counters(&mut self, _set: &CounterSet) -> Result<Reading, String> {
        Ok(Reading { profiler: "unattached".into(), ..Reading::default() })
    }

    fn profile(&mut self, request: &ProfileRequest) -> Result<String, String> {
        match request {
            ProfileRequest::Status { json: true } => {
                Ok(json!({"schema": SCHEMA, "profiler": "unattached", "recording": false}).to_string())
            }
            ProfileRequest::Status { json: false } => {
                Ok("profiler: unattached (this client has installed none; `cav` and the window do)".into())
            }
            _ => Err("no profiler is attached to this client (`cav` and the window attach one)".into()),
        }
    }
}

/// The host slot of an engine.
pub(crate) struct Slot(pub(crate) Box<dyn DebugHost>);

impl Default for Slot {
    fn default() -> Self {
        Self(Box::new(Unattached))
    }
}

impl std::fmt::Debug for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("a debug host")
    }
}

/// What a `debug` console line asks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DebugRequest {
    /// The table.
    List {
        /// JSON in place of text.
        json: bool,
    },
    /// Whether a view is on in a pane.
    Show {
        /// The row's id.
        id: String,
        /// The pane, from 0.
        pane: usize,
    },
    /// A counter set now.
    Dump {
        /// The row's id.
        id: String,
        /// JSON in place of text.
        json: bool,
        /// The JSON's byte cap, at most [`MAX_JSON_BYTES`].
        limit: Option<usize>,
    },
}

/// Leaves `value` as compact JSON of at most `limit` bytes, by dropping the last entries of the
/// longest of the arrays named in `lists` (top-level keys) until it fits. The cap is stated in
/// the result (`cap_bytes`), and what was dropped is too (`truncated`: `{cap_bytes, dropped:
/// {list: count}}`, null when nothing was). When no list is left to shorten and it still does not
/// fit, the envelope is returned whole with `truncated.note` saying so: a cap below the smallest
/// answer is reported, not obeyed.
#[must_use]
pub fn cap_json(mut value: Value, limit: usize, lists: &[&str]) -> String {
    let mut dropped: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    value["cap_bytes"] = json!(limit);
    value["truncated"] = Value::Null;
    loop {
        let text = value.to_string();
        if text.len() <= limit {
            return text;
        }
        let longest = lists
            .iter()
            .copied()
            .filter_map(|key| value.get(key).and_then(Value::as_array).map(|a| (key, a.len())))
            .filter(|(_, n)| *n > 0)
            .max_by_key(|(_, n)| *n);
        let Some((key, len)) = longest else {
            value["truncated"] = json!({
                "cap_bytes": limit,
                "dropped": dropped,
                "note": "the cap is below the smallest answer; the envelope is returned whole",
            });
            return value.to_string();
        };
        let drop = (len / 4).max(1);
        if let Some(array) = value.get_mut(key).and_then(Value::as_array_mut) {
            array.truncate(len - drop);
        }
        *dropped.entry(key).or_insert(0) += drop;
        value["truncated"] = json!({"cap_bytes": limit, "dropped": dropped});
    }
}

/// `text` with at most `max_lines` lines and `max_bytes` bytes. Past the line cap, the answer
/// ends in one line saying how many lines were left out (that line is one of the `max_lines`);
/// then past the byte cap it is cut there and a last line says so (after the cut text).
#[must_use]
pub fn cap_text(text: &str, max_lines: usize, max_bytes: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = if lines.len() > max_lines {
        let keep = max_lines.saturating_sub(1);
        let mut kept: Vec<String> = lines.iter().take(keep).map(|l| (*l).to_owned()).collect();
        kept.push(format!("… truncated: {keep} of {} lines shown (cap {max_lines} lines)", lines.len()));
        kept.join("\n")
    } else {
        text.to_owned()
    };
    if out.len() > max_bytes {
        let mut end = max_bytes;
        while !out.is_char_boundary(end) {
            end -= 1;
        }
        out = format!("{}\n… truncated at {max_bytes} bytes of {}", &out[..end], out.len());
    }
    out
}

/// The table as the text of `debug list`: three lines of ids and the three ways to use them.
#[must_use]
pub fn list_text() -> String {
    let ids = |word: &str| -> String {
        rows().iter().filter(|r| r.kind.word() == word).map(|r| r.id.as_str()).collect::<Vec<_>>().join(" ")
    };
    format!(
        "{SCHEMA}: {} rows\nviews (debug show <id> [on|off] [@N]): {}\ncounters (debug dump <id> [--json]): {}\n\
         profile (profile start|stop|status|summary|span|diff): {}",
        rows().len(),
        ids("view"),
        ids("counters"),
        ids("profile"),
    )
}

/// The table as JSON, capped at `limit` bytes.
#[must_use]
pub fn list_json(limit: usize) -> String {
    let table: Vec<Value> = rows()
        .iter()
        .map(|r| {
            json!({"id": r.id, "label": r.label, "kind": r.kind.word(), "line": r.line, "about": r.about})
        })
        .collect();
    cap_json(json!({"schema": SCHEMA, "what": "table", "rows": table}), limit, &["rows"])
}

/// The rows' ids and console lines for `--help`: what the CLI and the tools print so that every
/// row is findable.
#[must_use]
pub fn help_text() -> String {
    let width = rows().iter().map(|r| r.id.len()).max().unwrap_or(0);
    rows().iter().map(|r| format!("  {:<width$}  {}", r.id, r.about)).collect::<Vec<_>>().join("\n")
}

/// A counter set's answer: JSON when asked, else at most [`MAX_TEXT_LINES`] lines.
#[must_use]
pub fn dump(row: &Row, set: &CounterSet, reading: &Reading, json: bool, limit: usize) -> String {
    let find = |name: &str| reading.counters.iter().find(|c| c.name == name);
    let rates: Vec<(String, Option<f64>, &'static str)> = set
        .rates
        .iter()
        .map(|rate| match rate {
            Rate::Share(label, part, other) => {
                let (p, o) = (find(part).map_or(0, |c| c.value), find(other).map_or(0, |c| c.value));
                let value = (p + o > 0).then(|| p as f64 / (p + o) as f64);
                (label.clone(), value, "share")
            }
            Rate::PerSecond(label, name) => {
                let value = (reading.interval_s > 0.0)
                    .then(|| find(name).map_or(0, |c| c.delta) as f64 / reading.interval_s);
                (label.clone(), value, "per second")
            }
        })
        .collect();
    if json {
        let value = json!({
            "schema": SCHEMA,
            "id": row.id,
            "label": row.label,
            "profiler": reading.profiler,
            "interval_s": reading.interval_s,
            "counters": reading.counters,
            "gauges": reading.gauges,
            "rates": rates.iter().map(|(label, value, unit)| json!({"label": label, "value": value, "unit": unit})).collect::<Vec<_>>(),
        });
        return cap_json(value, limit.min(MAX_JSON_BYTES), &["counters", "gauges", "rates"]);
    }
    let mut lines = vec![format!(
        "{SCHEMA} {} profiler={} interval={:.2}s",
        row.id, reading.profiler, reading.interval_s
    )];
    if reading.counters.is_empty() && reading.gauges.is_empty() {
        lines.push(match reading.profiler.as_str() {
            "off" => "no values: the profiler is off; `profile start counters` records them".into(),
            "compiled-out" => "no values: this build has the profiler compiled out".into(),
            "unattached" => "no values: this client has no profiler attached".into(),
            _ => "no values yet: nothing of this set has run since the profiler started".into(),
        });
    }
    for (label, value, unit) in &rates {
        lines.push(value.map_or_else(|| format!("{label}: n/a"), |v| format!("{label}: {v:.4} {unit}")));
    }
    // Gauges first: they are what a set such as `counters.stream` is for, and the line cap cuts
    // from the end.
    for g in &reading.gauges {
        lines.push(format!("{} last {} p50 {} p99 {} max {}", g.name, g.last, g.p50, g.p99, g.max));
    }
    let mut counters: Vec<&CounterReading> = reading.counters.iter().collect();
    counters.sort_by(|a, b| b.value.cmp(&a.value).then_with(|| a.name.cmp(&b.name)));
    for c in counters {
        lines.push(format!("{} {} ({}, +{})", c.name, c.value, c.class, c.delta));
    }
    cap_text(&lines.join("\n"), MAX_TEXT_LINES, MAX_JSON_BYTES)
}

/// Refuses a pane the engine does not have (the lines count panes from 1; `pane` is from 0).
///
/// # Errors
/// A pane at or beyond [`crate::MAX_PANES`].
pub fn check_pane(pane: usize) -> Result<(), String> {
    if pane < crate::MAX_PANES {
        Ok(())
    } else {
        Err(format!("pane {} does not exist; panes are 1..={}", pane + 1, crate::MAX_PANES))
    }
}

impl Engine {
    /// Installs what reads the profiler for this engine ([`DebugHost`]).
    pub fn set_debug_host(&mut self, host: Box<dyn DebugHost>) {
        self.debug_host = Slot(host);
    }

    /// Answers a `debug` console line.
    ///
    /// # Errors
    /// An unknown row, a row of another kind, or why the host could not read.
    pub fn run_debug(&mut self, request: &DebugRequest) -> Result<String, String> {
        match request {
            DebugRequest::List { json: true } => Ok(list_json(MAX_JSON_BYTES)),
            DebugRequest::List { json: false } => Ok(list_text()),
            DebugRequest::Show { id, pane } => {
                let row = row(id)?;
                let Kind::View(field) = &row.kind else {
                    return Err(format!("`{id}` is a {}, not a view; {}", row.kind.word(), row.line));
                };
                check_pane(*pane)?;
                let on = field.is_on(&self.view(*pane).overlay);
                Ok(format!("{id} is {} in pane {}", if on { "on" } else { "off" }, pane + 1))
            }
            DebugRequest::Dump { id, json, limit } => {
                let row = row(id)?;
                let Kind::Counters(set) = &row.kind else {
                    return Err(format!("`{id}` is a {}, not a counter set; {}", row.kind.word(), row.line));
                };
                let reading = self.debug_host.0.counters(set)?;
                Ok(dump(row, set, &reading, *json, limit.unwrap_or(MAX_JSON_BYTES)))
            }
        }
    }

    /// Runs a `profile` console line through the host.
    ///
    /// # Errors
    /// What the host refuses.
    pub fn run_profile(&mut self, request: &ProfileRequest) -> Result<String, String> {
        self.debug_host.0.profile(request)
    }
}

#[cfg(test)]
mod tests;
