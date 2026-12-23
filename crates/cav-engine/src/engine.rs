//! The engine: owns the scene and the views, applies commands, answers queries.
//!
//! S0's engine has no stages to run, so it is a plain value with `&mut` methods and no worker;
//! the worker and the stage cache arrive with the first thing worth waiting for (S1's forward pass).
//! What is fixed already is the shape: state changes only through [`Engine::apply`], every applied
//! command is journalled, and the journal replayed on a fresh engine gives the same state.

use std::sync::Arc;

use cav_core::time::Time;
use cav_sim::mosaic::Mosaic;
use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, SceneView, Target, ViewSpec};
use serde::Serialize;

use crate::command::{
    COMB_HARMONICS, Comb, Command, Harmonic, MAX_PANES, PeriodogramReply, Query, ReadingReply, Reply,
    SignalReply, Standing, Stats, TowerReading, ViewCommand, WindowReply,
};
use crate::console;
use crate::forward::{Forward, SignalState};
use crate::history::{Edit, History, JOURNAL_BYTES, Step, weigh};
use crate::log::{Level, Log, Subsystem};

/// How long a line typed at a console waits for the numbers it asks for, unless a client sets
/// otherwise: a tenth of a second, which a person does not see and a long computation outlasts
/// (the answer then says `stale` or `computing`). Nothing the application does every frame waits.
pub const TYPED_LINE_PATIENCE: std::time::Duration = std::time::Duration::from_millis(100);

/// How long a replay waits for the signal an export is written from, unless told otherwise
/// ([`Engine::replay_into_within`]): an hour. A replay is a batch job, and a journal may hold a
/// long series; a tenth of a second would refuse what the session itself wrote.
pub const REPLAY_PATIENCE: std::time::Duration = std::time::Duration::from_secs(3600);

/// A quadrature estimate as people read it. `settled` says whether every read reached the
/// tolerance: only then is the estimate a bound ("within"); otherwise it is how far the worst
/// read was from settling, and is said as that. `truncated` is `Some(r)` when the world was read
/// only within `r` metres of the towers: then the numbers are said to be of that matter alone,
/// whatever the quadrature did ("not settled: of the matter within 2 m only, estimate 1e-8 rad").
#[must_use]
pub fn estimate_text(estimate: f64, settled: bool, truncated: Option<f64>) -> String {
    if truncated == Some(0.0) {
        // Since S5 the world is read whole or, past its caps, not at all.
        return "not settled: the world is not read".to_owned();
    }
    if let Some(radius) = truncated {
        // A truncated read is never settled; the estimate is the quadrature's, on what was read.
        let quadrature = if estimate.is_finite() {
            format!(" (quadrature of what was read within {estimate:.0e} rad)")
        } else {
            String::new()
        };
        return format!("not settled: of the matter within {} m only{quadrature}", short_metres(radius));
    }
    if !settled {
        if estimate.is_finite() {
            format!("did not settle, estimate {estimate:.0e} rad")
        } else {
            "did not settle".to_owned()
        }
    } else if estimate == 0.0 {
        "exact".to_owned()
    } else {
        format!("within {estimate:.0e} rad")
    }
}

/// How the world was read, as people read it (S5's badge): "world within 3e-4 rad (ledger, 412
/// nodes)" when every tower's walk reached `world.read.tolerance`, the ledger the largest of any
/// tower and the nodes the largest cut (nodes accepted and chunks opened); otherwise "world not
/// settled: ledger 2e-3 rad, 1e-3 over τ (412 nodes)", the ledger then the walk's and by how much
/// it is over the tolerance (infinite when a node near the atoms could not be opened).
#[must_use]
pub fn world_text(world: &cav_sim::read::WorldLedger) -> String {
    let (within, nodes) = (world.worst(), world.nodes());
    if world.settled() {
        format!("world within {within:.0e} rad (ledger and series, {nodes} nodes)")
    } else {
        let ledger = world.towers.iter().map(|t| t.ledger).fold(0.0, f64::max);
        format!(
            "world not settled: ledger {ledger:.0e} rad, {:.0e} over τ ({nodes} nodes)",
            ledger - world.tolerance
        )
    }
}

/// [`world_text`] short enough for the status bar's badge, whose tooltip says it whole (S5's
/// review, I5): "world ≤ 3e-4 rad · 38,229 nodes" when every walk settled (the nodes in thousands,
/// "138k", from 100,000 up), otherwise "world not settled: 1e-3 over τ". At most 32 characters.
#[must_use]
pub fn world_badge(world: &cav_sim::read::WorldLedger) -> String {
    let (within, nodes) = (world.worst(), world.nodes());
    if world.settled() {
        let nodes = if nodes >= 100_000 {
            format!("{}k", nodes / 1000)
        } else if nodes >= 1000 {
            format!("{},{:03}", nodes / 1000, nodes % 1000)
        } else {
            nodes.to_string()
        };
        format!("world ≤ {within:.0e} rad · {nodes} nodes")
    } else {
        let ledger = world.towers.iter().map(|t| t.ledger).fold(0.0, f64::max);
        format!("world not settled: {:.0e} over τ", ledger - world.tolerance)
    }
}

/// How swaying objects were promoted and budgeted, as people read it (`TASK-S6-35`).
#[must_use]
pub fn sway_text(sway: &cav_sim::read::SwayLedger) -> String {
    let (unread, vis, phys) = (sway.worst(), sway.visual_objects(), sway.physical_objects());
    if !sway.within_tolerance() {
        format!(
            "sway unread {unread:.0e} rad, {:.0e} over τ ({vis} visual, {phys} physical)",
            unread - sway.tolerance
        )
    } else if vis == 0 {
        format!("sway exact ({phys} physical, 0 visual)")
    } else {
        format!("sway unread <= {unread:.0e} rad ({vis} visual, {phys} physical)")
    }
}

/// [`sway_text`] short enough for the status bar's badge.
#[must_use]
pub fn sway_badge(sway: &cav_sim::read::SwayLedger) -> String {
    let (unread, vis, phys) = (sway.worst(), sway.visual_objects(), sway.physical_objects());
    if !sway.within_tolerance() {
        if !unread.is_finite() || !sway.tolerance.is_finite() {
            "sway over τ · non-finite".to_owned()
        } else if phys == 0 {
            format!("sway over τ: {:.0e} · {vis} vis", unread - sway.tolerance)
        } else {
            format!("sway over τ: {:.0e} · {vis}v/{phys}p", unread - sway.tolerance)
        }
    } else if vis == 0 {
        format!("sway exact · {phys} phys")
    } else if phys == 0 {
        format!("sway ≤ {unread:.0e} rad · {vis} vis")
    } else {
        format!("sway ≤ {unread:.0e} · {vis} vis · {phys} phys")
    }
}

/// A distance in metres in as few digits as it needs: 2, 0.5, 12.5, 0.03, 2e4 (to a tenth of a
/// metre from 1 m up, a millimetre below).
fn short_metres(metres: f64) -> String {
    if metres >= 1e4 {
        format!("{metres:.0e}")
    } else if metres >= 1.0 {
        format!("{}", (metres * 10.0).round() / 10.0)
    } else {
        format!("{}", (metres * 1000.0).round() / 1000.0)
    }
}

/// Where an engine's exports go.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum Exports {
    /// To the path each command names: a session a person or an agent is driving.
    #[default]
    AsNamed,
    /// Into this directory and never outside it: a replay, which must not write where someone
    /// else's journal says.
    ///
    /// - A relative path keeps its folders under the directory: `figures/a.svg` is written as
    ///   `<directory>/figures/a.svg`, the folders made as needed.
    /// - An absolute path, or one with `..` anywhere in it, keeps its file name alone.
    /// - `/` and `\` both separate, whatever the platform, so a journal lands the same way
    ///   wherever it is replayed.
    /// - The same journal path lands in the same place every time, as it did in the session
    ///   (a file saved twice is written twice). Two different journal paths that would land on
    ///   one file (`b.ron` and `/somewhere/b.ron`) are kept apart: the later is written as
    ///   `b (2).ron`, the next as `b (3).ron`, and the log says so. Names are compared without
    ///   regard to case, as Windows compares them.
    Into(std::path::PathBuf),
    /// Nowhere: the command is applied and journalled and nothing is written.
    Skipped,
}

/// What a command will do, worked out before anything is changed.
enum Prepared {
    /// Nothing needs working out beforehand.
    Plain,
    /// An edit: the scene it makes, and the step that undoes and redoes it.
    Edit(Box<SceneSpec>, Step),
    /// An undo or a redo: the scene it restores.
    Restore(Box<SceneSpec>),
    /// An export: the file to write and its bytes.
    Write(std::path::PathBuf, Vec<u8>),
    /// An export of a bundle: the directory to write it into.
    Bundle(std::path::PathBuf),
    /// An export of a figure: the file to write, which the client's exporter draws.
    Figure(std::path::PathBuf),
}

impl Prepared {
    /// The file or the directory an export writes, if this is one.
    fn path(&self) -> Option<&std::path::Path> {
        match self {
            Self::Write(path, _) | Self::Bundle(path) | Self::Figure(path) => Some(path),
            _ => None,
        }
    }
}

/// What the instrument of a comparison is called.
fn compared_name(instrument: &cav_sim::InstrumentSpec) -> &'static str {
    cav_sim::presets::name_of(instrument).unwrap_or("another instrument")
}

/// What draws a figure and writes its files: the figure's file at the path given, its data and
/// its provenance beside it. It answers with every file it wrote. The engine cannot draw (it
/// knows nothing of fonts or pictures), so a client that can installs one
/// ([`Engine::set_figure_exporter`]).
pub type FigureExporter =
    Box<dyn Fn(&Engine, &crate::Figure, &std::path::Path) -> Result<Vec<std::path::PathBuf>, String> + Send>;

/// The client's figure exporter, if it has installed one.
#[derive(Default)]
struct Drawer(Option<FigureExporter>);

impl std::fmt::Debug for Drawer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.0.is_some() { "a figure exporter" } else { "no figure exporter" })
    }
}

/// Staggered MAC fluid grid attached to [`Engine`] for viewer visualisation (`TASK-S8-06`).
#[derive(Clone, Debug)]
pub enum EngineFluidGrid {
    /// Double-precision solver grid.
    Grid64(std::sync::Arc<cav_core::fluid::FluidGridF64>),
    /// Single-precision solver grid.
    Grid32(std::sync::Arc<cav_core::fluid::FluidGridF32>),
}

/// Cached per-tower fluid response entry keyed by `(fluid_rev, spec_rev, tower_index)`.
type FluidResponseCacheEntry = (u64, u64, usize, std::sync::Arc<cav_core::fluid::FluidResponseMap>);

/// How many frequencies a spectral window is answered at.
pub const WINDOW_POINTS: usize = 1201;

/// How many log entries the engine keeps.
const LOG_CAPACITY: usize = 2000;
/// The closest and furthest a camera may stand from its target, metres.
const DISTANCE_RANGE: (f64, f64) = (0.05, 1.0e5);

/// The engine. Create one with [`Engine::new`]; it starts on the default scene.
#[derive(Debug)]
pub struct Engine {
    spec: Arc<SceneSpec>,
    /// Monotonic revision bumped whenever `self.spec` changes.
    spec_rev: u64,
    /// `spec_rev` last refreshed into `self.dynamics`.
    dynamics_spec_rev: Option<u64>,
    time: Time,
    selection: Option<Target>,
    /// How the figure is divided into viewports. A pane's number is its label's rank in it.
    mosaic: Mosaic,
    /// How many panes the mosaic has (kept beside it: it is asked for with every command).
    panes: usize,
    active: usize,
    /// Each pane's view, by number; those past `panes` are kept for when they return.
    views: [ViewSpec; MAX_PANES],
    /// What each pane shows.
    contents: [PaneContent; MAX_PANES],
    /// The stretch of its plot's horizontal axis each pane shows.
    spans: [Option<[f64; 2]>; MAX_PANES],
    history: History,
    /// The scene as it was last opened (loaded) or saved: what a field's reset puts back, and
    /// what the window's unsaved mark compares with.
    baseline: Arc<SceneSpec>,
    /// Monotonic revision bumped whenever `self.baseline` changes.
    baseline_rev: u64,
    /// Cached `spec != baseline` result keyed by `(spec_rev, baseline_rev)`.
    unsaved_cache: std::cell::Cell<Option<(u64, u64, bool)>>,
    journal: Vec<Command>,
    /// The bytes the journal is counted as holding, and whether it still records every command.
    journal_bytes: usize,
    journal_whole: bool,
    journal_budget: usize,
    /// The bytes the journal's last entry is counted as.
    journal_last: usize,
    /// The last command applied since the journal stopped recording: what a run of overwrites
    /// is then compared with, in place of the journal's last entry, which no longer moves.
    unrecorded: Option<Command>,
    /// While exports go into a directory: each journal path exported so far and where under the
    /// directory it landed.
    landed: Vec<(String, std::path::PathBuf)>,
    /// Whether the last command offered was refused: a step that says it continues the edit
    /// before it then has nothing to continue.
    refused: bool,
    /// The path of the `Set` that made the history's last step, while nothing else has edited
    /// the scene since: the run a later `Set { continues: true }` of that path continues, even
    /// with seeks, selections and camera moves between them (S18's review, R2: a drag while the
    /// scene plays). Any other edit, an undo or a redo ends it.
    run: Option<String>,
    /// Where exports are written.
    exports: Exports,
    /// What draws figures: the client's.
    drawer: Drawer,
    /// What reads the profiler for `debug` and `profile` lines (`crate::debug`).
    pub(crate) debug_host: crate::debug::Slot,
    /// The last spectral window answered, with what it was made from.
    window: std::sync::Mutex<Option<(String, WindowReply)>>,
    /// The last cadence prediction answered, with what it was made from.
    prediction: std::sync::Mutex<Option<(String, cav_sim::schedule::Prediction)>>,
    log: Log,
    /// `log.total()` just after the last command's entry: tells whether that entry is still the newest.
    log_mark: u64,
    generation: u64,
    /// The forward stage: its worker, what it has kept, the last whole signal.
    forward: Forward,
    /// The dynamics stage: what the rigid dynamics of bodies with `contact` made, under its key.
    dynamics: crate::dynamics::Dynamics,
    /// The instrument the scene is also read on, and that reading's own forward stage.
    compare: Option<(Box<cav_sim::InstrumentSpec>, Forward)>,
    /// How long a text client waits for the signal before it asks for one (`run_line`).
    patience: std::time::Duration,
    /// The voxel bodies' trees, made when a shape or a mass changes, for drawing.
    voxels: crate::voxels::Voxels,
    /// Each pane's LOD view and world overlay, from the world read's octree and cuts.
    lods: crate::lod::Lods,
    /// The world volume's resident chunks and bricks, streamed around the cameras and towers.
    world: crate::world::Streaming,
    /// Files dropped on the window, by name, newest last: what `import <name>` reads first (in a
    /// page, the only files it can read). At most [`MAX_DROPPED_BYTES`] together.
    dropped: Vec<(String, Vec<u8>)>,
    /// How many scenes have been loaded ([`Self::loads`]).
    loads: u64,
    /// The scene with its rules written out, and what fired: `None` for a scene with no rules,
    /// which costs nothing (a box, so that the spec's history holds no copy of it).
    rules: Option<Box<Rules>>,
    /// Whether edits and loads schedule background gravity forward/octree work.
    forward_enabled: bool,
    /// Optional fluid grid attached for viewer slices, volumes, and streamlines (`TASK-S8-06`).
    fluid_grid: Option<(u64, EngineFluidGrid)>,
    fluid_rev: u64,
    /// Optional adaptive `OctreeGrid` attached for the debug wireframe overlay.
    fluid_octree: Option<(u64, std::sync::Arc<cav_core::fluid::OctreeGrid>)>,
    /// Optional generic free-surface snapshot attached for 3D surface extraction.
    fluid_free_surface: Option<(u64, std::sync::Arc<cav_core::fluid::FluidFreeSurfaceData>)>,
    /// Cached per-tower fluid gravitational response maps (`TASK-S8-03`), keyed by `(fluid_rev, spec_rev, tower_index)`.
    fluid_response_cache: std::sync::Mutex<Option<FluidResponseCacheEntry>>,
}

/// A scene with rules, resolved (TASK-S6-14): what the read, the drawing and the bundle see.
#[derive(Debug)]
struct Rules {
    /// The scene the rules make.
    scene: SceneSpec,
    /// What fired, in order.
    firings: Vec<cav_sim::events::Firing>,
    /// Why the rules cannot be resolved, if they cannot; `scene` is then the scene without them.
    error: Option<String>,
    /// For a scene with a rule on a reading (which resolves by reading shots): a hash of the
    /// scene it was resolved from, so that a command that changes nothing in it (a click, a
    /// playhead, a view) does not read them again. 0 otherwise.
    input: u64,
}

/// The most bytes of dropped files the engine keeps at once: older ones are let go first.
pub const MAX_DROPPED_BYTES: usize = 64 << 20;

/// Everything a replay must reproduce, in one serialisable piece. The journal and the log are not
/// part of it: they are the record, not the state.
#[derive(Serialize)]
struct State<'a> {
    spec: &'a SceneSpec,
    #[serde(with = "cav_sim::time_serde")]
    time: Time,
    selection: Option<Target>,
    mosaic: &'a Mosaic,
    panes: usize,
    active: usize,
    views: &'a [ViewSpec; MAX_PANES],
    contents: [PaneContent; MAX_PANES],
    spans: [Option<[f64; 2]>; MAX_PANES],
    history: &'a History,
    compare: Option<&'a cav_sim::InstrumentSpec>,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// A fresh engine on the default scene (the five towers in their room), one pane, time zero.
    #[must_use]
    pub fn new() -> Self {
        let spec = Arc::new(SceneSpec::room());
        let views = std::array::from_fn(|pane| home_view(&spec, pane, DrawStyle::Shaded));
        let mut log = Log::new(LOG_CAPACITY);
        log.push(
            Level::Info,
            Subsystem::Engine,
            format!("cavendish {} · scene `{}`", crate::VERSION, spec.name),
        );
        let mut forward = Forward::new();
        forward.schedule(&spec, false);
        forward.request_reading(&spec, 0.0);
        Self {
            spec: Arc::clone(&spec),
            spec_rev: 0,
            dynamics_spec_rev: None,
            time: Time::ZERO,
            selection: None,
            mosaic: Mosaic::single(),
            panes: 1,
            active: 0,
            views,
            contents: [PaneContent::Scene; MAX_PANES],
            spans: [None; MAX_PANES],
            history: History::default(),
            baseline: spec,
            baseline_rev: 0,
            unsaved_cache: std::cell::Cell::new(None),
            journal: Vec::new(),
            journal_bytes: crate::journal::envelope(),
            journal_whole: true,
            journal_budget: JOURNAL_BYTES,
            journal_last: 0,
            unrecorded: None,
            landed: Vec::new(),
            refused: false,
            run: None,
            exports: Exports::AsNamed,
            drawer: Drawer::default(),
            debug_host: crate::debug::Slot::default(),
            window: std::sync::Mutex::new(None),
            prediction: std::sync::Mutex::new(None),
            log,
            log_mark: 0,
            generation: 0,
            forward,
            dynamics: crate::dynamics::Dynamics::new(),
            compare: None,
            patience: TYPED_LINE_PATIENCE,
            voxels: crate::voxels::Voxels::default(),
            lods: crate::lod::Lods::default(),
            world: {
                // Natively the world's chunks are made off the frame (TASK-S25-10).
                let mut world = crate::world::Streaming::default();
                world.set_background(true);
                // Camera panes draw the cut + one-way handover (`TASK-S25-63`, `TASK-S25-64`) by
                // default; `CAV_CUT=0` or `set_cut(false)` selects the bare clipmap control arm.
                world.use_cut = std::env::var_os("CAV_CUT").is_none_or(|v| v != "0");
                world
            },
            dropped: Vec::new(),
            loads: 0,
            rules: None,
            forward_enabled: true,
            fluid_grid: None,
            fluid_rev: 0,
            fluid_octree: None,
            fluid_free_surface: None,
            fluid_response_cache: std::sync::Mutex::new(None),
        }
    }

    /// Attaches a double-precision fluid grid for viewer slice, volume, and streamline rendering (`TASK-S8-06`).
    pub fn set_fluid_grid_f64(&mut self, grid: std::sync::Arc<cav_core::fluid::FluidGridF64>) {
        self.fluid_rev = self.fluid_rev.wrapping_add(1).max(1);
        self.fluid_grid = Some((self.fluid_rev, EngineFluidGrid::Grid64(grid)));
    }

    /// Attaches a single-precision fluid grid for viewer slice, volume, and streamline rendering (`TASK-S8-06`).
    pub fn set_fluid_grid_f32(&mut self, grid: std::sync::Arc<cav_core::fluid::FluidGridF32>) {
        self.fluid_rev = self.fluid_rev.wrapping_add(1).max(1);
        self.fluid_grid = Some((self.fluid_rev, EngineFluidGrid::Grid32(grid)));
    }

    /// Detaches any fluid grid from the engine (`0 B` fluid-vis GPU textures).
    pub fn clear_fluid_grid(&mut self) {
        self.fluid_rev = self.fluid_rev.wrapping_add(1);
        self.fluid_grid = None;
    }

    /// Attached fluid grid and its monotonic revision (`None` when none attached).
    #[must_use]
    pub fn fluid_grid(&self) -> Option<(u64, &EngineFluidGrid)> {
        self.fluid_grid.as_ref().map(|(rev, g)| (*rev, g))
    }

    /// Attaches (or clears) an adaptive [`cav_core::fluid::OctreeGrid`] for the debug wireframe
    /// overlay (purely visual; never affects fluid simulation or gravity reads).
    pub fn set_fluid_octree(&mut self, grid: Option<std::sync::Arc<cav_core::fluid::OctreeGrid>>) {
        self.fluid_rev = self.fluid_rev.wrapping_add(1).max(1);
        self.fluid_octree = grid.map(|g| (self.fluid_rev, g));
    }

    /// Attached adaptive fluid octree grid and its monotonic revision (`None` when none attached).
    #[must_use]
    pub fn fluid_octree(&self) -> Option<(u64, &std::sync::Arc<cav_core::fluid::OctreeGrid>)> {
        self.fluid_octree.as_ref().map(|(rev, g)| (*rev, g))
    }

    /// Attaches (or clears) a generic [`cav_core::fluid::FluidFreeSurfaceData`] snapshot for
    /// `Smooth` / `Voxel` free-surface extraction (purely visual).
    pub fn set_fluid_free_surface(
        &mut self,
        data: Option<std::sync::Arc<cav_core::fluid::FluidFreeSurfaceData>>,
    ) {
        self.fluid_rev = self.fluid_rev.wrapping_add(1).max(1);
        self.fluid_free_surface = data.map(|d| (self.fluid_rev, d));
    }

    /// Attached free-surface snapshot and its monotonic revision (`None` when none attached).
    #[must_use]
    pub fn fluid_free_surface(
        &self,
    ) -> Option<(u64, &std::sync::Arc<cav_core::fluid::FluidFreeSurfaceData>)> {
        self.fluid_free_surface.as_ref().map(|(rev, d)| (*rev, d))
    }

    /// Monotonic revision of the scene specification (`spec_rev`, used to key cached fluid response maps).
    #[must_use]
    pub const fn spec_rev(&self) -> u64 {
        self.spec_rev
    }

    /// Computes (or returns cached) tower gravitational [`cav_core::fluid::FluidResponseMap`] for
    /// `tower_index` on the currently attached fluid grid (`TASK-S8-03`).
    ///
    /// # Errors
    /// Returns an error if no fluid grid is attached or `tower_index` is out of range.
    pub fn fluid_response_map(
        &self,
        tower_index: usize,
    ) -> Result<std::sync::Arc<cav_core::fluid::FluidResponseMap>, String> {
        let Some((fluid_rev, grid)) = self.fluid_grid.as_ref() else {
            return Err("no fluid grid is attached to the engine".into());
        };
        let Some(tower) = self.spec.array.towers.get(tower_index) else {
            return Err(format!(
                "tower {} does not exist (scene has {})",
                tower_index + 1,
                self.spec.array.towers.len()
            ));
        };
        if let Some((c_frev, c_srev, c_tower, ref cached)) =
            *self.fluid_response_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
            && c_frev == *fluid_rev
            && c_srev == self.spec_rev
            && c_tower == tower_index
        {
            return Ok(std::sync::Arc::clone(cached));
        }

        let dims = match grid {
            EngineFluidGrid::Grid64(g) => g.dims,
            EngineFluidGrid::Grid32(g) => g.dims,
        };
        let instrument = self.spec.array.instrument_of(tower_index).instrument();
        let spec = cav_core::fluid::FluidResponseSpec::new(
            tower_index,
            cav_core::Vec3::from_array(tower.position),
            instrument,
            cav_core::forward::Channel::Gradiometer,
        )
        .map_err(|e| e.to_string())?;
        let map = std::sync::Arc::new(
            cav_core::fluid::FluidResponseMap::build(dims, spec, cav_core::fluid::FluidResponseControl::None)
                .map_err(|e| e.to_string())?,
        );
        *self.fluid_response_cache.lock().unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some((*fluid_rev, self.spec_rev, tower_index, std::sync::Arc::clone(&map)));
        Ok(map)
    }

    /// Computes the signed per-cell [`cav_core::fluid::FluidContributionMap`] for `tower_index` on
    /// the currently attached fluid grid (`TASK-S8-03`).
    ///
    /// # Errors
    /// Returns an error if no fluid grid is attached or `tower_index` is out of range.
    pub fn fluid_contribution_map(
        &self,
        tower_index: usize,
    ) -> Result<cav_core::fluid::FluidContributionMap, String> {
        let resp = self.fluid_response_map(tower_index)?;
        let Some((_, grid)) = self.fluid_grid.as_ref() else {
            return Err("no fluid grid is attached to the engine".into());
        };
        match grid {
            EngineFluidGrid::Grid64(g) => resp.contribute_mac_grid(g, None),
            EngineFluidGrid::Grid32(g) => resp.contribute_mac_grid(g, None),
        }
        .map_err(|e| e.to_string())
    }

    /// Keeps the bytes of a file dropped on the window under `name` (its file name), for
    /// `import <name>` to read: in a page, where nothing is read by its path, the only way a file
    /// comes in. A file of the same name is replaced; the oldest are let go to stay within
    /// [`MAX_DROPPED_BYTES`]. Not an edit: nothing is journalled until the import is.
    ///
    /// # Errors
    /// When the one file is larger than [`MAX_DROPPED_BYTES`].
    pub fn keep_dropped(&mut self, name: &str, bytes: Vec<u8>) -> Result<(), String> {
        if bytes.len() > MAX_DROPPED_BYTES {
            return Err(format!(
                "{name}: {} bytes is more than a dropped file may be, {MAX_DROPPED_BYTES}",
                bytes.len()
            ));
        }
        self.dropped.retain(|(n, _)| n != name);
        while self.dropped.iter().map(|(_, b)| b.len()).sum::<usize>() + bytes.len() > MAX_DROPPED_BYTES {
            self.dropped.remove(0);
        }
        self.dropped.push((name.to_owned(), bytes));
        Ok(())
    }

    /// The bytes of the file dropped under `name`, if it is kept.
    #[must_use]
    pub fn dropped(&self, name: &str) -> Option<&[u8]> {
        self.dropped.iter().rev().find(|(n, _)| n == name).map(|(_, b)| b.as_slice())
    }

    /// A fresh engine whose undo history and journal hold at most the given bytes, in place of
    /// [`crate::HISTORY_BYTES`] and [`crate::JOURNAL_BYTES`]: for tests that fill them, which at
    /// the real sizes would take a hundred megabytes of scenes to do.
    #[doc(hidden)]
    #[must_use]
    pub fn with_budgets(history: usize, journal: usize) -> Self {
        let mut engine = Self::new();
        engine.history = History::with_budget(history);
        engine.journal_budget = journal;
        engine
    }

    /// A fresh engine with `journal` applied in order. Exports in the journal are applied and
    /// written nowhere: see [`Self::replay_into`].
    ///
    /// # Errors
    /// The first command that is refused, with its position; a journal the engine wrote never fails.
    pub fn replay(journal: &[Command]) -> Result<Self, String> {
        Self::replay_with(journal, Exports::Skipped, TYPED_LINE_PATIENCE)
    }

    /// A fresh engine with `journal` applied in order, its exports written into `directory`
    /// under their file names alone. A journal is someone's record of where they wrote; replaying
    /// it must not write there.
    ///
    /// # Errors
    /// As [`Self::replay`], and when an export cannot be written.
    pub fn replay_into(journal: &[Command], directory: &std::path::Path) -> Result<Self, String> {
        Self::replay_into_within(journal, directory, REPLAY_PATIENCE)
    }

    /// [`Self::replay_into`], waiting at most `patience` for the signal each export is written
    /// from. A replay is a batch: nobody is typing, so it waits far longer than a typed line.
    ///
    /// # Errors
    /// As [`Self::replay_into`]; an export whose signal is not refined within `patience` is a
    /// refusal, and nothing of it is written.
    pub fn replay_into_within(
        journal: &[Command],
        directory: &std::path::Path,
        patience: std::time::Duration,
    ) -> Result<Self, String> {
        Self::replay_with(journal, Exports::Into(directory.to_path_buf()), patience)
    }

    fn replay_with(
        journal: &[Command],
        exports: Exports,
        patience: std::time::Duration,
    ) -> Result<Self, String> {
        let mut engine = Self::new();
        engine.exports = exports;
        engine.patience = patience;
        for (n, command) in journal.iter().enumerate() {
            engine.apply(command.clone()).map_err(|why| format!("replay: command {n}: {why}"))?;
        }
        // The replayed engine goes on as a session of its own would.
        engine.set_exports(Exports::AsNamed);
        engine.patience = TYPED_LINE_PATIENCE;
        Ok(engine)
    }

    /// Says where this engine's exports go from now on. Which paths have landed where
    /// ([`Exports::Into`]) starts again.
    pub fn set_exports(&mut self, exports: Exports) {
        self.exports = exports;
        self.landed.clear();
    }

    /// Installs what draws this engine's figures. Without one, a figure export is refused.
    pub fn set_figure_exporter(&mut self, exporter: FigureExporter) {
        self.drawer = Drawer(Some(exporter));
    }

    /// Whether a figure exporter is installed.
    #[must_use]
    pub const fn draws_figures(&self) -> bool {
        self.drawer.0.is_some()
    }

    /// Applies a command. On success the state has changed, the command is in the journal and the
    /// log says what was done. On refusal nothing has changed except the log, which has the reason.
    ///
    /// # Errors
    /// Why the command was refused.
    pub fn apply(&mut self, command: Command) -> Result<(), String> {
        cav_prof::count!(work, "engine.commands", 1);
        let heavy_edit = !matches!(command, Command::View(_) | Command::Seek(_) | Command::Select(_));
        if heavy_edit {
            cav_prof::span!(L1, "engine.apply");
            self.apply_inner(command, true)
        } else {
            self.apply_inner(command, true)
        }
    }

    /// Applies a batch of commands in order, deferring view/LOD/cut refreshes across consecutive
    /// lightweight commands (`View`, `Seek`, `Select`) until the end of the batch or the next
    /// scene-mutating command. Preserves per-command journal, log, and counter behaviour.
    ///
    /// # Errors
    /// Why a command was refused (any prior commands in the batch remain applied and refreshed).
    pub fn apply_batch(&mut self, commands: impl IntoIterator<Item = Command>) -> Result<(), String> {
        let mut pending_refresh = false;
        let mut pending_forward_reading = false;
        for command in commands {
            let defer = matches!(command, Command::View(_) | Command::Seek(_) | Command::Select(_));
            if !defer && pending_refresh {
                self.refresh_after_apply(pending_forward_reading);
                pending_refresh = false;
                pending_forward_reading = false;
            }
            cav_prof::count!(work, "engine.commands", 1);
            let res = if !defer {
                cav_prof::span!(L1, "engine.apply");
                self.apply_inner(command, !defer)
            } else {
                pending_forward_reading |= !matches!(command, Command::Select(_) | Command::View(_));
                self.apply_inner(command, false)
            };
            if let Err(err) = res {
                if pending_refresh {
                    self.refresh_after_apply(pending_forward_reading);
                }
                return Err(err);
            }
            if defer {
                pending_refresh = true;
            }
        }
        if pending_refresh {
            self.refresh_after_apply(pending_forward_reading);
        }
        Ok(())
    }

    fn refresh_after_apply(&mut self, request_reading: bool) {
        let voxel_notes = self.voxels.refresh_with_rev(
            &self.spec,
            Some(self.spec_rev),
            self.time,
            &self.views[..self.panes],
        );
        if self.dynamics_spec_rev != Some(self.spec_rev) {
            self.dynamics_spec_rev = Some(self.spec_rev);
            if let Some(line) = self.dynamics.refresh(&self.spec) {
                self.log.push(Level::Info, Subsystem::Dynamics, line);
            }
        }
        self.refresh_lods();
        if self.forward_enabled && request_reading {
            self.forward.request_reading(self.rules.as_ref().map_or(&self.spec, |r| &r.scene), self.time);
        }
        if !voxel_notes.is_empty() {
            for note in voxel_notes {
                self.log.push(Level::Warn, Subsystem::Render, note);
            }
            self.log_mark = self.log.total();
        }
    }

    fn apply_inner(&mut self, command: Command, refresh: bool) -> Result<(), String> {
        let described = console::describe(&command, self.active);
        // A bundle is of finished numbers: the signal is waited for, as long as this client
        // waits for anything (a tenth of a second in the application, which is then told to
        // try again; a minute or more from the command line).
        let of_the_signal = match &command {
            Command::Export { what: crate::ExportKind::Bundle, .. } => true,
            Command::Export { what: crate::ExportKind::Figure(figure), .. } => {
                figure.needs_signal() && self.draws_figures()
            }
            _ => false,
        };
        if of_the_signal && self.exports != Exports::Skipped {
            self.settle(self.patience);
        }
        let prepared = match self.prepare(&command) {
            Ok(prepared) => prepared,
            Err(why) => {
                self.note(Level::Error, Subsystem::Engine, format!("refused `{described}`: {why}"));
                self.refused = true;
                return Err(why);
            }
        };
        // A replay's export may land in a folder the journal names: it is made under the
        // replay's directory, where the session had it already.
        if matches!(self.exports, Exports::Into(_))
            && let Some(folder) = prepared.path().and_then(std::path::Path::parent)
            && let Err(why) = crate::files::create_dir_all(folder)
        {
            let why = format!("{}: not made: {why}", folder.display());
            self.note(Level::Error, Subsystem::Engine, format!("refused `{described}`: {why}"));
            self.refused = true;
            return Err(why);
        }
        // A file is written before anything is recorded: an export that fails is a refusal.
        let mut wrote = None;
        if let Prepared::Write(path, bytes) = &prepared {
            if let Err(why) = crate::files::write(path, bytes) {
                let why = format!("{}: not written: {why}", path.display());
                self.note(Level::Error, Subsystem::Engine, format!("refused `{described}`: {why}"));
                self.refused = true;
                return Err(why);
            }
            wrote = Some(format!("{} ({} bytes)", path.display(), bytes.len()));
            // A scene saved is the scene the unsaved mark and a field's reset now compare with.
            if matches!(command, Command::Export { what: crate::ExportKind::Scene, .. }) {
                self.baseline = Arc::clone(&self.spec);
                self.baseline_rev += 1;
            }
        }
        if let Prepared::Bundle(directory) = &prepared {
            let signal = self.forward.signal().expect("prepare saw a refined signal");
            // A bundle is of the scene's own instrument. With a comparison on, the manifest and
            // the log say that the other reading is not in it.
            let compared = self.comparison().map(compared_name);
            match cav_sim::bundle::write_with(
                directory,
                &self.spec,
                signal,
                crate::build(),
                compared,
                self.voxels.trees(),
            ) {
                Ok(files) => {
                    let also = compared.map_or_else(String::new, |name| {
                        format!(", of the scene's own instrument: the comparison with {name} is not in it")
                    });
                    wrote = Some(format!("{} ({} files{also})", directory.display(), files.len()));
                }
                Err(why) => {
                    self.note(Level::Error, Subsystem::Engine, format!("refused `{described}`: {why}"));
                    self.refused = true;
                    return Err(why);
                }
            }
        }
        if let (Prepared::Figure(path), Command::Export { what: crate::ExportKind::Figure(figure), .. }) =
            (&prepared, &command)
        {
            let exporter = self.drawer.0.as_ref().expect("prepare saw an exporter");
            match exporter(self, figure, path) {
                Ok(files) => wrote = Some(format!("{} ({} files)", path.display(), files.len())),
                Err(why) => {
                    self.note(Level::Error, Subsystem::Engine, format!("refused `{described}`: {why}"));
                    self.refused = true;
                    return Err(why);
                }
            }
        }
        // A step of a drag continues the step before it. If that step was refused there is
        // nothing to continue, and this one is an edit of its own: it must not be folded into
        // whatever earlier set of the same path happens to be the journal's last entry.
        // It is journalled as one, too, so that a replay (which never sees the refusal) does
        // the same.
        let mut command = command;
        if std::mem::take(&mut self.refused)
            && let Command::Set { continues, .. } = &mut command
        {
            *continues = false;
        }
        let (level, subsystem) = match &command {
            Command::Load(_)
            | Command::Set { .. }
            | Command::Insert { .. }
            | Command::Remove { .. }
            | Command::Folder(_)
            | Command::Undo
            | Command::Redo => (Level::Info, Subsystem::Edit),
            Command::Run { .. } | Command::Export { .. } | Command::Compare(_) => {
                (Level::Info, Subsystem::Engine)
            }
            Command::Select(_) => (Level::Info, Subsystem::Engine),
            Command::Seek(_) => (Level::Debug, Subsystem::Engine),
            Command::View(_) => (Level::Debug, Subsystem::View),
        };
        // A replay's export: where it landed is kept, so that the same journal path lands there
        // again and another path does not; and the log says when it was moved aside for one.
        let mut aside = String::new();
        if let (Exports::Into(_), Command::Export { to, .. }, Some(_)) = (&self.exports, &command, &wrote)
            && let Ok((landing, moved)) = self.landing(to)
        {
            if moved {
                aside = format!(
                    " · as `{}`: an earlier export of this replay, of another path, has the plain name",
                    landing.display()
                );
            }
            if !self.landed.iter().any(|(named, _)| named == to) {
                self.landed.push((to.clone(), landing));
            }
        }
        let message = match (&command, &prepared) {
            (Command::Load(spec), _) => format!("{described} · {}", summary(spec)),
            (Command::Export { .. }, _) => match (&wrote, &self.exports) {
                (Some(wrote), _) => format!("{described} · wrote {wrote}{aside}"),
                _ => format!("{described} · not written (a replay with nowhere for exports to go)"),
            },
            _ => described,
        };
        // A run of commands that overwrite one another (a scrub, a drag) is one journal entry and
        // one log line: the last. For an edit it is also one step of undo: the first of the run.
        // The run is told by the command before this one: the journal's last entry while the
        // journal records, and the last command applied once it has stopped. (The journal's last
        // entry then no longer moves; compared with it, a seek long after the journal stopped
        // was taken for a step of a scrub that ended there, and rewrote the entry.)
        let previous = if self.journal_whole { self.journal.last() } else { self.unrecorded.as_ref() };
        let overwrites = previous.is_some_and(|previous| command.overwrites(previous));
        // A run of sets is journalled as its last step, standing where its first stood: it
        // continues what the first continued, which for a drag is nothing. (Kept as the last
        // step's own flag, a drag replayed after an edit of the same path merged into it.)
        let mut command = command;
        if overwrites
            && let (Some(Command::Set { continues: first, .. }), Command::Set { continues, .. }) =
                (previous, &mut command)
        {
            *continues = *first;
        }
        // A step of a run continues it whatever came between, so long as nothing else edited the
        // scene: a seek each frame while the scene plays, a camera move, a selection. (The
        // journal then holds each step, and a replay, which sees the same commands, makes the
        // same one step of undo.)
        let continues = overwrites
            || matches!(&command, Command::Set { path, continues: true, .. } if self.run.as_deref() == Some(path));
        // Any edit ends the run, Home included: it prepares nothing but pushes a step of its own,
        // which the run's next set would otherwise rewrite (S18's second review, I1). A Home that
        // leaves the camera where it was pushes no step, so it does not end the run either (S18's
        // third review, minor 4: a drag with such a Home in it was two steps with nothing between).
        let views_before =
            matches!(&command, Command::View(view) if view.is_edit()).then(|| self.views.clone());
        let edited_scene = matches!(prepared, Prepared::Edit(..) | Prepared::Restore(_));
        self.perform(&command, prepared, continues);
        let edit = edited_scene || views_before.is_some_and(|before| before != self.views);
        if edit {
            self.run = match &command {
                Command::Set { path, .. } => Some(path.clone()),
                _ => None,
            };
        }
        self.generation += 1;
        let request_reading = !matches!(command, Command::Select(_) | Command::View(_));
        let voxel_notes = if refresh {
            let notes = self.voxels.refresh_with_rev(
                &self.spec,
                Some(self.spec_rev),
                self.time,
                &self.views[..self.panes],
            );
            // The dynamics are up to date with the scene, by their key: an edit that cannot move a
            // body with `contact` leaves them be. Their line goes before the command's own, which
            // stays the newest entry (a client finds what a command did by it).
            if self.dynamics_spec_rev != Some(self.spec_rev) {
                self.dynamics_spec_rev = Some(self.spec_rev);
                if let Some(line) = self.dynamics.refresh(&self.spec) {
                    self.log.push(Level::Info, Subsystem::Dynamics, line);
                }
            }
            self.refresh_lods();
            // Whatever changed the scene or moved the playhead changes what the towers read under it.
            if self.forward_enabled && request_reading {
                self.forward.request_reading(self.rules.as_ref().map_or(&self.spec, |r| &r.scene), self.time);
            }
            notes
        } else {
            Vec::new()
        };
        if overwrites && self.log.total() == self.log_mark {
            self.log.amend_last(message);
        } else {
            self.log.push(level, subsystem, message);
        }
        for note in voxel_notes {
            self.log.push(Level::Warn, Subsystem::Render, note);
        }
        // The journal grows with the session, so it has a size: the bytes of the file it would
        // be written as. A command that would take it past that is still applied; what stops is
        // the record, and it says so rather than replay as if whole.
        let weight = weigh(&command);
        let replaced = if overwrites { self.journal_last } else { 0 };
        if !self.journal_whole {
            self.unrecorded = Some(command);
        } else if self.journal_bytes - replaced + weight > self.journal_budget {
            self.journal_whole = false;
            self.unrecorded = Some(command);
            self.log.push(
                Level::Error,
                Subsystem::Engine,
                format!(
                    "the journal has reached its {} KiB and records no further commands: this session can \
                     no longer be replayed from it. `journal restart` starts a new journal from the session \
                     as it stands",
                    self.journal_budget >> 10
                ),
            );
        } else {
            self.journal_bytes = self.journal_bytes - replaced + weight;
            self.journal_last = weight;
            if overwrites {
                *self.journal.last_mut().expect("there is a previous command") = command;
            } else {
                self.journal.push(command);
            }
        }
        self.log_mark = self.log.total();
        Ok(())
    }

    /// Starts the journal again from the session as it stands, and answers with how many
    /// commands the new journal opens with. The way on when the journal has stopped recording
    /// ([`crate::JOURNAL_BYTES`]), and allowed at any time.
    ///
    /// The new journal opens with the commands that make this state on a fresh engine: a load of
    /// the scene as it is, the comparison if one is on, the panes with what each shows and its
    /// camera, the playhead and the selection. The engine then *is* a fresh engine with those
    /// commands applied, so the new journal replays to it exactly. What that costs: the undo
    /// history starts again (the edits before this can no longer be undone), and the signal is
    /// computed again. The log, the figure exporter and where exports go are kept.
    ///
    /// # Errors
    /// When the scene alone is larger than the journal's budget; nothing has changed.
    pub fn restart_journal(&mut self) -> Result<usize, String> {
        let mut fresh = Self::with_budgets(self.history.budget(), self.journal_budget);
        for command in self.standing() {
            fresh.apply(command).map_err(|why| format!("the journal was not started again: {why}"))?;
        }
        if !fresh.journal_whole {
            return Err(format!(
                "the journal was not started again: the session as it stands is larger than the journal's {} KiB",
                self.journal_budget >> 10
            ));
        }
        // What is not state goes with the engine: its log, what draws its figures, where its
        // exports go and how long it waits.
        std::mem::swap(&mut fresh.log, &mut self.log);
        fresh.drawer = std::mem::take(&mut self.drawer);
        fresh.debug_host = std::mem::take(&mut self.debug_host);
        fresh.exports = self.exports.clone();
        fresh.landed = std::mem::take(&mut self.landed);
        fresh.patience = self.patience;
        fresh.generation = self.generation + 1;
        let commands = fresh.journal.len();
        *self = fresh;
        self.log.push(
            Level::Info,
            Subsystem::Engine,
            format!(
                "journal restart · a new journal of {commands} commands that make the session as it stands; \
                 the undo history starts again"
            ),
        );
        self.log_mark = self.log.total();
        Ok(commands)
    }

    /// The commands that make this engine's state on a fresh engine, the undo history apart.
    fn standing(&self) -> Vec<Command> {
        let mut commands = vec![Command::load((*self.spec).clone())];
        if let Some(instrument) = self.comparison() {
            commands.push(Command::Compare(Some(Box::new(instrument.clone()))));
        }
        let view = |change: ViewCommand| Command::View(change);
        commands.push(view(ViewCommand::Mosaic { layout: self.mosaic.clone(), from: None }));
        for (pane, camera) in self.views.iter().enumerate() {
            commands.extend([
                // The projection and what is shown first: each may move the camera or forget
                // the span, which are then put where they were.
                view(ViewCommand::Project { pane, projection: camera.projection }),
                view(ViewCommand::Style { pane, style: camera.style }),
                view(ViewCommand::Show { pane, content: self.contents[pane] }),
                view(ViewCommand::Span { pane, span: self.spans[pane] }),
                view(ViewCommand::Orbit { pane, yaw: camera.yaw, pitch: camera.pitch }),
                view(ViewCommand::Zoom { pane, distance: camera.distance }),
                view(ViewCommand::Pan { pane, target: camera.target }),
            ]);
        }
        commands.push(view(ViewCommand::Activate(self.active)));
        commands.push(Command::Seek(self.time));
        commands.push(Command::Select(self.selection));
        commands
    }

    /// Where under a replay's directory the export that a journal names `to` lands
    /// ([`Exports::Into`]), and whether it was moved aside for an earlier export of another path.
    fn landing(&self, to: &str) -> Result<(std::path::PathBuf, bool), String> {
        if let Some((_, landing)) = self.landed.iter().find(|(named, _)| named == to) {
            return Ok((landing.clone(), false));
        }
        // Both separators, on every platform: a journal lands the same way wherever it is replayed.
        let parts: Vec<&str> = to.split(['/', '\\']).collect();
        let outside = to.starts_with(['/', '\\'])
            || parts.first().is_some_and(|first| first.contains(':'))
            || parts.contains(&"..");
        let mut kept: Vec<&str> =
            parts.iter().copied().filter(|part| !part.is_empty() && *part != "." && *part != "..").collect();
        if outside {
            // A path that is absolute or climbs: its file name alone.
            kept.drain(..kept.len().saturating_sub(1));
        }
        let Some((name, folders)) = kept.split_last() else {
            return Err(format!("`{to}` names no file"));
        };
        let folder: std::path::PathBuf = folders.iter().collect();
        // Names are compared as Windows compares them, on every platform.
        let taken = |candidate: &std::path::Path| {
            let key = candidate.to_string_lossy().to_lowercase().replace('\\', "/");
            self.landed
                .iter()
                .any(|(_, landing)| landing.to_string_lossy().to_lowercase().replace('\\', "/") == key)
        };
        let plain = folder.join(name);
        if !taken(&plain) {
            return Ok((plain, false));
        }
        // `b.ron` is another export's: `b (2).ron`, `b (3).ron`, … the first that is free. There
        // is one, since only as many are taken as there have been exports.
        let (stem, extension) = match name.rsplit_once('.') {
            Some((stem, extension)) if !stem.is_empty() => (stem, format!(".{extension}")),
            _ => (*name, String::new()),
        };
        let free = (2..)
            .map(|n| folder.join(format!("{stem} ({n}){extension}")))
            .find(|candidate| !taken(candidate))
            .expect("fewer names are taken than there are numbers");
        Ok((free, true))
    }

    /// Works out what the command will do to the current state, or why it cannot be applied;
    /// changes nothing. An edit's scene is made here, once, and handed to [`Self::perform`].
    fn prepare(&self, command: &Command) -> Result<Prepared, String> {
        let edit =
            |spec: SceneSpec, undo: Edit, redo: Edit| Ok(Prepared::Edit(Box::new(spec), Step { undo, redo }));
        match command {
            Command::Load(spec) => {
                spec.validate().map_err(|e| e.0)?;
                edit(
                    (**spec).clone(),
                    Edit::Replace(Box::new((*self.spec).clone())),
                    Edit::Replace(spec.clone()),
                )
            }
            Command::Set { path, value, .. } => {
                let (spec, before) = self.spec.edited(path, value)?;
                edit(
                    spec,
                    Edit::Put { path: path.clone(), value: before },
                    Edit::Put { path: path.clone(), value: value.clone() },
                )
            }
            Command::Insert { path, index, value } => {
                let (spec, at) = self.spec.inserted(path, *index, value)?;
                edit(
                    spec,
                    Edit::Remove { path: format!("{path}[{at}]") },
                    Edit::Insert { list: path.clone(), index: at, value: value.clone() },
                )
            }
            Command::Remove { path } => {
                let (spec, item) = self.spec.removed(path)?;
                // `removed` has checked that the path ends in an index of a list.
                let (list, index) = path.trim().rsplit_once('[').ok_or("not an item of a list")?;
                let index = index.trim_end_matches(']').parse().map_err(|_| "not an item of a list")?;
                edit(
                    spec,
                    Edit::Insert { list: list.to_owned(), index, value: item },
                    Edit::Remove { path: path.clone() },
                )
            }
            Command::Folder(change) => {
                let spec = self.spec.folder_edit(change)?;
                let line = console::describe(command, self.active);
                let (before, after) = (self.spec.membership(), spec.membership());
                let folders =
                    |to: cav_sim::folders::Membership| Edit::Folders { line: line.clone(), to: Box::new(to) };
                let (bodies, towers) = (self.spec.bodies.len(), self.spec.array.towers.len());
                if spec.bodies.len() == bodies && spec.array.towers.len() == towers {
                    return edit(spec, folders(before), folders(after));
                }
                // A duplicate added bodies or towers at the ends of their lists: the folders
                // first (the new ones empty), then each copy, which says its folder itself; and
                // back, the copies out from the last, then the folders as they were.
                let mut redo = vec![folders(cav_sim::folders::Membership {
                    folders: after.folders,
                    bodies: after.bodies[..bodies].to_vec(),
                    towers: after.towers[..towers].to_vec(),
                })];
                let mut undo = Vec::new();
                for (n, body) in spec.bodies.iter().enumerate().skip(bodies) {
                    let value = serde_json::to_value(body).expect("a body is JSON");
                    redo.push(Edit::Insert { list: "bodies".into(), index: n, value });
                    undo.push(Edit::Remove { path: format!("bodies[{n}]") });
                }
                for (n, tower) in spec.array.towers.iter().enumerate().skip(towers) {
                    let value = serde_json::to_value(tower).expect("a tower is JSON");
                    redo.push(Edit::Insert { list: "array.towers".into(), index: n, value });
                    undo.push(Edit::Remove { path: format!("array.towers[{n}]") });
                }
                undo.reverse();
                undo.push(folders(before));
                edit(spec, Edit::Batch { line: line.clone(), edits: undo }, Edit::Batch { line, edits: redo })
            }
            Command::Export { what, to } => self.prepare_export(what, to),
            Command::Run { .. } | Command::Compare(None) => Ok(Prepared::Plain),
            Command::Compare(Some(instrument)) => {
                // The scene must be one on that instrument too.
                self.compared_spec(instrument)
                    .validate()
                    .map(|()| Prepared::Plain)
                    .map_err(|e| format!("the scene cannot be read on that instrument: {}", e.0))
            }
            Command::Seek(t) if !t.is_finite() => Err(format!("a time must be finite, not {t}")),
            Command::Seek(_) => Ok(Prepared::Plain),
            Command::Select(None) => Ok(Prepared::Plain),
            Command::Select(Some(target)) => self.check_target(*target).map(|()| Prepared::Plain),
            Command::Undo => match self.history.last() {
                None => Err("nothing to undo".into()),
                Some(step) => step
                    .undo
                    .apply(&self.spec)
                    .map(|spec| Prepared::Restore(Box::new(spec)))
                    .map_err(|why| format!("the history no longer fits the scene: {why}")),
            },
            Command::Redo => match self.history.next() {
                None => Err("nothing to redo".into()),
                Some(step) => step
                    .redo
                    .apply(&self.spec)
                    .map(|spec| Prepared::Restore(Box::new(spec)))
                    .map_err(|why| format!("the history no longer fits the scene: {why}")),
            },
            Command::View(view) => self.check_view(view).map(|()| Prepared::Plain),
        }
    }

    /// The file an export writes and its bytes; `Plain` when exports are skipped.
    fn prepare_export(&self, what: &crate::ExportKind, to: &str) -> Result<Prepared, String> {
        if to.trim().is_empty() {
            return Err("an export needs a file to write".into());
        }
        if let crate::ExportKind::Figure(figure) = what {
            self.check_figure(figure, to)?;
        }
        let path = match &self.exports {
            Exports::Skipped => return Ok(Prepared::Plain),
            Exports::AsNamed => std::path::PathBuf::from(to),
            Exports::Into(directory) => directory.join(self.landing(to)?.0),
        };
        let bytes = match what {
            crate::ExportKind::Bundle if !crate::files::FOLDERS => {
                return Err(
                    "a bundle is a folder of files, which a browser page cannot write: export it from \
                            the native application or with `cav run`"
                        .into(),
                );
            }
            crate::ExportKind::Bundle => {
                // Never from a stale signal: the numbers would be another scene's.
                return match (self.forward.why(), self.forward.state(), self.forward.signal()) {
                    (Some(why), _, _) => Err(format!("the scene has no signal to bundle: {why}")),
                    (None, SignalState::Refined, Some(_)) => Ok(Prepared::Bundle(path)),
                    _ => Err("the signal is still being computed: a bundle is written only from a refined signal; \
                              try again when it is (the header says `signal · …`)"
                        .into()),
                };
            }
            crate::ExportKind::Figure(figure) => {
                if self.drawer.0.is_none() {
                    return Err("no figure exporter is installed in this client: the engine does not draw; \
                                `cav`, the MCP server and the application install cav-plot's"
                        .into());
                }
                if !figure.needs_signal() {
                    return Ok(Prepared::Figure(path));
                }
                // As a bundle: never from a stale signal.
                return match (self.forward.why(), self.forward.state(), self.forward.signal()) {
                    (Some(why), _, _) => Err(format!("the scene has no signal to draw: {why}")),
                    (None, SignalState::Refined, Some(_)) => Ok(Prepared::Figure(path)),
                    _ => Err(
                        "the signal is still being computed: a figure of it is written only from a refined \
                              signal; try again when it is (the header says `signal · …`)"
                            .into(),
                    ),
                };
            }
            crate::ExportKind::Scene => self.spec.to_ron().into_bytes(),
            crate::ExportKind::Journal => {
                if !self.journal_whole {
                    return Err("the journal stopped recording: it is not the whole session and is not written \
                                as one. `journal restart` starts a new journal from the session as it stands, \
                                which can then be saved"
                        .into());
                }
                crate::journal::write(&self.journal).into_bytes()
            }
        };
        Ok(Prepared::Write(path, bytes))
    }

    /// Whether a figure can be asked for at all: what the engine can say without drawing.
    fn check_figure(&self, figure: &crate::Figure, to: &str) -> Result<(), String> {
        use crate::{FigureKind, MAX_FIGURE_DPI, MAX_FIGURE_MM};
        if crate::FigureFormat::of_file(to) != Some(figure.format) {
            return Err(format!(
                "`{to}` is not the name of a .{} file: a figure's file ends in .svg, .pdf or .png, and is that format",
                figure.format.name()
            ));
        }
        if let Some(size) = figure.size_mm
            && !size.iter().all(|side| side.is_finite() && *side >= 10.0 && *side <= MAX_FIGURE_MM)
        {
            return Err(format!(
                "a figure of {} × {} mm cannot be made: each side is from 10 to {MAX_FIGURE_MM} mm",
                size[0], size[1]
            ));
        }
        if let Some(dpi) = figure.dpi
            && !(dpi.is_finite() && (10.0..=MAX_FIGURE_DPI).contains(&dpi))
        {
            return Err(format!("{dpi} is not a resolution: pixels per inch, from 10 to {MAX_FIGURE_DPI}"));
        }
        if let Some([from, to]) = figure.span
            && !(from.is_finite() && to.is_finite() && from < to)
        {
            return Err(format!("a span runs from a number to a larger one, not from {from} to {to}"));
        }
        let towers = self.spec.array.towers.len();
        if let Some(n) = figure.tower
            && (n == 0 || n > towers)
        {
            return Err(no_tower(n, towers));
        }
        if let Some(view) = figure.paper
            && view.finite().is_none()
        {
            return Err(format!("a section is cut at a place in metres, not at {}", view.words()));
        }
        if figure.what == FigureKind::View && figure.pane >= self.panes {
            return Err(format!("there is no pane {}; the figure has {}", figure.pane + 1, self.panes));
        }
        Ok(())
    }

    /// Everything a tower's spectral window is made from, as text: the timeline's length, the
    /// instrument, the schedule, the tower and its own timing, and where the window ends. Two
    /// scenes with the same key have the same shots at that tower.
    fn window_key(&self, tower: usize, to: f64) -> String {
        // The tower itself: its timing, and its own instrument if it has one.
        let own = self.spec.array.towers.get(tower.wrapping_sub(1));
        serde_json::json!([
            self.spec.duration,
            self.spec.array.instrument,
            self.spec.array.schedule,
            tower,
            own,
            to.to_bits(),
        ])
        .to_string()
    }

    /// Everything a cadence prediction is made from, as text: the timeline's length, the
    /// instrument, the schedule and how many towers there are (each loses its own shots). Not
    /// the towers' offsets: they move shots and neither add nor take any.
    fn prediction_key(&self) -> String {
        serde_json::json!([
            self.spec.duration,
            self.spec.array.instrument,
            self.spec.array.schedule,
            self.spec.array.towers.len(),
            // Towers of their own instruments or schedules have their own counts of shots.
            self.spec.array.towers.iter().map(|tower| &tower.instrument).collect::<Vec<_>>(),
            self.spec.array.towers.iter().map(|tower| &tower.schedule).collect::<Vec<_>>(),
        ])
        .to_string()
    }

    /// The shots of the scene as it is now: when each tower launches and reads out each one,
    /// and which it takes. They are made once an edit (`cav_sim::read::shots`) and kept, so
    /// asking costs nothing; whatever draws or counts shots goes by these.
    ///
    /// # Errors
    /// When the scene's signal is refused (too many shots, or more than the engine keeps), with
    /// the reason.
    pub fn shots(&self) -> Result<&cav_sim::read::Shots, &str> {
        self.forward.why().map_or_else(|| Ok(self.forward.shots()), Err)
    }

    fn check_target(&self, target: Target) -> Result<(), String> {
        let towers = self.spec.array.towers.len();
        match target {
            Target::Tower(n) if n == 0 || n > towers => Err(no_tower(n, towers)),
            Target::Room if self.spec.room.is_none() => Err("the scene has no room".into()),
            Target::Floor if self.spec.floor.is_none() => Err("the scene has no floor".into()),
            Target::World | Target::WorldPiece(_) if self.spec.world.is_none() => {
                Err("the scene has no world".into())
            }
            Target::WorldPiece(_) if self.spec.world.as_ref().is_some_and(|w| w.pieces.is_empty()) => {
                Err("the world has no pieces".into())
            }
            Target::WorldPiece(n) => {
                let count = self.spec.world.as_ref().map_or(0, |w| w.pieces.len());
                if n == 0 || n > count {
                    Err(format!("there is no world piece {n}; the world has pieces 1 to {count}"))
                } else {
                    Ok(())
                }
            }
            Target::Body(_) if self.spec.bodies.is_empty() => Err("the scene has no bodies".into()),
            Target::Body(n) if n == 0 || n > self.spec.bodies.len() => {
                Err(format!("there is no body {n}; the scene has bodies 1 to {}", self.spec.bodies.len()))
            }
            _ => Ok(()),
        }
    }

    fn check_view(&self, view: &ViewCommand) -> Result<(), String> {
        if let Some(pane) = view.pane()
            && pane >= MAX_PANES
        {
            return Err(format!("there is no pane {}; panes are 1 to {MAX_PANES}", pane + 1));
        }
        match *view {
            ViewCommand::Panes(n) if !matches!(n, 1 | 2 | 4) => Err(format!(
                "`panes` splits the figure into 1, 2 or 4 panes, not {n}; `mosaic` arranges up to {MAX_PANES}"
            )),
            ViewCommand::Mosaic { from: Some(label), .. } if self.mosaic.number(label).is_none() => {
                Err(format!("there is no viewport `{label}` to copy; the figure is {}", self.mosaic.quoted()))
            }
            ViewCommand::Activate(pane) if pane >= self.panes => {
                Err(format!("pane {} is not shown; the figure has {} pane(s)", pane + 1, self.panes))
            }
            ViewCommand::Orbit { yaw, pitch, .. } if !(yaw.is_finite() && pitch.is_finite()) => {
                Err(format!("orbit angles must be finite, not {yaw} and {pitch}"))
            }
            ViewCommand::Zoom { distance, .. } if !(distance.is_finite() && distance > 0.0) => {
                Err(format!("a distance must be positive and finite, not {distance}"))
            }
            ViewCommand::Span { span: Some([from, to]), .. }
                if !(from.is_finite() && to.is_finite() && to > from) =>
            {
                Err(format!("a span runs from one value up to a larger one, not from {from} to {to}"))
            }
            ViewCommand::Pan { target, .. } if target.iter().any(|c| !c.is_finite()) => {
                Err(format!("a target must be finite, not {target:?}"))
            }
            ViewCommand::Camera { target, yaw, pitch, distance, .. }
                if target.iter().any(|c| !c.is_finite())
                    || !(yaw.is_finite() && pitch.is_finite())
                    || !(distance.is_finite() && distance > 0.0) =>
            {
                Err(format!(
                    "a camera needs a finite target, finite angles and a positive distance, not {target:?}, {yaw}, {pitch}, {distance}"
                ))
            }
            _ => Ok(()),
        }
    }

    /// Carries out a command that [`Self::prepare`] has accepted. `continues` says that it
    /// overwrites the command before it: a drag in progress.
    fn perform(&mut self, command: &Command, prepared: Prepared, continues: bool) {
        // The bodies' names before, so that a view's hidden bodies follow a rename.
        let labels: Vec<String> = self.spec.bodies.iter().map(|b| b.label.clone()).collect();
        match (command, prepared) {
            (Command::Load(_), Prepared::Edit(spec, step)) => {
                self.spec = Arc::new(*spec);
                self.spec_rev += 1;
                self.baseline = Arc::clone(&self.spec);
                self.baseline_rev += 1;
                self.loads += 1;
                // A new scene's bodies are all shown: a name hidden in the last scene is not
                // hidden in this one (S19's review, minor 7).
                for view in &mut self.views {
                    view.hidden.clear();
                }
                self.history.edited(step);
                self.time = Time::ZERO;
                self.selection = None;
                // Every pane keeps its direction, projection and style and re-frames the new scene.
                for view in &mut self.views {
                    view.frame(&self.spec);
                }
                self.forward.forget();
                if let Some((_, compared)) = &mut self.compare {
                    compared.forget();
                }
                self.schedule(false);
            }
            (_, Prepared::Edit(spec, step)) => {
                self.spec = Arc::new(*spec);
                self.spec_rev += 1;
                self.follow_renames(&labels);
                if continues {
                    self.history.continued(step.redo);
                } else {
                    self.history.edited(step);
                }
                self.settle_after_history();
                self.schedule(false);
            }
            (Command::Undo, Prepared::Restore(spec)) => {
                // A step of the view (Home) puts a camera back, the viewport's with that label
                // wherever it now is; any other, the scene.
                if let Some(Edit::View { label, view }) = self.history.last().map(|s| s.undo.clone())
                    && let Some(pane) = self.mosaic.number(label)
                {
                    self.views[pane] = *view;
                }
                self.spec = Arc::new(*spec);
                self.spec_rev += 1;
                self.follow_renames(&labels);
                self.history.undone();
                self.settle_after_history();
                self.schedule(false);
            }
            (Command::Redo, Prepared::Restore(spec)) => {
                if let Some(Edit::View { label, view }) = self.history.next().map(|s| s.redo.clone())
                    && let Some(pane) = self.mosaic.number(label)
                {
                    self.views[pane] = *view;
                }
                self.spec = Arc::new(*spec);
                self.spec_rev += 1;
                self.follow_renames(&labels);
                self.history.redone();
                self.settle_after_history();
                self.schedule(false);
            }
            (Command::Run { .. }, _) => self.schedule(true),
            (Command::Compare(None), _) => self.compare = None,
            (Command::Compare(Some(instrument)), _) => {
                self.compare = Some((instrument.clone(), Forward::new()));
                self.schedule(false);
            }
            (Command::Seek(t), _) => self.time = t.clamp(Time::ZERO, Time::from_seconds(self.spec.duration)),
            (Command::Select(target), _) => self.selection = *target,
            (Command::View(view), _) => self.perform_view(view),
            // What is left changes nothing here, and is named so that a new command is a
            // compile error in this match until it is given its arm: an export wrote its file in
            // `apply`; an edit, an undo or a redo that prepared nothing to do has nothing to do.
            (
                Command::Load(_)
                | Command::Set { .. }
                | Command::Insert { .. }
                | Command::Remove { .. }
                | Command::Folder(_)
                | Command::Export { .. }
                | Command::Undo
                | Command::Redo,
                _,
            ) => {} // An export changed nothing here; the file was written before this was reached.
        }
    }

    /// The scene as it is read on `instrument`: everything the same but the array's instrument.
    /// A tower's own override stays in place on top of it: `compare aice` reads every tower that
    /// flies the array's instrument on AICE, and a tower with an instrument of its own on AICE
    /// with its own differences.
    fn compared_spec(&self, instrument: &cav_sim::InstrumentSpec) -> SceneSpec {
        let mut spec = (*self.spec).clone();
        spec.array.instrument = instrument.clone();
        spec
    }

    /// The scene has changed (or `fresh` asks for everything again): the forward stage, and the
    /// comparison's if there is one, work out what they need.
    fn schedule(&mut self, fresh: bool) {
        self.refresh_rules();
        if !self.forward_enabled {
            return;
        }
        let scene = self.rules.as_ref().map_or(&*self.spec, |r| &r.scene);
        self.forward.schedule(scene, fresh);
        if let Some((instrument, _)) = &self.compare {
            let spec = self.compared_spec(instrument);
            if let Some((_, compared)) = &mut self.compare {
                compared.schedule(&spec, fresh);
            }
        }
    }

    /// Resolves the scene's rules ([`cav_sim::events::resolve`]) and says in the log what fired,
    /// when that has changed. A scene with none keeps nothing. Firings are derived, never
    /// commands: a replay, an undo and a redo reach the same firings by reaching the same scene.
    fn refresh_rules(&mut self) {
        if self.spec.events.is_empty() {
            self.rules = None;
            return;
        }
        // A rule on a reading is resolved by reading shots: not again for a scene that has not changed.
        let reads =
            self.spec.events.iter().any(|r| matches!(r.when, cav_sim::events::Condition::Reading { .. }));
        let input = if reads {
            let text = serde_json::to_vec(&*self.spec).unwrap_or_default();
            // FNV-1a, never 0.
            text.iter()
                .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3))
                | 1
        } else {
            0
        };
        if input != 0 && self.rules.as_ref().is_some_and(|r| r.input == input) {
            return;
        }
        let before = self.rules.as_ref().map(|r| (r.firings.clone(), r.error.clone()));
        let rules = match cav_sim::events::resolve(&self.spec) {
            Ok(resolved) => Rules { scene: resolved.scene, firings: resolved.firings, error: None, input },
            Err(why) => {
                let mut scene = (*self.spec).clone();
                scene.events.clear();
                Rules { scene, firings: Vec::new(), error: Some(why), input }
            }
        };
        if before.as_ref() != Some(&(rules.firings.clone(), rules.error.clone())) {
            match &rules.error {
                Some(why) => self.log.push(Level::Error, Subsystem::Events, why.clone()),
                None => {
                    const LOGGED: usize = 20;
                    for f in rules.firings.iter().take(LOGGED) {
                        self.log.push(
                            Level::Info,
                            Subsystem::Events,
                            format!(
                                "rule `{}` fired{} at t = {} s (its condition met at {} s)",
                                f.label,
                                if f.n > 1 { format!(" ({} times)", f.n) } else { String::new() },
                                f.instant,
                                f.crossing
                            ),
                        );
                    }
                    if rules.firings.len() > LOGGED {
                        self.log.push(
                            Level::Info,
                            Subsystem::Events,
                            format!(
                                "… and {} more firings (`events` lists them)",
                                rules.firings.len() - LOGGED
                            ),
                        );
                    }
                }
            }
        }
        self.rules = Some(Box::new(rules));
    }

    /// What fired, in order, as the scene's rules resolve ([`cav_sim::events::resolve`]): empty
    /// for a scene with none. Each firing's instant is when its actions applied, its crossing
    /// when its condition was met.
    #[must_use]
    pub fn firings(&self) -> &[cav_sim::events::Firing] {
        self.rules.as_ref().map_or(&[], |r| &r.firings)
    }

    /// The words of the `events` command: each rule, and when each firing was.
    #[must_use]
    pub fn events_words(&self) -> String {
        let rules = &self.spec.events;
        if rules.is_empty() {
            return "the scene has no rules (add one with `add events {…}`: when condition, do actions)"
                .into();
        }
        let mut lines = vec![format!("{} rule(s):", rules.len())];
        for (n, rule) in rules.iter().enumerate() {
            let fired: Vec<&cav_sim::events::Firing> =
                self.firings().iter().filter(|f| f.rule == n).collect();
            let when = match fired.as_slice() {
                [] => "never fired".to_owned(),
                [one] => format!("fired at t = {} s", one.instant),
                [first, .., last] => {
                    format!("fired {} times, from t = {} s to {} s", fired.len(), first.instant, last.instant)
                }
            };
            lines.push(format!("  {}. `{}`: {} action(s), {when}", n + 1, rule.label, rule.then.len()));
        }
        if let Some(why) = self.rules_error() {
            lines.push(format!("the rules cannot be applied: {why}"));
        }
        lines.join("\n")
    }

    /// Why the scene's rules cannot be resolved (words naming the rule and the instant), if they
    /// cannot. The scene is then read and drawn without them.
    #[must_use]
    pub fn rules_error(&self) -> Option<&str> {
        self.rules.as_ref().and_then(|r| r.error.as_deref())
    }

    /// The scene as it is read and drawn: [`Self::spec`] with its rules written out
    /// ([`cav_sim::events::resolve`]): the same scene when it has none. Bodies the rules make
    /// come after the scene's own, so every body's index keeps its meaning.
    #[must_use]
    pub fn read_scene(&self) -> &SceneSpec {
        self.rules.as_ref().map_or(&self.spec, |r| &r.scene)
    }

    /// The instrument the scene is also being read on, if one is.
    #[must_use]
    pub fn comparison(&self) -> Option<&cav_sim::InstrumentSpec> {
        self.compare.as_ref().map(|(instrument, _)| &**instrument)
    }

    /// Where the comparison's signal stands, and the signal itself if there is a whole one.
    #[must_use]
    pub fn compared_signal(&self) -> (SignalState, Option<&std::sync::Arc<cav_sim::read::Signal>>) {
        self.compare
            .as_ref()
            .map_or((SignalState::None, None), |(_, forward)| (forward.state(), forward.signal()))
    }

    /// A body renamed (the same number of bodies, one's label changed: `before` the labels as they
    /// were) keeps its place in every view's hidden list under its new name (S19's review,
    /// minor 7: a rename showed a hidden body again).
    fn follow_renames(&mut self, before: &[String]) {
        if before.len() != self.spec.bodies.len() {
            return;
        }
        for (old, body) in before.iter().zip(&self.spec.bodies) {
            if *old != body.label {
                for view in &mut self.views {
                    for hidden in view.hidden.iter_mut().filter(|h| *h == old) {
                        hidden.clone_from(&body.label);
                    }
                }
            }
        }
    }

    /// How many scenes have been loaded into this engine: what a shell keys the state it keeps
    /// for one scene's bodies by (a lock is not carried to another scene's body of that name).
    #[must_use]
    pub const fn loads(&self) -> u64 {
        self.loads
    }

    /// The dynamics stage: how many times it has run, its key and what the last run made
    /// ([`crate::dynamics::Dynamics`]). It has run nothing while no body has `contact`.
    #[must_use]
    pub const fn dynamics(&self) -> &crate::dynamics::Dynamics {
        &self.dynamics
    }

    /// After undo or redo the cameras stay where they are; the playhead and the selection are kept
    /// only as far as the restored scene allows.
    fn settle_after_history(&mut self) {
        self.time = self.time.clamp(Time::ZERO, Time::from_seconds(self.spec.duration));
        if self.selection.is_some_and(|target| self.check_target(target).is_err()) {
            self.selection = None;
        }
    }

    /// Moves pane `pane`'s camera without recording into the journal or undo history (for
    /// scripted benchmarks and non-destructive previews).
    pub fn preview_camera(&mut self, pane: usize, target: [f64; 3], yaw: f64, pitch: f64, distance: f64) {
        if pane >= self.panes
            || target.iter().any(|c| !c.is_finite())
            || !(yaw.is_finite() && pitch.is_finite() && distance.is_finite() && distance > 0.0)
        {
            return;
        }
        let view = &mut self.views[pane];
        view.target = target;
        view.yaw = 180.0 - (180.0 - yaw).rem_euclid(360.0);
        view.pitch = pitch.clamp(-90.0, 90.0);
        view.distance = distance.clamp(DISTANCE_RANGE.0, DISTANCE_RANGE.1);
        self.generation += 1;
        self.refresh_lods();
    }

    /// Arranges the figure as `next`, the views carried with their labels
    /// ([`ViewCommand::Mosaic`] says how). Every one of the [`MAX_PANES`] kept views goes on
    /// being kept, but those a copy displaces from the far end.
    fn set_mosaic(&mut self, next: Mosaic, from: Option<char>) {
        let (old, new) = (self.mosaic.labels(), next.labels());
        let source = from.and_then(|label| self.mosaic.number(label));
        let carried: Vec<Option<usize>> =
            new.iter().map(|label| old.iter().position(|o| o == label)).collect();
        // The panes whose label is not in the new mosaic, in order: what a label new to the
        // figure, and every pane past the shown ones, takes its view from.
        let mut spare = (0..MAX_PANES).filter(|pane| !carried.contains(&Some(*pane)));
        let picks: Vec<usize> = (0..MAX_PANES)
            .map(|pane| match (carried.get(pane).copied().flatten(), source) {
                (Some(kept), _) => kept,
                (None, Some(copied)) if pane < new.len() => copied,
                _ => spare.next().expect("as many panes are spare as are not carried"),
            })
            .collect();
        let (views, contents, spans) = (self.views.clone(), self.contents, self.spans);
        for (pane, pick) in picks.into_iter().enumerate() {
            self.views[pane] = views[pick].clone();
            self.contents[pane] = contents[pick];
            self.spans[pane] = spans[pick];
        }
        self.active = old.get(self.active).and_then(|label| next.number(*label)).unwrap_or(0);
        self.panes = new.len();
        self.mosaic = next;
    }

    fn perform_view(&mut self, view: &ViewCommand) {
        match *view {
            ViewCommand::Panes(n) => {
                let layout = Mosaic::panes(n).expect("check_view let through 1, 2 or 4");
                self.set_mosaic(layout, None);
            }
            ViewCommand::Mosaic { ref layout, from } => self.set_mosaic(layout.clone(), from),
            ViewCommand::Activate(pane) => self.active = pane,
            ViewCommand::Look { pane, view } => {
                // A named view is a view of the scene: it looks from there and frames what it sees.
                // (Keeping the last distance left a plan view half the height of the picture.)
                (self.views[pane].yaw, self.views[pane].pitch) = view.angles();
                self.views[pane].frame(&self.spec);
            }
            ViewCommand::Project { pane, projection } => {
                // A view that frames the scene goes on framing it in the other projection, which
                // needs another distance; a camera the user has moved is left where it is.
                let view = &mut self.views[pane];
                let mut framed = view.clone();
                framed.frame(&self.spec);
                let was_framed = framed == *view;
                view.projection = projection;
                if was_framed {
                    view.frame(&self.spec);
                }
            }
            ViewCommand::Style { pane, style } => self.views[pane].style = style,
            ViewCommand::Show { pane, content } => {
                // Another plot has another axis: the span does not carry over.
                if self.contents[pane] != content {
                    self.spans[pane] = None;
                }
                self.contents[pane] = content;
            }
            ViewCommand::Span { pane, span } => self.spans[pane] = span,
            ViewCommand::Orbit { pane, yaw, pitch } => {
                // Yaw is kept in (−180, 180]; pitch cannot pass the poles.
                let wrapped = 180.0 - (180.0 - yaw).rem_euclid(360.0);
                self.views[pane].yaw = wrapped;
                self.views[pane].pitch = pitch.clamp(-90.0, 90.0);
            }
            ViewCommand::Zoom { pane, distance } => {
                self.views[pane].distance = distance.clamp(DISTANCE_RANGE.0, DISTANCE_RANGE.1);
            }
            ViewCommand::Pan { pane, target } => self.views[pane].target = target,
            ViewCommand::Camera { pane, target, yaw, pitch, distance } => {
                let view = &mut self.views[pane];
                view.target = target;
                view.yaw = 180.0 - (180.0 - yaw).rem_euclid(360.0);
                view.pitch = pitch.clamp(-90.0, 90.0);
                view.distance = distance.clamp(DISTANCE_RANGE.0, DISTANCE_RANGE.1);
            }
            ViewCommand::Home { pane } => {
                // Home is the camera's: the style, the colouring, the overlays and the section
                // are kept.
                let before = self.views[pane].clone();
                let (colour, overlay, section) = (before.colour, before.overlay, before.section);
                let (hidden, body_draw, lod_view) =
                    (before.hidden.clone(), before.body_draw, before.lod_view.clone());
                self.views[pane] = ViewSpec {
                    colour,
                    overlay,
                    section,
                    hidden,
                    body_draw,
                    lod_view,
                    seams: before.seams,
                    look: before.look,
                    ..home_view(&self.spec, pane, before.style)
                };
                // The one camera move that is an edit: undo puts the camera back where it was.
                // The step names the viewport by its label, which a close or a split elsewhere
                // does not change (its number they may).
                if before != self.views[pane]
                    && let Some(label) = self.mosaic.label(pane)
                {
                    self.history.edited(Step {
                        undo: Edit::View { label, view: Box::new(before) },
                        redo: Edit::View { label, view: Box::new(self.views[pane].clone()) },
                    });
                }
            }
            ViewCommand::Colour { pane, colour } => self.views[pane].colour = colour,
            ViewCommand::Overlay { pane, overlay } => self.views[pane].overlay = overlay,
            ViewCommand::FluidVis { pane, fluid } => self.views[pane].overlay.fluid = fluid,
            ViewCommand::Section { pane, section } => self.views[pane].section = section,
            ViewCommand::Draw { pane, draw } => self.views[pane].body_draw = draw,
            ViewCommand::LodView { pane, ref view } => self.views[pane].lod_view = view.clone(),
            ViewCommand::Seams { pane, seams } => self.views[pane].seams = seams,
            ViewCommand::Lighting { pane, ref look } => self.views[pane].look = look.as_deref().copied(),
            ViewCommand::Hide { ref label, hidden } => {
                for view in &mut self.views {
                    view.hidden.retain(|l| l != label);
                    if hidden {
                        view.hidden.push(label.clone());
                    }
                }
            }
        }
    }

    /// Answers a query. Queries change nothing and are not journalled.
    ///
    /// # Errors
    /// When the query asks for something that does not exist (a path, a pane).
    pub fn query(&self, query: &Query) -> Result<Reply, String> {
        match query {
            Query::Spec(path) => {
                let whole = self.spec.to_value();
                cav_sim::paths::get(&whole, path.as_deref().unwrap_or_default())
                    .map(|v| Reply::Spec(v.clone()))
            }
            Query::Schema(path) => {
                cav_sim::paths::schema_at(path.as_deref().unwrap_or_default()).map(Reply::Schema)
            }
            Query::Ls(path) => {
                cav_sim::paths::ls(&self.spec, path.as_deref().unwrap_or_default()).map(Reply::Entries)
            }
            Query::Stats => Ok(Reply::Stats(self.stats())),
            Query::Log(filter) => Ok(Reply::Log(self.log.select(filter))),
            Query::View(pane) => self
                .views
                .get(*pane)
                .map(|v| Reply::View(Box::new(v.clone())))
                .ok_or_else(|| format!("there is no pane {}; panes are 1 to {MAX_PANES}", pane + 1)),
            Query::Journal if !self.journal_whole => Err(format!(
                "the journal stopped recording at {} KiB: it is not the whole session and is not offered as \
                 one. `journal restart` starts a new journal from the session as it stands",
                self.journal_budget >> 10
            )),
            Query::Journal => Ok(Reply::Journal(self.journal.clone())),
            Query::Signal { tower, channel, span, compared } => {
                let towers = self.spec.array.towers.len();
                if *tower == 0 || *tower > towers {
                    return Err(no_tower(*tower, towers));
                }
                // The scene's own reading, or the comparison's.
                let forward = match (&self.compare, compared) {
                    (_, false) => &self.forward,
                    (Some((_, forward)), true) => forward,
                    (None, true) => {
                        return Err(
                            "nothing is being compared: `compare aice` reads the scene on AICE as well"
                                .into(),
                        );
                    }
                };
                if let Some(why) = forward.why() {
                    return Err(why.to_owned());
                }
                let state = match (forward.state(), forward.signal()) {
                    (SignalState::Refined, Some(_)) => Standing::Refined,
                    (_, Some(_)) => Standing::Stale,
                    _ => Standing::Computing,
                };
                if let Some([from, to]) = span
                    && !(from.is_finite() && to.is_finite() && to >= from)
                {
                    return Err(format!(
                        "a span runs from one time up to a later one, not from {from} to {to}"
                    ));
                }
                // A stale signal may be an earlier scene's, with another number of towers.
                let signal = forward.signal().filter(|signal| *tower <= signal.towers);
                // The shots inside the span, by this tower's own readout times: they rise, so
                // the shots are one stretch.
                let offset = signal.map_or(0.0, |s| s.offsets[tower - 1]);
                let stretch = |signal: &cav_sim::read::Signal| match span {
                    None => 0..signal.count(tower - 1),
                    Some([from, to]) => {
                        let times = signal.times(tower - 1);
                        times.partition_point(|t| *t + offset < *from)
                            ..times.partition_point(|t| *t + offset <= *to)
                    }
                };
                Ok(Reply::Signal(SignalReply {
                    tower: *tower,
                    channel: *channel,
                    state: if signal.is_some() { state } else { Standing::Computing },
                    times: signal.map_or_else(Vec::new, |s| {
                        s.readouts(tower - 1)[stretch(s)].iter().map(|t| t.seconds()).collect()
                    }),
                    taken: signal.map_or_else(Vec::new, |s| s.taken(tower - 1)[stretch(s)].to_vec()),
                    values: signal.map_or_else(Vec::new, |s| {
                        s.channel(tower - 1, channel.channel())[stretch(s)].to_vec()
                    }),
                    estimate: signal.map_or(0.0, |s| s.estimate),
                    settled: signal.is_none_or(|s| s.settled),
                    truncated: signal.and_then(|s| s.truncated),
                    world: signal.and_then(|s| s.world.clone()),
                    sway: signal.and_then(|s| s.sway.clone()),
                    warnings: signal.map_or_else(Vec::new, |s| s.warnings.clone()),
                }))
            }
            Query::Periodogram { tower, channel, compared } => {
                let asked =
                    Query::Signal { tower: *tower, channel: *channel, span: None, compared: *compared };
                let Reply::Signal(signal) = self.query(&asked)? else {
                    unreachable!("a signal query answers with a signal")
                };
                // The tower's own instrument: on the comparison's, the compared instrument with
                // the tower's own override on top, as `compare` reads it.
                let instrument = match (&self.compare, compared) {
                    (Some((instrument, _)), true) => {
                        self.compared_spec(instrument).array.instrument_of(tower - 1)
                    }
                    _ => self.spec.array.instrument_of(tower - 1),
                };
                // The tower's own schedule (`array.towers[n].schedule` over the array's).
                let schedule = self.spec.array.schedule_of(tower - 1);
                let nyquist = 0.5 / schedule.mean_cycle(instrument.cycle);
                // The shots the tower took, at its own times.
                let (times, values): (Vec<f64>, Vec<f64>) = signal
                    .times
                    .iter()
                    .zip(&signal.values)
                    .zip(&signal.taken)
                    .filter(|(_, taken)| **taken)
                    .map(|((time, value), _)| (*time, *value))
                    .unzip();
                let even = schedule.is_uniform() && times.len() == signal.times.len();
                let (method, spectrum) = if even {
                    // Evenly spaced and all there: the classical periodogram, as in S1.
                    let spectrum = cav_core::spectrum::periodogram(
                        &values,
                        instrument.cycle,
                        cav_core::spectrum::Classical::SCRIPTS,
                    );
                    ("classical periodogram (FFT)", spectrum)
                } else if times.len() < 2 {
                    (
                        "too few shots",
                        cav_core::spectrum::Spectrum { frequencies: Vec::new(), power: Vec::new() },
                    )
                } else {
                    // Uneven or gapped: Lomb–Scargle on the shots there are, at multiples of one
                    // over the span up to the Nyquist frequency of the mean rate.
                    let span = times[times.len() - 1] - times[0] + schedule.mean_cycle(instrument.cycle);
                    let df = 1.0 / span;
                    let count =
                        ((nyquist / df).floor() as usize).clamp(1, cav_sim::schedule::MAX_FREQUENCIES - 1);
                    // The upper clamp cannot bind for a scene that is valid: the frequencies are
                    // half the shots, and the shots are held to `MAX_SHOTS`. It is there for the
                    // day one of the two constants moves, and this fails the build on that day
                    // so that the bound is looked at (S2's review, finding 8: no test could see
                    // the clamp, because no valid scene reaches it).
                    const _: () = assert!(cav_sim::read::MAX_SHOTS / 2 < cav_sim::schedule::MAX_FREQUENCIES);
                    let power = cav_core::spectrum::lomb_scargle_fast(&times, &values, df, count + 1);
                    let frequencies = (1..=count).map(|k| k as f64 * df).collect();
                    (
                        "Lomb–Scargle (non-uniform FFT)",
                        cav_core::spectrum::Spectrum { frequencies, power: power[1..].to_vec() },
                    )
                };
                let poses = self.spec.poses();
                let combs = self
                    .spec
                    .bodies
                    .iter()
                    .enumerate()
                    .filter_map(|(k, body)| {
                        let fundamental = poses.frequency(k)?;
                        let harmonics = (1..=COMB_HARMONICS)
                            .map(|n| {
                                let frequency = f64::from(n) * fundamental;
                                Harmonic {
                                    n,
                                    frequency,
                                    appears_at: cav_core::spectrum::fold_frequency(frequency, nyquist),
                                    folded: frequency > nyquist,
                                }
                            })
                            .collect();
                        Some(Comb { label: body.label.clone(), fundamental, harmonics })
                    })
                    .collect();
                Ok(Reply::Periodogram(PeriodogramReply {
                    tower: *tower,
                    channel: *channel,
                    state: signal.state,
                    method: method.to_owned(),
                    shots: times.len(),
                    nyquist,
                    frequencies: spectrum.frequencies,
                    power: spectrum.power,
                    combs,
                    truncated: signal.truncated,
                }))
            }
            Query::Cadence => {
                // A pane and the timeline's caption ask every frame, and a prediction counts
                // every shot of every tower: the last answer is kept, under everything it was
                // made from (one answer: a count for each tower and a dozen lines).
                let key = self.prediction_key();
                let mut kept = self.prediction.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some((made_from, prediction)) = kept.as_ref()
                    && *made_from == key
                {
                    return Ok(Reply::Cadence(prediction.clone()));
                }
                let prediction = cav_sim::schedule::predict(&self.spec)?;
                *kept = Some((key, prediction.clone()));
                Ok(Reply::Cadence(prediction))
            }
            Query::Window { tower, to } => {
                let towers = self.spec.array.towers.len();
                if *tower == 0 || *tower > towers {
                    return Err(no_tower(*tower, towers));
                }
                // The mean cycle is the schedule's own arithmetic at the tower's own cycle: no
                // prediction is made for it.
                let cycle = self.spec.array.instrument_of(tower - 1).cycle;
                let mean_cycle = self.spec.array.schedule_of(tower - 1).mean_cycle(cycle);
                let to = to.unwrap_or(2.5 / mean_cycle);
                // A pane asks for the same window every frame: the last answer is kept, under
                // everything it was made from (one answer, about 20 kB).
                let key = self.window_key(*tower, to);
                let mut kept = self.window.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some((made_from, reply)) = kept.as_ref()
                    && *made_from == key
                {
                    return Ok(Reply::Window(reply.clone()));
                }
                let (frequencies, window) =
                    cav_sim::schedule::window(&self.spec, tower - 1, to, WINDOW_POINTS)?;
                let reply = WindowReply { tower: *tower, frequencies, window };
                *kept = Some((key, reply.clone()));
                Ok(Reply::Window(reply))
            }
            Query::Reading(time) => {
                let time = time.unwrap_or(self.time);
                if !time.is_finite() {
                    return Err(format!("a time must be finite, not {time}"));
                }
                let (state, held) = self.forward.reading();
                // The reading held is for the time it was asked for; one for another time is an
                // earlier answer, to be shown as such.
                let state = match (state, held) {
                    (_, None) => Standing::Computing,
                    (SignalState::Refined, Some(reading)) if reading.time == time => Standing::Refined,
                    _ => Standing::Stale,
                };
                let towers = held.map_or_else(Vec::new, |reading| {
                    let labels = self.spec.array.towers.iter().map(|t| t.label.clone());
                    labels
                        .zip(&reading.towers)
                        .map(|(label, phases)| TowerReading {
                            label,
                            lower: phases.lower,
                            upper: phases.upper,
                            gradiometer: phases.gradiometer,
                        })
                        .collect()
                });
                Ok(Reply::Reading(ReadingReply {
                    time: held.map_or(time, |reading| reading.time),
                    state,
                    towers,
                    estimate: held.map_or(0.0, |reading| reading.estimate),
                    settled: held.is_none_or(|reading| reading.settled),
                    truncated: held.and_then(|reading| reading.truncated),
                    world: held.and_then(|reading| reading.world.clone()),
                    sway: held.and_then(|reading| reading.sway.clone()),
                    warnings: held.map_or_else(Vec::new, |reading| reading.warnings.clone()),
                }))
            }
        }
    }

    /// Takes what the forward workers have finished. True when a new whole signal or a new reading
    /// has just arrived; a signal's arrival is said in the log, with anything it warns of. The
    /// application calls this every frame; nothing in it waits and nothing in it computes.
    pub fn poll(&mut self) -> bool {
        // The world's chunks and bricks, a few a frame (`world.rs`).
        let streamed = self.world.step(crate::world::MAX_BUILDS_PER_POLL, crate::world::STEP_MILLISECONDS);
        for note in self.world.take_notes() {
            self.log.push(Level::Warn, Subsystem::Render, note);
        }
        if streamed {
            self.generation += 1;
        }
        // A cut that learnt a node's error wants other chunks and bricks (and draws other nodes).
        let cut_dirty = self.world.take_cut_dirty();
        let arrived = self.forward.poll();
        let will_refresh_lods = self.lods.stale(self.forward.world_view().as_ref());
        if cut_dirty {
            if !will_refresh_lods {
                self.sync_lods_cuts();
            }
            self.generation += 1;
        }
        let compared = self.compare.as_mut().is_some_and(|(_, forward)| forward.poll().0);
        if compared {
            self.generation += 1;
        }
        self.took(arrived) || compared || streamed || cut_dirty
    }

    /// Waits, at most `patience`, for the signal and the reading to be the current scene's. For
    /// clients that print numbers (`cav exec`, MCP); the application polls instead. True when
    /// both are.
    pub fn settle(&mut self, patience: std::time::Duration) -> bool {
        let started = web_time::Instant::now();
        let arrived = self.forward.settle(patience);
        self.took(arrived);
        // The comparison has what is left of the patience. (Its reading is never asked for:
        // only its signal is waited on.)
        let mut compared = true;
        if let Some((_, forward)) = &mut self.compare {
            // Its own `settle` waits on its results as they come, with no fixed nap (and runs the
            // work itself where there are no threads, in a browser).
            forward.settle(patience.saturating_sub(started.elapsed()));
            compared = forward.state() != SignalState::Stale;
            self.generation += 1;
        }
        compared
            && self.forward.state() != SignalState::Stale
            && self.forward.reading().0 != SignalState::Stale
    }

    /// Whether any visible scene pane needs the gravity read / octree overlay.
    #[must_use]
    pub fn needs_world_read(&self) -> bool {
        self.spec.world.is_some()
            && (0..self.panes).any(|pane| {
                self.contents.get(pane) == Some(&PaneContent::Scene)
                    && self.views.get(pane).is_some_and(crate::lod::needs_read)
            })
    }

    /// Enables or disables background forward/gravity-octree scheduling on loads and edits.
    /// Enabling from a disabled state immediately schedules the current scene and playhead reading.
    pub fn set_forward_enabled(&mut self, enabled: bool) {
        let was = self.forward_enabled;
        self.forward_enabled = enabled;
        if enabled && !was {
            self.schedule(false);
            self.forward.request_reading(self.rules.as_ref().map_or(&self.spec, |r| &r.scene), self.time);
        }
    }

    /// Waits, at most `patience`, for the world's read (a part of the signal's first contribution) to arrive when a scene pane draws something
    /// of it (the octree's nodes, a tower's cut), for clients that take one picture (`cav render`,
    /// MCP `render_view`): the application's `poll` does the same by the frame. True when nothing
    /// is waited for or the read is here.
    pub fn settle_overlays(&mut self, patience: std::time::Duration) -> bool {
        let wanted = self.needs_world_read();
        if !wanted {
            return true;
        }
        // The read's view comes with the world's contribution to the signal, which is kept as it
        // arrives: wait in short turns for it rather than for the whole signal.
        let started = web_time::Instant::now();
        while self.forward.world_view().is_none() && started.elapsed() < patience {
            if self.settle(std::time::Duration::from_millis(20)) {
                break;
            }
        }
        self.forward.world_view().is_some()
    }

    /// Makes the world's wanted chunks and bricks until none is left or `patience` has passed: for
    /// clients that take one picture (`cav render`, MCP `render_view`, the headless app) rather
    /// than poll. True when the whole of what the cameras and towers want is resident.
    pub fn settle_world(&mut self, patience: std::time::Duration) -> bool {
        let started = web_time::Instant::now();
        let deadline = started + patience;
        let mut first_cut_step = self.world.use_cut;
        while (first_cut_step || self.world.pending() > 0) && started.elapsed() < patience {
            first_cut_step = false;
            if self.world.settle_step(crate::world::MAX_BUILDS_PER_POLL, deadline) {
                self.generation += 1;
            }
            // The cut was completed by the step: the cameras want what it draws.
            if self.world.take_cut_dirty() {
                self.sync_lods_cuts();
                self.generation += 1;
            }
        }
        for note in self.world.take_notes() {
            self.log.push(Level::Warn, Subsystem::Render, note);
        }
        self.world.pending() == 0
    }

    /// Whether the cameras want and draw the cut + handover (`TASK-S25-63`, `TASK-S25-64`) with
    /// `true` (the default, unless `CAV_CUT=0` is set when the engine is made), or the bare
    /// clipmap control arm with `false`. Not part of the scene and not journalled.
    pub fn set_cut(&mut self, on: bool) {
        self.world.use_cut = on;
        self.refresh_world_cuts();
        self.generation += 1;
    }

    /// Sets the minimum coarse LOD level (`>= 1`) that renders with smooth Dual Contouring
    /// surfaces (`DEFAULT_SURFACE_MIN_LEVEL = 4`, keeping `L0..L3` as crisp blocky voxel cubes).
    pub fn set_surface_min_level(&mut self, level: u8) {
        self.world.set_surface_min_level(level);
        self.refresh_world_cuts();
        self.generation += 1;
    }

    /// The world's streaming: what is resident and queued, its cache and its picture's bands.
    #[must_use]
    pub fn streaming(&self) -> &crate::world::Streaming {
        &self.world
    }

    /// Reads and writes the world's chunks through region files under `folder` (natively), or
    /// no cache for `None`.
    pub fn set_world_cache(&mut self, folder: Option<std::path::PathBuf>) {
        self.world.set_cache(folder);
    }

    /// Sets whether world chunks and bricks are built on background threads (`true` by default
    /// natively) or synchronously inside `step` (`false`, used by `flythrough --drain` and
    /// deterministic streaming tests).
    pub fn set_background_streaming(&mut self, on: bool) {
        self.world.set_background(on);
    }

    /// Waits for all queued background writes of the world's region cache to land on disk, logs
    /// any warning from the cache, and returns the cumulative [`crate::world::SaveReport`].
    pub fn flush_world_cache(&mut self) -> crate::world::SaveReport {
        let report = self.world.flush_cache();
        for note in self.world.take_notes() {
            self.log.push(Level::Warn, Subsystem::Render, note);
        }
        report
    }

    /// Waits, at most `patience`, for the reading alone to be the one asked for: a reading that
    /// is ready in milliseconds is not held up by a series that takes a minute. True when it is.
    pub fn settle_reading(&mut self, patience: std::time::Duration) -> bool {
        let arrived = self.forward.settle_reading(patience);
        self.took(arrived);
        self.forward.reading().0 != SignalState::Stale
    }

    /// Answers a query, first waiting (at most the engine's patience) for the numbers it asks
    /// for: the signal for a signal or a periodogram, the reading alone for a reading. A reading
    /// at a time other than the playhead is asked of the worker here, and the playhead's again
    /// afterwards. [`Self::query`] never waits and never asks: it answers with what there is.
    ///
    /// # Errors
    /// As [`Self::query`].
    pub fn ask(&mut self, query: &Query) -> Result<Reply, String> {
        match query {
            Query::Signal { .. } | Query::Periodogram { .. } => {
                self.settle(self.patience);
                self.query(query)
            }
            Query::Reading(None) => {
                self.settle_reading(self.patience);
                self.query(query)
            }
            Query::Reading(Some(time)) => {
                if !time.is_finite() {
                    return self.query(query);
                }
                self.ask_reading(*time);
                self.settle_reading(self.patience);
                let answer = self.query(query);
                self.ask_reading(self.time);
                answer
            }
            _ => self.query(query),
        }
    }

    /// Records what has arrived: a signal is announced, and either is a change of what is shown.
    /// Makes each pane's LOD frame again, from the current world read.
    /// The world's streaming follows: it makes what the panes' draw lists name.
    fn refresh_lods(&mut self) {
        let read = self.forward.world_view();
        let world = self.spec.world.is_some();
        self.lods.refresh(&self.views[..self.panes], &self.contents[..self.panes], read, world);
        self.refresh_world_cuts();
    }

    /// Syncs `self.world`'s current per-pane `cut_list` and `cut_handover` stamps into `self.lods`
    /// without re-running `self.world.refresh_with_rev` (used after `world.step` advances cuts).
    fn sync_lods_cuts(&mut self) {
        let world = &self.world;
        self.lods.set_cuts_stamped_in_place(
            |pane| world.cut_stamp(pane),
            |pane, prev| world.cut_tree_matches(pane, prev),
            |pane, dst_cut, dst_handover| world.sync_cut_handover_into(pane, dst_cut, dst_handover),
        );
    }

    /// Refreshes streaming camera cuts and attaches their `(cut, handover)` payloads onto the
    /// existing per-pane `LodFrame`s without rebuilding tower `ReadView` overlays (`lod.cuts`).
    fn refresh_world_cuts(&mut self) {
        let lists: Vec<Option<&[(u8, cav_core::voxel::world::ChunkKey)]>> =
            (0..self.panes).map(|pane| self.lods.frame(pane).and_then(|f| f.list.as_deref())).collect();
        self.world.refresh_with_rev(
            &self.spec,
            Some(self.spec_rev),
            &self.views[..self.panes],
            &self.contents[..self.panes],
            &lists,
        );
        // The cut and handover each camera draws, for the renderer.
        self.sync_lods_cuts();
        // `self.lods` now holds the refreshed cut/handover; clear `cut_dirty` so a subsequent
        // `poll()` only re-refreshes cuts when `world.step` itself advances them.
        let _ = self.world.take_cut_dirty();
    }

    fn took(&mut self, (signal, reading): (bool, bool)) -> bool {
        if signal {
            self.announce();
        }
        // A world read that has arrived gives the views its octree and cuts.
        if self.lods.stale(self.forward.world_view().as_ref()) {
            self.refresh_lods();
            self.generation += 1;
        }
        if reading {
            self.generation += 1;
        }
        signal || reading
    }

    /// Asks the reading worker for the reading of a shot read out at `time`, which need not be the
    /// playhead. The answer arrives by [`Self::poll`] or [`Self::settle`]; the next command that
    /// moves the playhead or edits the scene asks for the playhead's again.
    pub fn ask_reading(&mut self, time: impl Into<Time>) {
        self.forward.request_reading(self.rules.as_ref().map_or(&self.spec, |r| &r.scene), time.into());
    }

    /// How long `run_line` waits for the numbers a line asks for ([`TYPED_LINE_PATIENCE`] unless
    /// set). `cav exec` and MCP set a minute.
    pub const fn set_patience(&mut self, patience: std::time::Duration) {
        self.patience = patience;
    }

    /// Reads the window `[from, to)` of a long run (the shots launched in it, numbered as the run
    /// numbers them), or, with `None`, the whole run, and asks for it afresh. It is a setting of the
    /// reading, like the patience: not part of the scene, not journalled and not undone. A bundle
    /// written while it is set is of the window (`first_shot` in its manifest says which shots).
    /// `cav run --from --to` sets it.
    pub fn set_window(&mut self, window: Option<[Time; 2]>) {
        self.forward.set_window(window);
        self.schedule(true);
    }

    /// Holds the series worker alone before its next job, or lets it go on; readings still
    /// arrive. For tests that must say a reading did not wait for the series, without a clock.
    #[doc(hidden)]
    pub fn hold_series(&self, held: bool) {
        self.forward.hold_series(held);
    }

    /// Holds the forward workers before their next job, or lets them go on: for tests that must
    /// say what happened on the caller's thread without a clock, and for `cav bench flythrough
    /// --read off`, which holds them before the load so that the frame is measured alone.
    #[doc(hidden)]
    pub fn hold_workers(&self, held: bool) {
        self.forward.hold(held);
        if let Some((_, forward)) = &self.compare {
            forward.hold(held);
        }
    }

    /// Says in the log that a signal has arrived.
    fn announce(&mut self) {
        let Some(signal) = self.forward.signal().cloned() else { return };
        self.generation += 1;
        let took = self.forward.took.map_or(0.0, |d| d.as_secs_f64() * 1e3);
        // How long it took is this machine's business and changes from run to run: it is a
        // debug entry of its own, written first, so that the line a person reads (and a
        // screenshot shows in the footer) says the same thing every time.
        self.log.push(
            Level::Debug,
            Subsystem::Forward,
            format!("the signal was whole {took:.0} ms after the edit"),
        );
        self.log.push(
            Level::Info,
            Subsystem::Forward,
            format!(
                "signal: {} tower(s), {} shot(s) in all, quadrature {}{}{}",
                signal.towers,
                signal.clock.len(),
                estimate_text(signal.estimate, signal.settled, signal.truncated),
                signal.world.as_ref().map_or_else(String::new, |w| format!(", {}", world_text(w))),
                signal.sway.as_ref().map_or_else(String::new, |s| format!(", {}", sway_text(s))),
            ),
        );
        for warning in &signal.warnings {
            self.log.push(Level::Warn, Subsystem::Forward, warning.text.clone());
        }
        if let Some(sway) = signal.sway.as_ref().filter(|s| !s.within_tolerance())
            && !signal.warnings.iter().any(|w| w.text.contains("sway"))
        {
            self.log.push(Level::Warn, Subsystem::Forward, sway_text(sway));
        }
    }

    /// Where the signal stands, and the signal itself if there is a whole one to show.
    #[must_use]
    pub fn signal(&self) -> (SignalState, Option<&std::sync::Arc<cav_sim::read::Signal>>) {
        (self.forward.state(), self.forward.signal())
    }

    /// How many contributions the forward worker has finished since the engine started: work
    /// that was dropped because the scene moved on is asked for and never finished.
    #[must_use]
    pub const fn contributions_finished(&self) -> u64 {
        self.forward.finished
    }

    /// How many contributions the forward worker has been asked for since the engine started.
    #[must_use]
    pub const fn contributions_computed(&self) -> u64 {
        self.forward.computed
    }

    /// Adds a line to the log on behalf of a client (the app, the renderer, the MCP server).
    pub fn note(&mut self, level: Level, subsystem: Subsystem, message: impl Into<String>) {
        self.log.push(level, subsystem, message);
    }

    /// Empties the log. The journal is untouched.
    pub fn clear_log(&mut self) {
        self.log.clear();
    }

    /// A digest of the whole state. Two engines with equal digests are in the same state: same
    /// scene, playhead, selection, panes, views and undo history, to the last bit of every number.
    #[must_use]
    pub fn digest(&self) -> String {
        let state = State {
            spec: &self.spec,
            time: self.time,
            selection: self.selection,
            mosaic: &self.mosaic,
            panes: self.panes,
            active: self.active,
            views: &self.views,
            contents: self.contents,
            spans: self.spans,
            history: &self.history,
            compare: self.comparison(),
        };
        // serde_json writes the shortest decimal that reads back to the same f64, so distinct
        // values give distinct text. FNV-1a over that text is the digest.
        let text = serde_json::to_string(&state).expect("the state is JSON");
        let hash = text
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3));
        format!("{hash:016x}")
    }

    fn stats(&self) -> Stats {
        Stats {
            engine: crate::VERSION.into(),
            scene: self.spec.name.clone(),
            towers: self.spec.array.towers.len(),
            bodies: self.spec.bodies.len(),
            room: self.spec.room.is_some(),
            floor: self.spec.floor.is_some(),
            time: self.time,
            duration: self.spec.duration,
            selection: self.selection,
            panes: self.panes,
            mosaic: self.mosaic.to_string(),
            active_pane: self.active,
            journal: self.journal.len(),
            journal_whole: self.journal_whole,
            undo: self.history.depth().0,
            redo: self.history.depth().1,
            generation: self.generation,
            digest: self.digest(),
            signal: self.forward.state().name().to_owned(),
            compare: self.comparison().map(|instrument| compared_name(instrument).to_owned()),
        }
    }

    /// The current scene.
    #[must_use]
    pub fn spec(&self) -> &SceneSpec {
        &self.spec
    }

    /// A shared handle to the current scene (`Arc::clone` — O(1) refcount bump).
    #[must_use]
    pub fn spec_arc(&self) -> Arc<SceneSpec> {
        Arc::clone(&self.spec)
    }

    /// The playhead, on the scene's clock.
    #[must_use]
    pub const fn time(&self) -> Time {
        self.time
    }

    /// What is selected.
    #[must_use]
    pub const fn selection(&self) -> Option<Target> {
        self.selection
    }

    /// What the Probe tool reads at `point` (metres, the world's frame) at the playhead: the
    /// gravity of every body and a slab floor (what it leaves out it names), the finest voxel
    /// cell there and its share of each tower's phase, the distance to each tower
    /// ([`cav_sim::probe`]). The view's trees are lent; a body the view's byte budget left out is
    /// voxelised for the probe. A question: nothing changes, nothing is journalled.
    #[must_use]
    pub fn probe(&self, point: [f64; 3]) -> cav_sim::probe::Probe {
        cav_sim::probe::probe(&self.spec, self.voxels.trees(), self.time, point)
    }

    /// Body `n`'s voxel tree (from 0) as the panes draw it, in its own frame: what the inspector
    /// reads a body's mass from when its materials set it, the probe's cell, the paint brush's
    /// target. None for a body not made of voxels, or one the scene's tree budget left out
    /// (the log says which). Kept up to date with the scene by every command.
    #[must_use]
    pub fn body_tree(&self, n: usize) -> Option<&std::sync::Arc<cav_core::voxel::VoxTree>> {
        self.voxels.trees().get(n).and_then(Option::as_ref)
    }

    /// Body `n`'s ray occupancy (from 0) for picking: built on demand from [`Self::body_tree`] and
    /// kept within [`crate::voxels::OCCUPANCY_CACHE_BYTES`], pruned when the body is removed or
    /// its tree changes. `None` when body `n` has no voxel tree.
    #[must_use]
    pub fn body_occupancy(&self, n: usize) -> Option<std::sync::Arc<cav_core::voxel::ray::Occupancy>> {
        self.voxels.occupancy(n)
    }

    /// How many panes (viewports) the figure shows: the mosaic's labels, 1 to [`MAX_PANES`].
    #[must_use]
    pub const fn panes(&self) -> usize {
        self.panes
    }

    /// How the figure is divided into viewports. Pane `n` (from 0) is the viewport of the
    /// mosaic's label `n` ([`Mosaic::label`]); its rectangle in a figure of some size is
    /// [`Mosaic::rects`]'s `n`th.
    #[must_use]
    pub const fn mosaic(&self) -> &Mosaic {
        &self.mosaic
    }

    /// The pane that keys and unaddressed commands act on, from 0.
    #[must_use]
    pub const fn active_pane(&self) -> usize {
        self.active
    }

    /// A pane's view. Panes beyond the shown count keep their views for when they return.
    ///
    /// # Panics
    /// When `pane` is not below [`MAX_PANES`].
    #[must_use]
    pub fn view(&self, pane: usize) -> &ViewSpec {
        &self.views[pane]
    }

    /// Whether pane `pane` shows the scene or a plot.
    ///
    /// # Panics
    /// When `pane` is not below [`MAX_PANES`].
    #[must_use]
    pub const fn content(&self, pane: usize) -> PaneContent {
        self.contents[pane]
    }

    /// What pane `pane` shows, for a renderer to draw: the scene, the pane's view, the selection
    /// and the playhead, together. Every client that draws (the app's panes, `cav render`, MCP
    /// `render_view`) asks here, so their pictures are of the same thing.
    ///
    /// It answers for every pane the engine keeps a view of, shown or not (1 to [`MAX_PANES`]:
    /// a viewport that is closed keeps its camera for when it returns, and `view top @3` may be
    /// said before `panes 4`). Whether a pane is in the figure is [`Self::panes`]; a client that
    /// draws one picture of a viewport (`cav render`, MCP `render_view`, `figure view … @N`)
    /// refuses one that is not shown, saying how many there are.
    ///
    /// # Errors
    /// When `pane` is not below [`MAX_PANES`].
    pub fn frame(&self, pane: usize) -> Result<SceneView<'_>, String> {
        let view = self
            .views
            .get(pane)
            .ok_or_else(|| format!("there is no pane {}; panes are 1 to {MAX_PANES}", pane + 1))?;
        Ok(SceneView {
            scene: self.rules.as_ref().map_or(&self.spec, |r| &r.scene),
            view,
            highlight: self.selection,
            time: self.time,
            content: self.contents[pane],
            span: self.spans[pane],
            voxels: self.voxels.frame(pane),
            world: self.world.frame(),
            lod: self.lods.frame(pane),
        })
    }

    /// The journal: every applied command, oldest first, runs of overwrites kept as their last.
    #[must_use]
    pub fn journal(&self) -> &[Command] {
        &self.journal
    }

    /// The event log.
    #[must_use]
    pub const fn log(&self) -> &Log {
        &self.log
    }

    /// Rises by one with every applied command: a cheap "has anything changed?".
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether there is an edit to undo, and one to redo.
    #[must_use]
    pub fn history(&self) -> (bool, bool) {
        let (undo, redo) = self.history.depth();
        (undo > 0, redo > 0)
    }

    /// How many steps can be undone, and how many redone: the depth of the history, which tells
    /// one step from two where [`Self::history`] cannot.
    #[must_use]
    pub fn depth(&self) -> (usize, usize) {
        self.history.depth()
    }

    /// The steps of the history themselves (what undoing and redoing each does), as
    /// [`Self::steps`] orders them: for a client that says them in its own words.
    #[must_use]
    pub fn history_steps(&self) -> (Vec<&crate::history::Step>, Vec<&crate::history::Step>) {
        self.history.steps()
    }

    /// The lines that made the edits that can be undone, oldest first, and those that can be
    /// redone, the next first: the editor's history list.
    #[must_use]
    pub fn steps(&self) -> (Vec<String>, Vec<String>) {
        self.history.said()
    }

    /// The scene as it was last opened (load) or saved (save).
    #[must_use]
    pub fn baseline(&self) -> &SceneSpec {
        &self.baseline
    }

    /// A shared handle to the baseline scene (`Arc::clone` — O(1) refcount bump).
    #[must_use]
    pub fn baseline_arc(&self) -> Arc<SceneSpec> {
        Arc::clone(&self.baseline)
    }

    /// Monotonic revision of [`Self::baseline`], bumped whenever the baseline changes.
    #[must_use]
    pub const fn baseline_rev(&self) -> u64 {
        self.baseline_rev
    }

    /// Whether the scene differs from the one last opened or saved: unsaved edits.
    #[must_use]
    pub fn unsaved(&self) -> bool {
        let key = (self.spec_rev, self.baseline_rev);
        if let Some((sr, br, val)) = self.unsaved_cache.get()
            && sr == key.0
            && br == key.1
        {
            return val;
        }
        let val = self.spec != self.baseline;
        self.unsaved_cache.set(Some((key.0, key.1, val)));
        val
    }

    /// The bytes the undo history and the journal are counted as holding, and whether the journal
    /// still records every command: each is held to its budget ([`crate::history`]).
    #[must_use]
    pub const fn held(&self) -> (usize, usize, bool) {
        (self.history.bytes(), self.journal_bytes, self.journal_whole)
    }

    /// The bytes of contributions the forward stage keeps.
    #[must_use]
    pub const fn forward_bytes(&self) -> usize {
        self.forward.kept_bytes()
    }

    /// Reports all CPU subsystems owned by this engine (and the process's [`crate::forward::world_store`]
    /// if initialised) into `ledger` (`docs/research/profiler.md` §4.1).
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        self.world.memory(ledger);
        self.forward.memory(ledger);
        if let Some((_, cmp_fwd)) = &self.compare {
            cmp_fwd.memory(ledger);
        }
        if let Some(ws) = crate::forward::world_store_if_init() {
            ws.memory(ledger);
        }
        self.voxels.memory(ledger);
        self.history.memory(ledger);
        let journal_resident = self.journal.capacity() * size_of::<Command>() + self.journal_bytes;
        ledger.record("journal", journal_resident as u64, Some(self.journal_budget as u64));
    }
}

/// A pane's home view: the first pane is the isometric perspective; the next three are the plan,
/// the front and the side, square-on and orthographic, as a drawing's three views; panes past the
/// fourth go round the same four again.
fn home_view(spec: &SceneSpec, pane: usize, style: DrawStyle) -> ViewSpec {
    let (named, projection) = match pane % 4 {
        0 => (NamedView::Iso, Projection::Perspective),
        1 => (NamedView::Top, Projection::Orthographic),
        2 => (NamedView::South, Projection::Orthographic),
        _ => (NamedView::East, Projection::Orthographic),
    };
    ViewSpec::framing(spec, named, projection, style)
}

/// One line on what a scene holds.
fn summary(spec: &SceneSpec) -> String {
    let towers = spec.array.towers.len();
    let room = if spec.room.is_some() { "a room" } else { "no room" };
    let floor = if spec.floor.is_some() { "a floor" } else { "no floor" };
    let bodies = match spec.bodies.len() {
        0 => "no bodies".to_owned(),
        1 => "1 body".to_owned(),
        n => format!("{n} bodies"),
    };
    format!("{towers} tower{}, {room}, {floor}, {bodies}", if towers == 1 { "" } else { "s" })
}

/// Why tower `n` (counted from 1) is not one of the scene's `towers`: said for a scene with none
/// as well as for one with too few.
fn no_tower(n: usize, towers: usize) -> String {
    if towers == 0 {
        format!("there is no tower {n}: the scene has no towers")
    } else {
        format!("there is no tower {n}; the scene has towers 1 to {towers}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::log::LogFilter;
    use cav_sim::dev;

    /// An engine showing the cut test's world (no towers), the cut as `on` says.
    fn cut_engine(on: bool) -> Engine {
        let mut engine = Engine::new();
        engine.apply(Command::load(crate::world::tests::cut_spec())).unwrap();
        engine.set_cut(on);
        engine
    }

    /// The camera pane's cut as the renderer is handed it, and as the streaming holds it.
    fn cuts_of(engine: &Engine) -> (Option<Vec<crate::world::Entry>>, Option<Vec<crate::world::Entry>>) {
        let drawn = engine.frame(0).unwrap().lod.and_then(|l| l.cut.clone());
        (drawn, engine.streaming().cut_list(0).map(<[_]>::to_vec))
    }

    #[test]
    fn the_cameras_draw_the_cut_by_default_and_the_clipmap_when_off() {
        // Pass criterion (`TASK-S25-64`): a new engine wants and draws the cut + handover by
        // default unless `CAV_CUT=0` is set; `set_cut(false)` switches both the renderer's frame
        // and the streaming back to the bare clipmap (`(None, None)`); `set_cut(true)` restores
        // both, and `poll()` returns `true` when `cut_dirty` updates a cut even before any chunk
        // or brick finishes building.
        let mut engine = Engine::new();
        engine.apply(Command::load(crate::world::tests::cut_spec())).unwrap();
        if std::env::var_os("CAV_CUT").is_none_or(|v| v != "0") {
            assert!(engine.streaming().use_cut, "the cut must be on by default");
            let (drawn, held) = cuts_of(&engine);
            assert!(drawn.is_some() && drawn == held, "default engine must carry the cut");
        }
        engine.set_cut(false);
        assert_eq!(cuts_of(&engine), (None, None), "set_cut(false) must clear the cut");
        engine.set_cut(true);
        let (drawn, held) = cuts_of(&engine);
        assert!(drawn.is_some() && drawn == held, "set_cut(true) must restore the cut");
    }

    #[test]
    fn the_renderer_is_handed_the_cut_the_streaming_wants_and_it_follows_the_camera() {
        // Pass criterion, written first: with the cut on and the world settled (`settle_world`
        // returns true: it can only once every provisional leaf is built, so the engine asked
        // again after a step), the frame's cut is the streaming's, no node of it is provisional,
        // and it differs from the first, provisional one. After a camera command (a climb to
        // 3 km) and a settle the frame's cut is again the streaming's and has changed.
        // Controls: an engine with the cut off holds none; the frame's cut differing from the
        // first one shows the settle did something; the climb changing it shows it follows.
        let mut engine = cut_engine(true);
        let (first, _) = cuts_of(&engine);
        let first = first.expect("a cut at once");
        assert!(engine.settle_world(std::time::Duration::from_secs(300)), "the world did not settle");
        assert_eq!(engine.streaming().pending(), 0);
        let (drawn, held) = cuts_of(&engine);
        let settled = drawn.expect("a settled cut");
        assert_eq!(Some(&settled), held.as_ref(), "the renderer's cut is not the streaming's");
        assert_ne!(settled, first, "the settle changed nothing: the provisional cut was final");
        engine.run_line("camera 0 0 0 -60 25 3000").unwrap();
        assert!(
            engine.settle_world(std::time::Duration::from_secs(300)),
            "the world did not settle after the move"
        );
        let (drawn, held) = cuts_of(&engine);
        let climbed = drawn.expect("a cut after the move");
        assert_eq!(Some(&climbed), held.as_ref(), "the renderer's cut is not the streaming's after the move");
        assert_ne!(climbed, settled, "the camera moved 3 km and the cut did not");
        assert_eq!(cuts_of(&cut_engine(false)), (None, None), "the control holds a cut");
    }

    #[test]
    fn home_is_the_one_camera_move_that_undo_takes_back() {
        // S18 C2 (the owner's rule): Home is undoable; no other camera move is.
        let mut engine = Engine::new();
        engine.run_line("set duration 30").unwrap();
        engine.run_line("orbit 10 20").unwrap();
        engine.run_line("zoom 7").unwrap();
        let moved = engine.view(0).clone();
        engine.run_line("view home").unwrap();
        assert_ne!(engine.view(0), &moved, "Home moved the camera");
        engine.run_line("undo").unwrap();
        assert_eq!(engine.view(0), &moved, "undo after Home puts the camera back");
        assert_eq!(engine.spec().duration, 30.0, "and leaves the scene as it was");
        engine.run_line("redo").unwrap();
        assert_ne!(engine.view(0), &moved, "redo is Home again");
        engine.run_line("undo").unwrap();
        // Control: undo after an orbit undoes the last scene edit, not the orbit.
        engine.run_line("orbit 40 30").unwrap();
        let orbited = engine.view(0).clone();
        engine.run_line("undo").unwrap();
        assert_eq!(engine.view(0), &orbited, "an orbit is not undone");
        assert_eq!(engine.spec().duration, SceneSpec::room().duration, "the edit before it is");
        // Home on a camera already home is no step.
        let mut fresh = Engine::new();
        fresh.run_line("view home").unwrap();
        assert_eq!(fresh.history(), (false, false));
    }

    #[test]
    fn a_run_of_sets_is_one_step_whatever_comes_between() {
        // S18's review, R2: a drag while the scene plays is a seek each frame between its sets;
        // it is still one step of undo, live and replayed, and one that ends where it began is
        // none.
        let [x0, y0, z0] = dev::point().bodies[0].motion.anchor().0;
        let set = |x: f64, continues: bool| Command::Set {
            path: "bodies[0].motion.Static.position".into(),
            value: serde_json::json!([x, y0, z0]),
            continues,
        };
        let mut engine = Engine::new();
        engine.apply(Command::load(dev::point())).unwrap();
        let start = engine.depth();
        for (n, step) in [0.5, 1.0, 1.5, 2.0].into_iter().enumerate() {
            engine.apply(set(x0 + step, n > 0)).unwrap();
            engine.apply(Command::Seek(cav_core::time::Time::from_seconds(0.1 * (n + 1) as f64))).unwrap();
            engine.apply(Command::View(ViewCommand::Orbit { pane: 0, yaw: n as f64, pitch: 20.0 })).unwrap();
        }
        assert_eq!(engine.depth(), (start.0 + 1, 0), "one step for the run");
        let replayed = Engine::replay(engine.journal()).unwrap();
        assert_eq!(replayed.depth(), engine.depth(), "and the replay makes the same");
        assert_eq!(replayed.spec(), engine.spec());
        engine.apply(Command::Undo).unwrap();
        assert_eq!(engine.spec().bodies[0].motion.anchor().0[0], x0, "one undo takes the run back");
        // A run that comes back to its start, seeks between, leaves no step.
        engine.apply(Command::Redo).unwrap();
        engine.apply(Command::Undo).unwrap();
        let before = engine.depth();
        engine.apply(set(x0 + 1.0, false)).unwrap();
        engine.apply(Command::Seek(cav_core::time::Time::from_seconds(0.5))).unwrap();
        engine.apply(set(x0, true)).unwrap();
        assert_eq!(engine.depth().0, before.0, "a cancelled run leaves nothing to undo");
        // Control: an edit between ends the run, so the next set is a step of its own.
        let mut broken = Engine::new();
        broken.apply(Command::load(dev::point())).unwrap();
        let start = broken.depth().0;
        broken.apply(set(x0 + 1.0, false)).unwrap();
        broken.apply(Command::set("duration", serde_json::json!(20.0))).unwrap();
        broken.apply(set(x0 + 2.0, true)).unwrap();
        assert_eq!(broken.depth().0, start + 3);
        // And a set of another path does not continue it.
        let mut other = Engine::new();
        other.apply(Command::load(dev::point())).unwrap();
        let start = other.depth().0;
        other.apply(set(x0 + 1.0, false)).unwrap();
        other
            .apply(Command::Set { path: "duration".into(), value: serde_json::json!(21.0), continues: true })
            .unwrap();
        assert_eq!(other.depth().0, start + 2);
        // Home between two steps of a run is an edit of its own: it ends the run, and keeps its
        // step whole (S18's second review, I1: the set after it rewrote Home's step).
        let homing = |middle: Command| {
            let mut engine = Engine::new();
            engine.apply(Command::load(dev::point())).unwrap();
            engine.run_line("orbit 33 20").unwrap();
            engine.apply(set(x0 + 1.0, false)).unwrap();
            engine.apply(middle).unwrap();
            engine.apply(set(x0 + 2.0, true)).unwrap();
            engine
        };
        let homed = homing(Command::View(ViewCommand::Home { pane: 0 }));
        let (done, _) = homed.history_steps();
        assert_eq!(homed.depth().0, 4, "the load, a set, Home, a set");
        let last = done.last().unwrap();
        assert!(matches!((&last.undo, &last.redo), (Edit::Put { .. }, Edit::Put { .. })), "{last:?}");
        assert!(matches!(&done[2].redo, Edit::View { .. }), "Home's step is Home's");
        let mut undone = homed;
        undone.apply(Command::Undo).unwrap();
        assert_eq!(undone.spec().bodies[0].motion.anchor().0[0], x0 + 1.0, "one undo, one set");
        // Control: an orbit between is no edit, and the run goes on as one step.
        let orbited = homing(Command::View(ViewCommand::Orbit { pane: 0, yaw: 10.0, pitch: 10.0 }));
        assert_eq!(orbited.depth().0, 2);
    }

    #[test]
    fn homes_undo_follows_the_viewport_by_its_label() {
        // S20's review, minor 4. Criterion: Home on viewport B of "AB", then A closed (B becomes
        // viewport 1): undo puts B's camera back where it was before Home, on the viewport now
        // numbered 1, and redo homes it again. The step's line names it `@B`, which the console
        // reads. Control: a Home on a viewport that is then closed puts back nothing shown.
        let homed = |close: &str| {
            let mut engine = Engine::new();
            engine.apply(Command::load(dev::point())).unwrap();
            engine.run_script("mosaic \"AB\"; orbit 40 25 @2; orbit -30 10 @1").unwrap();
            let before = engine.view(1).clone();
            engine.run_line("view home @B").unwrap();
            let home = engine.view(1).clone();
            assert_ne!(before, home, "Home moved B's camera");
            engine.run_line(close).unwrap();
            (engine, before, home)
        };
        let (mut engine, before, home) = homed("close @A");
        assert_eq!((engine.mosaic().labels(), engine.panes()), (vec!['B'], 1));
        let (done, _) = engine.history_steps();
        assert_eq!(done.last().unwrap().redo.line(), "view home @B");
        engine.apply(Command::Undo).unwrap();
        assert_eq!(engine.view(0), &before, "undo put B's camera back, B now viewport 1");
        engine.apply(Command::Redo).unwrap();
        assert_eq!(engine.view(0), &home, "redo homed it again");
        // Control: B closed, A is left; undo touches A's camera not at all.
        let (mut engine, _, _) = homed("close @B");
        let a = engine.view(0).clone();
        engine.apply(Command::Undo).unwrap();
        assert_eq!(engine.view(0), &a, "nothing shown has B's label: nothing is put back");
        assert!(engine.run_line("view home @C").unwrap_err().contains("no viewport C"));
    }

    #[test]
    fn a_home_that_changes_nothing_keeps_the_run() {
        // S18's third review, minor 4: a Home with the camera already at home pushes no step, so
        // it must not end the run either; a drag with one in it is still one step. Control: a
        // Home that moves the camera ends the run (the load, a set, Home, a set: four).
        let [x0, y0, z0] = dev::point().bodies[0].motion.anchor().0;
        let set = |x: f64, continues: bool| Command::Set {
            path: "bodies[0].motion.Static.position".into(),
            value: serde_json::json!([x, y0, z0]),
            continues,
        };
        let homing = |moved_first: bool| {
            let mut engine = Engine::new();
            engine.apply(Command::load(dev::point())).unwrap();
            if moved_first {
                engine.run_line("orbit 33 20").unwrap();
            }
            engine.apply(set(x0 + 1.0, false)).unwrap();
            engine.apply(Command::View(ViewCommand::Home { pane: 0 })).unwrap();
            engine.apply(set(x0 + 2.0, true)).unwrap();
            engine.depth().0
        };
        assert_eq!(homing(false), 2, "the load and one step for the run");
        assert_eq!(homing(true), 4, "control: a Home that moved is a step of its own");
    }

    #[test]
    fn a_camera_command_is_one_step_and_replays() {
        // S18 C1: the target, angles and distance in one command, one journal line for a run.
        let mut engine = Engine::new();
        for step in 0..5 {
            let x = f64::from(step) * 0.25;
            engine.run_line(&format!("camera {x} 1 2 -30 15 9")).unwrap();
        }
        assert_eq!(engine.journal().len(), 1, "a run of camera moves is one journal entry");
        let view = engine.view(0);
        assert_eq!((view.target, view.yaw, view.pitch, view.distance), ([1.0, 1.0, 2.0], -30.0, 15.0, 9.0));
        let replayed = Engine::replay(engine.journal()).unwrap();
        assert_eq!(replayed.view(0), engine.view(0), "the replay has the identical camera");
        // Angles wrap and clamp as an orbit's; a bad one is refused.
        engine.run_line("camera 0 0 0 270 120 5").unwrap();
        assert_eq!((engine.view(0).yaw, engine.view(0).pitch), (-90.0, 90.0));
        assert!(engine.run_line("camera 0 0 0 0 0 -1").is_err());
        assert!(engine.run_line("camera 0 0 nan 0 0 1").is_err());
    }

    /// A session in which every command matters to the final state, so that dropping any one of
    /// them must change the digest. (`Home` is left out because it overwrites what came before it;
    /// `loading_reframes_every_pane_and_home_restores_the_camera` covers it.)
    fn session() -> Vec<Command> {
        vec![
            Command::View(ViewCommand::Panes(4)),
            Command::View(ViewCommand::Activate(2)),
            Command::View(ViewCommand::Look { pane: 2, view: NamedView::West }),
            Command::load(dev::infinite_floor()),
            Command::View(ViewCommand::Project { pane: 0, projection: Projection::Orthographic }),
            Command::View(ViewCommand::Style { pane: 3, style: DrawStyle::Paper }),
            Command::load(dev::void()),
            Command::Undo,
            Command::Seek(cav_core::time::Time::from_seconds(7.0)),
            Command::Undo,
            Command::Redo,
            Command::View(ViewCommand::Orbit { pane: 0, yaw: 200.0, pitch: 17.5 }),
            Command::View(ViewCommand::Zoom { pane: 0, distance: 0.1 + 0.2 }),
            Command::View(ViewCommand::Pan { pane: 1, target: [1.0 / 3.0, -2.0, 0.5] }),
            Command::Select(Some(Target::Floor)),
        ]
    }

    fn run(commands: &[Command]) -> Engine {
        let mut engine = Engine::new();
        for command in commands {
            engine.apply(command.clone()).unwrap_or_else(|why| panic!("{command:?}: {why}"));
        }
        engine
    }

    #[test]
    fn every_applied_command_is_journalled_and_logged() {
        let commands = session();
        let engine = run(&commands);
        assert_eq!(engine.journal(), commands.as_slice(), "nothing in this session coalesces");
        assert_eq!(engine.generation(), commands.len() as u64);
        // One log line per command, after the start-up line, each the command's console text.
        let lines: Vec<String> = engine.log().iter().skip(1).map(|e| e.message.clone()).collect();
        assert_eq!(lines.len(), commands.len());
        assert_eq!(lines[0], "panes 4");
        assert_eq!(lines[8], "seek 7");
        assert_eq!(lines[3], "load infinite-floor · 5 towers, no room, a floor, no bodies");
        // Control: a query is not a command; it leaves no trace.
        let before = (engine.journal().len(), engine.log().total(), engine.generation(), engine.digest());
        engine.query(&Query::Stats).unwrap();
        engine.query(&Query::Spec(Some("array.towers[0]".into()))).unwrap();
        assert_eq!(
            before,
            (engine.journal().len(), engine.log().total(), engine.generation(), engine.digest())
        );
    }

    #[test]
    fn session_replays_from_its_journal() {
        let mut original = run(&session());
        let mut replayed = Engine::replay(original.journal()).unwrap();
        // Where the signal stands is a matter of when one looks, not of the state: both are let
        // finish before the two are laid side by side.
        let patience = std::time::Duration::from_secs(60);
        assert!(original.settle(patience) && replayed.settle(patience));
        assert_eq!(replayed.digest(), original.digest());
        assert_eq!(replayed.spec(), original.spec());
        // The generation counts arrivals from the workers as well as commands (a reading that
        // comes in is a change of what is shown), so it is a clock of sorts and not state.
        let stats = |engine: &Engine| {
            let Ok(Reply::Stats(stats)) = engine.query(&Query::Stats) else { panic!("stats") };
            Stats { generation: 0, ..stats }
        };
        assert_eq!(stats(&replayed), stats(&original));
        // The journal survives a trip through JSON, as a saved session would.
        let saved = serde_json::to_string(original.journal()).unwrap();
        let loaded: Vec<Command> = serde_json::from_str(&saved).unwrap();
        assert_eq!(Engine::replay(&loaded).unwrap().digest(), original.digest());

        // Control arms: the digest sees every part of the state. Drop any one command from the
        // journal and the replay must differ (each command in the session matters to the end state).
        for skip in 0..original.journal().len() {
            let mut shorter = original.journal().to_vec();
            let dropped = shorter.remove(skip);
            let differs = Engine::replay(&shorter).map_or(true, |e| e.digest() != original.digest());
            assert!(differs, "dropping command {skip} ({dropped:?}) went unnoticed");
        }
        // And one unit in the last place of one camera angle is seen.
        // (The orbit is found in the journal, wherever a session with more commands puts it.)
        let mut nudged = original.journal().to_vec();
        let mut orbits = 0;
        for command in &mut nudged {
            if let Command::View(ViewCommand::Orbit { pitch, .. }) = command {
                *pitch = f64::from_bits(pitch.to_bits() + 1);
                orbits += 1;
                break;
            }
        }
        assert_eq!(orbits, 1, "the session has an orbit to nudge");
        assert_ne!(Engine::replay(&nudged).unwrap().digest(), original.digest());
    }

    #[test]
    fn a_folder_session_replays_from_its_journal() {
        // TASK-S20-07. Criterion (written before measuring): each folder command is one journal
        // line and one step of undo; the session replays from its journal (and from the JSON of
        // it) to the same scene and the same digest; undoing every step gives the scene before
        // the first, and redoing them the scene after the last. Control: the journal without
        // its folder lines replays to a scene with no folders.
        let mut engine = Engine::new();
        engine.run_script("load point; mass 5 at 1 1 1; mass 6 at -1 1 1").unwrap();
        let start = engine.spec().clone();
        let (lines, depth) = (engine.journal().len(), engine.depth().0);
        let session = [
            "folder new rig",
            "folder new \"the inner one\" in rig",
            "folder new north in array",
            "folder move body 1 body 2 \"the inner one\"",
            "folder move tower 1 north",
            "folder rename rig frame",
            "folder duplicate frame",
            "folder move body 3 frame",
            "folder remove \"the inner one\"",
        ];
        let mut scenes = vec![start.clone()];
        for (n, line) in session.iter().enumerate() {
            engine.run_line(line).unwrap();
            assert_eq!(engine.journal().len(), lines + n + 1, "`{line}` is one journal line");
            assert_eq!(engine.depth(), (depth + n + 1, 0), "`{line}` is one step of undo");
            assert_eq!(console::describe(engine.journal().last().unwrap(), 0), *line);
            scenes.push(engine.spec().clone());
        }
        let end = engine.spec().clone();
        // What the session made: the duplicate copied the two bodies, nothing was deleted.
        assert_eq!(end.bodies.len(), start.bodies.len() + 2);
        let folders: Vec<&str> = end.folders.iter().map(|f| f.label.as_str()).collect();
        assert_eq!(folders, ["frame", "north", "frame 2", "the inner one 2"]);
        assert_eq!(end.bodies[0].folder.as_deref(), Some("frame"), "removed: its bodies moved up");
        assert_eq!(end.bodies[2].folder.as_deref(), Some("frame"));
        assert_eq!(end.bodies[3].folder.as_deref(), Some("the inner one 2"));
        assert_eq!(end.array.towers[0].folder.as_deref(), Some("north"));
        // The history says each step in the line that made it.
        let said = engine.history.said().0;
        assert_eq!(said[said.len() - session.len()..], session.map(str::to_owned));
        // A refusal changes nothing and leaves no line.
        let why = engine.run_line("folder move body 1 north").unwrap_err();
        assert!(why.contains("a body goes in a folder of the Bodies"), "{why}");
        assert_eq!((engine.spec(), engine.journal().len()), (&end, lines + session.len()));
        // The replay, and the replay of the saved journal.
        let replayed = Engine::replay(engine.journal()).unwrap();
        assert_eq!((replayed.spec(), replayed.digest()), (&end, engine.digest()));
        let saved = serde_json::to_string(engine.journal()).unwrap();
        assert!(saved.contains(r#"{"Folder":{"Rename":{"from":"rig","to":"frame"}}}"#), "{saved}");
        let loaded: Vec<Command> = serde_json::from_str(&saved).unwrap();
        assert_eq!(Engine::replay(&loaded).unwrap().digest(), engine.digest());
        // One undo a step, back to the start; one redo a step, forward to the end.
        for n in (0..session.len()).rev() {
            engine.apply(Command::Undo).unwrap();
            assert_eq!(engine.spec(), &scenes[n], "undo of `{}`", session[n]);
        }
        assert_eq!(engine.spec(), &start);
        for n in 0..session.len() {
            engine.apply(Command::Redo).unwrap();
            assert_eq!(engine.spec(), &scenes[n + 1], "redo of `{}`", session[n]);
        }
        // Control: without its folder lines the journal replays to a scene with no folders.
        let without: Vec<Command> =
            loaded.iter().filter(|c| !matches!(c, Command::Folder(_))).cloned().collect();
        assert_eq!(without.len(), loaded.len() - session.len());
        assert_eq!(Engine::replay(&without).unwrap().spec(), &start);
    }

    #[test]
    fn a_mosaic_replays_from_the_journal() {
        // M7. Criterion (written before measuring): a session with a split, a splitter's drag
        // and a swap replays to the same mosaic and the same views, bit for bit (the digest);
        // each of them is one journal line and none is an edit. Control: the same journal
        // without its mosaic lines replays to one pane.
        use cav_sim::mosaic::Boundary;
        let mut engine = Engine::new();
        engine.run_script("load point; view top; split right; orbit 30 20 @2; show periodogram @2").unwrap();
        // (A split halves the weight of what it splits: the sum is kept, nothing else moves.)
        assert_eq!(engine.mosaic().to_string(), "AB cols 0.5 0.5");
        // The new viewport began as a copy of the one split, and then went its own way.
        assert_eq!(engine.view(1).named(), None);
        assert_eq!(
            (engine.view(1).yaw, engine.view(1).pitch, engine.view(0).named()),
            (30.0, 20.0, Some(NamedView::Top))
        );
        assert_eq!(engine.view(1).distance.to_bits(), engine.view(0).distance.to_bits());
        let lines = engine.journal().len();
        engine.run_line("split down @2").unwrap();
        assert_eq!(engine.journal().len(), lines + 1, "a split is one journal line");
        assert_eq!(engine.mosaic().to_string(), "AB;AC cols 0.5 0.5 rows 0.5 0.5");
        assert_eq!((engine.view(2), engine.content(2)), (engine.view(1), PaneContent::Periodogram));
        // A splitter's drag: the one command it ends as.
        let dragged = engine.mosaic().resize(Boundary::Column(0), 0.25).unwrap();
        engine.apply(Command::View(ViewCommand::Mosaic { layout: dragged, from: None })).unwrap();
        engine.run_script("swap A C; pane 3; zoom 7").unwrap();
        assert_eq!(engine.mosaic().to_string(), "CB;CA cols 0.75 0.25 rows 0.5 0.5");
        assert_eq!((engine.panes(), engine.active_pane()), (3, 2), "C is still the third viewport");
        assert_eq!((engine.view(2).distance, engine.view(2).yaw), (7.0, 30.0));
        assert_eq!(engine.view(0).named(), Some(NamedView::Top), "A kept its camera through the swap");
        assert_eq!(engine.history(), (true, false));
        let undo = engine.history_steps().0.len();
        assert_eq!(undo, 1, "the load is the one edit: no mosaic command is undone");

        let replayed = Engine::replay(engine.journal()).unwrap();
        assert_eq!(replayed.mosaic(), engine.mosaic());
        assert_eq!(replayed.digest(), engine.digest());
        for pane in 0..MAX_PANES {
            assert_eq!(replayed.view(pane), engine.view(pane), "pane {}", pane + 1);
            assert_eq!(replayed.content(pane), engine.content(pane));
        }
        // Through JSON, as a saved session.
        let saved = serde_json::to_string(engine.journal()).unwrap();
        assert!(saved.contains(r#"{"Mosaic":{"layout":"CB;CA cols 0.75 0.25 rows 0.5 0.5"}}"#), "{saved}");
        let loaded: Vec<Command> = serde_json::from_str(&saved).unwrap();
        assert_eq!(Engine::replay(&loaded).unwrap().digest(), engine.digest());
        // Control: without the mosaic's lines (and the activation of a pane they made) the
        // replay has one pane, and is not this session.
        let without: Vec<Command> = engine
            .journal()
            .iter()
            .filter(|c| !matches!(c, Command::View(ViewCommand::Mosaic { .. } | ViewCommand::Activate(_))))
            .cloned()
            .collect();
        assert_eq!(without.len(), engine.journal().len() - 5);
        let other = Engine::replay(&without).unwrap();
        assert_eq!((other.panes(), other.mosaic().to_string().as_str()), (1, "A"));
        assert_ne!(other.digest(), engine.digest());

        // Closing: the others keep their cameras with their labels, whatever their numbers
        // become; the active viewport stays the active one.
        let (a, c) = (engine.view(0).clone(), engine.view(2).clone());
        engine.run_line("close @2").unwrap();
        assert_eq!(engine.mosaic().to_string(), "CA cols 0.75 0.25");
        assert_eq!((engine.view(0), engine.view(1), engine.active_pane()), (&a, &c, 1));
        assert_eq!(engine.content(1), PaneContent::Periodogram);
        // A journal started again from here holds the mosaic, and replays to it.
        engine.restart_journal().unwrap();
        assert_eq!(Engine::replay(engine.journal()).unwrap().digest(), engine.digest());
        assert_eq!(engine.mosaic().to_string(), "CA cols 0.75 0.25");
        // `panes` is the shorthand it was: the same figure as the mosaic it stands for.
        let mut short = Engine::new();
        let mut long = Engine::new();
        short.run_script("panes 4; pane 3; panes 2").unwrap();
        long.run_script("mosaic \"AB;CD\"; pane 3; mosaic \"AB\"").unwrap();
        assert_eq!((short.mosaic(), short.active_pane()), (long.mosaic(), 0));
        assert_eq!(short.digest(), long.digest());
        // The cap: twelve viewports are held and the thirteenth is refused with the number,
        // changing nothing.
        let mut full = Engine::new();
        for _ in 1..MAX_PANES {
            full.run_line("split right").unwrap();
        }
        assert_eq!(full.panes(), 12);
        let before = (full.digest(), full.journal().len());
        let refused = full.run_line("split down @5").unwrap_err();
        assert!(refused.contains("at most 12 viewports"), "{refused}");
        assert_eq!(before, (full.digest(), full.journal().len()));
        assert!(full.frame(11).is_ok(), "the twelfth pane is drawn from like the first");
        assert!(Engine::new().run_line("close").unwrap_err().contains("last viewport"));
    }

    #[test]
    fn repeated_seeks_and_orbits_coalesce_without_changing_the_replay() {
        let mut engine = Engine::new();
        let mut every_command = Vec::new();
        let mut apply = |engine: &mut Engine, command: Command| {
            every_command.push(command.clone());
            engine.apply(command).unwrap();
        };
        apply(&mut engine, Command::View(ViewCommand::Panes(2)));
        for step in 0..50 {
            apply(&mut engine, Command::Seek(cav_core::time::Time::from_seconds(f64::from(step) * 0.1)));
        }
        for step in 0..50 {
            apply(
                &mut engine,
                Command::View(ViewCommand::Orbit { pane: 0, yaw: f64::from(step), pitch: 20.0 }),
            );
        }
        // A different pane does not coalesce with the run before it.
        apply(&mut engine, Command::View(ViewCommand::Orbit { pane: 1, yaw: 5.0, pitch: 5.0 }));
        apply(&mut engine, Command::Seek(cav_core::time::Time::from_seconds(1.0)));
        assert_eq!(every_command.len(), 103);
        assert_eq!(engine.journal().len(), 5, "panes, one seek, one orbit per pane, one seek");
        assert_eq!(engine.generation(), 103, "every command still counted as a change");
        assert_eq!(engine.log().len(), 1 + 5, "and the log has one line per run");
        // The short journal and the full list of commands lead to the same state.
        let from_journal = Engine::replay(engine.journal()).unwrap();
        let from_everything = Engine::replay(&every_command).unwrap();
        assert_eq!(from_journal.digest(), engine.digest());
        assert_eq!(from_everything.digest(), engine.digest());
        // Control: coalescing is not blanket deduplication. A command that does not merely
        // overwrite (a relative one would not; here, one separated by another command) is kept.
        let separated = run(&[
            Command::Seek(cav_core::time::Time::from_seconds(1.0)),
            Command::Select(None),
            Command::Seek(cav_core::time::Time::from_seconds(2.0)),
        ]);
        assert_eq!(separated.journal().len(), 3);
    }

    #[test]
    fn undo_and_redo_restore_the_spec() {
        let mut engine = Engine::new();
        let room = engine.spec().clone();
        engine.apply(Command::load(dev::void())).unwrap();
        engine.apply(Command::load(dev::infinite_floor())).unwrap();
        engine.apply(Command::Select(Some(Target::Floor))).unwrap();
        assert_eq!(engine.history(), (true, false));

        engine.apply(Command::Undo).unwrap();
        assert_eq!(engine.spec(), &dev::void());
        assert_eq!(engine.selection(), None, "the void has no floor to keep selected");
        engine.apply(Command::Undo).unwrap();
        assert_eq!(engine.spec(), &room);
        assert_eq!(engine.history(), (false, true));
        engine.apply(Command::Redo).unwrap();
        engine.apply(Command::Redo).unwrap();
        assert_eq!(engine.spec(), &dev::infinite_floor());

        // A new edit after an undo discards the redo branch.
        engine.apply(Command::Undo).unwrap();
        engine.apply(Command::load(room.clone())).unwrap();
        assert_eq!(engine.history(), (true, false));
        assert_eq!(engine.apply(Command::Redo), Err("nothing to redo".into()));

        // Control: undo is not a no-op that happens to pass. With nothing to undo it is refused.
        let mut fresh = Engine::new();
        assert_eq!(fresh.apply(Command::Undo), Err("nothing to undo".into()));
    }

    #[test]
    fn view_commands_do_not_touch_the_undo_history() {
        let mut engine = Engine::new();
        engine.apply(Command::load(dev::void())).unwrap();
        engine.apply(Command::View(ViewCommand::Look { pane: 0, view: NamedView::Top })).unwrap();
        engine.apply(Command::Seek(cav_core::time::Time::from_seconds(3.0))).unwrap();
        engine.apply(Command::Select(Some(Target::Tower(2)))).unwrap();
        let looked = engine.view(0).clone();
        // Undo takes back the load, not the look, the seek or the selection.
        engine.apply(Command::Undo).unwrap();
        assert_eq!(engine.spec(), &SceneSpec::room());
        assert_eq!(engine.view(0), &looked);
        assert_eq!(engine.time(), 3.0);
        assert_eq!(engine.selection(), Some(Target::Tower(2)));
        assert_eq!(engine.history(), (false, true), "one edit was made, so one undo was available");
    }

    #[test]
    fn a_refused_command_changes_nothing_and_logs_an_error() {
        let refused = [
            (Command::Select(Some(Target::Tower(6))), "there is no tower 6"),
            (Command::Select(Some(Target::Tower(0))), "there is no tower 0"),
            (Command::Select(Some(Target::Floor)), "the scene has no floor"),
            (Command::Select(Some(Target::Body(1))), "the scene has no bodies"),
            (Command::Seek(cav_core::time::Time::from_seconds(f64::NAN)), "must be finite"),
            (Command::View(ViewCommand::Panes(3)), "1, 2 or 4"),
            (Command::View(ViewCommand::Activate(1)), "not shown"),
            // (Pane 5 was the first not to exist while a figure held four; S20's mosaic holds twelve.)
            (Command::View(ViewCommand::Home { pane: MAX_PANES }), "no pane 13"),
            (
                Command::View(ViewCommand::Mosaic { layout: Mosaic::panes(2).unwrap(), from: Some('Q') }),
                "no viewport `Q`",
            ),
            (Command::View(ViewCommand::Zoom { pane: 0, distance: -1.0 }), "positive"),
            (Command::View(ViewCommand::Orbit { pane: 0, yaw: f64::INFINITY, pitch: 0.0 }), "finite"),
            (Command::load(SceneSpec { duration: -1.0, ..SceneSpec::room() }), "duration"),
            (Command::Redo, "nothing to redo"),
        ];
        let mut engine = run(&[
            Command::Seek(cav_core::time::Time::from_seconds(2.0)),
            Command::Select(Some(Target::Room)),
        ]);
        let count = refused.len();
        for (command, expected) in refused {
            let before = (engine.digest(), engine.journal().len(), engine.generation());
            let why = engine.apply(command.clone()).expect_err("should be refused");
            assert!(why.contains(expected), "{command:?}: `{why}` should mention `{expected}`");
            assert_eq!(before, (engine.digest(), engine.journal().len(), engine.generation()), "{command:?}");
            let last = engine.log().iter().next_back().unwrap();
            assert_eq!(last.level, Level::Error);
            assert!(last.message.contains(&why), "{}", last.message);
        }
        let errors =
            engine.log().select(&LogFilter { min_level: Some(Level::Error), ..LogFilter::default() });
        // One error a refusal, however many refusals the list above has.
        assert_eq!(errors.len(), count);
        // Control: the same kinds of command with acceptable values are applied.
        assert!(engine.apply(Command::Select(Some(Target::Tower(5)))).is_ok());
        assert!(engine.apply(Command::View(ViewCommand::Zoom { pane: 0, distance: 1.0 })).is_ok());
    }

    #[test]
    fn values_are_clamped_where_the_command_says_so() {
        let mut engine = Engine::new();
        engine.apply(Command::Seek(cav_core::time::Time::from_seconds(1e9))).unwrap();
        assert_eq!(engine.time(), engine.spec().duration);
        engine.apply(Command::Seek(cav_core::time::Time::from_seconds(-3.0))).unwrap();
        assert_eq!(engine.time(), 0.0);
        engine.apply(Command::View(ViewCommand::Orbit { pane: 0, yaw: 270.0, pitch: 120.0 })).unwrap();
        assert_eq!((engine.view(0).yaw, engine.view(0).pitch), (-90.0, 90.0));
        engine.apply(Command::View(ViewCommand::Orbit { pane: 0, yaw: 180.0, pitch: -95.0 })).unwrap();
        assert_eq!((engine.view(0).yaw, engine.view(0).pitch), (180.0, -90.0));
        engine.apply(Command::View(ViewCommand::Zoom { pane: 0, distance: 1e-9 })).unwrap();
        assert_eq!(engine.view(0).distance, DISTANCE_RANGE.0);
    }

    #[test]
    fn loading_reframes_every_pane_and_home_restores_the_camera() {
        let mut engine = Engine::new();
        engine.apply(Command::View(ViewCommand::Style { pane: 0, style: DrawStyle::Paper })).unwrap();
        engine.apply(Command::View(ViewCommand::Look { pane: 0, view: NamedView::North })).unwrap();
        engine.apply(Command::View(ViewCommand::Zoom { pane: 0, distance: 3.0 })).unwrap();
        engine.apply(Command::load(dev::void())).unwrap();
        let view = engine.view(0);
        // The void is smaller than the room, so the framing distance shrinks; direction and style stay.
        assert_eq!(view.named(), Some(NamedView::North));
        assert_eq!(view.style, DrawStyle::Paper);
        let framed = |scene: &SceneSpec| {
            ViewSpec::framing(scene, NamedView::North, Projection::Perspective, DrawStyle::Paper)
        };
        assert_eq!(view, &framed(&dev::void()));
        assert!(view.distance < framed(&SceneSpec::room()).distance);
        engine.apply(Command::View(ViewCommand::Home { pane: 0 })).unwrap();
        assert_eq!(engine.view(0).named(), Some(NamedView::Iso));
        assert_eq!(engine.view(0).style, DrawStyle::Paper, "Home resets the camera, not the style");
        // The other panes' homes are the drawing's three views.
        assert_eq!(engine.view(1).named(), Some(NamedView::Top));
        assert_eq!(engine.view(2).named(), Some(NamedView::South));
        assert_eq!(engine.view(3).named(), Some(NamedView::East));
        assert_eq!(engine.view(3).projection, Projection::Orthographic);
    }

    #[test]
    fn spec_paths_reach_into_the_scene() {
        let engine = Engine::new();
        let get = |path: &str| engine.query(&Query::Spec(Some(path.into())));
        assert_eq!(get("array.towers[1].position[0]"), Ok(Reply::Spec(serde_json::json!(4.0))));
        assert_eq!(get("room.size"), Ok(Reply::Spec(serde_json::json!([10.0, 10.0, 3.0]))));
        assert_eq!(get("name"), Ok(Reply::Spec(serde_json::json!("room"))));
        assert_eq!(get("floor"), Ok(Reply::Spec(serde_json::Value::Null)));
        // Refusals say what is there instead.
        assert!(get("array.tower").unwrap_err().contains("it has: instrument, towers"));
        assert!(get("array.towers[5]").unwrap_err().contains("has 5 items"));
        assert!(get("name[0]").unwrap_err().contains("not a list"));
        assert!(get("array.towers[x]").unwrap_err().contains("not an index"));
        // `ls` and the schema at a path are the same walk, answered by the engine.
        let Ok(Reply::Entries(inside)) = engine.query(&Query::Ls(Some("array.instrument".into()))) else {
            panic!("entries")
        };
        assert_eq!(inside[0].path, "array.instrument.tower_height");
        assert_eq!(inside[0].unit.as_deref(), Some("m"));
        let Ok(Reply::Schema(schema)) = engine.query(&Query::Schema(Some("duration".into()))) else {
            panic!("a schema")
        };
        assert_eq!(schema["x-unit"], "s");
        assert!(engine.query(&Query::Ls(Some("array.nothing".into()))).is_err());
    }

    cav_validate::case! {
        test: validation_replay_reproduces_the_session,
        name: "engine.replay",
        subsystem: "engine",
        slice: "S0",
        reference: Exact,
        against: "a session replayed from its journal, and from its journal saved as JSON; replays whose state digest differs",
        unit: Count,
        tolerance: 0.0,
        measure: {
            let original = run(&session());
            let saved = serde_json::to_string(original.journal()).unwrap();
            let loaded: Vec<Command> = serde_json::from_str(&saved).unwrap();
            let replays = [Engine::replay(original.journal()).unwrap(), Engine::replay(&loaded).unwrap()];
            let differing = replays.iter().filter(|replay| replay.digest() != original.digest()).count();
            cav_validate::Measured::Error(differing as f64)
        },
    }

    #[test]
    fn the_frame_is_the_scene_the_view_the_selection_and_the_time() {
        let mut engine = Engine::new();
        engine.run_script("load infinite-floor; panes 2; view west @2; select tower 4; seek 3.25").unwrap();
        let frame = engine.frame(1).unwrap();
        assert_eq!(frame.scene, engine.spec());
        assert_eq!(frame.view, engine.view(1));
        assert_eq!(frame.view.named(), Some(NamedView::West));
        assert_eq!((frame.highlight, frame.time), (Some(Target::Tower(4)), Time::from_seconds(3.25)));
        // The other pane has the same scene, selection and time, and its own camera.
        let other = engine.frame(0).unwrap();
        assert_eq!((other.scene, other.highlight, other.time), (frame.scene, frame.highlight, frame.time));
        assert_ne!(other.view, frame.view);
        // Control: it follows the engine. Change each part and the frame changes with it.
        engine.run_script("select none; seek 1; load void").unwrap();
        let after = engine.frame(1).unwrap();
        assert_eq!((after.scene.name.as_str(), after.highlight, after.time), ("void", None, Time::ZERO));
        // (S20: the cap is twelve, so the first pane there is not is the thirteenth.)
        assert!(engine.frame(MAX_PANES).unwrap_err().contains("no pane 13"));
    }

    #[test]
    fn a_named_view_frames_the_scene() {
        let mut engine = Engine::new();
        // Zoomed in and panned away, then asked for the plan.
        engine.run_script("zoom 3; pan 40 40 0; view top; proj ortho").unwrap();
        // Framed as a plan, and still framed after the change of projection, whichever came first.
        let framed =
            ViewSpec::framing(engine.spec(), NamedView::Top, Projection::Orthographic, DrawStyle::Shaded);
        assert_eq!(engine.view(0), &framed, "the plan is framed, not left at the last zoom");
        let mut other_order = Engine::new();
        other_order.run_script("proj ortho; view top").unwrap();
        assert_eq!(other_order.view(0), &framed);
        // Control: commands that are not named views leave the camera where it is.
        engine.run_script("zoom 3; style flat; proj persp").unwrap();
        assert_eq!(engine.view(0).distance, 3.0);
        // And it frames for the pane's own projection.
        engine.run_script("proj ortho; view south").unwrap();
        let south =
            ViewSpec::framing(engine.spec(), NamedView::South, Projection::Orthographic, DrawStyle::Flat);
        assert_eq!(engine.view(0), &south);
    }

    #[test]
    fn world_pieces_select_round_trip_and_refuse_invalid_targets() {
        // TASK-S25-33: `Target::WorldPiece(n)` in console, `Stats`, `SceneView.highlight`,
        // `duplicate`, `remove`, undo/redo, `restart_journal` and `Engine::replay`.
        // Criterion (written before measuring): `select piece N` and `select world piece N`
        // select `Target::WorldPiece(N)`, round-trip through `describe`, `Query::Stats`,
        // `Engine::frame`, `restart_journal` and `Engine::replay` with identical `digest()`, and
        // clear cleanly when the selected piece is removed. Controls: `piece 0`, `piece 999`, and
        // `piece 1` in a worldless or pieceless scene are refused without mutating state; another
        // piece or `select none` gives a different `Stats.selection` and `digest()`.
        let mut engine = Engine::new();
        assert!(engine.run_line("select piece 1").unwrap_err().contains("no world"));

        engine.run_line("load town").unwrap();
        let count = engine.spec().world.as_ref().unwrap().pieces.len();
        assert!(count >= 4);
        let before = (engine.digest(), engine.journal().len());
        assert!(engine.run_line("select piece 0").unwrap_err().contains("no world piece 0"));
        assert!(
            engine
                .run_line(&format!("select piece {}", count + 1))
                .unwrap_err()
                .contains(&format!("pieces 1 to {count}"))
        );
        assert_eq!((engine.digest(), engine.journal().len()), before, "control: refusals mutate nothing");

        engine.run_line("select piece 4").unwrap();
        assert_eq!(engine.selection(), Some(Target::WorldPiece(4)));
        assert_eq!(engine.frame(0).unwrap().highlight, Some(Target::WorldPiece(4)));
        let crate::Reply::Stats(stats) = engine.query(&crate::Query::Stats).unwrap() else {
            panic!("expected stats");
        };
        assert_eq!(stats.selection, Some(Target::WorldPiece(4)));
        let digest_4 = engine.digest();

        // `select world piece N` is an accepted alias and `describe` prints `select piece N`.
        engine.run_line("select world piece 2").unwrap();
        assert_eq!(engine.selection(), Some(Target::WorldPiece(2)));
        assert_eq!(console::describe(&Command::Select(Some(Target::WorldPiece(2))), 0), "select piece 2");
        assert_ne!(engine.digest(), digest_4, "control: another piece differs");

        // Replay and `restart_journal` preserve `Target::WorldPiece`.
        engine.run_line("select piece 4").unwrap();
        let replayed = Engine::replay(engine.journal()).unwrap();
        assert_eq!(replayed.selection(), Some(Target::WorldPiece(4)));
        assert_eq!(replayed.digest(), engine.digest());
        engine.restart_journal().unwrap();
        let restarted = Engine::replay(engine.journal()).unwrap();
        assert_eq!(restarted.selection(), Some(Target::WorldPiece(4)));

        // Duplicating a piece adds one; removing the last piece while selected clears selection.
        engine.run_line("duplicate world.pieces[0]").unwrap();
        assert_eq!(engine.spec().world.as_ref().unwrap().pieces.len(), count + 1);
        engine.run_line(&format!("select piece {}", count + 1)).unwrap();
        engine.run_line(&format!("remove world.pieces[{count}]")).unwrap();
        assert_eq!(engine.selection(), None, "removing the selected tail piece clears selection");
        engine.run_line("undo").unwrap();
        assert_eq!(engine.spec().world.as_ref().unwrap().pieces.len(), count + 1);
    }

    #[test]
    fn apply_batch_matches_sequential_apply() {
        let cmds = || {
            vec![
                Command::View(ViewCommand::Pan { pane: 0, target: [12.0, -8.0, 3.0] }),
                Command::View(ViewCommand::Orbit { pane: 0, yaw: 42.5, pitch: 18.0 }),
                Command::View(ViewCommand::Zoom { pane: 0, distance: 35.0 }),
                Command::Select(Some(Target::Room)),
                Command::Seek(cav_core::time::Time::from_seconds(0.5)),
            ]
        };
        let mut seq = cut_engine(true);
        for c in cmds() {
            seq.apply(c).unwrap();
        }
        let mut batched = cut_engine(true);
        batched.apply_batch(cmds()).unwrap();

        assert_eq!(batched.view(0), seq.view(0));
        assert_eq!(batched.selection(), seq.selection());
        assert_eq!(batched.spec(), seq.spec());
        assert_eq!(batched.depth(), seq.depth());
        assert_eq!(batched.digest(), seq.digest());
        assert_eq!(cuts_of(&batched), cuts_of(&seq));
    }

    #[test]
    fn unsaved_cache_tracks_edits_undo_redo_and_save() {
        let mut engine = Engine::new();
        assert!(!engine.unsaved());
        engine.run_line("set name \"edited-cache\"").unwrap();
        assert!(engine.unsaved());
        // Query twice to exercise cached fast path.
        assert!(engine.unsaved());
        engine.run_line("undo").unwrap();
        assert!(!engine.unsaved());
        engine.run_line("redo").unwrap();
        assert!(engine.unsaved());
        engine.run_line("load room").unwrap();
        assert!(!engine.unsaved());
    }

    #[test]
    fn lods_refresh_and_cut_stamp_cache_preserve_payload_across_camera_orbits() {
        let spec = crate::world::tests::cut_spec();
        let mut engine = Engine::new();
        engine.apply(Command::Load(Box::new(spec))).unwrap();
        let before = engine.frame(0).unwrap().lod.unwrap().clone();
        assert!(before.handover.is_some(), "cut handover must be populated");
        // Pure camera orbit within the same cut must preserve the handover & cut lists.
        engine.apply(Command::View(ViewCommand::Orbit { pane: 0, yaw: 33.0, pitch: 22.0 })).unwrap();
        let after_orbit = engine.frame(0).unwrap().lod.unwrap().clone();
        assert_eq!(after_orbit.handover, before.handover);
        assert_eq!(after_orbit.cut, before.cut);

        // Non-camera command (`Select`) preserves the exact `cut_stamp` (O(1) stamp cache hit).
        let stamp_before = engine.world.cut_stamp(0).expect("pane 0 cut stamp");
        engine.apply(Command::Select(Some(Target::Room))).unwrap();
        assert_eq!(engine.world.cut_stamp(0), Some(stamp_before));

        // Ineligible -> eligible pane transition (`Scene -> Signal -> Scene`) must never repeat an
        // earlier handover_stamp within the same `(live_id, known)`.
        engine
            .apply(Command::View(ViewCommand::Show { pane: 0, content: cav_sim::PaneContent::Signal }))
            .unwrap();
        assert!(engine.frame(0).unwrap().lod.is_none());
        assert!(engine.world.cut_stamp(0).is_none());
        engine
            .apply(Command::View(ViewCommand::Show { pane: 0, content: cav_sim::PaneContent::Scene }))
            .unwrap();
        let after_reentry = engine.frame(0).unwrap().lod.unwrap();
        assert!(after_reentry.handover.is_some());
        let stamp_reentry = engine.world.cut_stamp(0).expect("re-eligible cut stamp");
        assert_eq!(stamp_reentry.0, stamp_before.0);
        assert!(stamp_reentry.1 > stamp_before.1, "re-eligible stamp must advance past {stamp_before:?}");

        // Switching LodView to Tower(0) and back to Camera must invalidate & restore cleanly.
        engine
            .apply(Command::View(ViewCommand::LodView {
                pane: 0,
                view: cav_sim::world::lod_view::LodView::Tower(0),
            }))
            .unwrap();
        let after_tower = engine.frame(0).unwrap().lod.unwrap();
        assert_eq!(after_tower.view, cav_sim::world::lod_view::LodView::Tower(0));
        engine
            .apply(Command::View(ViewCommand::LodView {
                pane: 0,
                view: cav_sim::world::lod_view::LodView::Camera,
            }))
            .unwrap();
        let after_cam = engine.frame(0).unwrap().lod.unwrap();
        assert_eq!(after_cam.view, cav_sim::world::lod_view::LodView::Camera);
        assert!(after_cam.handover.is_some());

        // Switching overlay must invalidate Lods::refresh key and update overlay cleanly.
        let mut overlay = engine.view(0).overlay;
        overlay.world = cav_sim::world::lod_view::WorldOverlay::Level;
        engine.apply(Command::View(ViewCommand::Overlay { pane: 0, overlay })).unwrap();
        let after_overlay = engine.frame(0).unwrap().lod.unwrap();
        assert_eq!(after_overlay.overlay, cav_sim::world::lod_view::WorldOverlay::Level);
        assert!(after_overlay.handover.is_some());
    }

    #[test]
    fn fluid_response_and_contribution_cache_and_debug_views() {
        let mut engine = Engine::new();
        assert!(engine.fluid_response_map(0).is_err());

        let dims =
            cav_core::fluid::FluidDims::new(4, 4, 4, 0.5, cav_core::Vec3::new(-1.0, -1.0, 0.0)).unwrap();
        let mask = cav_core::fluid::SolidMask::sealed_box(dims);
        let mut grid =
            cav_core::fluid::FluidGridF64::new(dims, cav_core::fluid::FluidParams::default(), mask).unwrap();
        grid.add_thermal_blob(cav_core::Vec3::new(0.0, 0.0, 1.0), 0.6, 5.0);
        engine.set_fluid_grid_f64(std::sync::Arc::new(grid));

        let r0 = engine.fluid_response_map(0).unwrap();
        let r0_cached = engine.fluid_response_map(0).unwrap();
        assert!(std::sync::Arc::ptr_eq(&r0, &r0_cached), "repeated query should hit cache");
        let contrib = engine.fluid_contribution_map(0).unwrap();
        assert!(contrib.total_phase_rad.abs() > 0.0);

        // Moving tower 0 bumps spec_rev, invalidates the cache, and updates weights.
        engine.run_line("set array.towers[0].position[0] 6.5").unwrap();
        let r0_moved = engine.fluid_response_map(0).unwrap();
        assert!(!std::sync::Arc::ptr_eq(&r0, &r0_moved), "moving tower must invalidate response cache");
        assert!((r0_moved.spec.tower.x - 6.5).abs() < 1e-12);

        // Out-of-range tower fails cleanly.
        assert!(engine.fluid_response_map(99).is_err());

        // Debug views toggle response and contribution slice modes.
        engine.run_line("debug show overlay.fluid_response on").unwrap();
        assert!(engine.view(0).overlay.fluid.slice.enabled);
        assert_eq!(
            engine.view(0).overlay.fluid.slice.field,
            cav_sim::fluid_vis::FluidFieldSpec::TowerResponse
        );
        engine.run_line("debug show overlay.fluid_contribution on").unwrap();
        assert_eq!(
            engine.view(0).overlay.fluid.slice.field,
            cav_sim::fluid_vis::FluidFieldSpec::PhaseContribution
        );
        engine.run_line("debug show overlay.fluid_contribution off").unwrap();
        assert!(!engine.view(0).overlay.fluid.slice.enabled);
    }

    #[test]
    fn spec_arc_and_baseline_rev_track_edits_and_save() {
        let mut engine = Engine::new();
        let s0 = engine.spec_arc();
        let b0 = engine.baseline_arc();
        assert!(Arc::ptr_eq(&s0, &engine.spec_arc()));
        assert!(Arc::ptr_eq(&b0, &engine.baseline_arc()));
        let base_rev0 = engine.baseline_rev();

        engine.apply(Command::set("name", serde_json::json!("renamed-room"))).unwrap();
        let s1 = engine.spec_arc();
        assert!(!Arc::ptr_eq(&s0, &s1));
        assert_eq!(s1.name, "renamed-room");
        assert!(Arc::ptr_eq(&b0, &engine.baseline_arc()));
        assert_eq!(engine.baseline_rev(), base_rev0);

        let tmp = std::env::temp_dir().join(format!("cav_engine_wave8c_save_{}.ron", std::process::id()));
        engine
            .apply(Command::Export { what: crate::ExportKind::Scene, to: tmp.display().to_string() })
            .unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(engine.baseline_rev() > base_rev0);
        assert!(Arc::ptr_eq(&s1, &engine.baseline_arc()));
    }

    #[test]
    #[ignore = "paired Wave 8F release CPU microbenchmark"]
    fn opt_wave8f_bench_streaming_engine() {
        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let mut engine = Engine::new();
        engine.set_forward_enabled(false);
        engine.set_background_streaming(false);
        engine.apply(Command::load(spec)).unwrap();
        assert!(engine.settle_world(std::time::Duration::from_secs(120)), "alpine-valley settled");
        let (chunks, bricks, surfaces) = {
            let f = engine.world.frame().expect("frame");
            (f.chunks.len(), f.bricks.len(), f.surfaces.len())
        };
        let (_, world_arc) = engine.world.world().expect("world");
        let world_arc = Arc::clone(world_arc);

        // 1. Measure `sync_cut_wants_inner` (4 calls per step simulation or per-call cost).
        let sync_iters = 200usize;
        let t_sync = std::time::Instant::now();
        let mut queue_sink = 0usize;
        for _ in 0..sync_iters {
            queue_sink ^= engine.world.bench_sync_cut_wants_once(&world_arc);
        }
        let sync_us = t_sync.elapsed().as_nanos() as f64 / 1e3 / sync_iters as f64;

        // 2. Measure `Engine::poll()` when `cut_dirty` triggers (steady settled world, cut_dirty=true).
        let poll_iters = 200usize;
        let t_poll = std::time::Instant::now();
        let mut gen_sink = 0u64;
        for _ in 0..poll_iters {
            engine.world.bench_mark_cut_dirty();
            let _ = engine.poll();
            gen_sink ^= engine.generation;
        }
        let poll_us = t_poll.elapsed().as_nanos() as f64 / 1e3 / poll_iters as f64;

        // 3. Measure `resident_world_bytes_estimate()`.
        let bytes_iters = 20_000usize;
        let t_bytes = std::time::Instant::now();
        let mut bytes_sink = 0usize;
        for _ in 0..bytes_iters {
            bytes_sink ^= engine.world.resident_world_bytes_estimate();
        }
        let bytes_ns = t_bytes.elapsed().as_nanos() as f64 / bytes_iters as f64;

        eprintln!(
            "OPT_WAVE8F_ENGINE_BENCH alpine-valley chunks={chunks} bricks={bricks} surfaces={surfaces} \
             sync_cut_wants={sync_us:.2}us poll_cut_dirty={poll_us:.2}us resident_bytes={bytes_ns:.1}ns \
             sinks=({queue_sink},{gen_sink},{bytes_sink})"
        );
    }

    #[test]
    fn poll_cut_dirty_syncs_lods_without_rerunning_refresh() {
        let mut engine = cut_engine(true);
        engine.set_background_streaming(false);
        let before_made = engine.streaming().made;
        // Advance streaming until a cut update sets `cut_dirty` and poll syncs it to `lods`.
        let mut saw_poll_true = false;
        for _ in 0..64 {
            if engine.poll() {
                saw_poll_true = true;
            }
            let drawn = engine.frame(0).unwrap().lod.and_then(|l| l.cut.clone());
            let held = engine.streaming().cut_list(0).map(<[_]>::to_vec);
            assert_eq!(drawn, held, "lods cut must stay synced with streaming cut_list after poll");
            if engine.streaming().pending() == 0 {
                break;
            }
        }
        assert!(saw_poll_true);
        assert!(engine.streaming().made >= before_made);
        assert_eq!(
            engine.streaming().resident_world_bytes_estimate(),
            engine.streaming().resident_world_bytes_estimate_slow()
        );
    }
}
