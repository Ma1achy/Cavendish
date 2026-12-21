//! The forward stage: every tower's signal, and the reading under the playhead, computed off the
//! caller's thread.
//!
//! The phase is a sum over sources, so each source's contribution is a job of its own and is kept
//! by the hash of what it depends on (the instrument, the towers, the timeline and that source).
//! Moving one body asks the worker for that body alone; the rest is already here. The signal is
//! the kept contributions summed in the scene's order, which is the order a cold run sums them
//! in, so the two are the same bits.
//!
//! Nothing here waits, and nothing here computes: [`Forward::schedule`] and
//! [`Forward::request_reading`] hand work over and return; [`Forward::poll`] takes whatever has
//! come back. Two workers, so that the one number under the playhead is not queued behind a long
//! series.
//!
//! **Where the workers run is the platform seam** (`forward/threads.rs`, `forward/inline.rs`):
//! natively, two threads; in a browser, where a thread cannot be started, the same two jobs are
//! run from [`Forward::poll`] for at most [`POLL_BUDGET`] a call, the reading first. The slots,
//! the store, the epochs and the gates are the same on both, and the signal is summed in the
//! same order: the same bits, later. One source's contribution is not cut, so a scene whose
//! single source takes longer than a frame makes that frame long on the web.
//!
//! **Nothing here grows with what is asked.** Work is handed over through a [`Slot`] that holds
//! one item: a newer request replaces one that has not been started, so no queue of superseded
//! scenes can build up behind a busy worker. The series worker checks the current epoch as it
//! goes and drops work for a scene that has since changed. The reading worker finishes the
//! reading it has begun (a drag that asks sixty times a second would otherwise never see one)
//! and then takes the latest. What is kept is counted in bytes and held to
//! [`FORWARD_STORE_BYTES`]; a scene whose own contributions would not fit is refused with the
//! numbers. Until a new result is whole, the last whole one stays in place, marked stale.
//!
//! **The world store** ([`world_store`], S25). Below the contributions, the world's read keeps
//! its octree, its chunks' trees and each tower's read in the process's
//! [`cav_sim::world::store::WorldStore`], by a hash of what each depends on and within
//! [`cav_sim::world::store::MAX_WORLD_STORE_BYTES`]. Both workers read through it: the playhead's
//! reading of a world the signal has read takes the towers' reads from it (no second read; the
//! same bits), and a load of a world read before, or a seek, reads nothing. Natively the two
//! threads share it, and the second to ask for a world waits for the first; in a page each Web
//! Worker keeps its own (a worker reads a world once, then takes it from its store).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::Duration;

use web_time::Instant;

use cav_core::time::Time;
use cav_sim::SceneSpec;
use cav_sim::read::{self, Contribution, ReadingAt, Shots, Signal, SourceId};

/// The most bytes of contributions the forward stage keeps: the current scene's, and earlier
/// scenes' while there is room (a drag makes a new one at every step, and going back to an
/// earlier place finds it still here). Earlier scenes' are dropped first, oldest first; a scene
/// whose own contributions exceed this has no signal, and says why.
pub const FORWARD_STORE_BYTES: usize = 256 << 20;

/// The bytes one value of a contribution takes: three channels of `f64`.
const BYTES_PER_VALUE: usize = 3 * std::mem::size_of::<f64>();

/// Where a result of the forward stage stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalState {
    /// It is the current scene's.
    Refined,
    /// The scene has changed; what is shown is the last whole result, and work is under way.
    Stale,
    /// There is nothing to show: the scene cannot have one, or none has been asked for.
    None,
}

impl SignalState {
    /// The word used in replies.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Refined => "refined",
            Self::Stale => "stale",
            Self::None => "none",
        }
    }
}

/// The longest [`Forward::poll`] runs the workers' jobs for where they have no threads (in a
/// browser): half a frame at 60 Hz. At least one job is run a call, whatever it takes. Natively
/// the workers have threads and `poll` runs nothing.
pub const POLL_BUDGET: Duration = Duration::from_millis(8);

pub mod wire;

/// The process's world store: what both workers (and, in a page, each Web Worker's
/// [`wire::serve`]) read the world through. Made empty at its first use; held to
/// [`cav_sim::world::store::MAX_WORLD_STORE_BYTES`].
pub fn world_store() -> &'static cav_sim::world::store::WorldStore {
    world_store_cell()
        .get_or_init(|| cav_sim::world::store::WorldStore::new(cav_sim::world::store::MAX_WORLD_STORE_BYTES))
}

/// Returns the process's [`cav_sim::world::store::WorldStore`] if it has already been initialised,
/// without allocating it lazily when no world scene has been read.
#[must_use]
pub fn world_store_if_init() -> Option<&'static cav_sim::world::store::WorldStore> {
    world_store_cell().get()
}

fn world_store_cell() -> &'static std::sync::OnceLock<cav_sim::world::store::WorldStore> {
    static STORE: std::sync::OnceLock<cav_sim::world::store::WorldStore> = std::sync::OnceLock::new();
    &STORE
}

// The platform seam: where the two workers run. See the module's notes.
#[cfg(not(target_arch = "wasm32"))]
#[path = "forward/threads.rs"]
mod workers;
#[cfg(target_arch = "wasm32")]
#[path = "forward/inline.rs"]
mod workers;

/// A place for one item of work. Putting a second replaces the first: the latest wins, and what
/// is waiting never grows. A worker with a thread blocks until there is an item or the slot is
/// closed; one without takes what is there, if anything.
struct Slot<T> {
    held: Mutex<(Option<T>, bool)>,
    filled: Condvar,
}

impl<T> Slot<T> {
    fn new() -> Self {
        Self { held: Mutex::new((None, false)), filled: Condvar::new() }
    }

    fn put(&self, item: T) {
        self.held.lock().unwrap_or_else(PoisonError::into_inner).0 = Some(item);
        self.filled.notify_one();
    }

    fn close(&self) {
        let mut held = self.held.lock().unwrap_or_else(PoisonError::into_inner);
        *held = (None, true);
        self.filled.notify_all();
    }

    /// Whether nothing is waiting to be taken.
    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.held.lock().unwrap_or_else(PoisonError::into_inner).0.is_none()
    }
}

/// Everything the series worker is asked for at once: the scene, and the sources whose
/// contributions are not kept yet.
struct Batch {
    epoch: u64,
    spec: Arc<SceneSpec>,
    shots: Arc<Shots>,
    work: Vec<(SourceId, u64)>,
    prof_ctx: cav_prof::Context,
}

struct Done {
    key: u64,
    contribution: Contribution,
}

struct ReadJob {
    epoch: u64,
    spec: Arc<SceneSpec>,
    time: Time,
    prof_ctx: cav_prof::Context,
}

/// What both workers share with the caller: their slots, where they send results, and what tells
/// them a job is no longer wanted.
struct Shared {
    batches: Arc<Slot<Batch>>,
    outbox: Sender<Done>,
    epoch: Arc<AtomicU64>,
    read_jobs: Arc<Slot<ReadJob>>,
    read_outbox: Sender<(u64, ReadingAt)>,
    read_abandon: Arc<AtomicU64>,
    gate: Arc<Gate>,
    series_gate: Arc<Gate>,
}

impl Shared {
    /// Whether a batch belongs to a scene that has since changed.
    fn stale(&self, batch: &Batch) -> bool {
        self.epoch.load(Ordering::Relaxed) != batch.epoch
    }
}

/// A gate the workers pass before each job. Closed, they wait (or, with no thread, run nothing):
/// a test can then say exactly what the workers have and have not done, with no clock in it.
#[derive(Default)]
struct Gate {
    closed: Mutex<bool>,
    opened: Condvar,
}

impl Gate {
    fn set(&self, closed: bool) {
        *self.closed.lock().unwrap_or_else(PoisonError::into_inner) = closed;
        self.opened.notify_all();
    }
}

/// One kept contribution: when it was kept (a count, not a clock), and its size.
struct Kept {
    order: u64,
    bytes: usize,
    contribution: Arc<Contribution>,
}

/// The forward stage's state: the workers, the kept contributions, the last whole signal and
/// the last whole reading.
pub struct Forward {
    /// Where the jobs run: two threads, or `poll` itself in a browser.
    workers: workers::Workers,
    batches: Arc<Slot<Batch>>,
    done: Receiver<Done>,
    /// The epoch of the current scene; the series worker drops any work from another.
    epoch: Arc<AtomicU64>,
    kept: HashMap<u64, Kept>,
    /// The bytes of everything in `kept`.
    kept_bytes: usize,
    /// How many contributions have ever been kept: the next one's `order`.
    kept_count: u64,
    /// The keys the current scene's signal is made of, in summing order.
    wanted: Vec<u64>,
    /// The channel each of `wanted` is part of (TASK-S11-11), in the same order.
    wanted_channels: Vec<cav_sim::SourceChannel>,
    /// The scene's injections, put on the signal after its sources (TASK-S11-11).
    injections: Vec<cav_sim::Injection>,
    /// The scene's noise, compiled with the sources (TASK-S11-08); put on the signal after the injections.
    noise: Option<Arc<cav_sim::NoiseModel>>,
    shots: Arc<Shots>,
    /// The window of a long run the signal is of (`[from, to)`, launch times), or `None` for the
    /// whole run. A reading setting, not part of the scene: it is in every contribution's key.
    window: Option<[Time; 2]>,
    signal: Option<Arc<Signal>>,
    state: SignalState,
    /// Why there is no signal, when there cannot be one.
    why: Option<String>,
    /// How many contributions the worker has been asked for since the start.
    pub computed: u64,
    /// How many it has finished and handed back.
    pub finished: u64,
    /// How many readings the reading worker has finished and handed back.
    pub readings_finished: u64,
    started: Instant,
    /// How long the last signal took from the edit to being whole.
    pub took: Option<Duration>,
    read_jobs: Arc<Slot<ReadJob>>,
    read_done: Receiver<(u64, ReadingAt)>,
    /// The epoch of the reading wanted now.
    read_epoch: u64,
    /// The epoch of the reading held: a later one replaces it, an earlier one is dropped.
    read_held: u64,
    /// Readings asked for at or before this epoch belong to a scene that has gone (a load, or
    /// the engine's end): the reading worker abandons one it has begun.
    read_abandon: Arc<AtomicU64>,
    reading: Option<Arc<ReadingAt>>,
    reading_state: SignalState,
    gate: Arc<Gate>,
    /// A second gate that only the series worker passes: a test can hold the series and let
    /// readings through.
    series_gate: Arc<Gate>,
}

impl std::fmt::Debug for Forward {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Forward")
            .field("state", &self.state)
            .field("kept", &self.kept.len())
            .field("kept_bytes", &self.kept_bytes)
            .finish()
    }
}

/// FNV-1a over text: the key a contribution is kept under.
fn hash(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

/// What every source's contribution depends on besides the source itself: the array (instrument
/// and towers), the timeline and the cap on shots, hashed once for a scene. (Written out again
/// for each of a thousand sources it was a quarter of a gigabyte of text an edit.)
fn common(spec: &SceneSpec, window: Option<[Time; 2]>) -> u64 {
    let json = |value: &dyn erased::Json| value.text();
    // A tower's folder is the scene tree's, not the read's (`cav_sim::folders`): left out, so
    // that moving a tower into a folder keeps every contribution.
    // Nor is a tower's noise, which is put on the assembled signal and changes no source's read.
    // Nor are the noise pieces, the record and the marks a rule wrote (`array.pieces`): only the schedule's
    // pieces change which shots are read.
    let kept_pieces = |array: &cav_sim::ArraySpec| -> bool {
        array.pieces.as_ref().is_some_and(|p| {
            !p.record.is_empty() || !p.marks.is_empty() || p.towers.iter().any(|t| !t.noise.is_empty())
        })
    };
    if spec.array.towers.iter().any(|t| t.folder.is_some())
        || spec.array.noise.is_some()
        || !spec.array.tower_noise.is_empty()
        || kept_pieces(&spec.array)
    {
        let mut array = spec.array.clone();
        array.noise = None;
        array.tower_noise.clear();
        if let Some(pieces) = array.pieces.as_mut() {
            pieces.record.clear();
            pieces.marks.clear();
            pieces.towers.iter_mut().for_each(|t| t.noise.clear());
            if pieces.is_empty() {
                array.pieces = None;
            }
        }
        array.towers.iter_mut().for_each(|t| t.folder = None);
        return hash(&format!("{} {} {} {window:?}", json(&array), spec.duration, read::MAX_SHOTS));
    }
    hash(&format!("{} {} {} {window:?}", json(&spec.array), spec.duration, read::MAX_SHOTS))
}

/// Every bone's palette of materials (library or the scene's own), in bone order: what a walker's
/// read depends on besides its spec. A palette that cannot be found is its error's words.
fn rig_materials(
    rig: &cav_sim::RigSpec,
    scene: &[cav_sim::MaterialSpec],
) -> Vec<Result<Vec<cav_sim::MaterialSpec>, String>> {
    rig.bones.iter().map(|b| b.part.materials(scene, "").map(|m| m.into_iter().cloned().collect())).collect()
}

/// Appends hash inputs for body `root_body` and all its reachable `Motion::In` frames and
/// spring-coupled `Motion::Live` partners, returning a suffix string for `key`.
fn frame_chain_key(spec: &SceneSpec, root_body: usize, include_self_motion: bool) -> String {
    let json = |value: &dyn erased::Json| value.text();
    let live_inputs = |b: &cav_sim::BodySpec| -> String {
        let mass_bits = if b.mass == 0.0 { 0 } else { b.mass.to_bits() };
        if let Some(rig) = &b.rig {
            return format!("{mass_bits:016x} {} {}", json(rig), json(&rig_materials(rig, &spec.materials)));
        }
        match &b.shape {
            Some(shape) => match shape.materials(&spec.materials, "") {
                Ok(materials) => format!("{mass_bits:016x} {} {}", json(shape), json(&materials)),
                Err(why) => format!("{mass_bits:016x} {} {why}", json(shape)),
            },
            None => format!("{mass_bits:016x}"),
        }
    };
    let springs_to = |l: &cav_sim::live::Live, target: usize| -> bool {
        l.law
            .springs
            .iter()
            .any(|s| matches!(s.to, cav_sim::live::SpringEnd::Body { body: b } if b == target))
    };
    let mut by_label: std::collections::HashMap<&str, usize> =
        std::collections::HashMap::with_capacity(spec.bodies.len());
    for (idx, b) in spec.bodies.iter().enumerate() {
        by_label.entry(b.label.as_str()).or_insert(idx);
    }
    let mut seen = vec![false; spec.bodies.len()];
    seen[root_body] = true;
    let mut queue = std::collections::VecDeque::from([root_body]);
    let mut out = String::new();
    if include_self_motion {
        let b = &spec.bodies[root_body];
        out.push_str(&format!(
            " host {root_body} {} {} {:?} {:?}",
            json(&b.motion),
            json(&b.orientation),
            b.appears.map(f64::to_bits),
            b.vanishes.map(f64::to_bits),
        ));
        if b.motion.as_live().is_some() {
            out.push_str(&format!(" {}", live_inputs(b)));
        }
    }
    while let Some(cur) = queue.pop_front() {
        for label in spec.bodies[cur].motion.frame_labels() {
            if let Some(&f) = by_label.get(label)
                && !std::mem::replace(&mut seen[f], true)
            {
                let frame = &spec.bodies[f];
                out.push_str(&format!(" frame {f} {} {}", json(&frame.motion), json(&frame.orientation)));
                if frame.motion.as_live().is_some() {
                    out.push_str(&format!(" {}", live_inputs(frame)));
                }
                queue.push_back(f);
            }
        }
        if let Some(l) = spec.bodies[cur].motion.as_live() {
            for (j, other) in spec.bodies.iter().enumerate() {
                if j == cur {
                    continue;
                }
                let Some(lj) = other.motion.as_live() else { continue };
                if lj.at == l.at
                    && lj.step == l.step
                    && (springs_to(l, j) || springs_to(lj, cur))
                    && !std::mem::replace(&mut seen[j], true)
                {
                    out.push_str(&format!(
                        " coupled {j} {} {} {}",
                        json(&other.motion),
                        json(&other.orientation),
                        live_inputs(other)
                    ));
                    queue.push_back(j);
                }
            }
        }
    }
    out
}

/// The key of one source's contribution: everything it depends on, and nothing else. serde_json
/// writes the shortest text that reads back to the same number, so different inputs differ.
fn key(common: u64, spec: &SceneSpec, source: SourceId) -> u64 {
    let json = |value: &dyn erased::Json| value.text();
    let this = match source {
        SourceId::Floor => format!("floor {}", json(&spec.floor)),
        // The world's read depends on every tower's place and instrument, which `common` holds,
        // and on the scene's voxel bodies through the kernel's share.
        SourceId::World => format!(
            "world {} {}",
            json(&spec.world),
            spec.bodies.iter().filter(|b| b.shape.is_some() || b.rig.is_some()).count()
        ),
        // A body of materials depends on what they are too (a scene's own lead may change);
        // a uniform body names none, so its key is what it was before materials (S19).
        SourceId::Body(n) => {
            // The body's folder is the scene tree's, not the read's: left out of the key, so
            // that a body moved into a folder keeps its contribution.
            // Nor is its channel: the contribution is the same whichever channel it is summed into.
            let unfiled;
            let body = if spec.bodies[n].folder.is_some() || !spec.bodies[n].channel.is_default() {
                unfiled = cav_sim::BodySpec {
                    folder: None,
                    channel: cav_sim::SourceChannel::Target,
                    ..spec.bodies[n].clone()
                };
                &unfiled
            } else {
                &spec.bodies[n]
            };
            let mut this = match body.shape.as_ref().map(|s| s.materials(&spec.materials, "")) {
                Some(Ok(materials)) if !materials.is_empty() => {
                    format!("body {} {}", json(body), json(&materials))
                }
                _ => format!("body {}", json(body)),
            };
            // A walker's bones have materials too (TASK-S6-02): a scene's own may change.
            if let Some(rig) = &body.rig {
                let palettes = rig_materials(rig, &spec.materials);
                this = format!("{this} {}", json(&palettes));
            }
            if !body.motion.frame_labels().is_empty() || body.motion.as_live().is_some() {
                this.push_str(&frame_chain_key(spec, n, false));
            }
            this
        }
        SourceId::Emitter(n) => {
            let emitter = &spec.emitters[n];
            let mut this = format!("emitter {} {}", emitter.label, json(emitter));
            if let cav_sim::EmitterPlacement::Body { body } = &emitter.placement
                && let Some(b_idx) = spec.bodies.iter().position(|b| b.label == *body)
            {
                this.push_str(&frame_chain_key(spec, b_idx, true));
            }
            this
        }
    };
    hash(&format!("{common:016x} {this}"))
}

mod erased {
    pub trait Json {
        fn text(&self) -> String;
    }

    impl<T: serde::Serialize> Json for T {
        fn text(&self) -> String {
            serde_json::to_string(self).expect("a spec is JSON")
        }
    }
}

/// The bytes a contribution holds: its three channels and its warnings.
fn size_of(contribution: &Contribution) -> usize {
    let values =
        contribution.lower.capacity() + contribution.upper.capacity() + contribution.gradiometer.capacity();
    values * std::mem::size_of::<f64>()
        + contribution.warnings.iter().map(|warning| warning.text.capacity()).sum::<usize>()
        + contribution.view.as_ref().map_or(0, |view| view.bytes())
        + std::mem::size_of::<Contribution>()
}

impl Forward {
    /// Starts the two workers (natively, two threads). They live until this value is dropped.
    #[must_use]
    pub fn new() -> Self {
        let gate = Arc::new(Gate::default());
        let series_gate = Arc::new(Gate::default());
        let batches = Arc::new(Slot::<Batch>::new());
        let (outbox, done) = channel::<Done>();
        let epoch = Arc::new(AtomicU64::new(0));
        let read_jobs = Arc::new(Slot::<ReadJob>::new());
        let (read_outbox, read_done) = channel::<(u64, ReadingAt)>();
        let read_abandon = Arc::new(AtomicU64::new(0));
        let workers = workers::Workers::start(Shared {
            batches: Arc::clone(&batches),
            outbox,
            epoch: Arc::clone(&epoch),
            read_jobs: Arc::clone(&read_jobs),
            read_outbox,
            read_abandon: Arc::clone(&read_abandon),
            gate: Arc::clone(&gate),
            series_gate: Arc::clone(&series_gate),
        });

        Self {
            workers,
            batches,
            done,
            epoch,
            kept: HashMap::new(),
            kept_bytes: 0,
            kept_count: 0,
            wanted: Vec::new(),
            wanted_channels: Vec::new(),
            injections: Vec::new(),
            noise: None,
            shots: Arc::new(Shots::default()),
            window: None,
            signal: None,
            state: SignalState::None,
            why: None,
            computed: 0,
            finished: 0,
            readings_finished: 0,
            started: Instant::now(),
            took: None,
            read_jobs,
            read_done,
            read_epoch: 0,
            read_held: 0,
            read_abandon,
            reading: None,
            reading_state: SignalState::None,
            gate,
            series_gate,
        }
    }

    /// Holds the workers before their next job (`true`), or lets them go on. While they are held
    /// nothing is computed, whatever is asked for: for tests that must say what a caller's thread
    /// did without timing it.
    pub fn hold(&self, held: bool) {
        self.gate.set(held);
    }

    /// Holds the series worker alone before its next job (`true`), or lets it go on; the reading
    /// worker is not held. For tests that must say a reading did not wait for the series,
    /// without timing either.
    pub fn hold_series(&self, held: bool) {
        self.series_gate.set(held);
    }

    /// How many bytes of contributions are kept now: never more than [`FORWARD_STORE_BYTES`].
    #[must_use]
    pub const fn kept_bytes(&self) -> usize {
        self.kept_bytes
    }

    /// The window of the run the signal is of, `[from, to)` on the launch times, or `None` for the
    /// whole run; takes effect at the next [`Self::schedule`].
    pub const fn set_window(&mut self, window: Option<[Time; 2]>) {
        self.window = window;
    }

    /// The scene has changed (or `fresh` asks for everything again): works out which
    /// contributions are already here and asks the worker for the rest. Returns at once.
    pub fn schedule(&mut self, spec: &SceneSpec, fresh: bool) {
        // A scene with rules is read as the scene they make (`SceneSpec::resolved`); the engine
        // hands this the one it has already resolved, which is borrowed here as it is.
        let resolved = match spec.resolved() {
            Ok(resolved) => resolved,
            Err(why) => {
                self.take_done();
                (self.signal, self.state, self.why) = (None, SignalState::None, Some(why));
                self.wanted.clear();
                self.shots = Arc::new(Shots::default());
                self.trim();
                return;
            }
        };
        let spec = &*resolved;
        // Whatever the worker has finished is taken now, so that results cannot pile up behind a
        // caller that edits and never asks; whatever it is doing for an earlier scene is no
        // longer wanted.
        self.take_done();
        let epoch = self.epoch.fetch_add(1, Ordering::Relaxed) + 1;
        self.started = Instant::now();
        if fresh {
            self.kept.clear();
            self.kept_bytes = 0;
        }
        let sources = read::sources(spec);
        let planned = Shots::checked(spec, self.window, |values| {
            // The scene's own contributions must fit in the store, or it would never be whole;
            // checked before `Shots` reserves `clock` and `valid`.
            let need = values.saturating_mul(sources.len()).saturating_mul(BYTES_PER_VALUE);
            if need > FORWARD_STORE_BYTES {
                return Err(format!(
                    "{} source(s) × {} tower(s) with {values} shot(s) between them is {} MiB of contributions, more \
                     than the {} MiB the engine keeps; shorten the timeline or use fewer sources",
                    sources.len(),
                    spec.array.towers.len(),
                    need >> 20,
                    FORWARD_STORE_BYTES >> 20
                ));
            }
            Ok(())
        });
        let readouts = match planned {
            Ok(readouts) => Arc::new(readouts),
            Err(why) => {
                (self.signal, self.state, self.why) = (None, SignalState::None, Some(why));
                self.wanted.clear();
                self.shots = Arc::new(Shots::default());
                self.trim();
                return;
            }
        };
        let common = common(spec, self.window);
        self.wanted = sources.iter().map(|&source| key(common, spec, source)).collect();
        self.wanted_channels =
            sources.iter().map(|&source| cav_sim::read::channel_of(spec, source)).collect();
        self.injections.clone_from(&spec.injections);
        // A compile error cannot reach here: `SceneSpec::validate` compiles the noise first and refuses the scene.
        // The noise is not in any source's key (`common` leaves it out), so editing it keeps every contribution.
        self.noise = match cav_sim::NoiseModel::compile(spec) {
            Ok(model) if !model.is_empty() => Some(Arc::new(model)),
            _ => None,
        };
        (self.shots, self.why) = (readouts, None);
        let work: Vec<(SourceId, u64)> = sources
            .iter()
            .zip(&self.wanted)
            .filter(|(_, key)| !self.kept.contains_key(key))
            .map(|(&source, &key)| (source, key))
            .collect();
        self.computed += work.len() as u64;
        if !work.is_empty() {
            self.batches.put(Batch {
                epoch,
                spec: Arc::new(spec.clone()),
                shots: Arc::clone(&self.shots),
                work,
                prof_ctx: cav_prof::context(),
            });
        }
        self.state = SignalState::Stale;
        self.trim();
        self.assemble();
        self.sample_bake_front();
    }

    /// Asks the reading worker for what every tower reads from a shot read out at `time`. Returns
    /// at once; the last whole reading stays, marked stale, until this one arrives. A request not
    /// yet begun is replaced by this one.
    pub fn request_reading(&mut self, spec: &SceneSpec, time: impl Into<Time>) {
        let time = time.into();
        self.read_epoch += 1;
        self.read_jobs.put(ReadJob {
            epoch: self.read_epoch,
            spec: Arc::new(spec.clone()),
            time,
            prof_ctx: cav_prof::context(),
        });
        self.reading_state = SignalState::Stale;
    }

    /// Forgets the last whole signal and reading: they belong to another scene altogether (a
    /// load), and showing them under the new scene's name, even marked stale, would mislead. A
    /// reading under way for that scene is abandoned.
    pub fn forget(&mut self) {
        self.signal = None;
        self.reading = None;
        self.read_abandon.store(self.read_epoch, Ordering::Relaxed);
        self.read_held = self.read_epoch;
    }

    /// Sums the kept contributions into the signal if every one the scene needs is here.
    fn assemble(&mut self) -> bool {
        if self.state != SignalState::Stale || !self.wanted.iter().all(|key| self.kept.contains_key(key)) {
            return false;
        }
        let mut signal = Signal::silent(&self.shots);
        for (key, channel) in self.wanted.iter().zip(&self.wanted_channels) {
            signal.add_in(&self.kept[key].contribution, *channel);
        }
        signal.inject_all(&self.injections);
        match &self.noise {
            Some(model) => signal.put_noise(model),
            None => signal.put_noise(&cav_sim::NoiseModel::default()),
        }
        cav_prof::count!(work, "bake.shots", self.shots.total() as u64);
        self.signal = Some(Arc::new(signal));
        self.state = SignalState::Refined;
        self.took = Some(self.started.elapsed());
        self.sample_bake_front();
        true
    }

    fn sample_bake_front(&self) {
        let front = if self.wanted.is_empty() {
            1.0
        } else {
            let have = self.wanted.iter().filter(|k| self.kept.contains_key(k)).count();
            (have as f64) / (self.wanted.len() as f64)
        };
        cav_prof::gauge!("gauge.bake_front", front);
    }

    fn keep(&mut self, done: Done) {
        // Kept by what it is, whichever scene asked for it: a later scene may want it again.
        self.finished += 1;
        cav_prof::count!(work, "bake.steps", 1);
        let bytes = size_of(&done.contribution);
        let kept = Kept { order: self.kept_count, bytes, contribution: Arc::new(done.contribution) };
        self.kept_count += 1;
        if let Some(replaced) = self.kept.insert(done.key, kept) {
            self.kept_bytes -= replaced.bytes;
        }
        self.kept_bytes += bytes;
        self.trim();
        self.sample_bake_front();
    }

    /// Holds the store to its budget: contributions the current scene does not need are dropped,
    /// oldest first, until it fits. The current scene's always fit ([`Self::schedule`] refuses a
    /// scene whose would not).
    fn trim(&mut self) {
        if self.kept_bytes <= FORWARD_STORE_BYTES {
            return;
        }
        let mut spare: Vec<(u64, u64)> = self
            .kept
            .iter()
            .filter(|(key, _)| !self.wanted.contains(key))
            .map(|(key, kept)| (kept.order, *key))
            .collect();
        spare.sort_unstable();
        for (_, key) in spare {
            if self.kept_bytes <= FORWARD_STORE_BYTES {
                break;
            }
            if let Some(dropped) = self.kept.remove(&key) {
                self.kept_bytes -= dropped.bytes;
            }
        }
    }

    /// Takes every contribution the worker has finished.
    fn take_done(&mut self) {
        while let Ok(done) = self.done.try_recv() {
            self.keep(done);
        }
    }

    /// Takes a finished reading unless a later one is already held. True when it was taken. It
    /// is the one asked for last only when its epoch is the current one; an earlier one is still
    /// shown, as stale, so that a drag sees numbers move.
    fn take_reading(&mut self, (epoch, reading): (u64, ReadingAt)) -> bool {
        self.readings_finished += 1;
        if epoch <= self.read_held {
            return false;
        }
        self.read_held = epoch;
        self.reading = Some(Arc::new(reading));
        if epoch == self.read_epoch {
            self.reading_state = SignalState::Refined;
        }
        true
    }

    /// Takes what the workers have finished: `(a new whole signal has just been made, a new
    /// reading has just arrived)`.
    pub fn poll(&mut self) -> (bool, bool) {
        self.workers.run(POLL_BUDGET);
        self.take_done();
        let mut read = false;
        while let Ok(reading) = self.read_done.try_recv() {
            read |= self.take_reading(reading);
        }
        (self.assemble(), read)
    }

    /// Waits, at most `patience`, for the signal and the reading to be whole. For clients that
    /// print numbers; the application never calls it. Returns what [`Self::poll`] returns, over
    /// the whole wait.
    pub fn settle(&mut self, patience: Duration) -> (bool, bool) {
        self.wait(patience, true)
    }

    /// Waits, at most `patience`, for the reading alone: a reading that is ready in milliseconds
    /// is not held up by a long series.
    pub fn settle_reading(&mut self, patience: Duration) -> (bool, bool) {
        self.wait(patience, false)
    }

    fn wait(&mut self, patience: Duration, for_signal: bool) -> (bool, bool) {
        let deadline = Instant::now() + patience;
        let (mut signal, mut read) = self.poll();
        while (for_signal && self.state == SignalState::Stale) || self.reading_state == SignalState::Stale {
            let Some(left) = deadline.checked_duration_since(Instant::now()) else { break };
            let nap = left.min(Duration::from_millis(5));
            // Wait on whichever is outstanding; the other is looked at on the way round.
            if for_signal && self.state == SignalState::Stale {
                match self.workers.receive(&self.done, nap) {
                    Ok(done) => self.keep(done),
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match self.workers.receive(&self.read_done, nap) {
                    Ok(reading) => read |= self.take_reading(reading),
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            let (s, r) = self.poll();
            signal |= s;
            read |= r;
        }
        (signal, read)
    }

    /// What the views draw of the current scene's world read (its octree's nodes and the towers'
    /// cuts), once its contribution is here; None before, and for a scene with no world.
    #[must_use]
    pub fn world_view(&self) -> Option<Arc<cav_sim::world::lod_view::ReadView>> {
        self.wanted
            .iter()
            .filter_map(|key| self.kept.get(key))
            .find_map(|kept| kept.contribution.view.clone())
    }

    /// The last whole signal, which is the current scene's only when the state is `Refined`.
    #[must_use]
    pub const fn signal(&self) -> Option<&Arc<Signal>> {
        self.signal.as_ref()
    }

    /// Where the signal stands.
    #[must_use]
    pub const fn state(&self) -> SignalState {
        self.state
    }

    /// The last whole reading and where it stands: the one asked for last only when `Refined`.
    #[must_use]
    pub const fn reading(&self) -> (SignalState, Option<&Arc<ReadingAt>>) {
        (self.reading_state, self.reading.as_ref())
    }

    /// Why there is no signal, when the scene cannot have one.
    #[must_use]
    pub fn why(&self) -> Option<&str> {
        self.why.as_deref()
    }

    /// The shots of the scene as it is now: the ones the signal is read at. Made once an edit,
    /// in [`Self::schedule`]; empty while the scene is refused ([`Self::why`]).
    #[must_use]
    pub fn shots(&self) -> &Shots {
        &self.shots
    }

    /// Resident heap bytes held across kept contributions, the assembled signal, the shot schedule,
    /// and the latest playhead reading.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_prof::memory::hashmap_heap_bytes;
        use std::mem::size_of as mem_size_of;
        let kept_heap = hashmap_heap_bytes::<u64, Kept>(self.kept.capacity())
            + self
                .kept
                .values()
                .map(|k| 16 + mem_size_of::<Contribution>() + k.contribution.resident_bytes())
                .sum::<usize>();
        let sig_heap = self.signal.as_ref().map_or(0, |s| 16 + mem_size_of::<Signal>() + s.resident_bytes());
        let shots_heap = 16 + mem_size_of::<Shots>() + self.shots.resident_bytes();
        let read_heap = self.reading.as_ref().map_or(0, |r| {
            16 + mem_size_of::<ReadingAt>() + r.towers.capacity() * mem_size_of::<cav_sim::read::Phases>()
        });
        kept_heap
            + sig_heap
            + shots_heap
            + read_heap
            + self.wanted.capacity() * mem_size_of::<u64>()
            + self.wanted_channels.capacity() * mem_size_of::<cav_sim::SourceChannel>()
            + self.injections.capacity() * mem_size_of::<cav_sim::Injection>()
            + self.why.as_ref().map_or(0, String::capacity)
    }

    /// Reports resident forward-stage bytes and [`FORWARD_STORE_BYTES`] into `ledger` under `"forward"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("forward", self.resident_bytes() as u64, Some(FORWARD_STORE_BYTES as u64));
    }
}

impl Default for Forward {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Forward {
    /// The engine is going: whatever the workers are in the middle of is wanted by nobody. They
    /// see it at their next step, drop the work, find their slot closed and end.
    fn drop(&mut self) {
        self.epoch.fetch_add(1, Ordering::Relaxed);
        self.read_abandon.store(u64::MAX, Ordering::Relaxed);
        self.batches.close();
        self.read_jobs.close();
        self.gate.set(false);
        self.series_gate.set(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Waits until the reading worker has taken what was in its slot (it then stands at the gate).
    fn taken(forward: &Forward) {
        for _ in 0..5000 {
            if forward.read_jobs.is_empty() {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("the reading worker never took its job");
    }

    #[test]
    fn a_folder_changes_no_key_of_the_read() {
        // Folders are the scene tree's (S20): a body or a tower moved into one keeps every
        // contribution that was made for it. Control: a change of mass, and of a tower's place,
        // changes the key.
        use cav_sim::{FolderEdit, FolderItem};
        let plain = cav_sim::dev::point();
        let made = plain.folder_edit(&FolderEdit::New { name: "f".into(), within: None }).unwrap();
        let made =
            made.folder_edit(&FolderEdit::New { name: "g".into(), within: Some("array".into()) }).unwrap();
        let filed = made
            .folder_edit(&FolderEdit::Move { items: vec![FolderItem::Body(1)], to: Some("f".into()) })
            .unwrap();
        let filed = filed
            .folder_edit(&FolderEdit::Move { items: vec![FolderItem::Tower(2)], to: Some("g".into()) })
            .unwrap();
        assert!(filed.bodies[0].folder.is_some() && filed.array.towers[1].folder.is_some());
        let keys = |spec: &SceneSpec| (common(spec, None), key(common(spec, None), spec, SourceId::Body(0)));
        assert_eq!(keys(&filed), keys(&plain));
        let mut heavier = filed.clone();
        heavier.bodies[0].mass = 101.0;
        assert_ne!(keys(&heavier).1, keys(&plain).1, "control: the body's mass is in its key");
        let mut moved = filed;
        moved.array.towers[1].position[0] += 1.0;
        assert_ne!(keys(&moved).0, keys(&plain).0, "control: a tower's place is in the common key");
    }

    /// TASK-S6-02 review I2. Criterion (written first): a walker's contribution key changes when a
    /// scene material one of its bones names changes its density, and the world's key changes when a
    /// walker is added (the kernel's share counts it). Mutants: (a) leaving `rig_materials` out of the
    /// body key makes the first assert fail; (b) counting only `shape.is_some()` in the world key makes
    /// the second fail. Control: a material no bone names changes neither body key.
    #[test]
    fn a_walkers_key_holds_its_bones_materials_and_the_world_counts_it() {
        let mut walker = cav_sim::starters::find("walker").unwrap().body.clone().unwrap();
        walker.rig.as_mut().unwrap().bones[0].part.material = Some("flesh".into());
        let mut spec = cav_sim::dev::void();
        spec.materials.push(cav_sim::MaterialSpec::plain("flesh", 1000.0, "#aa8866"));
        spec.materials.push(cav_sim::MaterialSpec::plain("other", 500.0, "#222222"));
        spec.bodies = vec![walker];
        let body_key = |s: &SceneSpec| key(common(s, None), s, SourceId::Body(0));
        let before = body_key(&spec);
        let mut denser = spec.clone();
        denser.materials[0].density = 1100.0;
        assert_ne!(body_key(&denser), before, "a bone's material is in the walker's key");
        let mut unrelated = spec.clone();
        unrelated.materials[1].density = 600.0;
        assert_eq!(body_key(&unrelated), before, "control: a material no bone names is not");

        let mut with_world = cav_sim::dev::void();
        with_world.world = spec.world.clone();
        let world_key = |s: &SceneSpec| key(common(s, None), s, SourceId::World);
        let mut walking = with_world.clone();
        walking.bodies = spec.bodies.clone();
        assert_ne!(world_key(&walking), world_key(&with_world), "the world's share counts a walker");
    }

    /// The signal's bits and the reading's of `spec`, from a new forward stage (nothing kept in
    /// its own store: what the engine had after a load).
    fn signal_and_reading(spec: &SceneSpec) -> (Vec<u64>, Vec<u64>) {
        let mut forward = Forward::new();
        forward.schedule(spec, false);
        forward.request_reading(spec, 0.0);
        forward.settle(Duration::from_secs(600));
        assert_eq!(forward.state(), SignalState::Refined);
        let signal = forward.signal().unwrap();
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (state, reading) = forward.reading();
        assert_eq!(state, SignalState::Refined);
        let phases: Vec<f64> =
            reading.unwrap().towers.iter().flat_map(|p| [p.lower, p.upper, p.gradiometer]).collect();
        ([bits(&signal.lower), bits(&signal.upper), bits(&signal.gradiometer)].concat(), bits(&phases))
    }

    #[test]
    fn a_second_read_of_an_unchanged_world_is_kept() {
        // E1 (`docs/slices/S25.md`): the world's octree and each tower's read are kept by the
        // world store, so a second read of an unchanged world (a new engine's, or the playhead's
        // reading beside the signal) takes them: the same bits, the reads taken, not made. A
        // world of its own (an origin no other test uses), so that the process's store holds
        // nothing of it before.
        use cav_sim::world::store::tower_keys;
        let global = world_store;
        let mut spec = cav_sim::dev::world_box();
        let world = spec.world.as_mut().unwrap();
        (world.origin, world.read.tolerance) = ([0.0625, -0.125, 0.0], 1e-2);
        let keys = tower_keys(&spec);
        assert!(keys.iter().all(|k| global().tower_hits(*k).is_none()), "nothing held before");
        let first = signal_and_reading(&spec);
        // The signal and the reading asked for the world at once: one made it, the other took it.
        assert!(keys.iter().all(|k| global().tower_hits(*k) == Some(1)));
        let second = signal_and_reading(&spec);
        assert_eq!(second, first, "the same bits");
        assert!(keys.iter().all(|k| global().tower_hits(*k) == Some(3)), "both taken from the store");
        // The reading under the playhead is the signal's value at a shot, bit for bit: a static
        // world reads the same at every readout.
        let shot = first.0.len() / 3 / keys.len();
        assert_eq!(first.1[2], first.0[2 * first.0.len() / 3], "tower 1's gradiometer, {shot} shots a tower");
        // Control: an edited piece misses. Its towers' keys are new and were not held; the read
        // is made again, and differs.
        let mut edited = spec.clone();
        if let Some(cav_sim::world::PieceKind::Box { centre, .. }) =
            edited.world.as_mut().unwrap().pieces.first_mut().map(|p| &mut p.kind)
        {
            centre[0] += 0.5;
        }
        let new_keys = tower_keys(&edited);
        assert!(new_keys.iter().all(|k| !keys.contains(k) && global().tower_hits(*k).is_none()));
        let moved = signal_and_reading(&edited);
        assert_ne!(moved.0, first.0, "the edit is read");
        assert!(new_keys.iter().all(|k| global().tower_hits(*k) == Some(1)));
    }

    #[test]
    fn a_drag_does_not_starve_the_reading() {
        // A drag asks for a reading at every step. Each request used to cancel the one under
        // way, so a reading that took longer than a frame was never finished while the pointer
        // moved. Now: a reading that has been begun is finished and shown (as stale, since a
        // later one is wanted), and requests that were never begun are replaced by the latest.
        let scene = cav_sim::dev::point();
        let mut forward = Forward::new();
        forward.hold(true);
        forward.request_reading(&scene, 1.0);
        taken(&forward);
        // The worker holds the first request at the gate. Three more arrive: only the last waits.
        for time in [2.0, 3.0, 4.0] {
            forward.request_reading(&scene, time);
        }
        assert!(!forward.read_jobs.is_empty());
        forward.hold(false);
        // The first is finished, not abandoned, and the last is the one that stands: two
        // readings were made, for 1 s and for 4 s. The two in between were never begun: what
        // waits is one item, whatever is asked. (When each request cancelled the one under way,
        // one reading was made, and during a drag none.)
        forward.settle_reading(Duration::from_secs(60));
        assert_eq!(forward.readings_finished, 2);
        let (state, reading) = forward.reading();
        assert_eq!((state, reading.unwrap().time), (SignalState::Refined, Time::from_seconds(4.0)));
        // A reading for an earlier request than the one wanted is shown, as stale: asked of the
        // logic directly, since which of two arrivals a poll sees first is a matter of timing.
        let made = (*forward.reading.clone().unwrap()).clone();
        let mut manual = Forward::new();
        (manual.read_epoch, manual.reading_state) = (3, SignalState::Stale);
        assert!(manual.take_reading((2, made.clone())));
        assert_eq!(
            manual.reading().0,
            SignalState::Stale,
            "newer than what was shown, older than what is wanted"
        );
        assert!(!manual.take_reading((1, made.clone())), "older than what is shown: dropped");
        assert!(manual.take_reading((3, made)));
        assert_eq!(manual.reading().0, SignalState::Refined);
        // Control: a load is another scene. Its predecessor's reading under way is abandoned and
        // never shown under the new scene's name.
        forward.hold(true);
        forward.request_reading(&scene, 5.0);
        taken(&forward);
        forward.forget();
        forward.request_reading(&cav_sim::dev::pass(), 6.0);
        forward.hold(false);
        forward.settle_reading(Duration::from_secs(60));
        let (state, reading) = forward.reading();
        assert_eq!((state, reading.unwrap().time), (SignalState::Refined, Time::from_seconds(6.0)));
        assert_eq!(reading.unwrap().towers.len(), 5);
    }

    #[test]
    fn a_rider_s_key_depends_on_its_frames_poses_and_not_their_masses_or_cycles() {
        use cav_sim::{BodySpec, Motion, Orientation};
        let mut spec = cav_sim::dev::point();
        spec.bodies = vec![
            BodySpec::moving("ship", 10.0, Motion::Static { position: [0.0, 0.0, 1.0] }),
            BodySpec::moving(
                "train",
                20.0,
                Motion::In {
                    frame: "ship".into(),
                    motion: Box::new(Motion::Static { position: [1.0, 0.0, 0.0] }),
                },
            ),
            BodySpec::moving(
                "walker",
                70.0,
                Motion::In {
                    frame: "train".into(),
                    motion: Box::new(Motion::Static { position: [2.0, 0.0, 0.0] }),
                },
            ),
        ];
        let body_key = |s: &SceneSpec, n: usize| key(common(s, None), s, SourceId::Body(n));
        let rider0 = body_key(&spec, 2);
        let train0 = body_key(&spec, 1);

        // Changing a frame body's mass, lifetime or channel keeps the rider's key.
        let mut heavier_ship = spec.clone();
        heavier_ship.bodies[0].mass = 500.0;
        heavier_ship.bodies[0].appears = Some(1.0);
        heavier_ship.bodies[0].channel = cav_sim::SourceChannel::Ambient;
        assert_eq!(body_key(&heavier_ship, 2), rider0);
        assert_eq!(body_key(&heavier_ship, 1), train0);

        // Control: moving or turning the transitive frame body changes both riders' keys.
        let mut moved_ship = spec.clone();
        moved_ship.bodies[0].motion = Motion::Static { position: [50.0, 0.0, 1.0] };
        assert_ne!(body_key(&moved_ship, 1), train0);
        assert_ne!(body_key(&moved_ship, 2), rider0);

        let mut turned_ship = spec;
        turned_ship.bodies[0].orientation = Some(Orientation::Fixed { axis: [0.0, 0.0, 1.0], angle: 45.0 });
        assert_ne!(body_key(&turned_ship, 1), train0);
        assert_ne!(body_key(&turned_ship, 2), rider0);

        // An unvalidated cycle of frames terminates cleanly.
        let mut cyclic = cav_sim::dev::point();
        cyclic.bodies = vec![
            BodySpec::moving(
                "a",
                1.0,
                Motion::In { frame: "b".into(), motion: Box::new(Motion::Static { position: [0.0; 3] }) },
            ),
            BodySpec::moving(
                "b",
                1.0,
                Motion::In { frame: "a".into(), motion: Box::new(Motion::Static { position: [0.0; 3] }) },
            ),
        ];
        let _ = (body_key(&cyclic, 0), body_key(&cyclic, 1));
    }

    #[test]
    fn acoustic_emitter_cache_key_tracks_emitter_and_host_motion() {
        use cav_sim::{
            EmitterDirectivity, EmitterGainLaw, EmitterPlacement, SoundEmitterKind, SoundEmitterSpec,
        };
        let mut spec = cav_sim::dev::pass();
        spec.bodies.push(cav_sim::BodySpec::point("decoy", 5.0, [4.0, 4.0, 1.0]));
        spec.emitters.push(SoundEmitterSpec {
            label: "infra-host".into(),
            placement: EmitterPlacement::Body { body: spec.bodies[0].label.clone() },
            kind: SoundEmitterKind::Tone { frequency_hz: 1.0, phase_turns: 0.0 },
            power_w: 0.5,
            band_power_w: None,
            infra_power_w: None,
            physical_coupling: true,
            directivity: EmitterDirectivity::Monopole,
            gain_law: EmitterGainLaw::FreeField,
        });
        let emitter_key = |s: &SceneSpec| key(common(s, None), s, SourceId::Emitter(0));
        let k0 = emitter_key(&spec);

        // Moving an unrelated body keeps the emitter contribution key.
        let mut unrelated = spec.clone();
        unrelated.bodies[1].mass = 99.0;
        assert_eq!(emitter_key(&unrelated), k0);

        // Changing emitter power or moving host body invalidates the emitter key.
        let mut louder = spec.clone();
        louder.emitters[0].power_w = 1.0;
        assert_ne!(emitter_key(&louder), k0);

        let mut moved_host = spec;
        moved_host.bodies[0].motion = cav_sim::Motion::Static { position: [0.0, 0.0, 2.0] };
        assert_ne!(emitter_key(&moved_host), k0);
    }
}
