//! Script-dependent counter determinism rules (`docs/research/profiler.md` §5, `TASK-S25-36`).
//!
//! Whether a counter is exact (`work.*`, compared for bit-equality across thread counts and host
//! loads) or schedule-dependent (`state.*`, compared statistically) depends on the script mode:
//! - Read, octree, world-voxelisation, bake, and command counters are deterministic (`Work`) in
//!   every script mode.
//! - Streaming, meshing, and GPU draw/upload counters are deterministic (`Work`) when the script
//!   drains asynchronous queues before each frame (`flythrough --drain` and synchronous `exec`),
//!   and schedule-dependent (`State`) in asynchronous `flythrough` where camera motion races
//!   background chunk makers and meshers.
//! - Worker steals, cache hit/miss splits, evictions, and disk region I/O bytes depend on thread
//!   scheduling or warm-cache state and are `State` in every script mode.

use std::collections::BTreeMap;

use crate::{CounterClass, CounterSnapshot, Snapshot};

/// Profiling script execution mode (`docs/research/profiler.md` §§5, 6.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScriptMode {
    /// Forward world read (`cav bench tower` / `cav profile run --script read`).
    Read,
    /// Full forward signal bake (`cav run` / `cav profile run --script bake`).
    Bake,
    /// Synchronous drained flythrough (`flythrough --drain`: streaming and meshing queues drained
    /// before each frame, background read off).
    FlythroughDrain,
    /// Asynchronous flythrough (`flythrough`, as the interactive app runs).
    FlythroughAsync,
    /// Deterministic console/script execution (`exec`).
    Exec,
}

impl ScriptMode {
    /// Canonical CLI/catalogue label for this script mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Bake => "bake",
            Self::FlythroughDrain => "flythrough --drain",
            Self::FlythroughAsync => "flythrough",
            Self::Exec => "exec",
        }
    }
}

/// Per-script determinism rule for one named engine counter (`docs/profile/spans.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CounterRule {
    /// Stable `subsystem.metric` counter name.
    pub name: &'static str,
    /// Owning subsystem label in `docs/profile/spans.md`.
    pub subsystem: &'static str,
    /// Physical or count unit (`leaves`, `nodes`, `bytes`, `draws`, …).
    pub unit: &'static str,
    /// Class under [`ScriptMode::Read`].
    pub read: CounterClass,
    /// Class under [`ScriptMode::Bake`].
    pub bake: CounterClass,
    /// Class under [`ScriptMode::FlythroughDrain`].
    pub flythrough_drain: CounterClass,
    /// Class under [`ScriptMode::FlythroughAsync`].
    pub flythrough_async: CounterClass,
    /// Class under [`ScriptMode::Exec`].
    pub exec: CounterClass,
}

impl CounterRule {
    /// Returns this counter's [`CounterClass`] for `mode`.
    #[inline]
    #[must_use]
    pub const fn class_for(&self, mode: ScriptMode) -> CounterClass {
        match mode {
            ScriptMode::Read => self.read,
            ScriptMode::Bake => self.bake,
            ScriptMode::FlythroughDrain => self.flythrough_drain,
            ScriptMode::FlythroughAsync => self.flythrough_async,
            ScriptMode::Exec => self.exec,
        }
    }
}

const fn always_work(name: &'static str, subsystem: &'static str, unit: &'static str) -> CounterRule {
    CounterRule {
        name,
        subsystem,
        unit,
        read: CounterClass::Work,
        bake: CounterClass::Work,
        flythrough_drain: CounterClass::Work,
        flythrough_async: CounterClass::Work,
        exec: CounterClass::Work,
    }
}

const fn work_when_drained(name: &'static str, subsystem: &'static str, unit: &'static str) -> CounterRule {
    CounterRule {
        name,
        subsystem,
        unit,
        read: CounterClass::State,
        bake: CounterClass::State,
        flythrough_drain: CounterClass::Work,
        flythrough_async: CounterClass::State,
        exec: CounterClass::Work,
    }
}

const fn always_state(name: &'static str, subsystem: &'static str, unit: &'static str) -> CounterRule {
    CounterRule {
        name,
        subsystem,
        unit,
        read: CounterClass::State,
        bake: CounterClass::State,
        flythrough_drain: CounterClass::State,
        flythrough_async: CounterClass::State,
        exec: CounterClass::State,
    }
}

/// Complete per-script classification table for all engine counters (`docs/research/profiler.md` §5).
///
/// Cross-checked against `docs/profile/spans.md` and workspace `count!` callsites by `PR-P4`.
pub const COUNTER_RULES: &[CounterRule] = &[
    // Forward read, walk, kernel, octree, world voxelisation (deterministic everywhere)
    always_work("read.leaves_read", "read", "leaves"),
    always_work("read.nodes_visited", "read", "nodes"),
    always_work("read.chunks_opened", "read", "chunks"),
    always_work("read.kernel_calls", "kernel", "calls"),
    always_work("read.kernel_series", "kernel", "calls"),
    always_work("read.kernel_split", "kernel", "calls"),
    always_work("read.kernel_prism", "kernel", "calls"),
    always_work("read.series_terms", "kernel", "terms"),
    always_work("octree.nodes_built", "octree", "nodes"),
    always_work("world.chunks_made", "world", "chunks"),
    // Emitter tree (S21, TASK-S21-08): a function of the world's emitters and the edit alone (integer
    // sums, no timing, no streaming), so deterministic everywhere; no profiled script builds one yet.
    always_work("emitters.chunks_made", "emitters", "chunks"),
    always_work("emitters.ancestors_summed", "emitters", "nodes"),
    // CPU emitter light (S21, TASK-S21-09): a function of the world and the points (deterministic)
    always_work("light.rays", "light", "rays"),
    always_work("light.cells", "light", "points"),
    always_work("light.volume_fills", "light", "fills"),
    always_work("light.volume_cells", "light", "cells"),
    // GPU shadow rays (S21, TASK-S21-11): counted by the shader, read back a few frames late; a
    // function of the world and the cells filled, so deterministic for a fixed script
    always_work("light.gpu_rays", "light", "rays"),
    always_work("light.gpu_rays_clipped", "light", "rays"),
    always_work("light.shadow_blocks", "light", "blocks"),
    // Atmosphere LUT rebuild dispatches (S21, TASK-S21-28; deterministic per sky/camera state)
    always_work("atmosphere.lut_rebuilds", "atmosphere", "rebuilds"),
    // LOD cuts made for scene panes (deterministic for any fixed script)
    always_work("lod.cuts", "lod", "cuts"),
    // Events resolver (deterministic everywhere)
    always_work("events.evaluations", "events", "evaluations"),
    always_work("events.readings", "events", "readings"),
    // Signal bake (deterministic everywhere)
    always_work("bake.shots", "bake", "shots"),
    always_work("bake.steps", "bake", "steps"),
    // Instrument noise (keyed, so deterministic everywhere)
    always_work("noise.shots", "noise", "shots"),
    // Engine commands (deterministic for any fixed script)
    always_work("engine.commands", "engine", "commands"),
    // Streaming, meshing, and GPU draw/upload (deterministic when drained, state when async)
    work_when_drained("stream.made", "stream", "chunks"),
    work_when_drained("handover.moves", "stream", "moves"),
    // The cameras' cuts (`TASK-S25-63`): made when a view moves and as the streaming learns a node's error.
    work_when_drained("cut.nodes", "cut", "nodes"),
    work_when_drained("cut.builds", "cut", "bricks"),
    work_when_drained("mesh.chunks_meshed", "mesh", "chunks"),
    work_when_drained("mesh.vertices", "mesh", "vertices"),
    work_when_drained("gpu.passes", "gpu", "passes"),
    work_when_drained("gpu.dispatches", "gpu", "dispatches"),
    work_when_drained("gpu.draw_calls", "gpu", "draws"),
    work_when_drained("gpu.indirect_draws", "gpu", "draws"),
    work_when_drained("gpu.bytes_uploaded", "gpu", "bytes"),
    work_when_drained("gpu.buffers_created", "gpu", "buffers"),
    work_when_drained("gpu.chunks_drawn", "gpu", "chunks"),
    work_when_drained("gpu.bricks_marched", "gpu", "bricks"),
    // GPU timing's own bookkeeping (TASK-S25-38): the blocking waits a frame made (none, by design:
    // PR-G1) and the timing scopes that did not fit the frame's query set (none, normally).
    always_work("gpu.blocking_polls", "gpu", "polls"),
    always_work("gpu.scopes_dropped", "gpu", "scopes"),
    // Schedule- and cache-dependent state counters (statistical everywhere)
    always_state("pool.steals", "pool", "steals"),
    always_state("stream.cache_hits", "stream", "chunks"),
    always_state("stream.cache_misses", "stream", "chunks"),
    always_state("stream.let_go", "stream", "chunks"),
    always_state("store.bytes_read", "store", "bytes"),
    always_state("store.bytes_written", "store", "bytes"),
];

/// Looks up the [`CounterRule`] for `name` in [`COUNTER_RULES`].
#[must_use]
pub fn rule_for_counter(name: &str) -> Option<&'static CounterRule> {
    COUNTER_RULES.iter().find(|r| r.name == name)
}

/// Classifies `counter` under `mode`: uses [`COUNTER_RULES`] when catalogued, falling back to the
/// counter's registered `class` for synthetic/test-only counters.
#[must_use]
pub fn classify_for_script(mode: ScriptMode, counter: &CounterSnapshot) -> CounterClass {
    rule_for_counter(counter.name).map_or(counter.class, |r| r.class_for(mode))
}

/// Extracts all counters classified as [`CounterClass::Work`] under `mode` in deterministic key order.
#[must_use]
pub fn work_counters(snapshot: &Snapshot, mode: ScriptMode) -> BTreeMap<&'static str, u64> {
    snapshot
        .counters
        .iter()
        .filter(|c| classify_for_script(mode, c) == CounterClass::Work)
        .map(|c| (c.name, c.value))
        .collect()
}

/// Extracts all counters classified as [`CounterClass::State`] under `mode` in deterministic key order.
#[must_use]
pub fn state_counters(snapshot: &Snapshot, mode: ScriptMode) -> BTreeMap<&'static str, u64> {
    snapshot
        .counters
        .iter()
        .filter(|c| classify_for_script(mode, c) == CounterClass::State)
        .map(|c| (c.name, c.value))
        .collect()
}
