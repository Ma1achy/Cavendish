//! Streaming the world volume (S4): which chunks and bricks are resident, made from the world's
//! pieces or read from the region-file cache, around every scene pane's camera **and** around
//! every tower (the instrument always has its neighbourhood: `plan/REBUILD.md` §5.3).
//!
//! What is wanted is worked out when the scene or a view changes ([`Streaming::refresh`]): for
//! each camera pane on the cut (`TASK-S25-63`, `TASK-S25-64`), its [`cav_sim::world::handover::Handover`]
//! (`Handover::drawn` stays resident, `Step::waiting` is the streaming's queue, nearest first), or
//! on the legacy clipmap (`cav_sim::world::clipmap`), level 0 as chunks and the levels above as
//! bricks; for each tower, every chunk within `world.stream.tower_radius` of its atoms' path.
//! Residents no longer wanted are dropped; the rest wait in a queue, nearest first. Each
//! [`Streaming::step`] (once a frame, from `Engine::poll`) makes at most a stated number of them
//! within a stated time, so the frame is never held for long and the work is the same in a page,
//! which has one thread.
//!
//! **Off the frame** (TASK-S25-10). Natively the engine's streaming makes its chunks and bricks on
//! threads of its own ([`Streaming::set_background`]): a step hands out what is queued, takes in
//! what is done and never waits; what the camera no longer wants when it arrives is let go. In a
//! page, which has one thread, and in tests that must be the same on every machine, a step makes
//! them itself, in batches, as before.
//!
//! **Bounded** (`docs/slices/S4.md` §3.1, rows W5 and W6; [`Caps`]): at most [`MAX_RESIDENT`] chunks and
//! bricks and [`MAX_RESIDENT_BYTES`] of them; the queue is what is wanted and not resident, so at
//! most [`MAX_RESIDENT`]; the wanted set is cut to the nearest [`MAX_RESIDENT`] and the cut is
//! said; at most [`MAX_BUILDS_PER_POLL`] made a step.
//!
//! **The cache** (`world/cache_native.rs`): natively, when a folder is set
//! ([`Streaming::set_cache`]), a chunk made is written to its region file
//! (`<folder>/v<format>-x<voxeliser>/<world hash>/r.<x>.<y>.<z>.cavr`, the format of `cav_core::voxel::region`) and a
//! chunk wanted is read from there first. In a page there is no cache (`world/cache_web.rs`):
//! chunks are made again when wanted again.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::voxel::world::{ChunkCells, ChunkKey};
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, level_count_with, levels, lod_centre, ring};
use cav_sim::{PaneContent, SceneSpec, ViewSpec};

#[cfg(not(target_arch = "wasm32"))]
#[path = "world/cache_native.rs"]
mod cache;
#[cfg(target_arch = "wasm32")]
#[path = "world/cache_web.rs"]
mod cache;

#[cfg(not(target_arch = "wasm32"))]
#[path = "world/maker_native.rs"]
mod maker;
#[cfg(target_arch = "wasm32")]
#[path = "world/maker_web.rs"]
mod maker;
#[cfg(test)]
#[allow(dead_code)]
#[path = "world/maker_web.rs"]
mod maker_web_test;

#[path = "world/save.rs"]
mod save;

#[path = "world/cuts.rs"]
mod cuts;
#[path = "world/wire.rs"]
pub mod wire;
pub use cav_sim::world::live_cut::CutMemory;
pub use cuts::{Entry, NOMINAL_ASPECT, NOMINAL_ROWS, PaneCuts, pane_view};

pub use cache::{
    Cache, MAX_SAVE_QUEUE_BYTES, RegionSaver, SaveReport, SaverOptions, WriteGate, load_world_save,
};
pub use cav_sim::world::saved::{
    DecodeControl, EncodeControl, MAX_DELTA_CHUNKS, MAX_WORLD_FILE_BYTES, SavedWorld, WORLD_FILE_MAGIC,
    WORLD_FILE_VERSION,
};
pub use save::{
    MAX_WORLD_SAVE_BYTES, WorldSave, decode_saved_world, decode_saved_world_with_cap,
    decode_saved_world_with_control, encode_saved_world, encode_saved_world_with_control, load_world_file,
    load_world_file_with_cap, save_world_file,
};

/// The most chunks and bricks resident together.
pub const MAX_RESIDENT: usize = 24_576;
/// The most bytes of resident chunks and bricks.
pub const MAX_RESIDENT_BYTES: usize = 512 << 20;
/// The most chunks and bricks made in one step (in batches as wide as the machine's threads;
/// one at a time in a page).
pub const MAX_BUILDS_PER_POLL: usize = 256;
/// The longest one step means to spend making chunks and bricks, milliseconds: it starts no
/// batch once they have gone, nor one that the longest batch so far says would pass them (at
/// least one batch a step, so a batch longer than this still passes it).
pub const STEP_MILLISECONDS: f64 = 3.0;
/// The most keys known to be empty that are remembered (past it they are forgotten and made
/// again if wanted).
pub const MAX_KNOWN_EMPTY: usize = 1 << 20;
/// Default minimum coarse LOD level (`L4+`) rendered via smooth Dual Contouring (`SurfaceArena`);
/// finer levels (`L0..L3`) render as crisp greedy-meshed voxel cubes (`QuadArena`).
pub const DEFAULT_SURFACE_MIN_LEVEL: u8 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SurfaceMinLevel(u8);

impl Default for SurfaceMinLevel {
    fn default() -> Self {
        Self(DEFAULT_SURFACE_MIN_LEVEL)
    }
}

/// One thing to make: a chunk (level 0) or a brick of a level above.
type Want = (u8, ChunkKey);

/// What making one thing gave.
enum Made {
    /// A chunk read from the cache (`None`: made empty before).
    Cached(Option<Arc<ChunkCells>>),
    /// A chunk made now.
    Chunk(Option<Arc<ChunkCells>>),
    /// A chunk made now and already written to the cache (by a background thread).
    #[allow(dead_code)] // made only by the native threads (`world/maker_native.rs`)
    Stored(Option<Arc<ChunkCells>>),
    /// A brick made now (`use_cut == false`).
    Brick(Option<cav_core::voxel::world::Brick>),
    /// A coarse brick and its parent-linked smooth [`cav_core::voxel::coarse::mesh::SurfaceMesh`]
    /// made now (`use_cut == true`, `TASK-S25-59`).
    Coarse(Option<(Arc<cav_core::voxel::world::Brick>, Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>)>),
    /// A chunk or brick that could not be made, and why.
    Refused(String),
}

/// The caps a [`Streaming`] holds itself to: [`MAX_RESIDENT`] and [`MAX_RESIDENT_BYTES`] unless
/// a test asks for smaller ([`Streaming::with_caps`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Caps {
    /// The most chunks and bricks resident together.
    pub resident: usize,
    /// The most bytes of resident chunks and bricks.
    pub bytes: usize,
}

impl Default for Caps {
    fn default() -> Self {
        Self { resident: MAX_RESIDENT, bytes: MAX_RESIDENT_BYTES }
    }
}

/// The world's resident part and its queue.
#[derive(Default)]
pub struct Streaming {
    /// What it holds itself to.
    caps: Caps,
    /// The world being streamed: its hash, and its pieces made solids (shared with the makers).
    world: Option<(u64, Arc<World>)>,
    frame: WorldFrame,
    queue: VecDeque<Want>,
    bytes: usize,
    /// Those threads, for the world being streamed (natively, when `background`). Declared before
    /// `cache` so dropping `Streaming` stops and joins maker workers before dropping `Cache`.
    maker: Option<maker::Maker>,
    /// The region cache, shared with the background threads, which read and write it off the
    /// frame (TASK-S25-10, TASK-S25-14).
    cache: Option<Arc<std::sync::Mutex<Cache>>>,
    /// What streaming has to say once: a cut, a refusal.
    notes: Vec<String>,
    /// What the last refresh was asked for (the world, the cameras' snapped level boxes, the
    /// towers): a refresh asked the same again changes nothing and is skipped.
    asked: Vec<u64>,
    /// Reusable scratch buffer for building `asked` in `refresh_with_rev` without per-frame allocs.
    asked_scratch: Vec<u64>,
    /// Whether the bytes cap stopped the making since the last refresh (said once).
    full: bool,
    /// How many chunks and bricks have been made, and how many read from the cache.
    pub made: u64,
    /// See `made`.
    pub cached: u64,
    /// How many things made on the background threads were let go on arrival, the camera having
    /// moved on (for tests: the late arrival's path is taken).
    pub let_go: u64,
    /// Whether chunks and bricks are made on threads of their own ([`Streaming::set_background`]).
    background: bool,
    /// Whether the camera's panes want and draw the cut + handover (`TASK-S25-63`, `TASK-S25-64`,
    /// [`cuts::PaneCuts`]) and not the bare clipmap (`cav_sim::world::clipmap`: levels in snapped
    /// boxes, the seams' band), which is the control. On by default in [`crate::Engine::new`]
    /// (unless `CAV_CUT=0`); off on bare [`Streaming::default`] for clipmap tests.
    pub use_cut: bool,
    /// Minimum coarse LOD level (`>= 1`) that builds smooth Dual Contouring `SurfaceMesh`es
    /// (`DEFAULT_SURFACE_MIN_LEVEL = 4`, so `L1..L3` build crisp blocky `Brick`s only).
    surface_min_level: SurfaceMinLevel,
    /// Each camera pane's cut and handover, and what is not yet known of it ([`Self::step`] makes it).
    cuts: cuts::PaneCuts,
    /// Non-cut wants from the last refresh (tower neighbourhood chunks and tower `LodView` lists),
    /// kept so [`Self::sync_cut_wants`] can merge them with each step's handover wants.
    non_cut_wants: Vec<(Want, f64)>,
    /// Monotonic revision bumped whenever [`Self::non_cut_wants`] is rebuilt.
    non_cut_wants_rev: u64,
    /// Whether a step changed a pane's cut or handover: the engine asks again ([`Self::take_cut_dirty`]).
    cut_dirty: bool,
    /// Whether [`Self::sync_cut_wants`] must run because a cut changed, streaming items arrived,
    /// or GPU readiness / sync flags changed.
    cut_wants_dirty: bool,
    /// Whether a previous `step_cut_errors_bg` hit the frame time budget before refreshing every
    /// provisional pane.
    pending_bg_cut_refresh: bool,
    /// Last [`cuts::PaneCuts::gpu_readiness_stamp`] observed by [`Self::sync_cut_wants`].
    seen_gpu_readiness: u64,
    /// Last `(check_gpu, keep_settled_ancestors)` flags passed to [`Self::sync_cut_wants`].
    last_sync_flags: Option<(bool, bool)>,
    /// What the last refresh or handover step kept resident or queued: something made after the
    /// camera moved on is let go when it arrives.
    keep: HashSet<Want>,
    /// Memoized `world.reaches` per node for the active world, cleared on world rebuild.
    reaches_cache: std::collections::HashMap<Want, bool>,
    /// Memoized `(spec_rev, world_spec.hash())` so camera moves skip `WorldSpec::hash()` JSON work.
    cached_world_hash: Option<(u64, u64)>,
    /// Memoized `world.extent()` for the active `world`.
    world_extent: Option<cav_core::voxel::Aabb>,
    /// Cached `World::cells(world_spec)` for the active `world` so UI panels never call `World::new`.
    world_cells: Option<f64>,
    /// Full-specification 64-bit cache key for the active `world` (`wire::spec_cache_key`),
    /// distinguishing `base` / material `colour` / `glow` / `colour_rules` overrides.
    wire_key: u64,
    /// Memoized `(spec_rev, wire_key)` matching [`Self::cached_world_hash`].
    cached_wire_key: Option<(u64, u64)>,
    /// Nodes refused by a maker in the current world so steady frames never re-queue poisoned jobs.
    refused: HashSet<Want>,
    /// Cut-error nodes refused by a worker in the current world so steady frames never retry them.
    cut_refused: HashSet<Want>,
    /// Bounded shared memo of `level >= 1` `CoarseBrick`s and unlinked parent `SurfaceMesh`es for
    /// this world, with in-flight deduplication across worker threads (`TASK-S25-59`).
    coarse_memo: Arc<SharedCoarseMemo>,
    /// Incremental GPU arena byte estimate for resident `frame.surfaces`.
    gpu_surf_bytes: usize,
    /// Incremental GPU arena byte estimate for resident `frame.chunks`.
    gpu_chunk_bytes: usize,
    /// Incremental GPU arena byte estimate for resident fallback `frame.bricks` (not in `surfaces`).
    gpu_fallback_brick_bytes: usize,
    /// Persistent scratch collections reused by [`Self::sync_cut_wants_inner`].
    sync_scratch: SyncScratch,
    #[cfg(test)]
    disable_cut_sink: bool,
}

#[derive(Default)]
struct PaneAncestorCache {
    list_key: Option<(u64, u64, u8, bool, u64)>,
    drawn_key: Option<(u64, u64, u64, u8)>,
    wanted_base_rev: u64,
    max_cut_level: u8,
    max_gpu_level: u8,
    cut_strict_ancestors: HashSet<Want>,
    cut_set: HashSet<Want>,
    gpu_set: HashSet<Want>,
    needed_strict_ancestors: HashSet<Want>,
    refining_parents: HashSet<Want>,
    coarsening_targets: Vec<Want>,
    coarsening_target_set: HashSet<Want>,
    gpu_bridge_targets: Vec<Want>,
    gpu_bridge_target_set: HashSet<Want>,
    cut_not_in_base: Vec<Want>,
    drawn_empty: bool,
    drawn_eq_cut: bool,
}

#[derive(Default)]
struct SyncScratch {
    wanted_map: HashMap<Want, f64>,
    wanted: Vec<(Want, f64)>,
    wanted_untruncated_len: usize,
    wanted_rev: u64,
    base_keep: HashSet<Want>,
    keep: HashSet<Want>,
    cached_wanted_key: Option<(u64, usize, u64)>,
    cached_pane_stamps: Vec<(u64, u64, u64, u64, u64)>,
    scratch_pane_stamps: Vec<(u64, u64, u64, u64, u64)>,
    pane_ancestors: Vec<PaneAncestorCache>,
    gpu_list: Vec<Entry>,
    non_cut_set: HashSet<Want>,
    in_flight_keep: Vec<Want>,
}

fn brick_entry_bytes(b: &cav_core::voxel::coarse::CoarseBrick) -> usize {
    16 + size_of::<cav_core::voxel::coarse::CoarseBrick>() + b.resident_bytes()
}

fn parent_entry_bytes(m: &cav_core::voxel::coarse::mesh::SurfaceMesh) -> usize {
    16 + size_of::<cav_core::voxel::coarse::mesh::SurfaceMesh>() + m.heap_bytes()
}

fn chunk_entry_bytes(c: &ChunkCells) -> usize {
    16 + size_of::<ChunkCells>() + c.resident_bytes()
}

#[derive(Default)]
struct CoarseMemoInner {
    tick: u64,
    chunks: HashMap<ChunkKey, (Arc<ChunkCells>, u64)>,
    chunk_lru: BTreeMap<u64, ChunkKey>,
    chunk_bytes: usize,
    empty_chunks: HashSet<ChunkKey>,
    mesh_bricks: HashMap<Want, (Arc<cav_core::voxel::coarse::CoarseBrick>, u64)>,
    mesh_lru: BTreeMap<u64, Want>,
    mesh_bytes: usize,
    bricks: HashMap<Want, (Arc<cav_core::voxel::coarse::CoarseBrick>, u64)>,
    lru_top: BTreeMap<u64, Want>,
    lru_fine: BTreeMap<u64, Want>,
    lru_mid: BTreeMap<u64, Want>,
    brick_bytes: usize,
    empty_bricks: HashSet<Want>,
    parent_surfaces: HashMap<Want, (f32, Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>, u64)>,
    parent_lru: BTreeMap<u64, Want>,
    parent_bytes: usize,
    empty_parents: HashSet<Want>,
    in_flight_chunks: std::collections::BTreeSet<ChunkKey>,
    in_flight_mesh: std::collections::BTreeSet<Want>,
    in_flight_bricks: std::collections::BTreeSet<Want>,
    in_flight_parents: std::collections::BTreeSet<Want>,
}

impl CoarseMemoInner {
    fn touch_chunk(&mut self, key: ChunkKey) -> Option<Arc<ChunkCells>> {
        let (arc, old_tick) = self.chunks.get_mut(&key)?;
        let out = Arc::clone(arc);
        let prev = *old_tick;
        self.tick += 1;
        let t = self.tick;
        *old_tick = t;
        self.chunk_lru.remove(&prev);
        self.chunk_lru.insert(t, key);
        Some(out)
    }

    fn store_chunk(&mut self, key: ChunkKey, val: Option<Arc<ChunkCells>>, max_total_bytes: usize) {
        match val {
            None => {
                if self.empty_chunks.len() >= MAX_KNOWN_EMPTY {
                    self.empty_chunks.clear();
                }
                self.empty_chunks.insert(key);
            }
            Some(arc) => {
                let max_chunk_bytes = max_total_bytes / 4;
                if max_chunk_bytes == 0 {
                    return;
                }
                self.tick += 1;
                let t = self.tick;
                match self.chunks.entry(key) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        self.chunk_bytes += chunk_entry_bytes(&arc);
                        e.insert((arc, t));
                        self.chunk_lru.insert(t, key);
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let prev = o.get().1;
                        o.get_mut().1 = t;
                        self.chunk_lru.remove(&prev);
                        self.chunk_lru.insert(t, key);
                    }
                }
                self.trim_chunks(max_chunk_bytes);
                self.trim_bricks(
                    max_total_bytes
                        .saturating_sub(self.parent_bytes)
                        .saturating_sub(self.chunk_bytes)
                        .saturating_sub(self.mesh_bytes),
                );
            }
        }
    }

    fn trim_chunks(&mut self, max_chunk_bytes: usize) {
        if max_chunk_bytes == 0 {
            self.chunks.clear();
            self.chunk_lru.clear();
            self.chunk_bytes = 0;
            return;
        }
        while self.chunk_bytes > max_chunk_bytes {
            let Some((_, old)) = self.chunk_lru.pop_first() else {
                self.chunk_bytes = 0;
                break;
            };
            if let Some((removed, _)) = self.chunks.remove(&old) {
                self.chunk_bytes = self.chunk_bytes.saturating_sub(chunk_entry_bytes(&removed));
            }
        }
    }

    fn touch_mesh_brick(&mut self, node: Want) -> Option<Arc<cav_core::voxel::coarse::CoarseBrick>> {
        let (arc, old_tick) = self.mesh_bricks.get_mut(&node)?;
        let out = Arc::clone(arc);
        let prev = *old_tick;
        self.tick += 1;
        let t = self.tick;
        *old_tick = t;
        self.mesh_lru.remove(&prev);
        self.mesh_lru.insert(t, node);
        Some(out)
    }

    fn store_mesh_brick(
        &mut self,
        node: Want,
        val: Option<Arc<cav_core::voxel::coarse::CoarseBrick>>,
        max_total_bytes: usize,
    ) {
        match val {
            None => {
                if self.empty_bricks.len() >= MAX_KNOWN_EMPTY {
                    self.empty_bricks.clear();
                }
                self.empty_bricks.insert(node);
            }
            Some(arc) => {
                let max_mesh_bytes = (max_total_bytes * 3) / 10;
                if max_mesh_bytes == 0 {
                    return;
                }
                self.tick += 1;
                let t = self.tick;
                match self.mesh_bricks.entry(node) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        self.mesh_bytes += brick_entry_bytes(&arc);
                        e.insert((arc, t));
                        self.mesh_lru.insert(t, node);
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let prev = o.get().1;
                        o.get_mut().1 = t;
                        self.mesh_lru.remove(&prev);
                        self.mesh_lru.insert(t, node);
                    }
                }
                self.trim_mesh_bricks(max_mesh_bytes);
                self.trim_bricks(
                    max_total_bytes
                        .saturating_sub(self.parent_bytes)
                        .saturating_sub(self.chunk_bytes)
                        .saturating_sub(self.mesh_bytes),
                );
            }
        }
    }

    fn trim_mesh_bricks(&mut self, max_mesh_bytes: usize) {
        if max_mesh_bytes == 0 {
            self.mesh_bricks.clear();
            self.mesh_lru.clear();
            self.mesh_bytes = 0;
            return;
        }
        while self.mesh_bytes > max_mesh_bytes {
            let Some((_, old)) = self.mesh_lru.pop_first() else {
                self.mesh_bytes = 0;
                break;
            };
            if let Some((removed, _)) = self.mesh_bricks.remove(&old) {
                self.mesh_bytes = self.mesh_bytes.saturating_sub(brick_entry_bytes(&removed));
            }
        }
    }

    fn lru_mut(&mut self, level: u8) -> &mut BTreeMap<u64, Want> {
        if level >= 4 {
            &mut self.lru_top
        } else if level == 1 {
            &mut self.lru_fine
        } else {
            &mut self.lru_mid
        }
    }

    fn touch_brick(&mut self, node: Want) -> Option<Arc<cav_core::voxel::coarse::CoarseBrick>> {
        let (arc, old_tick) = self.bricks.get_mut(&node)?;
        let out = Arc::clone(arc);
        let prev = *old_tick;
        self.tick += 1;
        let t = self.tick;
        *old_tick = t;
        let lru = if node.0 >= 4 {
            &mut self.lru_top
        } else if node.0 == 1 {
            &mut self.lru_fine
        } else {
            &mut self.lru_mid
        };
        lru.remove(&prev);
        lru.insert(t, node);
        Some(out)
    }

    fn touch_parent(&mut self, node: Want) -> Option<(f32, Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>)> {
        let (err_c, arc, old_tick) = self.parent_surfaces.get_mut(&node)?;
        let out = (*err_c, Arc::clone(arc));
        let prev = *old_tick;
        self.tick += 1;
        *old_tick = self.tick;
        self.parent_lru.remove(&prev);
        self.parent_lru.insert(self.tick, node);
        Some(out)
    }

    fn seed_l2_children(&self, key: ChunkKey, out: &mut cav_core::voxel::coarse::CoarseCache) {
        for octant in 0..8i64 {
            let ck = ChunkKey::new(
                2 * key.x + (octant & 1),
                2 * key.y + ((octant >> 1) & 1),
                2 * key.z + ((octant >> 2) & 1),
            );
            if self.empty_bricks.contains(&(1, ck)) {
                out.insert((1, ck), None);
            } else if let Some((arc, _)) = self.bricks.get(&(1, ck)) {
                out.insert((1, ck), Some(Arc::clone(arc)));
            }
        }
    }

    fn store_brick(
        &mut self,
        node: Want,
        val: Option<Arc<cav_core::voxel::coarse::CoarseBrick>>,
        max_total_bytes: usize,
    ) {
        if node.0 == 0 {
            return;
        }
        match val {
            None => {
                if self.empty_bricks.len() >= MAX_KNOWN_EMPTY {
                    self.empty_bricks.clear();
                }
                self.empty_bricks.insert(node);
            }
            Some(arc) => {
                let max_brick_bytes = max_total_bytes
                    .saturating_sub(self.parent_bytes)
                    .saturating_sub(self.chunk_bytes)
                    .saturating_sub(self.mesh_bytes);
                if max_brick_bytes == 0 {
                    return;
                }
                self.tick += 1;
                let t = self.tick;
                match self.bricks.entry(node) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        self.brick_bytes += brick_entry_bytes(&arc);
                        e.insert((arc, t));
                        self.lru_mut(node.0).insert(t, node);
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let prev = o.get().1;
                        o.get_mut().1 = t;
                        let lru = self.lru_mut(node.0);
                        lru.remove(&prev);
                        lru.insert(t, node);
                    }
                }
                self.trim_bricks(max_brick_bytes);
            }
        }
    }

    fn store_parent(
        &mut self,
        node: Want,
        val: Option<(f32, Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>)>,
        max_total_bytes: usize,
    ) {
        match val {
            None => {
                if self.empty_parents.len() >= MAX_KNOWN_EMPTY {
                    self.empty_parents.clear();
                }
                self.empty_parents.insert(node);
            }
            Some((err_cells, arc)) => {
                let max_parent_bytes = max_total_bytes / 5;
                if max_parent_bytes == 0 {
                    return;
                }
                self.tick += 1;
                let t = self.tick;
                match self.parent_surfaces.entry(node) {
                    std::collections::hash_map::Entry::Vacant(e) => {
                        self.parent_bytes += parent_entry_bytes(&arc);
                        e.insert((err_cells, arc, t));
                        self.parent_lru.insert(t, node);
                    }
                    std::collections::hash_map::Entry::Occupied(mut o) => {
                        let prev = o.get().2;
                        o.get_mut().2 = t;
                        self.parent_lru.remove(&prev);
                        self.parent_lru.insert(t, node);
                    }
                }
                self.trim_parents(max_parent_bytes);
                self.trim_bricks(
                    max_total_bytes
                        .saturating_sub(self.parent_bytes)
                        .saturating_sub(self.chunk_bytes)
                        .saturating_sub(self.mesh_bytes),
                );
            }
        }
    }

    fn trim_bricks(&mut self, max_brick_bytes: usize) {
        if max_brick_bytes == 0 {
            self.bricks.clear();
            self.lru_top.clear();
            self.lru_fine.clear();
            self.lru_mid.clear();
            self.brick_bytes = 0;
            return;
        }
        while self.brick_bytes > max_brick_bytes {
            let pop = self
                .lru_top
                .pop_first()
                .or_else(|| self.lru_fine.pop_first())
                .or_else(|| self.lru_mid.pop_first());
            let Some((_, old)) = pop else {
                self.brick_bytes = 0;
                break;
            };
            if let Some((removed, _)) = self.bricks.remove(&old) {
                self.brick_bytes = self.brick_bytes.saturating_sub(brick_entry_bytes(&removed));
            }
        }
    }

    fn trim_parents(&mut self, max_parent_bytes: usize) {
        if max_parent_bytes == 0 {
            self.parent_surfaces.clear();
            self.parent_lru.clear();
            self.parent_bytes = 0;
            return;
        }
        while self.parent_bytes > max_parent_bytes {
            let Some((_, old)) = self.parent_lru.pop_first() else {
                self.parent_bytes = 0;
                break;
            };
            if let Some((_, removed, _)) = self.parent_surfaces.remove(&old) {
                self.parent_bytes = self.parent_bytes.saturating_sub(parent_entry_bytes(&removed));
            }
        }
    }
}

/// Thread-safe shared coarse memo deduplicating concurrent `(level, key)` [`CoarseBrick`] and
/// parent [`SurfaceMesh`] builds across [`LiveCut`] and sibling worker threads (`TASK-S25-59`).
pub(super) struct SharedCoarseMemo {
    inner: std::sync::Mutex<CoarseMemoInner>,
    cvar: std::sync::Condvar,
    max_bytes: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    brick_builds: std::sync::atomic::AtomicUsize,
}

impl Default for SharedCoarseMemo {
    fn default() -> Self {
        Self {
            inner: std::sync::Mutex::new(CoarseMemoInner::default()),
            cvar: std::sync::Condvar::new(),
            max_bytes: std::sync::atomic::AtomicUsize::new(MAX_RESIDENT_BYTES),
            #[cfg(test)]
            brick_builds: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

impl SharedCoarseMemo {
    fn set_max_bytes(&self, max_bytes: usize) {
        self.max_bytes.store(max_bytes, std::sync::atomic::Ordering::Relaxed);
        let mut g = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        g.trim_parents(max_bytes / 5);
        g.trim_chunks(max_bytes / 4);
        g.trim_mesh_bricks((max_bytes * 3) / 10);
        let used = g.parent_bytes + g.chunk_bytes + g.mesh_bytes;
        g.trim_bricks(max_bytes.saturating_sub(used));
    }

    fn resident_bytes(&self) -> usize {
        use cav_prof::memory::{btreemap_heap_bytes, hashmap_heap_bytes, hashset_heap_bytes};
        let Ok(g) = self.inner.lock() else { return 0 };
        let unique_chunks: usize = g
            .chunks
            .values()
            .filter(|(c, _)| Arc::strong_count(c) == 1)
            .map(|(c, _)| chunk_entry_bytes(c))
            .sum();
        hashmap_heap_bytes::<ChunkKey, (Arc<ChunkCells>, u64)>(g.chunks.capacity())
            + btreemap_heap_bytes::<u64, ChunkKey>(g.chunk_lru.len())
            + hashset_heap_bytes::<ChunkKey>(g.empty_chunks.capacity())
            + unique_chunks
            + hashmap_heap_bytes::<Want, (Arc<cav_core::voxel::coarse::CoarseBrick>, u64)>(
                g.mesh_bricks.capacity(),
            )
            + btreemap_heap_bytes::<u64, Want>(g.mesh_lru.len())
            + g.mesh_bytes
            + hashmap_heap_bytes::<Want, (Arc<cav_core::voxel::coarse::CoarseBrick>, u64)>(
                g.bricks.capacity(),
            )
            + btreemap_heap_bytes::<u64, Want>(g.lru_top.len() + g.lru_fine.len() + g.lru_mid.len())
            + hashset_heap_bytes::<Want>(g.empty_bricks.capacity())
            + g.brick_bytes
            + hashmap_heap_bytes::<Want, (f32, Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>, u64)>(
                g.parent_surfaces.capacity(),
            )
            + btreemap_heap_bytes::<u64, Want>(g.parent_lru.len())
            + hashset_heap_bytes::<Want>(g.empty_parents.capacity())
            + g.parent_bytes
    }

    fn deposit_chunk(&self, key: ChunkKey, val: Option<Arc<ChunkCells>>) {
        let total = self.max_bytes.load(std::sync::atomic::Ordering::Relaxed);
        let mut g = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        g.store_chunk(key, val, total);
    }

    fn get_or_build_chunk(&self, world: &World, key: ChunkKey) -> Result<Option<Arc<ChunkCells>>, String> {
        {
            let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if guard.empty_chunks.contains(&key) {
                    return Ok(None);
                }
                if let Some(found) = guard.touch_chunk(key) {
                    return Ok(Some(found));
                }
                if !guard.in_flight_chunks.contains(&key) {
                    guard.in_flight_chunks.insert(key);
                    break;
                }
                guard = self.cvar.wait(guard).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        struct ChunkFlightGuard<'a>(&'a SharedCoarseMemo, ChunkKey);
        impl Drop for ChunkFlightGuard<'_> {
            fn drop(&mut self) {
                let mut g = self.0.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                g.in_flight_chunks.remove(&self.1);
                self.0.cvar.notify_all();
            }
        }
        let _flight = ChunkFlightGuard(self, key);
        let built = world.chunk(key)?.map(|c| Arc::new(ChunkCells::of(&c)));
        let total = self.max_bytes.load(std::sync::atomic::Ordering::Relaxed);
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.store_chunk(key, built.clone(), total);
        Ok(built)
    }

    fn deposit_brick(&self, node: Want, val: Option<Arc<cav_core::voxel::coarse::CoarseBrick>>) {
        // Only deposit empty or `exact == true` bricks (`B1`, `I1`, `I5`): when `LiveCut` evaluates a
        // high-level node (`L5+`) and exhausts `COARSE_CHUNK_BUDGET`, `source::build` caches sampled
        // (`exact == false`, `error == 0`) lower-level sub-bricks that would disagree with exact
        // neighbours across `1:1` faces and lose `E(P)`. Exact bricks are budget-independent (`I5`).
        if val.as_ref().is_some_and(|b| !b.exact) {
            return;
        }
        let total = self.max_bytes.load(std::sync::atomic::Ordering::Relaxed);
        let mut g = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        g.store_brick(node, val, total);
    }

    fn get_brick(
        &self,
        world: &World,
        level: u8,
        key: ChunkKey,
    ) -> Result<Option<Arc<cav_core::voxel::coarse::CoarseBrick>>, String> {
        Ok(self.get_brick_inner(world, level, key, true)?.brick)
    }

    fn get_brick_outcome(
        &self,
        world: &World,
        level: u8,
        key: ChunkKey,
    ) -> Result<cav_core::voxel::coarse::BuildOutcome, String> {
        self.get_brick_inner(world, level, key, true)
    }

    fn get_brick_inner(
        &self,
        world: &World,
        level: u8,
        key: ChunkKey,
        dedupe_in_flight: bool,
    ) -> Result<cav_core::voxel::coarse::BuildOutcome, String> {
        if !world.reaches_brick(level, key) {
            return Ok(cav_core::voxel::coarse::BuildOutcome { brick: None, exact: true });
        }
        let mut local_cache = cav_core::voxel::coarse::CoarseCache::new();
        if dedupe_in_flight {
            let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if guard.empty_bricks.contains(&(level, key)) {
                    return Ok(cav_core::voxel::coarse::BuildOutcome { brick: None, exact: true });
                }
                if let Some(found) = guard.touch_brick((level, key)) {
                    let exact = found.exact;
                    return Ok(cav_core::voxel::coarse::BuildOutcome { brick: Some(found), exact });
                }
                if !guard.in_flight_bricks.contains(&(level, key)) {
                    guard.in_flight_bricks.insert((level, key));
                    if level == 2 {
                        // An `L2` brick spans at most `4^3 = 64 <= COARSE_CHUNK_BUDGET (320)` chunks,
                        // so seeding already-cached `L1` children is unconditionally exact (`I5`).
                        guard.seed_l2_children(key, &mut local_cache);
                    }
                    break;
                }
                guard = self.cvar.wait(guard).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        struct FlightGuard<'a>(&'a SharedCoarseMemo, Want, bool);
        impl Drop for FlightGuard<'_> {
            fn drop(&mut self) {
                if self.2 {
                    let mut g = self.0.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                    g.in_flight_bricks.remove(&self.1);
                    self.0.cvar.notify_all();
                }
            }
        }
        let _flight = FlightGuard(self, (level, key), dedupe_in_flight);
        #[cfg(test)]
        self.brick_builds.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let built = if world.base.is_none() {
            struct MemoCoarseSource<'a> {
                world: &'a World,
                inner: cav_sim::world::coarse::CoarseWorld<'a>,
                memo: &'a SharedCoarseMemo,
            }
            impl cav_core::voxel::coarse::CoarseSource for MemoCoarseSource<'_> {
                fn grid(&self) -> &cav_core::voxel::world::WorldGrid {
                    &self.world.grid
                }
                fn densities(&self) -> &[f64] {
                    &self.world.densities
                }
                fn colours(&self) -> &[[u8; 3]] {
                    &self.world.colours
                }
                fn probe(&self, level: u8, key: ChunkKey) -> cav_core::voxel::coarse::Probe {
                    self.inner.probe(level, key)
                }
                fn chunk(
                    &self,
                    key: ChunkKey,
                ) -> Result<Option<cav_core::voxel::coarse::CoarseBrick>, String> {
                    Ok(self.memo.get_or_build_chunk(self.world, key)?.as_deref().map(|c| {
                        cav_core::voxel::coarse::CoarseBrick::of_chunk_cells(
                            c,
                            &self.world.grid,
                            &self.world.densities,
                        )
                    }))
                }
                fn chunks_batch(
                    &self,
                    keys: &[ChunkKey],
                ) -> Result<Vec<Option<cav_core::voxel::coarse::CoarseBrick>>, String> {
                    keys.iter().map(|&k| self.chunk(k)).collect()
                }
                fn sample(&self, level: u8, key: ChunkKey) -> Option<cav_core::voxel::coarse::CoarseBrick> {
                    self.inner.sample(level, key)
                }
            }
            let source = MemoCoarseSource {
                world,
                inner: cav_sim::world::coarse::CoarseWorld::new(world),
                memo: self,
            };
            world.coarse_brick_with_source_status(&source, level, key, &mut local_cache)
        } else {
            world.coarse_brick_status(level, key, &mut local_cache)
        };
        if let Ok(ref outcome) = built {
            let total = self.max_bytes.load(std::sync::atomic::Ordering::Relaxed);
            let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            // Only forward `L1` children built for `level == 2` (`seed_l2_children`), preventing
            // `L3+` requests from dumping dozens of sub-bricks (`~35 MiB` each) and evicting
            // warm parent/neighbour bricks from the fixed byte budget.
            if level == 2 {
                for (&k, v) in local_cache.range((1u8, ChunkKey::new(i64::MIN, i64::MIN, i64::MIN))..) {
                    if k.0 == 1 && k != (level, key) && v.as_ref().is_none_or(|b| b.exact) {
                        guard.store_brick(k, v.clone(), total);
                    }
                }
            }
            if outcome.brick.is_some() || outcome.exact {
                guard.store_brick((level, key), outcome.brick.clone(), total);
            }
        }
        built
    }

    fn get_parent_surface(
        &self,
        world: &World,
        p_level: u8,
        pk: ChunkKey,
        mesher: &mut cav_core::voxel::coarse::mesh::Mesher,
    ) -> Result<Option<(f32, Arc<cav_core::voxel::coarse::mesh::SurfaceMesh>)>, String> {
        if !world.reaches_brick(p_level, pk) {
            return Ok(None);
        }
        {
            let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if guard.empty_parents.contains(&(p_level, pk)) {
                    return Ok(None);
                }
                if let Some(found) = guard.touch_parent((p_level, pk)) {
                    return Ok(Some(found));
                }
                if !guard.in_flight_parents.contains(&(p_level, pk)) {
                    guard.in_flight_parents.insert((p_level, pk));
                    break;
                }
                guard = self.cvar.wait(guard).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        struct FlightGuard<'a>(&'a SharedCoarseMemo, Want);
        impl Drop for FlightGuard<'_> {
            fn drop(&mut self) {
                let mut g = self.0.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                g.in_flight_parents.remove(&self.1);
                self.0.cvar.notify_all();
            }
        }
        let _flight = FlightGuard(self, (p_level, pk));
        let built = world
            .build_unlinked_surface_with(p_level, pk, mesher, &mut |lvl, k| {
                if world.base.is_none() && p_level == 2 && k != pk {
                    self.get_brick_for_mesh(world, lvl, k)
                } else {
                    self.get_brick(world, lvl, k)
                }
            })?
            .map(|(pb, sm)| (world.parent_error_cells(p_level - 1, &pb), Arc::new(sm)));
        let total = self.max_bytes.load(std::sync::atomic::Ordering::Relaxed);
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.store_parent((p_level, pk), built.clone(), total);
        Ok(built)
    }

    fn get_brick_for_mesh(
        &self,
        world: &World,
        level: u8,
        key: ChunkKey,
    ) -> Result<Option<Arc<cav_core::voxel::coarse::CoarseBrick>>, String> {
        if level > 2 || world.base.is_some() {
            return self.get_brick(world, level, key);
        }
        if !world.reaches_brick(level, key) {
            return Ok(None);
        }
        {
            let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            loop {
                if guard.empty_bricks.contains(&(level, key)) {
                    return Ok(None);
                }
                if let Some(found) = guard.touch_brick((level, key)) {
                    return Ok(Some(found));
                }
                if let Some(found) = guard.touch_mesh_brick((level, key)) {
                    return Ok(Some(found));
                }
                if !guard.in_flight_mesh.contains(&(level, key)) {
                    guard.in_flight_mesh.insert((level, key));
                    break;
                }
                guard = self.cvar.wait(guard).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        }
        struct MeshFlightGuard<'a>(&'a SharedCoarseMemo, Want);
        impl Drop for MeshFlightGuard<'_> {
            fn drop(&mut self) {
                let mut g = self.0.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                g.in_flight_mesh.remove(&self.1);
                self.0.cvar.notify_all();
            }
        }
        let _flight = MeshFlightGuard(self, (level, key));
        use cav_core::voxel::coarse::{CoarseBrick, CoarseSource, L0MeshInput, Probe};
        let cw = cav_sim::world::coarse::CoarseWorld::new(world);
        let built = match cw.probe(level, key) {
            Probe::Empty => None,
            Probe::Full(m) => {
                let density = world.densities.get(usize::from(m)).copied().unwrap_or(0.0);
                Some(Arc::new(CoarseBrick::uniform(level, key, &world.grid, m, density)))
            }
            Probe::Mixed if level == 1 => {
                let mut cell_arcs: [Option<Arc<ChunkCells>>; 8] = Default::default();
                let mut full_mat: [Option<u8>; 8] = [None; 8];
                for octant in 0..8usize {
                    let ck = ChunkKey::new(
                        2 * key.x + (octant as i64 & 1),
                        2 * key.y + ((octant as i64 >> 1) & 1),
                        2 * key.z + ((octant as i64 >> 2) & 1),
                    );
                    match cw.probe(0, ck) {
                        Probe::Empty => {}
                        Probe::Full(m) => full_mat[octant] = Some(m),
                        Probe::Mixed => cell_arcs[octant] = self.get_or_build_chunk(world, ck)?,
                    }
                }
                let inputs: [L0MeshInput<'_>; 8] = std::array::from_fn(|o| {
                    if let Some(m) = full_mat[o] {
                        let density = world.densities.get(usize::from(m)).copied().unwrap_or(0.0);
                        L0MeshInput::Full { material: m, density }
                    } else if let Some(ref arc) = cell_arcs[o] {
                        L0MeshInput::Cells(arc.as_ref())
                    } else {
                        L0MeshInput::Empty
                    }
                });
                CoarseBrick::of_children_fields_from_l0(key, &inputs, &world.grid, &world.densities)
                    .map(Arc::new)
            }
            Probe::Mixed => {
                let mut children: [Option<Arc<CoarseBrick>>; 8] = Default::default();
                for (octant, child) in children.iter_mut().enumerate() {
                    let ck = ChunkKey::new(
                        2 * key.x + (octant as i64 & 1),
                        2 * key.y + ((octant as i64 >> 1) & 1),
                        2 * key.z + ((octant as i64 >> 2) & 1),
                    );
                    *child = self.get_brick_for_mesh(world, 1, ck)?;
                }
                let refs: [Option<&CoarseBrick>; 8] = std::array::from_fn(|o| children[o].as_deref());
                CoarseBrick::of_children_fields_only(level, key, &refs).map(Arc::new)
            }
        };
        let total = self.max_bytes.load(std::sync::atomic::Ordering::Relaxed);
        let mut guard = self.inner.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.store_mesh_brick((level, key), built.clone(), total);
        Ok(built)
    }

    fn build_linked_surface(
        &self,
        world: &World,
        level: u8,
        key: ChunkKey,
        surface_min_level: u8,
    ) -> Result<
        Option<(Arc<cav_core::voxel::coarse::CoarseBrick>, cav_core::voxel::coarse::mesh::SurfaceMesh)>,
        String,
    > {
        let top_level = cav_sim::world::cut::WorldCut::new(world)
            .map_or(0, |w| cav_sim::world::cut::CutSource::top_level(&w));
        let mut fetch_brick = |lvl: u8, k: ChunkKey| {
            if world.base.is_none() && lvl <= 2 {
                self.get_brick_for_mesh(world, lvl, k)
            } else {
                self.get_brick(world, lvl, k)
            }
        };
        SURFACE_MESHER.with(|mesher| {
            world.build_linked_surface_with_skirts(
                level,
                key,
                top_level,
                level == surface_min_level,
                &mut mesher.borrow_mut(),
                &mut fetch_brick,
                &mut |p_level, pk, m, _fb| self.get_parent_surface(world, p_level, pk, m),
            )
        })
    }
}

impl std::fmt::Debug for Streaming {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Streaming")
            .field("chunks", &self.frame.chunks.len())
            .field("bricks", &self.frame.bricks.len())
            .field("queue", &self.queue.len())
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

static NEXT_FRAME_REVISION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn next_frame_revision() -> u64 {
    loop {
        let rev = NEXT_FRAME_REVISION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if rev != 0 {
            return rev;
        }
    }
}

impl Streaming {
    /// A streaming held to `caps`, each at most its constant ([`MAX_RESIDENT`],
    /// [`MAX_RESIDENT_BYTES`]): for tests that reach the caps with a small scene. The engine's
    /// own is [`Streaming::default`]. Must not be used to raise a cap.
    #[must_use]
    pub fn with_caps(caps: Caps) -> Self {
        let caps =
            Caps { resident: caps.resident.min(MAX_RESIDENT), bytes: caps.bytes.min(MAX_RESIDENT_BYTES) };
        Self { caps, ..Self::default() }
    }

    fn bump_frame_revision(&mut self) {
        self.frame.revision = next_frame_revision();
        self.frame.empty_l0_journal.tracked_rev = self.frame.revision;
        self.frame.empty_l0_journal.tracked_len = self.frame.empty.len();
    }

    /// The caps it holds itself to.
    #[must_use]
    pub fn caps(&self) -> Caps {
        self.caps
    }

    /// Minimum coarse LOD level (`>= 1`) that builds smooth Dual Contouring `SurfaceMesh`es.
    #[must_use]
    pub const fn surface_min_level(&self) -> u8 {
        self.surface_min_level.0
    }

    /// Sets the minimum coarse LOD level (`>= 1`) that builds smooth Dual Contouring
    /// `SurfaceMesh`es (`L1..level-1` build blocky `Brick`s only), evicting stale coarse
    /// bricks/surfaces so mid-session toggles rebuild cleanly.
    pub fn set_surface_min_level(&mut self, level: u8) {
        let clamped = SurfaceMinLevel(level.max(1));
        if self.surface_min_level != clamped {
            self.surface_min_level = clamped;
            self.frame.surface_min_level = clamped.0;
            self.bump_frame_revision();
            self.maker = None;
            self.asked.clear();
            self.full = false;
            self.cut_wants_dirty = true;
            self.refused.clear();
            let keep_l0: HashSet<Want> = self.frame.chunks.keys().map(|&k| (0, k)).collect();
            self.retain_resident(&keep_l0);
            self.queue.retain(|w| w.0 == 0);
            self.frame.waiting.retain(|w| w.0 == 0);
            self.frame.pending = self.queue.len();
            self.keep.retain(|w| w.0 == 0);
        }
    }

    /// Reads and writes chunks through the region files under `folder` from now on (natively;
    /// in a page, nothing). `None` for no cache.
    pub fn set_cache(&mut self, folder: Option<std::path::PathBuf>) {
        self.maker.take();
        self.cache = folder.map(|f| Arc::new(std::sync::Mutex::new(Cache::new(f))));
    }

    /// Cumulative region-write report of the streaming cache (`0` when no cache is configured).
    #[must_use]
    pub fn cache_report(&self) -> SaveReport {
        self.cache.as_ref().and_then(|c| c.lock().ok().map(|c| c.report())).unwrap_or_default()
    }

    /// Flushes all queued background region writes of the streaming cache to disk and returns the
    /// cumulative [`SaveReport`].
    pub fn flush_cache(&mut self) -> SaveReport {
        let Some(Ok(mut cache)) = self.cache.as_ref().map(|c| c.lock()) else {
            return SaveReport::default();
        };
        let report = cache.flush();
        self.notes.extend(cache.note());
        report
    }

    /// The resident world, when the scene has one.
    #[must_use]
    pub fn frame(&self) -> Option<&WorldFrame> {
        self.world.as_ref().map(|_| &self.frame)
    }

    /// The world made ready to voxelise and its hash, when streaming has built it.
    #[must_use]
    pub fn world(&self) -> Option<(u64, &Arc<World>)> {
        self.world.as_ref().map(|(h, w)| (*h, w))
    }

    /// Cached approximate finest cell count of the active world (`World::cells`), computed once on
    /// world load so UI inspector panels never reconstruct `World::new` on steady frames.
    #[must_use]
    pub const fn world_cells(&self) -> Option<f64> {
        self.world_cells
    }

    /// What streaming knows of level-0 chunk `key` for a world of `hash` (TASK-S25-33): its
    /// resident cells, that it was voxelised empty, or [`cav_core::voxel::ray::ChunkLookup::Missing`]
    /// when `key` is not resident (or streaming holds another world).
    #[must_use]
    pub fn chunk_lookup(&self, hash: u64, key: ChunkKey) -> cav_core::voxel::ray::ChunkLookup<'_> {
        use cav_core::voxel::ray::ChunkLookup;
        if self.world.as_ref().is_none_or(|(h, _)| *h != hash) || self.frame.world != hash {
            return ChunkLookup::Missing;
        }
        if let Some(cells) = self.frame.chunks.get(&key) {
            ChunkLookup::Occupied(cells)
        } else if self.frame.empty.contains(&(0, key)) {
            ChunkLookup::Empty
        } else {
            ChunkLookup::Missing
        }
    }

    /// What streaming has said since it was last asked; taken once.
    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }

    /// What the cuts have learnt of the world ([`CutMemory`]), to hand to a run of the same world
    /// ([`Self::recall_cut`]): the gpu flight tests fly one world many times and settle it once.
    #[must_use]
    pub fn cut_memory(&self) -> Option<CutMemory> {
        self.cuts.remember()
    }

    /// Adopts what another run of **this world** learnt, then asks again on the next
    /// [`Self::refresh`] (call it after the first, which gives the cuts their world).
    pub fn recall_cut(&mut self, memory: &CutMemory) {
        self.cuts.recall(memory);
        self.cut_wants_dirty = true;
    }

    /// How many are waiting to be made, and how many nodes of the cameras' cuts are drawn only
    /// because their error is not made yet (`TASK-S25-63`).
    #[must_use]
    pub fn pending(&self) -> usize {
        self.queue.len() + self.in_flight().len() + self.cuts.provisional() as usize
    }

    /// Pane `pane`'s cut: the nodes its camera wants drawn of the world, `(level, key)`
    /// (`cav_sim::world::cut`, a partition of the world's matter); `None` for a pane that takes
    /// none (a LOD view's, a scene with no world, [`Self::use_cut`] off).
    #[must_use]
    pub fn cut_list(&self, pane: usize) -> Option<&[Entry]> {
        self.cuts.list(pane)
    }

    /// Pane `pane`'s streaming-side [`cav_sim::world::handover::Handover::drawn`] partition, or
    /// `None` when the pane takes no cut (`TASK-S25-64`).
    #[must_use]
    pub fn handover_drawn(&self, pane: usize) -> Option<Vec<Entry>> {
        self.cuts.handover_drawn(pane)
    }

    /// Pane `pane`'s [`cav_sim::world::lod_view::CutHandover`] payload for the renderer's own
    /// [`cav_sim::world::handover::Handover`], or `None` when the pane takes no cut (`TASK-S25-64`).
    #[must_use]
    pub fn cut_handover(&self, pane: usize) -> Option<cav_sim::world::lod_view::CutHandover> {
        self.cuts.handover_frame(pane)
    }

    /// Stamp identifying `pane`'s current `cut_list` / `cut_handover` payload, or `None` when none.
    #[must_use]
    pub fn cut_stamp(&self, pane: usize) -> Option<(u64, u64, usize)> {
        self.cuts.cut_stamp(pane)
    }

    /// Updates `dst_cut` and `dst_handover` in place for `pane`, reusing existing `Vec` heap
    /// capacities across cut refreshes.
    pub fn sync_cut_handover_into(
        &self,
        pane: usize,
        dst_cut: &mut Option<Vec<Entry>>,
        dst_handover: &mut Option<cav_sim::world::lod_view::CutHandover>,
    ) {
        self.cuts.handover_frame_into(pane, dst_cut, dst_handover);
    }

    /// Whether `prev`'s `CutTree` snapshot still matches `pane`'s active `LiveCut` (`Arc::ptr_eq`).
    #[must_use]
    pub fn cut_tree_matches(&self, pane: usize, prev: &cav_sim::world::lod_view::CutHandover) -> bool {
        self.cuts.cut_tree_matches(pane, prev)
    }

    /// Rule switches of the cameras' cuts ([`cav_sim::world::cut::CutOptions`]).
    #[must_use]
    pub const fn cut_options(&self) -> cav_sim::world::cut::CutOptions {
        self.cuts.options
    }

    /// Mutable rule switches of the cameras' cuts (for test control arms: e.g. hysteresis off).
    pub const fn cut_options_mut(&mut self) -> &mut cav_sim::world::cut::CutOptions {
        self.cut_wants_dirty = true;
        &mut self.cuts.options
    }

    /// Rule switches of the streaming-side [`cav_sim::world::handover::Handover`].
    #[must_use]
    pub const fn handover_options(&self) -> cav_sim::world::handover::HandoverOptions {
        self.cuts.handover_options
    }

    /// Mutable rule switches of the streaming-side [`cav_sim::world::handover::Handover`] (for test
    /// control arms: e.g. non-atomic refine or impatient handover).
    pub const fn handover_options_mut(&mut self) -> &mut cav_sim::world::handover::HandoverOptions {
        self.cut_wants_dirty = true;
        &mut self.cuts.handover_options
    }

    /// The largest `τ_eff` over the cameras' cuts, thousandths of a pixel, and whether a node
    /// budget set a cut (`cav_sim::world::cut::Cut::tau_eff_milli`).
    #[must_use]
    pub fn cut_tau_eff(&self) -> (u64, bool) {
        self.cuts.tau_eff_milli()
    }

    /// `(tau_milli, tau_eff_milli, tau_app_eff_milli, limited)` across active camera panes (`§10.7`).
    #[must_use]
    pub fn cut_tau_detail(&self) -> (u64, u64, u64, bool) {
        self.cuts.tau_detail()
    }

    /// Overrides the per-pane cut node budget (`<= MAX_CUT_NODES`) for budget-degrade tests.
    pub fn set_cut_budget(&mut self, budget: u64) {
        self.cuts.budget = budget.min(cav_sim::world::live_cut::MAX_CUT_NODES);
    }

    /// Overrides the soft resident world byte budget (defaults to [`cuts::WORLD_RESIDENT_BUDGET_BYTES`]).
    pub fn set_cut_byte_budget(&mut self, bytes: usize) {
        self.cuts.byte_budget = bytes;
    }

    /// Whether a step changed a cut or handover since this was last asked (taken once): the cameras
    /// want something else now, so [`Self::refresh_with`] or `refresh_lods` must be asked again.
    pub fn take_cut_dirty(&mut self) -> bool {
        std::mem::take(&mut self.cut_dirty)
    }

    /// Bytes resident.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Estimated total resident world bytes across `Streaming` CPU caches (`self.bytes()`) and
    /// active GPU geometry arenas (`SurfaceArena` + `QuadArena`), matching `LT-9`'s `60 MiB` bound.
    #[must_use]
    pub const fn resident_world_bytes_estimate(&self) -> usize {
        self.bytes + self.gpu_surf_bytes + self.gpu_chunk_bytes + self.gpu_fallback_brick_bytes
    }

    #[cfg(test)]
    pub(crate) fn resident_world_bytes_estimate_slow(&self) -> usize {
        let gpu_surf: usize = self.frame.surfaces.values().map(|s| s.gpu_arena_bytes()).sum();
        let gpu_chunks: usize = self.frame.chunks.values().map(|c| c.bytes() / 4).sum();
        let gpu_fallback_bricks: usize = self
            .frame
            .bricks
            .iter()
            .filter(|(k, _)| !self.frame.surfaces.contains_key(*k))
            .map(|(_, b)| b.bytes() / 4)
            .sum();
        self.bytes + gpu_surf + gpu_chunks + gpu_fallback_bricks
    }

    /// Total heap bytes currently held by this `Streaming` instance (`frame`, `world`, `cuts`,
    /// `queue`, `non_cut_wants`, `keep`, `notes`, `asked`).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_prof::memory::hashset_heap_bytes;
        let world_bytes =
            self.world.as_ref().map_or(0, |(_, w)| 16 + size_of::<World>() + w.resident_bytes());
        let notes_bytes = self.notes.capacity() * size_of::<String>()
            + self.notes.iter().map(String::capacity).sum::<usize>();
        let memo_bytes = self.coarse_memo.resident_bytes();
        world_bytes
            + self.frame.resident_bytes()
            + self.cuts.resident_bytes()
            + memo_bytes
            + self.queue.capacity() * size_of::<Want>()
            + self.non_cut_wants.capacity() * size_of::<(Want, f64)>()
            + hashset_heap_bytes::<Want>(self.keep.capacity())
            + notes_bytes
            + self.asked.capacity() * size_of::<u64>()
    }

    /// Reports resident streaming bytes against `self.caps.bytes` (`PR-M4` single source of truth)
    /// into `ledger` under `"streaming"`, plus `"region_cache"` if a folder cache is attached.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("streaming", self.resident_bytes() as u64, Some(self.caps.bytes as u64));
        if let Some(Ok(cache)) = self.cache.as_ref().map(|c| c.lock()) {
            cache.memory(ledger);
        }
    }

    /// Works out what `spec`'s panes (`views`, those whose `contents` are the scene) and towers
    /// want, drops what is resident and no longer wanted, and queues the rest nearest first.
    pub fn refresh(&mut self, spec: &SceneSpec, views: &[ViewSpec], contents: &[PaneContent]) {
        self.refresh_with(spec, views, contents, &[]);
    }

    /// [`Self::refresh`], with the draw list of each pane that draws the world by a tower's or
    /// towers' cut (`lists[pane]`, `cav_sim::world::lod_view`): those chunks and bricks are wanted
    /// too, in the order of their distance from the pane's camera in their own level's sides.
    pub fn refresh_with(
        &mut self,
        spec: &SceneSpec,
        views: &[ViewSpec],
        contents: &[PaneContent],
        lists: &[Option<&[(u8, ChunkKey)]>],
    ) {
        self.refresh_with_rev(spec, None, views, contents, lists);
    }

    /// [`Self::refresh_with`], skipping `world_spec.hash()` when `spec_rev` is unchanged.
    pub(crate) fn refresh_with_rev(
        &mut self,
        spec: &SceneSpec,
        spec_rev: Option<u64>,
        views: &[ViewSpec],
        contents: &[PaneContent],
        lists: &[Option<&[(u8, ChunkKey)]>],
    ) {
        let preserved_cuts = || {
            let mut c = cuts::PaneCuts::default();
            c.options = self.cuts.options;
            c.handover_options = self.cuts.handover_options;
            c.budget = self.cuts.budget;
            c.byte_budget = self.cuts.byte_budget;
            c
        };
        let Some(world_spec) = &spec.world else {
            self.maker.take();
            let background = self.background;
            let use_cut = self.use_cut;
            let cuts = preserved_cuts();
            *self = Self {
                cache: self.cache.take(),
                caps: self.caps,
                background,
                use_cut,
                surface_min_level: self.surface_min_level,
                cuts,
                ..Self::default()
            };
            self.bump_frame_revision();
            return;
        };
        let (hash, wire_key) = match (spec_rev, self.cached_world_hash, self.cached_wire_key) {
            (Some(rev), Some((prev_rev, h)), Some((prev_wrev, wk)))
                if rev == prev_rev && rev == prev_wrev =>
            {
                (h, wk)
            }
            _ => {
                let h = world_spec.hash();
                let wk = wire::spec_cache_key(world_spec);
                self.cached_world_hash = spec_rev.map(|rev| (rev, h));
                self.cached_wire_key = spec_rev.map(|rev| (rev, wk));
                (h, wk)
            }
        };
        let mut world_reset = false;
        if self.world.as_ref().is_none_or(|(h, _)| *h != hash) {
            world_reset = true;
            self.maker.take();
            let cache = self.cache.take();
            let cuts = preserved_cuts();
            *self = Self {
                cache,
                caps: self.caps,
                background: self.background,
                use_cut: self.use_cut,
                surface_min_level: self.surface_min_level,
                #[cfg(test)]
                disable_cut_sink: self.disable_cut_sink,
                cuts,
                cached_world_hash: self.cached_world_hash,
                cached_wire_key: self.cached_wire_key,
                wire_key,
                ..Self::default()
            };
            self.bump_frame_revision();
            let built = Arc::new(World::new(world_spec));
            self.world_extent = built.extent();
            self.world_cells = Some(built.cells(world_spec));
            if wire::remote().is_some() {
                wire::hold_world(wire_key, world_spec);
            }
            self.world = Some((hash, built));
        } else if self.wire_key != wire_key {
            // `WorldSpec::hash()` stayed identical while visual/base fields (`glow`, `colour`,
            // `colour_rules`, `base`) changed: refresh `Arc<World>` and worker key without
            // discarding disk-cached resident chunks.
            self.wire_key = wire_key;
            self.refused.clear();
            self.cut_refused.clear();
            let built = Arc::new(World::new(world_spec));
            self.world_cells = Some(built.cells(world_spec));
            if wire::remote().is_some() {
                wire::hold_world(wire_key, world_spec);
            }
            self.world = Some((hash, built));
        }
        let Some((_, world)) = &self.world else { return };
        let world = Arc::clone(world);
        let Some(extent) = self.world_extent else {
            self.bytes = 0;
            self.gpu_surf_bytes = 0;
            self.gpu_chunk_bytes = 0;
            self.gpu_fallback_brick_bytes = 0;
            let rev = next_frame_revision();
            self.frame = WorldFrame {
                grid: Some(world.grid),
                world: hash,
                surface_min_level: self.surface_min_level.0,
                revision: rev,
                empty_l0_journal: cav_sim::world::clipmap::EmptyL0Journal {
                    tracked_rev: rev,
                    tracked_len: 0,
                    epoch: 0,
                    entries: Arc::new(Vec::new()),
                },
                ..WorldFrame::default()
            };
            return;
        };
        let grid = world.grid;
        let n = ring(world_spec.lod.error_px);
        self.update_memo_budget();
        // Every scene pane keeps its camera cut + handover warm (`TASK-S25-63`, `TASK-S25-64`, `E6`)
        // even while temporarily viewing a tower's `LodView`, unless the clipmap control is asked for.
        let cut_changed = if !self.use_cut {
            let mut c = cuts::PaneCuts::default();
            c.options = self.cuts.options;
            c.handover_options = self.cuts.handover_options;
            c.budget = self.cuts.budget;
            c.byte_budget = self.cuts.byte_budget;
            self.cuts = c;
            false
        } else {
            self.attach_cut_sink();
            self.cuts.set_resident_bytes(self.resident_world_bytes_estimate());
            self.cuts.refresh(&world, world_spec.lod.cut_tau_px(), views, contents, |_| true)
        };
        self.cut_dirty |= cut_changed;
        self.cut_wants_dirty |= cut_changed;
        // Every non-cut scene pane, and the levels enough for the farthest of them to see the whole
        // world (kept resident even during a temporary tower `LodView` switch: `E6`).
        let centres: Vec<Vec3> = views
            .iter()
            .zip(contents)
            .enumerate()
            .filter(|(pane, (_, c))| **c == PaneContent::Scene && self.cuts.list(*pane).is_none())
            .map(|(_, (v, _))| lod_centre(v))
            .collect();
        let count = centres.iter().map(|c| level_count_with(&grid, &extent, *c, n, true)).max().unwrap_or(1);
        // The same boxes, cuts and towers as last time: nothing to do (a camera moving inside its
        // chunk, or a command that is not about the world).
        let hash_entry = |(l, k): &(u8, ChunkKey)| {
            (u64::from(*l) << 56)
                ^ ((k.x as u64 & 0xf_ffff) << 36)
                ^ ((k.y as u64 & 0xf_ffff) << 16)
                ^ (k.z as u64 & 0xffff)
        };
        let mut asked = std::mem::take(&mut self.asked_scratch);
        asked.clear();
        asked.extend([hash, wire_key, n as u64, u64::from(count), u64::from(self.use_cut)]);
        for centre in &centres {
            for level in levels(&grid, *centre, n, count) {
                asked.extend(level.lo.iter().map(|v| *v as u64));
            }
        }
        for (n_t, tower) in spec.array.towers.iter().enumerate() {
            asked.extend(tower.position.map(f64::to_bits));
            asked.push(spec.array.instrument_of(n_t).tower_height.to_bits());
        }
        asked.push(world_spec.stream.tower_radius.to_bits());
        for list in lists.iter().flatten() {
            asked.push(list.len() as u64);
            asked.extend(list.iter().map(hash_entry));
        }
        for pane in 0..views.len() {
            if let Some(cut) = self.cuts.list(pane) {
                asked.push(cut.len() as u64);
                asked.extend(cut.iter().map(hash_entry));
            }
            if let Some(needed) = self.cuts.needed(pane) {
                asked.push(needed.len() as u64);
                asked.extend(needed.iter().map(hash_entry));
            }
        }
        if !cut_changed && asked == self.asked {
            self.asked_scratch = asked;
            return;
        }
        cav_prof::span!(L1, "stream.refresh");
        std::mem::swap(&mut self.asked, &mut asked);
        self.asked_scratch = asked;
        let mut non_cut: BTreeMap<Want, f64> = BTreeMap::new();
        let mut want = |what: Want, distance: f64| {
            let entry = non_cut.entry(what).or_insert(distance);
            *entry = entry.min(distance);
        };
        // Non-cut camera panes (`use_cut == false`): clipmap boxes, nearest first.
        for centre in &centres {
            for level in levels(&grid, *centre, n, count) {
                let range = grid.bricks_of(level.level, &extent);
                let side = grid.brick_side(level.level);
                // With the bricks of each hole's outer layers that the seams' cross-fade draws.
                for key in level.keys_with(range, n, true) {
                    let boxed = grid.brick_box(level.level, key);
                    if world.reaches(&boxed) {
                        want((level.level, key), (boxed.centre() - *centre).length() / side);
                    }
                }
            }
        }
        // The panes that draw an explicit tower LOD view (`lists[pane]`): its entries.
        for (pane, list) in lists.iter().enumerate() {
            let (Some(list), Some(view)) = (list, views.get(pane)) else { continue };
            let centre = lod_centre(view);
            for &(level, key) in *list {
                let boxed = grid.brick_box(level, key);
                if world.reaches(&boxed) {
                    want((level, key), (boxed.centre() - centre).length() / grid.brick_side(level));
                }
            }
        }
        let radius = world_spec.stream.tower_radius;
        for (n_t, tower) in spec.array.towers.iter().enumerate() {
            let base = Vec3::from_array(tower.position);
            let top = base + Vec3::new(0.0, 0.0, spec.array.instrument_of(n_t).tower_height);
            let reach = cav_core::voxel::Aabb::new(base, top).grown(radius);
            if !reach.overlaps(&extent) {
                continue;
            }
            let (lo, hi) = grid.bricks_of(0, &reach);
            // A tower's neighbourhood is a few metres: bounded by its radius over the chunk side.
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let key = ChunkKey::new(x, y, z);
                        if world.reaches(&grid.chunk_box(key)) {
                            // Wanted first of all: the instrument's neighbourhood.
                            want((0, key), 0.0);
                        }
                    }
                }
            }
        }
        self.non_cut_wants = non_cut.into_iter().collect();
        self.non_cut_wants.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        self.non_cut_wants_rev = self.non_cut_wants_rev.wrapping_add(1).max(1);

        self.full = false;
        self.frame.grid = Some(grid);
        let mut content_changed = world_reset || self.frame.revision == 0 || self.frame.world != hash;
        if self.frame.colours != world.colours {
            self.frame.colours.clone_from(&world.colours);
            content_changed = true;
        }
        if self.frame.glow != world.glow {
            self.frame.glow.clone_from(&world.glow);
            content_changed = true;
        }
        if self.frame.colour_rules != world.colour_rules {
            self.frame.colour_rules.clone_from(&world.colour_rules);
            content_changed = true;
        }
        if self.frame.surface_min_level != self.surface_min_level.0 {
            content_changed = true;
        }
        self.frame.ring = n;
        self.frame.levels = count;
        self.frame.surface_min_level = self.surface_min_level.0;
        self.frame.extent = Some(extent);
        self.frame.world = hash;
        if content_changed {
            self.bump_frame_revision();
        }

        if self.use_cut {
            self.sync_cut_wants(&world, true, false, true, true);
        } else {
            let mut wanted = self.non_cut_wants.clone();
            let most = self.caps.resident;
            if wanted.len() > most {
                // The towers' chunks are wanted at distance 0, so they are the last to go.
                self.notes.push(format!(
                    "the world's cameras and towers want {} chunks and bricks; the {most} that matter most are kept",
                    wanted.len()
                ));
                wanted.truncate(most);
            }
            let keep: HashSet<Want> = wanted.iter().map(|(w, _)| *w).collect();
            self.retain_resident(&keep);
            let in_flight = self.in_flight();
            self.queue = wanted
                .iter()
                .map(|(w, _)| *w)
                .filter(|w| {
                    !self.is_resident(w)
                        && !self.frame.empty.contains(w)
                        && !self.refused.contains(w)
                        && !in_flight.contains(w)
                })
                .collect();
            self.keep = keep;
            self.frame.waiting = self.queue.iter().copied().collect();
            self.frame.waiting.extend(in_flight.iter().filter(|w| self.keep.contains(w)));
            self.frame.pending = self.frame.waiting.len();
        }
        self.sample_gauges();
    }

    fn is_resident(&self, w: &Want) -> bool {
        if w.0 == 0 { self.frame.chunks.contains_key(&w.1) } else { self.frame.bricks.contains_key(w) }
    }

    /// Drops resident chunks and bricks not in `keep`, updating [`Self::bytes`].
    fn retain_resident(&mut self, keep: &HashSet<Want>) {
        let mut freed = 0usize;
        let mut freed_gpu_chunks = 0usize;
        let mut freed_gpu_bricks = 0usize;
        let mut freed_gpu_surfs = 0usize;
        let mut removed = false;
        if self.frame.chunks.keys().any(|key| !keep.contains(&(0, *key))) {
            Arc::make_mut(&mut self.frame.chunks).retain(|key, cells| {
                let stays = keep.contains(&(0, *key));
                if !stays {
                    freed += cells.bytes();
                    freed_gpu_chunks += cells.bytes() / 4;
                    removed = true;
                }
                stays
            });
        }
        if self.frame.bricks.keys().any(|want| !keep.contains(want)) {
            let surfaces = &self.frame.surfaces;
            Arc::make_mut(&mut self.frame.bricks).retain(|want, brick| {
                let stays = keep.contains(want);
                if !stays {
                    freed += brick.bytes();
                    if !surfaces.contains_key(want) {
                        freed_gpu_bricks += brick.bytes() / 4;
                    }
                    removed = true;
                }
                stays
            });
        }
        self.frame.surfaces.retain(|want, surface| {
            let stays = keep.contains(want);
            if !stays {
                freed += size_of::<cav_core::voxel::coarse::mesh::SurfaceMesh>() + surface.heap_bytes();
                freed_gpu_surfs += surface.gpu_arena_bytes();
                removed = true;
            }
            stays
        });
        self.bytes -= freed.min(self.bytes);
        self.gpu_chunk_bytes -= freed_gpu_chunks.min(self.gpu_chunk_bytes);
        self.gpu_fallback_brick_bytes -= freed_gpu_bricks.min(self.gpu_fallback_brick_bytes);
        self.gpu_surf_bytes -= freed_gpu_surfs.min(self.gpu_surf_bytes);
        if removed {
            self.bump_frame_revision();
        }
    }

    fn needs_sync_cut_wants(&self, check_gpu: bool, keep_settled_ancestors: bool) -> bool {
        self.cut_wants_dirty
            || self.last_sync_flags != Some((check_gpu, keep_settled_ancestors))
            || self.cuts.gpu_readiness_stamp() != self.seen_gpu_readiness
    }

    /// Steps each active cut pane's [`cav_sim::world::handover::Handover`] (`TASK-S25-64`):
    /// `Handover::drawn` stays resident (`distance = -1.0`, ahead of everything else) and
    /// `Step::waiting` drives [`Self::queue`] nearest first alongside [`Self::non_cut_wants`].
    fn sync_cut_wants(
        &mut self,
        world: &World,
        check_gpu: bool,
        keep_settled_ancestors: bool,
        emit_cap_note: bool,
        allow_defer_provisional: bool,
    ) {
        let skip_provisional =
            allow_defer_provisional && self.background && maker::available() && !maker::can_wait();
        self.sync_cut_wants_inner(world, check_gpu, keep_settled_ancestors, emit_cap_note, skip_provisional);
    }

    #[cfg(test)]
    pub(crate) fn bench_sync_cut_wants_once(&mut self, world: &World) -> usize {
        self.cut_wants_dirty = true;
        self.sync_cut_wants_inner(world, true, false, false, true);
        self.queue.len()
    }

    #[cfg(test)]
    pub(crate) fn bench_mark_cut_dirty(&mut self) {
        self.cut_dirty = true;
    }

    fn sync_cut_wants_inner(
        &mut self,
        world: &World,
        check_gpu: bool,
        keep_settled_ancestors: bool,
        emit_cap_note: bool,
        skip_provisional: bool,
    ) {
        self.cut_wants_dirty = false;
        self.seen_gpu_readiness = self.cuts.gpu_readiness_stamp();
        self.last_sync_flags = Some((check_gpu, keep_settled_ancestors));
        let grid = world.grid;
        let handover_changed = {
            let chunks = &self.frame.chunks;
            let bricks = &self.frame.bricks;
            let empty = &self.frame.empty;
            let cpu_rev = self.frame.revision;
            self.cuts.step_handover_with_state(
                check_gpu,
                Some(cpu_rev),
                |w| empty.contains(&w),
                |w| if w.0 == 0 { chunks.contains_key(&w.1) } else { bricks.contains_key(&w) },
            )
        };
        self.cut_dirty |= handover_changed;

        let mut scratch = std::mem::take(&mut self.sync_scratch);
        scratch.scratch_pane_stamps.clear();
        let mut pane = 0;
        while let Some(stamps) = self.cuts.pane_stamps(pane) {
            scratch.scratch_pane_stamps.push(stamps);
            pane += 1;
        }
        let most = self.caps.resident;
        let world_hash = self.world.as_ref().map_or(0, |(h, _)| *h);
        let wanted_key = (self.non_cut_wants_rev, most, world_hash);
        if scratch.cached_wanted_key == Some(wanted_key)
            && scratch.cached_pane_stamps == scratch.scratch_pane_stamps
        {
            if emit_cap_note && scratch.wanted_untruncated_len > most {
                self.notes.push(format!(
                    "the world's cameras and towers want {} chunks and bricks; the {most} that matter most are kept",
                    scratch.wanted_untruncated_len
                ));
            }
            scratch.keep.clone_from(&scratch.base_keep);
        } else {
            scratch.wanted_map.clear();
            for &(w, d) in &self.non_cut_wants {
                let entry = scratch.wanted_map.entry(w).or_insert(d);
                *entry = entry.min(d);
            }
            {
                fn cached_reaches(
                    cache: &mut HashMap<Want, bool>,
                    world: &World,
                    grid: &cav_core::voxel::world::WorldGrid,
                    w: Want,
                ) -> bool {
                    if let Some(&r) = cache.get(&w) {
                        r
                    } else {
                        let r = world.reaches(&grid.brick_box(w.0, w.1));
                        cache.insert(w, r);
                        r
                    }
                }
                let reaches_cache = &mut self.reaches_cache;
                let mut pane = 0;
                while let Some(drawn_set) = self.cuts.handover_drawn_set(pane) {
                    for &w in drawn_set {
                        if cached_reaches(reaches_cache, world, &grid, w) {
                            let entry = scratch.wanted_map.entry(w).or_insert(-1.0);
                            *entry = entry.min(-1.0);
                        }
                    }
                    if self.cuts.gpu_drawn_into(pane, &mut scratch.gpu_list) {
                        for &w in &scratch.gpu_list {
                            if cached_reaches(reaches_cache, world, &grid, w) {
                                let entry = scratch.wanted_map.entry(w).or_insert(-1.0);
                                *entry = entry.min(-1.0);
                            }
                        }
                    }
                    if let Some((waiting, centre)) = self.cuts.handover_waiting(pane) {
                        for &w in waiting {
                            let boxed = grid.brick_box(w.0, w.1);
                            let r = if let Some(&cached) = reaches_cache.get(&w) {
                                cached
                            } else {
                                let v = world.reaches(&boxed);
                                reaches_cache.insert(w, v);
                                v
                            };
                            if r {
                                let dist = (boxed.centre() - centre).length() / grid.brick_side(w.0);
                                let entry = scratch.wanted_map.entry(w).or_insert(dist);
                                *entry = entry.min(dist);
                            }
                        }
                    }
                    pane += 1;
                }
            }
            scratch.wanted.clear();
            scratch.wanted.extend(scratch.wanted_map.drain());
            scratch.wanted.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
            scratch.wanted_untruncated_len = scratch.wanted.len();
            if scratch.wanted.len() > most {
                if emit_cap_note {
                    self.notes.push(format!(
                        "the world's cameras and towers want {} chunks and bricks; the {most} that matter most are kept",
                        scratch.wanted.len()
                    ));
                }
                scratch.wanted.truncate(most);
            }
            scratch.base_keep.clear();
            scratch.base_keep.extend(scratch.wanted.iter().map(|(w, _)| *w));
            scratch.keep.clone_from(&scratch.base_keep);
            scratch.cached_wanted_key = Some(wanted_key);
            scratch.cached_pane_stamps.clone_from(&scratch.scratch_pane_stamps);
            scratch.wanted_rev = scratch.wanted_rev.wrapping_add(1).max(1);
        }

        // Keep already-resident siblings/targets of an in-progress atomic refine or coarsen so a
        // child or parent built ahead of its siblings is not evicted before the rest arrive; once
        // the transition completes (`drawn` reaches `cut_list`), no extra ancestors or siblings
        // match and only the cut's drawn partition remains resident (plus intermediate bridge nodes
        // between `gpu_drawn` and `cut_list` during settled multi-level jumps).
        let pane_count = scratch.scratch_pane_stamps.len();
        scratch.pane_ancestors.truncate(pane_count);
        if scratch.pane_ancestors.len() < pane_count {
            scratch.pane_ancestors.resize_with(pane_count, PaneAncestorCache::default);
        }
        for pane in 0..pane_count {
            let Some(drawn_set) = self.cuts.handover_drawn_set(pane) else {
                continue;
            };
            let cut_list = self.cuts.list(pane).unwrap_or(&[]);
            let (live_id, handover_stamp, _, list_stamp, gpu_gen) = scratch.scratch_pane_stamps[pane];
            let pc = &mut scratch.pane_ancestors[pane];
            let drawn_empty = drawn_set.is_empty();
            let max_gpu_level = if keep_settled_ancestors {
                let _ = self.cuts.gpu_drawn_into(pane, &mut scratch.gpu_list);
                scratch.gpu_list.iter().map(|&(l, _)| l).max().unwrap_or(0)
            } else {
                0
            };
            let max_drawn_level = drawn_set.iter().next_back().map_or(0, |&(l, _)| l).max(max_gpu_level);
            let gpu_key = if keep_settled_ancestors { gpu_gen } else { 0 };
            let list_key = (live_id, list_stamp, max_drawn_level, keep_settled_ancestors, gpu_key);
            let list_changed = pc.list_key != Some(list_key);
            if list_changed {
                let needed_list = self.cuts.needed(pane).unwrap_or(&[]);
                pc.cut_strict_ancestors.clear();
                pc.cut_set.clear();
                pc.cut_set.reserve(cut_list.len());
                let mut max_cut_level = 0u8;
                for &(cl, ck) in cut_list {
                    pc.cut_set.insert((cl, ck));
                    max_cut_level = max_cut_level.max(cl);
                    for anc_l in (cl + 1)..=max_drawn_level {
                        pc.cut_strict_ancestors
                            .insert((anc_l, cav_sim::world::clipmap::ancestor(cl, ck, anc_l)));
                    }
                }
                pc.max_cut_level = max_cut_level;
                pc.max_gpu_level = max_gpu_level;
                pc.gpu_set.clear();
                pc.gpu_bridge_targets.clear();
                pc.gpu_bridge_target_set.clear();
                if keep_settled_ancestors && max_cut_level > 0 {
                    pc.gpu_set.extend(scratch.gpu_list.iter().copied());
                    for &w in &pc.cut_strict_ancestors {
                        if w.0 > 0
                            && (w.0 + 1..=max_gpu_level).any(|gl| {
                                pc.gpu_set.contains(&(gl, cav_sim::world::clipmap::ancestor(w.0, w.1, gl)))
                            })
                            && pc.gpu_bridge_target_set.insert(w)
                        {
                            pc.gpu_bridge_targets.push(w);
                        }
                    }
                    for &(gl, gk) in &scratch.gpu_list {
                        for anc_l in (gl + 1)..=max_cut_level {
                            let w = (anc_l, cav_sim::world::clipmap::ancestor(gl, gk, anc_l));
                            if (w.0 + 1..=max_cut_level).any(|cl| {
                                pc.cut_set.contains(&(cl, cav_sim::world::clipmap::ancestor(w.0, w.1, cl)))
                            }) && pc.gpu_bridge_target_set.insert(w)
                            {
                                pc.gpu_bridge_targets.push(w);
                            }
                        }
                    }
                }
                pc.needed_strict_ancestors.clear();
                for &(nl, nk) in needed_list {
                    for anc_l in (nl + 1)..=max_drawn_level {
                        pc.needed_strict_ancestors
                            .insert((anc_l, cav_sim::world::clipmap::ancestor(nl, nk, anc_l)));
                    }
                }
                pc.list_key = Some(list_key);
            }
            let max_cut_level = pc.max_cut_level;
            let drawn_key = (live_id, handover_stamp, list_stamp, max_cut_level);
            if list_changed || pc.drawn_key != Some(drawn_key) {
                pc.drawn_empty = drawn_empty;
                pc.drawn_eq_cut = drawn_set.len() == cut_list.len()
                    && drawn_set.iter().copied().eq(cut_list.iter().copied());
                pc.refining_parents.clear();
                pc.coarsening_targets.clear();
                pc.coarsening_target_set.clear();
                for &w in drawn_set {
                    if w.0 > 0
                        && pc.cut_strict_ancestors.contains(&w)
                        && pc.needed_strict_ancestors.contains(&w)
                    {
                        pc.refining_parents.insert(w);
                    }
                    for anc_l in (w.0 + 1)..=max_cut_level {
                        let cand = (anc_l, cav_sim::world::clipmap::ancestor(w.0, w.1, anc_l));
                        if (cand.0..=max_cut_level).any(|cl| {
                            pc.cut_set.contains(&(cl, cav_sim::world::clipmap::ancestor(cand.0, cand.1, cl)))
                        }) && pc.coarsening_target_set.insert(cand)
                        {
                            pc.coarsening_targets.push(cand);
                        }
                    }
                }
                pc.drawn_key = Some(drawn_key);
                pc.wanted_base_rev = 0;
            }
            if pc.wanted_base_rev != scratch.wanted_rev {
                pc.cut_not_in_base.clear();
                for &w in cut_list {
                    if !scratch.base_keep.contains(&w) {
                        pc.cut_not_in_base.push(w);
                    }
                }
                pc.wanted_base_rev = scratch.wanted_rev;
            }

            if (pc.drawn_empty && scratch.keep.len() < most && scratch.wanted.len() <= most)
                || (!keep_settled_ancestors && scratch.wanted.len() <= most && pc.drawn_eq_cut)
            {
                continue;
            }

            let extra_bound = pc.cut_not_in_base.len()
                + pc.refining_parents.len().saturating_mul(8)
                + pc.coarsening_targets.len()
                + if keep_settled_ancestors { pc.gpu_bridge_targets.len() } else { 0 };
            if scratch.keep.len().saturating_add(extra_bound) < most {
                for &(cl, ck) in &pc.cut_not_in_base {
                    if !scratch.keep.contains(&(cl, ck)) {
                        let resident = if cl == 0 {
                            self.frame.chunks.contains_key(&ck)
                        } else {
                            self.frame.bricks.contains_key(&(cl, ck))
                        };
                        if resident {
                            scratch.keep.insert((cl, ck));
                        }
                    }
                }
                for &(pl, pk) in &pc.refining_parents {
                    for dz in 0..2i64 {
                        for dy in 0..2i64 {
                            for dx in 0..2i64 {
                                let ck = ChunkKey::new(2 * pk.x + dx, 2 * pk.y + dy, 2 * pk.z + dz);
                                let cw = (pl - 1, ck);
                                if !scratch.keep.contains(&cw) {
                                    let resident = if cw.0 == 0 {
                                        self.frame.chunks.contains_key(&ck)
                                    } else {
                                        self.frame.bricks.contains_key(&cw)
                                    };
                                    if resident {
                                        scratch.keep.insert(cw);
                                    }
                                }
                            }
                        }
                    }
                }
                for &w in &pc.coarsening_targets {
                    if !scratch.keep.contains(&w) && self.frame.bricks.contains_key(&w) {
                        scratch.keep.insert(w);
                    }
                }
                if keep_settled_ancestors {
                    for &w in &pc.gpu_bridge_targets {
                        if !scratch.keep.contains(&w) && self.frame.bricks.contains_key(&w) {
                            scratch.keep.insert(w);
                        }
                    }
                }
            } else {
                for &k in self.frame.chunks.keys() {
                    if scratch.keep.len() < most
                        && (pc.cut_set.contains(&(0, k)) || pc.refining_parents.contains(&(1, k.parent())))
                    {
                        scratch.keep.insert((0, k));
                    }
                }
                for &w in self.frame.bricks.keys() {
                    if scratch.keep.len() >= most {
                        break;
                    }
                    let child_of_refining = pc.refining_parents.contains(&(w.0 + 1, w.1.parent()));
                    let coarsening_target = pc.coarsening_target_set.contains(&w);
                    let gpu_bridge = keep_settled_ancestors && pc.gpu_bridge_target_set.contains(&w);
                    if pc.cut_set.contains(&w) || child_of_refining || coarsening_target || gpu_bridge {
                        scratch.keep.insert(w);
                    }
                }
            }
        }
        self.retain_resident(&scratch.keep);
        if self.full {
            self.queue.clear();
            self.frame.waiting.clear();
            self.frame.pending = 0;
        } else {
            scratch.non_cut_set.clear();
            if skip_provisional && !self.non_cut_wants.is_empty() {
                scratch.non_cut_set.extend(self.non_cut_wants.iter().map(|&(w, _)| w));
            }
            scratch.in_flight_keep.clear();
            self.queue.clear();
            if let Some(maker) = &self.maker {
                let in_flight = &maker.in_flight;
                for &(w, _) in &scratch.wanted {
                    if !if w.0 == 0 {
                        self.frame.chunks.contains_key(&w.1)
                    } else {
                        self.frame.bricks.contains_key(&w)
                    } && !self.frame.empty.contains(&w)
                        && !self.refused.contains(&w)
                        && !in_flight.contains(&w)
                        && !(skip_provisional
                            && w.0 > 0
                            && !self.cuts.is_known(w)
                            && !scratch.non_cut_set.contains(&w))
                    {
                        self.queue.push_back(w);
                    }
                }
                for &w in in_flight {
                    if scratch.keep.contains(&w) {
                        scratch.in_flight_keep.push(w);
                    }
                }
            } else {
                for &(w, _) in &scratch.wanted {
                    if !self.is_resident(&w)
                        && !self.frame.empty.contains(&w)
                        && !self.refused.contains(&w)
                        && !(skip_provisional
                            && w.0 > 0
                            && !self.cuts.is_known(w)
                            && !scratch.non_cut_set.contains(&w))
                    {
                        self.queue.push_back(w);
                    }
                }
            }
            self.frame.waiting.clear();
            self.frame.waiting.extend(self.queue.iter().copied());
            self.frame.waiting.extend(scratch.in_flight_keep.iter().copied());
            self.frame.pending = self.frame.waiting.len();
        }
        std::mem::swap(&mut self.keep, &mut scratch.keep);
        self.sync_scratch = scratch;
    }

    fn sample_gauges(&self) {
        cav_prof::gauge!("gauge.stream_queue", self.frame.pending as f64);
        cav_prof::gauge!("gauge.stream_resident_bytes", self.bytes as f64);
        cav_prof::gauge!("gauge.handover_held", self.cuts.held() as f64);
    }

    /// Whether chunks and bricks are made on threads of their own, natively (the engine's
    /// streaming): a step then never waits for them (TASK-S25-10). Off by default, and always off
    /// in a page (one thread): a step makes them itself, so that what is resident after a step is
    /// the same on every machine, which tests need.
    pub fn set_background(&mut self, on: bool) {
        self.background = on;
        if !self.background {
            self.maker = None;
        }
    }

    /// What is being made on the background threads now (none in a page or when off).
    fn in_flight(&self) -> HashSet<Want> {
        self.maker.as_ref().map(|m| m.in_flight.clone()).unwrap_or_default()
    }

    /// Makes what is queued, nearest first: at most `most` of them, in batches as wide as the
    /// read's threads, starting no batch once `milliseconds` have gone or the longest batch so far
    /// would take the step past them (at least one batch). True when something new became
    /// resident.
    ///
    /// With [`Streaming::set_background`] on (natively), it makes nothing itself: it takes in what
    /// the background threads have made since the last step and hands them at most `most` more,
    /// within `milliseconds` (reading the region cache on this thread); with `milliseconds`
    /// infinite and something in flight, it waits for one to arrive (a load made whole).
    pub fn step(&mut self, most: usize, milliseconds: f64) -> bool {
        self.step_inner(most, milliseconds, None)
    }

    /// As [`Self::step`] for [`crate::Engine::settle_world`], bounded by `deadline`.
    pub fn settle_step(&mut self, most: usize, deadline: web_time::Instant) -> bool {
        self.step_inner(most, f64::INFINITY, Some(deadline))
    }

    fn ensure_maker(&mut self, hash: u64, world: &Arc<World>) {
        if self.maker.as_ref().is_none_or(|m| {
            m.hash != hash
                || m.wire_key != self.wire_key
                || m.use_cut != self.use_cut
                || m.surface_min_level != self.surface_min_level.0
        }) {
            let cache = self.cache.clone();
            let memo = Arc::clone(&self.coarse_memo);
            self.maker = Some(maker::Maker::new(
                hash,
                self.wire_key,
                self.use_cut,
                self.surface_min_level.0,
                Arc::clone(world),
                cache,
                memo,
                cav_sim::read::threads(),
            ));
        }
    }

    fn step_cut_errors_bg(
        &mut self,
        hash: u64,
        world: &Arc<World>,
        deadline: Option<web_time::Instant>,
    ) -> (bool, Vec<(Want, cav_core::voxel::world::Brick)>) {
        self.ensure_maker(hash, world);
        let answers = self.maker.as_mut().map(maker::Maker::take_cut_errors).unwrap_or_default();
        let mut bricks = Vec::new();
        let changed = if !answers.is_empty() {
            let mut delta = CutMemory::default();
            let mut built_count = 0u64;
            for (want, res) in answers {
                match res {
                    Ok((info, geom, app, opt_brick)) => {
                        delta.insert(want, info, geom, app);
                        if let Some(brick) = opt_brick {
                            bricks.push((want, brick));
                        }
                        built_count += 1;
                    }
                    Err(why) => {
                        if self.cut_refused.insert(want) {
                            self.notes.push(why);
                        }
                        delta.insert(
                            want,
                            cav_sim::world::cut::NodeInfo { empty: false, error: 0, cost: 1 },
                            0,
                            0,
                        );
                    }
                }
            }
            self.cuts.recall(&delta);
            self.cuts.record_external_builds(built_count);
            let (refreshed, done_all) = self.cuts.refresh_known_until(deadline);
            self.pending_bg_cut_refresh = !done_all;
            refreshed
        } else if self.pending_bg_cut_refresh {
            let (refreshed, done_all) = self.cuts.refresh_known_until(deadline);
            self.pending_bg_cut_refresh = !done_all;
            refreshed
        } else {
            false
        };
        if let Some(maker) = self.maker.as_mut()
            && self.cuts.provisional() > 0
        {
            // Keep cut-error concurrency bounded when `KIND_MAKE_ONE` chunks are already waiting so
            // near-camera terrain chunks interleave promptly instead of starving behind distant cut nodes.
            let max_in_flight =
                if self.queue.is_empty() { (2 * maker.threads).max(2) } else { maker.threads.max(2) };
            let room = max_in_flight.saturating_sub(maker.cut_in_flight.len());
            if room > 0 {
                let candidates =
                    self.cuts.provisional_nodes(room + maker.cut_in_flight.len() + self.cut_refused.len());
                let mut sent = 0usize;
                for want in candidates {
                    if sent >= room {
                        break;
                    }
                    if !maker.cut_in_flight.contains(&want) && !self.cut_refused.contains(&want) {
                        maker.send_cut_error(want);
                        sent += 1;
                    }
                }
            }
        }
        (changed, bricks)
    }

    fn step_inner(&mut self, most: usize, milliseconds: f64, deadline: Option<web_time::Instant>) -> bool {
        let started = web_time::Instant::now();
        let infinite = milliseconds.is_infinite();
        let settle = infinite && most >= MAX_BUILDS_PER_POLL;
        self.update_memo_budget();
        if self.use_cut {
            self.attach_cut_sink();
        }
        // Taken out while it is used, so that the rest of `self` can change; put back below.
        let Some((hash, world)) = self.world.take() else { return false };
        // The cut's unknown nodes first (`TASK-S25-63`): what the cameras want follows from them.
        self.cuts.set_resident_bytes(self.resident_world_bytes_estimate());
        let use_bg = self.background && maker::available() && (!infinite || maker::can_wait());
        let use_bg_cuts = self.use_cut && use_bg && !maker::can_wait() && !infinite;
        let (cut_step_changed, cut_bricks) = if use_bg_cuts {
            let cut_deadline = Some(
                started
                    + web_time::Duration::from_secs_f64(milliseconds.clamp(0.0, STEP_MILLISECONDS) * 1e-3),
            );
            self.step_cut_errors_bg(hash, &world, cut_deadline)
        } else {
            let timed_ms = milliseconds.min(STEP_MILLISECONDS);
            let ch = if infinite { self.cuts.complete_until(deadline) } else { self.cuts.step(timed_ms) };
            (ch, Vec::new())
        };
        self.cut_dirty |= cut_step_changed;
        self.cut_wants_dirty |= cut_step_changed;
        self.cuts.set_unattached_fast_forward(settle);
        let check_gpu = !settle;
        let keep_ancestors = settle && self.cuts.any_gpu_attached();
        if self.use_cut
            && (!use_bg || cut_step_changed || !cut_bricks.is_empty() || self.cuts.any_fast_forwarding())
            && (self.needs_sync_cut_wants(check_gpu, keep_ancestors) || self.cuts.any_fast_forwarding())
        {
            self.sync_cut_wants(&world, check_gpu, keep_ancestors, false, !infinite);
        }
        let mut took_cut_bricks = false;
        for (want, brick) in cut_bricks {
            if self.keep.contains(&want)
                && !self.is_resident(&want)
                && !self.refused.contains(&want)
                && self.take(hash, &world.grid, want, Made::Brick(Some(brick)))
            {
                took_cut_bricks = true;
                self.queue.retain(|w| *w != want);
                self.frame.waiting.remove(&want);
            }
        }
        let changed = took_cut_bricks
            | if use_bg {
                self.hand_out(hash, &world, most, milliseconds, check_gpu, keep_ancestors)
            } else {
                // Subtract cut time from the caller's budget so tight UI ticks (`<= 6 ms`) share one
                // frame slice cleanly while large finite caller budgets keep their remaining allowance.
                let make_ms = if infinite {
                    milliseconds
                } else {
                    (milliseconds - started.elapsed().as_secs_f64() * 1e3).max(0.0)
                };
                self.make(hash, &world, most, make_ms, deadline, check_gpu, keep_ancestors)
            };
        if !use_bg && self.use_cut {
            self.cuts.set_resident_bytes(self.resident_world_bytes_estimate());
            if self.cuts.enforce_byte_budget() {
                self.cut_dirty = true;
                self.cut_wants_dirty = true;
                self.refused.clear();
                self.sync_cut_wants(&world, check_gpu, keep_ancestors, false, !infinite);
            }
        }
        self.update_memo_budget();
        self.world = Some((hash, world));
        self.sample_gauges();
        changed
    }

    /// The background step: what has been made taken in, what is queued handed out.
    fn hand_out(
        &mut self,
        hash: u64,
        world: &Arc<World>,
        most: usize,
        milliseconds: f64,
        check_gpu: bool,
        keep_ancestors: bool,
    ) -> bool {
        let started = web_time::Instant::now();
        self.ensure_maker(hash, world);
        let mut changed = false;
        // Taken in: everything done (a hash map insert each, and the region cache's write).
        let wait = milliseconds.is_infinite();
        let done = self.maker.as_mut().map(|m| m.done(wait)).unwrap_or_default();
        for (want, made) in done {
            self.frame.waiting.remove(&want);
            if !self.keep.contains(&want) {
                self.let_go += 1;
                cav_prof::count!(state, "stream.let_go", 1);
                continue; // the camera has moved on
            }
            changed |= self.take(hash, &world.grid, want, made);
        }
        if self.use_cut {
            self.cuts.set_resident_bytes(self.resident_world_bytes_estimate());
            if self.cuts.enforce_byte_budget() {
                self.cut_dirty = true;
                self.cut_wants_dirty = true;
                self.refused.clear();
            }
            if self.needs_sync_cut_wants(check_gpu, keep_ancestors) {
                let before_bytes = self.bytes;
                self.sync_cut_wants(world, check_gpu, keep_ancestors, false, !wait);
                changed |= self.bytes != before_bytes;
            }
        }
        // The cache's notes, when no thread holds it (the frame never waits for a file).
        if let Some(note) = self.cache.as_ref().and_then(|c| c.try_lock().ok().and_then(|mut c| c.note())) {
            self.notes.push(note);
        }
        // Handed out: up to `most`, keeping the threads busy (twice as many in flight as
        // threads); the threads read and write the cache themselves.
        let mut left = most.min(MAX_BUILDS_PER_POLL);
        while left > 0 && started.elapsed().as_secs_f64() * 1e3 <= milliseconds {
            let Some(maker) = self.maker.as_ref() else { break };
            let cap = if wait { most.min(MAX_BUILDS_PER_POLL) } else { 2 * maker.threads };
            if maker.in_flight.len() >= cap {
                break;
            }
            let Some(want) = self.queue.pop_front() else { break };
            left -= 1;
            if let Some(maker) = self.maker.as_mut() {
                maker.send(want, cav_prof::context());
            }
        }
        self.frame.pending = self.queue.len() + self.maker.as_ref().map_or(0, |m| m.in_flight.len());
        changed
    }

    /// Takes in one thing made: resident (or remembered empty, or its refusal said), the region
    /// cache written for a chunk made now. True when it became resident.
    fn take(&mut self, hash: u64, grid: &cav_core::voxel::world::WorldGrid, want: Want, made: Made) -> bool {
        let (level, key) = want;
        match made {
            Made::Cached(cells) => {
                self.cut_wants_dirty = true;
                self.cached += 1;
                cav_prof::count!(state, "stream.cache_hits", 1);
                self.keep_chunk(want, cells)
            }
            Made::Chunk(cells) => {
                self.cut_wants_dirty = true;
                self.made += 1;
                cav_prof::count!(work, "stream.made", 1);
                if self.cache.is_some() {
                    cav_prof::count!(state, "stream.cache_misses", 1);
                }
                if let Some(Ok(mut cache)) = self.cache.as_ref().map(|c| c.lock()) {
                    cache.store(hash, grid, key, cells.as_deref());
                    self.notes.extend(cache.note());
                }
                self.keep_chunk(want, cells)
            }
            Made::Stored(cells) => {
                self.cut_wants_dirty = true;
                self.made += 1;
                cav_prof::count!(work, "stream.made", 1);
                cav_prof::count!(state, "stream.cache_misses", 1);
                self.keep_chunk(want, cells)
            }
            Made::Brick(brick) => {
                self.cut_wants_dirty = true;
                self.made += 1;
                cav_prof::count!(work, "stream.made", 1);
                match brick {
                    Some(brick) if self.fits(brick.bytes()) => {
                        let cpu_bytes = brick.bytes();
                        let gpu_bytes = cpu_bytes / 4;
                        let has_surf = self.frame.surfaces.contains_key(&(level, key));
                        if let Some(prev) = self.frame.bricks_mut().insert((level, key), Arc::new(brick)) {
                            self.bytes -= prev.bytes().min(self.bytes);
                            if !has_surf {
                                self.gpu_fallback_brick_bytes -=
                                    (prev.bytes() / 4).min(self.gpu_fallback_brick_bytes);
                            }
                        }
                        self.bytes += cpu_bytes;
                        if !has_surf {
                            self.gpu_fallback_brick_bytes += gpu_bytes;
                        }
                        self.bump_frame_revision();
                        true
                    }
                    Some(_) => false,
                    None => {
                        self.forget_empty(want);
                        false
                    }
                }
            }
            Made::Coarse(item) => {
                self.cut_wants_dirty = true;
                self.made += 1;
                cav_prof::count!(work, "stream.made", 1);
                match item {
                    Some((brick, surface)) => {
                        let surface_bytes =
                            size_of::<cav_core::voxel::coarse::mesh::SurfaceMesh>() + surface.heap_bytes();
                        let total = brick.bytes() + surface_bytes;
                        if self.fits(total) {
                            let surf_gpu = surface.gpu_arena_bytes();
                            let prev_brick = self.frame.bricks_mut().insert((level, key), brick);
                            let prev_surf = self.frame.surfaces.insert((level, key), surface);
                            if let Some(old_b) = prev_brick {
                                self.bytes -= old_b.bytes().min(self.bytes);
                                if prev_surf.is_none() {
                                    self.gpu_fallback_brick_bytes -=
                                        (old_b.bytes() / 4).min(self.gpu_fallback_brick_bytes);
                                }
                            }
                            if let Some(old_s) = prev_surf {
                                let old_cpu = size_of::<cav_core::voxel::coarse::mesh::SurfaceMesh>()
                                    + old_s.heap_bytes();
                                self.bytes -= old_cpu.min(self.bytes);
                                self.gpu_surf_bytes -= old_s.gpu_arena_bytes().min(self.gpu_surf_bytes);
                            }
                            self.bytes += total;
                            self.gpu_surf_bytes += surf_gpu;
                            self.bump_frame_revision();
                            true
                        } else {
                            false
                        }
                    }
                    None => {
                        self.forget_empty(want);
                        false
                    }
                }
            }
            Made::Refused(why) => {
                if self.refused.insert(want) {
                    self.notes.push(why);
                }
                false
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make(
        &mut self,
        hash: u64,
        world: &World,
        most: usize,
        milliseconds: f64,
        deadline: Option<web_time::Instant>,
        check_gpu: bool,
        keep_ancestors: bool,
    ) -> bool {
        let started = web_time::Instant::now();
        if !milliseconds.is_infinite() && milliseconds <= 0.0 {
            return false;
        }
        let mut changed = false;
        let mut left = most.min(MAX_BUILDS_PER_POLL);
        // Batches as wide as the read's threads (one in a page): each thread makes its share of
        // a batch, and the batch is put in the queue's order, so what is resident does not depend
        // on the thread count.
        let threads = cav_sim::read::threads();
        let infinite = milliseconds.is_infinite();
        let batch_threads = if infinite {
            std::thread::available_parallelism().map_or(threads, |n| n.get().min(12)).max(threads)
        } else {
            threads
        };
        // The longest batch so far this step: a batch that would likely pass the step's time is
        // not started (TASK-S4-27: the step had run a whole batch, 3 to 6 ms natively, past it).
        let mut longest = 0.0f64;
        while left > 0 && !self.queue.is_empty() {
            let spent = started.elapsed().as_secs_f64() * 1e3;
            if spent > milliseconds
                || (longest > 0.0 && spent + longest > milliseconds)
                || (longest > 0.0 && deadline.is_some_and(|d| web_time::Instant::now() >= d))
            {
                break;
            }
            let batch_started = web_time::Instant::now();
            let width = if infinite { (batch_threads * 4).min(left) } else { threads.min(left) };
            let batch: Vec<Want> = (0..width).map_while(|_| self.queue.pop_front()).collect();
            for want in &batch {
                self.frame.waiting.remove(want);
            }
            left -= batch.len();
            // The cache first, on this thread (it holds open files); what it has not, made below.
            let mut found: Vec<Option<Made>> = batch
                .iter()
                .map(|&(level, key)| {
                    (level == 0)
                        .then(|| {
                            self.cache.as_ref().and_then(|c| c.lock().ok()?.load(hash, &world.grid, key))
                        })
                        .flatten()
                        .map(|opt| Made::Cached(opt.map(Arc::new)))
                })
                .collect();
            let use_cut = self.use_cut;
            let surface_min_level = self.surface_min_level.0;
            let memo_ref = self.coarse_memo.as_ref();
            let make_one = |want: &Want| make_one(world, *want, use_cut, surface_min_level, Some(memo_ref));
            let missing: Vec<usize> = (0..batch.len()).filter(|&i| found[i].is_none()).collect();
            if missing.len() > 1 {
                let prof_ctx = cav_prof::context();
                let next = std::sync::atomic::AtomicUsize::new(0);
                let workers = batch_threads.min(missing.len());
                let results: Vec<std::sync::Mutex<Option<Made>>> =
                    (0..missing.len()).map(|_| std::sync::Mutex::new(None)).collect();
                std::thread::scope(|scope| {
                    for _ in 0..workers {
                        let next_ref = &next;
                        let res_ref = &results;
                        let missing_ref = &missing;
                        let batch_ref = &batch;
                        let make_one = &make_one;
                        scope.spawn(move || {
                            let _adopted = cav_prof::adopt(prof_ctx);
                            loop {
                                let k = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if k >= missing_ref.len() {
                                    break;
                                }
                                let made = make_one(&batch_ref[missing_ref[k]]);
                                *res_ref[k].lock().expect("streaming result lock") = Some(made);
                            }
                        });
                    }
                });
                for (k, &orig_idx) in missing.iter().enumerate() {
                    found[orig_idx] = results[k].lock().expect("streaming result lock").take();
                }
            } else if let Some(&i) = missing.first() {
                found[i] = Some(make_one(&batch[i]));
            }
            for (want, made) in batch.into_iter().zip(found) {
                if let Some(made) = made {
                    changed |= self.take(hash, &world.grid, want, made);
                }
            }
            if self.use_cut
                && self.queue.is_empty()
                && left > 0
                && self.needs_sync_cut_wants(check_gpu, keep_ancestors)
            {
                let before_bytes = self.bytes;
                self.sync_cut_wants(world, check_gpu, keep_ancestors, false, !infinite);
                changed |= self.bytes != before_bytes;
            }
            longest = longest.max(batch_started.elapsed().as_secs_f64() * 1e3);
        }
        if self.use_cut {
            if self.needs_sync_cut_wants(check_gpu, keep_ancestors) {
                let before_bytes = self.bytes;
                self.sync_cut_wants(world, check_gpu, keep_ancestors, false, !infinite);
                changed |= self.bytes != before_bytes;
            }
        } else {
            self.frame.pending = self.queue.len();
        }
        changed
    }

    /// Whether `more` bytes fit under the bytes cap. When they do not, nothing more is made until
    /// the next refresh (the queue is emptied) and that is said once: what is resident stays
    /// within the cap, a batch included.
    fn fits(&mut self, more: usize) -> bool {
        if self.bytes + more <= self.caps.bytes {
            return true;
        }
        if !self.full {
            self.notes.push(format!(
                "the world's resident chunks and bricks reached their {} bytes; no more are made until the view moves",
                self.caps.bytes
            ));
        }
        self.full = true;
        self.queue.clear();
        self.frame.waiting.clear();
        false
    }

    /// Keeps a chunk made or read (or remembers it empty). True when it became resident.
    fn keep_chunk(&mut self, want: Want, cells: Option<Arc<ChunkCells>>) -> bool {
        match cells {
            Some(cells) if !self.fits(cells.bytes()) => false,
            Some(cells) => {
                let cpu_bytes = cells.bytes();
                let gpu_bytes = cpu_bytes / 4;
                if let Some(prev) = self.frame.chunks_mut().insert(want.1, cells) {
                    self.bytes -= prev.bytes().min(self.bytes);
                    self.gpu_chunk_bytes -= (prev.bytes() / 4).min(self.gpu_chunk_bytes);
                }
                self.bytes += cpu_bytes;
                self.gpu_chunk_bytes += gpu_bytes;
                self.bump_frame_revision();
                true
            }
            None => {
                self.forget_empty(want);
                false
            }
        }
    }

    fn forget_empty(&mut self, what: Want) {
        let mut changed = false;
        if self.frame.empty.len() >= MAX_KNOWN_EMPTY {
            let before = self.frame.empty.len();
            self.frame.empty.retain(|w| self.keep.contains(w));
            if self.frame.empty.len() != before {
                changed = true;
                self.frame.empty_l0_journal.epoch = self.frame.empty_l0_journal.epoch.wrapping_add(1);
                self.frame.empty_l0_journal.entries =
                    Arc::new(self.frame.empty.iter().filter_map(|&(l, k)| (l == 0).then_some(k)).collect());
            }
        }
        if self.frame.empty.insert(what) {
            changed = true;
            if what.0 == 0 {
                Arc::make_mut(&mut self.frame.empty_l0_journal.entries).push(what.1);
            }
        }
        self.frame.empty_l0_journal.tracked_len = self.frame.empty.len();
        if changed {
            self.bump_frame_revision();
        }
    }

    fn attach_cut_sink(&mut self) {
        #[cfg(test)]
        if self.disable_cut_sink {
            self.cuts.set_brick_sink(None);
            self.cuts.set_chunk_sink(None);
            return;
        }
        let weak_sink = Arc::downgrade(&self.coarse_memo);
        let sink: cav_sim::world::live_cut::BrickSink = Arc::new(move |node, val| {
            if let Some(memo) = weak_sink.upgrade() {
                memo.deposit_brick(node, val);
            }
        });
        let weak_chunk_sink = Arc::downgrade(&self.coarse_memo);
        let chunk_sink: cav_sim::world::live_cut::ChunkSink = Arc::new(move |key, val| {
            if let Some(memo) = weak_chunk_sink.upgrade() {
                memo.deposit_chunk(key, val);
            }
        });
        self.cuts.set_brick_sink(Some(sink));
        self.cuts.set_chunk_sink(Some(chunk_sink));
    }

    fn update_memo_budget(&self) {
        let room = self.caps.bytes.saturating_sub(self.bytes);
        self.coarse_memo.set_max_bytes(room);
    }
}

thread_local! {
    static SURFACE_MESHER: std::cell::RefCell<cav_core::voxel::coarse::mesh::Mesher> =
        std::cell::RefCell::new(cav_core::voxel::coarse::mesh::Mesher::new());
}

/// Makes one chunk (level 0) or coarse brick/surface of `world`, as wanted.
fn make_one(
    world: &World,
    (level, key): Want,
    use_cut: bool,
    surface_min_level: u8,
    memo: Option<&SharedCoarseMemo>,
) -> Made {
    cav_prof::span!(L2, "stream.make", u32::from(level));
    if level == 0 {
        let res = match memo {
            Some(shared) => shared.get_or_build_chunk(world, key),
            None => world.chunk(key).map(|opt| opt.map(|c| Arc::new(ChunkCells::of(&c)))),
        };
        match res {
            Ok(cells) => Made::Chunk(cells),
            Err(why) => Made::Refused(format!("chunk {:?} is not drawn: {why}", key.to_array())),
        }
    } else if !use_cut {
        Made::Brick(world.brick(level, key))
    } else if level < surface_min_level {
        let built = match memo {
            Some(shared) if world.base.is_none() && level <= 2 => {
                shared.get_brick_for_mesh(world, level, key)
            }
            Some(shared) => shared.get_brick(world, level, key),
            None => {
                let mut local_bricks = cav_core::voxel::coarse::CoarseCache::new();
                world.coarse_brick(level, key, &mut local_bricks)
            }
        };
        match built {
            Ok(Some(cb)) => {
                let brick = cb.to_brick().unwrap_or_else(|| cav_core::voxel::world::Brick::empty(level, key));
                Made::Brick(Some(brick))
            }
            Ok(None) => Made::Brick(None),
            Err(why) => {
                Made::Refused(format!("coarse brick ({level}, {:?}) is not drawn: {why}", key.to_array()))
            }
        }
    } else {
        let built = match memo {
            Some(shared) => shared.build_linked_surface(world, level, key, surface_min_level),
            None => {
                let mut local_bricks = cav_core::voxel::coarse::CoarseCache::new();
                let mut local_parents: cav_sim::world::coarse::ParentSurfaceCache = BTreeMap::new();
                let top_level = cav_sim::world::cut::WorldCut::new(world)
                    .map_or(0, |w| cav_sim::world::cut::CutSource::top_level(&w));
                SURFACE_MESHER.with(|mesher| {
                    world.build_linked_surface_with_skirts(
                        level,
                        key,
                        top_level,
                        level == surface_min_level,
                        &mut mesher.borrow_mut(),
                        &mut |lvl, k| world.coarse_brick(lvl, k, &mut local_bricks),
                        &mut |p_level, pk, m, fb| {
                            if let Some(cached) = local_parents.get(&(p_level, pk)) {
                                return Ok(cached.clone());
                            }
                            let built = world
                                .build_unlinked_surface_with(p_level, pk, m, fb)?
                                .map(|(pb, sm)| (world.parent_error_cells(p_level - 1, &pb), Arc::new(sm)));
                            local_parents.insert((p_level, pk), built.clone());
                            Ok(built)
                        },
                    )
                })
            }
        };
        match built {
            Ok(Some((cb, mut surface))) => {
                let brick = cb.to_brick().unwrap_or_else(|| cav_core::voxel::world::Brick::empty(level, key));
                surface.shrink_to_fit();
                Made::Coarse(Some((Arc::new(brick), Arc::new(surface))))
            }
            Ok(None) => Made::Coarse(None),
            Err(why) => {
                Made::Refused(format!("coarse brick ({level}, {:?}) is not drawn: {why}", key.to_array()))
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use cav_sim::{DrawStyle, NamedView, Projection};

    fn view_above(target: [f64; 3], distance: f64) -> ViewSpec {
        let mut view =
            ViewSpec::framing(&SceneSpec::room(), NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
        view.target = target;
        view.distance = distance;
        view
    }

    /// Steps `streaming` until nothing is queued or in flight.
    fn settle(streaming: &mut Streaming) {
        for _ in 0..100_000 {
            if streaming.pending() == 0 {
                return;
            }
            streaming.step(MAX_BUILDS_PER_POLL, f64::INFINITY);
        }
        panic!("the streaming did not settle");
    }

    /// Steps `streaming` until nothing is queued, in flight or unknown in the cuts, asking for the
    /// wants again whenever a step changed a cut (what the engine's `poll` does).
    fn settle_cut(streaming: &mut Streaming, spec: &SceneSpec, views: &[ViewSpec], contents: &[PaneContent]) {
        for _ in 0..100_000 {
            if streaming.take_cut_dirty() {
                streaming.refresh(spec, views, contents);
            }
            if streaming.pending() == 0 {
                return;
            }
            streaming.step(MAX_BUILDS_PER_POLL, f64::INFINITY);
        }
        panic!("the streaming did not settle");
    }

    /// The world the cut tests use ([`cuts::tests::test_world`]), as a scene with no towers (their
    /// chunks are wanted by every view).
    pub(crate) fn cut_spec() -> SceneSpec {
        let mut spec = SceneSpec::room();
        spec.world = Some(cuts::tests::test_world());
        spec.array.towers.clear();
        spec
    }

    #[test]
    fn a_camera_pane_wants_its_cut_and_nothing_else() {
        // Criteria (`TASK-S25-63`, written before the first run): for a camera pane over the stress
        // world, (1) its cut is a partition (no node holds another), (2) once the streaming has settled
        // each entry of the cut with matter is resident (nothing of it waits), (3) every resident
        // chunk is a level-0 entry of the cut and every resident brick a coarser one (the cameras'
        // wants are the cut and no clipmap box beside it; no tower, no stand-in left). Control: the
        // `clipmap` streaming keeps nodes the cut does not hold, so (3) fails for it.
        let spec = cut_spec();
        let contents = [PaneContent::Scene];
        let views = [view_above([5.0, 5.0, 0.0], 12.0)];
        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        s.refresh(&spec, &views, &contents);
        settle_cut(&mut s, &spec, &views, &contents);
        let cut: Vec<Entry> = s.cut_list(0).expect("a camera pane has a cut").to_vec();
        assert!(cut.len() > 10, "{} nodes", cut.len());
        let nodes: HashSet<Entry> = cut.iter().copied().collect();
        for &(level, key) in &cut {
            for to in level + 1..cav_sim::world::clipmap::MAX_LEVELS {
                let above = (to, cav_sim::world::clipmap::ancestor(level, key, to));
                assert!(!nodes.contains(&above), "{:?} is held by {above:?}", (level, key));
            }
        }
        let frame = s.frame().unwrap();
        assert!(frame.waiting.is_empty() && s.pending() == 0);
        let resident_in_cut = |f: &WorldFrame, nodes: &HashSet<Entry>| {
            f.chunks.keys().all(|k| nodes.contains(&(0, *k))) && f.bricks.keys().all(|k| nodes.contains(k))
        };
        assert!(resident_in_cut(frame, &nodes), "something resident is not in the cut");
        let resident = frame.chunks.len() + frame.bricks.len();
        assert!(resident > 5 && resident <= cut.len(), "{resident} resident of {} nodes", cut.len());
        // Control: the clipmap build holds other nodes.
        let mut clip = Streaming::default();
        clip.refresh(&spec, &views, &contents);
        settle(&mut clip);
        assert!(clip.cut_list(0).is_none(), "the control makes no cut");
        assert!(
            !resident_in_cut(clip.frame().unwrap(), &nodes),
            "the clipmap's wants are the cut's: the control is dead"
        );
    }

    #[test]
    fn the_first_cut_is_what_is_known_and_a_step_makes_more() {
        // Criteria: a new world's first cut draws the roots (nothing known: every node provisional,
        // `pending` counts them); one step with no time left still makes at least one node's error
        // (progress is guaranteed); and the steps end with nothing unknown and a finer cut (more nodes,
        // finer levels). Control: a cut that is never stepped stays the roots.
        let spec = cut_spec();
        let contents = [PaneContent::Scene];
        let views = [view_above([5.0, 5.0, 0.0], 12.0)];
        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        s.refresh(&spec, &views, &contents);
        let first: Vec<Entry> = s.cut_list(0).unwrap().to_vec();
        let levels: HashSet<u8> = first.iter().map(|n| n.0).collect();
        assert_eq!(levels.len(), 1, "the roots are one level: {levels:?}");
        assert_eq!(s.cuts.provisional() as usize, first.len(), "every node is unknown");
        s.step(0, 0.0);
        assert!(s.cuts.built >= 1, "a step makes at least one");
        settle_cut(&mut s, &spec, &views, &contents);
        let last = s.cut_list(0).unwrap();
        assert!(last.len() > first.len() && last.iter().any(|n| n.0 < first[0].0), "the cut did not refine");
        assert_eq!(s.cuts.provisional(), 0);
        // Control: another streaming, refreshed and never stepped, is still the roots.
        let mut idle = Streaming { use_cut: true, ..Streaming::default() };
        idle.refresh(&spec, &views, &contents);
        assert!(idle.cut_list(0).unwrap() == &first[..]);
    }

    #[test]
    fn a_small_move_of_the_camera_leaves_the_cut_and_a_big_one_changes_it() {
        // Criteria (LT-1 for what the application wants): once settled, moving the camera by 5 cm
        // changes no entry (a node's distance changes by 5 cm of a 1 px rule), and a climb to 3 km changes the list. Control: the
        // second claim.
        let spec = cut_spec();
        let contents = [PaneContent::Scene];
        let here = [view_above([5.0, 5.0, 0.0], 12.0)];
        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        s.refresh(&spec, &here, &contents);
        settle_cut(&mut s, &spec, &here, &contents);
        let before: Vec<Entry> = s.cut_list(0).unwrap().to_vec();
        let nudge = [view_above([5.05, 5.0, 0.0], 12.0)];
        s.refresh(&spec, &nudge, &contents);
        settle_cut(&mut s, &spec, &nudge, &contents);
        assert!(s.cut_list(0).unwrap() == &before[..], "a nudge changed the cut");
        let away = [view_above([5.0, 5.0, 0.0], 3000.0)];
        s.refresh(&spec, &away, &contents);
        settle_cut(&mut s, &spec, &away, &contents);
        assert!(
            s.cut_list(0).unwrap() != &before[..],
            "a climb to 3 km changed nothing: the control is dead"
        );
    }

    #[test]
    fn chunks_made_off_the_frame_are_the_same_world() {
        // E5b's correctness (TASK-S25-10): made on background threads, the resident world after
        // the queue is empty is the one made in the frame's own batches, chunk by chunk and
        // brick by brick; the camera moved half-way, what it no longer wants is let go when it
        // arrives. Control: the camera elsewhere gives another world.
        let mut spec = cav_sim::dev::stress_1e10();
        spec.world.as_mut().unwrap().lod.error_px = 32.0;
        // No towers: their chunks are wanted by every view, so they would never arrive late.
        spec.array.towers.clear();
        let contents = [PaneContent::Scene];
        let (here, there) = (view_above([300.0, 0.0, 0.0], 4.0), view_above([-300.0, 100.0, 0.0], 4.0));
        let resident = |s: &Streaming| {
            let f = s.frame().unwrap();
            let chunks: BTreeMap<ChunkKey, Arc<ChunkCells>> =
                f.chunks.iter().map(|(k, c)| (*k, Arc::clone(c))).collect();
            let bricks: BTreeMap<Want, _> = f.bricks.iter().map(|(k, b)| (*k, Arc::clone(b))).collect();
            (chunks, bricks)
        };
        let mut inline = Streaming::default();
        inline.refresh(&spec, std::slice::from_ref(&there), &contents);
        settle(&mut inline);
        let mut background = Streaming::default();
        background.set_background(true);
        background.refresh(&spec, std::slice::from_ref(&here), &contents);
        // Some handed out for `here`, then the camera moves before they are taken in.
        // (Stepped until some of `here`'s own chunks are in flight, not only the coarse bricks
        // both views want, which come first.)
        for _ in 0..100_000 {
            background.step(64, 1.0);
            if background.in_flight().iter().any(|w| w.0 == 0) {
                break; // a chunk near `here` handed out and not yet taken in
            }
        }
        assert!(background.pending() > 0);
        background.refresh(&spec, std::slice::from_ref(&there), &contents);
        settle(&mut background);
        let (a, b) = (resident(&inline), resident(&background));
        assert!(a.0.len() > 10 && !a.1.is_empty(), "{} chunks, {} bricks", a.0.len(), a.1.len());
        assert_eq!(a.0.keys().collect::<Vec<_>>(), b.0.keys().collect::<Vec<_>>());
        assert_eq!(a.1.keys().collect::<Vec<_>>(), b.1.keys().collect::<Vec<_>>());
        assert!(a.0.iter().all(|(k, c)| **c == *b.0[k]), "a chunk differs");
        assert!(a.1.iter().all(|(k, c)| **c == *b.1[k]), "a brick differs");
        assert!(background.frame().unwrap().waiting.is_empty());
        // Some of what was in flight for `here` arrived after the move and was let go (the S25
        // interim review's M4): the equality above is of a world that had late arrivals.
        assert!(background.let_go > 0, "nothing arrived late");
        // Control: the camera left where it was gives a different world.
        let mut stayed = Streaming::default();
        stayed.refresh(&spec, std::slice::from_ref(&here), &contents);
        settle(&mut stayed);
        assert_ne!(resident(&stayed).0.keys().collect::<Vec<_>>(), a.0.keys().collect::<Vec<_>>());
    }

    #[test]
    fn the_handover_keeps_drawn_nodes_resident_while_children_are_made_off_the_frame() {
        // Criteria (`TASK-S25-64`, written before measuring): as a camera on the cut descends from
        // 400 m to 12 m with background maker threads running (`set_background(true)`, 1 build a
        // step), at EVERY step until `pending() == 0`:
        //   (1) `Coverage::defects` on `handover_drawn(0)` is `(0, 0)` (0 holes, 0 overlaps),
        //   (2) `unbalanced` on `handover_drawn(0)` is `0`,
        //   (3) every node in `handover_drawn(0)` is resident in `frame` (or verified empty in
        //       `frame.empty`) — no parent node is let go while any sibling child is still queued
        //       or in flight on a background thread.
        // Controls:
        //   - non-atomic refine (`HandoverOptions { atomic: false, .. }`) drops a parent as soon as
        //     one child arrives while siblings are still queued/in-flight -> `holes > 0`,
        //   - impatient handover (`HandoverOptions { wait: false, .. }`) draws unresident nodes
        //     before background makers finish -> `unready > 0`.
        use cav_sim::world::handover::{Coverage, HandoverOptions, unbalanced};
        let spec = cut_spec();
        let contents = [PaneContent::Scene];
        let high = [view_above([5.0, 5.0, 0.0], 3000.0)];
        let low = [view_above([5.0, 5.0, 0.0], 12.0)];

        let run_descent = |opts: HandoverOptions| -> (u64, u64, u64, u64) {
            let mut s = Streaming { use_cut: true, ..Streaming::default() };
            *s.handover_options_mut() = opts;
            s.refresh(&spec, &high, &contents);
            settle_cut(&mut s, &spec, &high, &contents);
            s.set_background(true);
            s.refresh(&spec, &low, &contents);

            let (mut holes, mut overlaps, mut bad_balance, mut unready) = (0u64, 0u64, 0u64, 0u64);
            for _ in 0..100_000 {
                let drawn = s.handover_drawn(0).expect("cut pane has handover");
                let live = s.cuts.live().expect("live cut");
                let tree = live.tree();
                let (h, o) = Coverage::new().defects(&tree, &drawn);
                holes += h;
                overlaps += o;
                bad_balance += unbalanced(&tree, &drawn);
                let frame = s.frame().unwrap();
                unready += drawn
                    .iter()
                    .filter(|&&(l, k)| {
                        let res = if l == 0 {
                            frame.chunks.contains_key(&k)
                        } else {
                            frame.bricks.contains_key(&(l, k))
                        };
                        !res && !frame.empty.contains(&(l, k))
                    })
                    .count() as u64;
                if s.take_cut_dirty() {
                    s.refresh(&spec, &low, &contents);
                }
                if s.pending() == 0 {
                    break;
                }
                if !s.step(1, 1.0) && !s.in_flight().is_empty() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            }
            assert_eq!(s.pending(), 0, "descent must settle");
            (holes, overlaps, bad_balance, unready)
        };

        let good = run_descent(HandoverOptions::default());
        assert_eq!(good, (0, 0, 0, 0), "atomic handover had defects during background descent: {good:?}");

        let non_atomic = run_descent(HandoverOptions { atomic: false, ..HandoverOptions::default() });
        assert!(
            non_atomic.0 > 0,
            "control (non-atomic refine) must open partition holes during background descent: {non_atomic:?}"
        );

        let impatient = run_descent(HandoverOptions { wait: false, ..HandoverOptions::default() });
        assert!(
            impatient.3 > 0,
            "control (wait = false) must put unresident nodes in drawn during background descent: {impatient:?}"
        );
    }

    #[test]
    fn slow_streaming_keeps_the_towers_and_the_camera() {
        let mut spec = cav_sim::dev::stress_1e10();
        spec.world.as_mut().unwrap().lod.error_px = 32.0;
        let mut streaming = Streaming::default();
        let contents = [PaneContent::Scene];
        // The camera far from the towers: 300 m east, 4 m up.
        let far = view_above([300.0, 0.0, 0.0], 4.0);
        streaming.refresh(&spec, std::slice::from_ref(&far), &contents);
        let queued = streaming.pending();
        assert!(queued > 0 && queued <= MAX_RESIDENT);
        // A step makes at most its count, however much is queued.
        assert!(streaming.step(5, f64::INFINITY));
        assert_eq!(streaming.made + streaming.cached, 5);
        while streaming.pending() > 0 {
            streaming.step(MAX_BUILDS_PER_POLL, f64::INFINITY);
        }
        let frame = streaming.frame().unwrap();
        // Every chunk of every tower's neighbourhood with matter is resident, though the camera is
        // 300 m away.
        let world = World::new(spec.world.as_ref().unwrap());
        let grid = world.grid;
        let mut tower_chunks = std::collections::BTreeSet::new();
        for tower in &spec.array.towers {
            let base = Vec3::from_array(tower.position);
            let reach = cav_core::voxel::Aabb::new(base, base + Vec3::new(0.0, 0.0, 10.1)).grown(8.0);
            let (lo, hi) = grid.bricks_of(0, &reach);
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let key = ChunkKey::new(x, y, z);
                        if world.chunk(key).unwrap().is_some() {
                            tower_chunks.insert(key);
                            assert!(frame.chunks.contains_key(&key), "tower chunk {key:?}");
                        }
                    }
                }
            }
        }
        assert!(tower_chunks.len() > 10, "{}", tower_chunks.len());
        // And the camera's own neighbourhood at level 0, and coarse bricks beyond.
        let near_camera = frame.chunks.keys().filter(|k| grid.chunk_box(**k).centre().x > 250.0).count();
        assert!(near_camera > 10 && !frame.bricks.is_empty(), "{near_camera}");
        assert!(frame.chunks.len() + frame.bricks.len() <= MAX_RESIDENT);
        assert!(streaming.bytes() <= MAX_RESIDENT_BYTES);
        // Moving the camera on the bare clipmap drops what it no longer wants at once (stand-ins
        // retired in TASK-S25-64), while never dropping a tower's chunks.
        let moved = view_above([-300.0, 200.0, 0.0], 4.0);
        streaming.refresh(&spec, std::slice::from_ref(&moved), &contents);
        let left_behind = streaming
            .frame()
            .unwrap()
            .chunks
            .keys()
            .filter(|k| grid.chunk_box(**k).centre().x > 250.0)
            .count();
        assert_eq!(left_behind, 0, "clipmap without stand-ins drops unwanted chunks at once");
        assert!(tower_chunks.iter().all(|k| streaming.frame().unwrap().chunks.contains_key(k)));
        settle(&mut streaming);
        let frame = streaming.frame().unwrap();
        assert_eq!(frame.chunks.keys().filter(|k| grid.chunk_box(**k).centre().x > 250.0).count(), 0);
        assert!(tower_chunks.iter().all(|k| frame.chunks.contains_key(k)));
        // Control: with no tower and the camera away, none of the towers' chunks would be wanted.
        let mut lonely = spec.clone();
        lonely.array.towers.clear();
        let mut other = Streaming::default();
        other.refresh(&lonely, std::slice::from_ref(&far), &contents);
        while other.pending() > 0 {
            other.step(MAX_BUILDS_PER_POLL, f64::INFINITY);
        }
        assert!(!other.frame().unwrap().chunks.keys().any(|k| grid.chunk_box(*k).centre().x.abs() < 20.0));
        // A scene without a world has no frame.
        let mut none = Streaming::default();
        none.refresh(&SceneSpec::room(), &[far], &contents);
        assert!(none.frame().is_none());
    }

    #[test]
    fn slow_the_frame_says_what_is_waiting() {
        // A renderer draws stand-ins over what the streaming has still to make (TASK-S4-26), so
        // the frame carries the queue: what is wanted and neither resident nor known empty.
        let mut spec = cav_sim::dev::stress_1e10();
        spec.world.as_mut().unwrap().lod.error_px = 32.0;
        let mut streaming = Streaming::default();
        streaming.refresh(&spec, &[view_above([300.0, 0.0, 0.0], 4.0)], &[PaneContent::Scene]);
        let queued: HashSet<Want> = streaming.queue.iter().copied().collect();
        let frame = streaming.frame().unwrap();
        assert!(queued.len() > 10 && frame.waiting == queued, "{} queued", queued.len());
        // As things are made they leave it; none of it is resident.
        streaming.step(7, f64::INFINITY);
        let frame = streaming.frame().unwrap();
        assert_eq!(frame.waiting.len(), queued.len() - 7);
        assert!(frame.waiting.iter().all(|w| {
            if w.0 == 0 { !frame.chunks.contains_key(&w.1) } else { !frame.bricks.contains_key(w) }
        }));
        // Control: made whole, nothing waits.
        while streaming.pending() > 0 {
            streaming.step(MAX_BUILDS_PER_POLL, f64::INFINITY);
        }
        assert!(streaming.frame().unwrap().waiting.is_empty());
    }

    /// Streams `spec` for a camera 300 m east with `caps` until nothing is queued; returns it.
    fn streamed(spec: &SceneSpec, caps: Caps) -> Streaming {
        let mut streaming = Streaming::with_caps(caps);
        streaming.refresh(spec, &[view_above([300.0, 0.0, 0.0], 4.0)], &[PaneContent::Scene]);
        for _ in 0..10_000 {
            if streaming.pending() == 0 {
                break;
            }
            streaming.step(MAX_BUILDS_PER_POLL, f64::INFINITY);
        }
        assert_eq!(streaming.pending(), 0);
        streaming
    }

    /// The chunks with matter within 8 m of some tower's atoms: what must stay resident.
    fn tower_chunks(spec: &SceneSpec) -> Vec<ChunkKey> {
        let world = World::new(spec.world.as_ref().unwrap());
        let mut keys = std::collections::BTreeSet::new();
        for tower in &spec.array.towers {
            let base = Vec3::from_array(tower.position);
            let reach = cav_core::voxel::Aabb::new(base, base + Vec3::new(0.0, 0.0, 10.1)).grown(8.0);
            let (lo, hi) = world.grid.bricks_of(0, &reach);
            for x in lo.x..=hi.x {
                for y in lo.y..=hi.y {
                    for z in lo.z..=hi.z {
                        let key = ChunkKey::new(x, y, z);
                        if world.chunk(key).unwrap().is_some() {
                            keys.insert(key);
                        }
                    }
                }
            }
        }
        keys.into_iter().collect()
    }

    #[test]
    fn slow_streaming_holds_its_caps() {
        let mut spec = cav_sim::dev::stress_1e10();
        spec.world.as_mut().unwrap().lod.error_px = 32.0;
        let towers = tower_chunks(&spec);
        // Builds a step: asked for any number, a step makes at most MAX_BUILDS_PER_POLL.
        let mut streaming = Streaming::default();
        streaming.refresh(&spec, &[view_above([300.0, 0.0, 0.0], 4.0)], &[PaneContent::Scene]);
        let queued = streaming.pending();
        assert!(queued > MAX_BUILDS_PER_POLL, "{queued}: more than a step's worth is wanted");
        streaming.step(usize::MAX, f64::INFINITY);
        let first = streaming.made + streaming.cached;
        assert!(first == MAX_BUILDS_PER_POLL as u64, "{first}");
        assert_eq!(streaming.pending(), queued - MAX_BUILDS_PER_POLL);
        let whole = streamed(&spec, Caps::default());
        let wants = whole.frame().map_or(0, |f| f.chunks.len() + f.bricks.len());
        // The resident cap: a cap below what the scene wants keeps the nearest, the towers'
        // chunks first, and says so.
        let cap = towers.len() + 40;
        assert!(wants > cap + 100, "{wants} wanted");
        let mut capped = streamed(&spec, Caps { resident: cap, bytes: MAX_RESIDENT_BYTES });
        let frame = capped.frame().unwrap();
        assert!(frame.chunks.len() + frame.bricks.len() <= cap);
        assert!(towers.iter().all(|k| frame.chunks.contains_key(k)), "every tower chunk is kept");
        assert!(
            capped.take_notes().iter().any(|n| n.contains(&format!("the {cap} that matter most are kept")))
        );
        // Control: with the default cap nothing is cut and nothing is said.
        let mut uncut = streamed(&spec, Caps::default());
        assert!(!uncut.take_notes().iter().any(|n| n.contains("that matter most")));
        // The bytes cap: held after every batch, not only before it (a batch is as wide as the
        // machine's threads), and said once.
        let bytes = whole.bytes() / 5;
        let mut small = streamed(&spec, Caps { resident: MAX_RESIDENT, bytes });
        assert!(small.bytes() <= bytes && small.bytes() > bytes / 2, "{} of {bytes}", small.bytes());
        let notes = small.take_notes();
        assert_eq!(notes.iter().filter(|n| n.contains("no more are made")).count(), 1, "{notes:?}");
        // Control: the default holds everything this scene wants, past the small cap.
        assert!(whole.bytes() > bytes);
        // A cap is never raised past its constant.
        let asked = Caps { resident: usize::MAX, bytes: usize::MAX };
        assert_eq!(Streaming::with_caps(asked).caps(), Caps::default());
    }

    #[test]
    fn shared_coarse_memo_deduplicates_concurrent_builds_and_evicts_to_exact_byte_budget() {
        // `I4`: Verify `SharedCoarseMemo`:
        //   1. Deduplicates 8 concurrent worker requests for the same `(level, key)` via `in_flight_bricks`
        //      + `Condvar`, building the brick once (`brick_builds == 1`) and handing all 8 threads the
        //      same `Arc`, while the single-variable control (`dedupe_in_flight = false`) builds 8 times!
        //   2. Measures exact `CoarseBrick::resident_bytes()` (>= 480 KiB dense payload + B-trees) and
        //      evicts FIFO down to `max_bytes` dynamically when `set_max_bytes` shrinks!
        let spec = cut_spec();
        let world = Arc::new(World::new(spec.world.as_ref().unwrap()));
        let target_key = ChunkKey::new(0, 0, -1);

        let memo = Arc::new(SharedCoarseMemo::default());
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let results: Vec<Arc<cav_core::voxel::coarse::CoarseBrick>> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    let memo = Arc::clone(&memo);
                    let world = Arc::clone(&world);
                    let barrier = Arc::clone(&barrier);
                    scope.spawn(move || {
                        barrier.wait();
                        memo.get_brick(&world, 1, target_key).unwrap().expect("non-empty L1 brick")
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        assert_eq!(
            memo.brick_builds.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "8 concurrent threads requesting one coarse brick must deduplicate to 1 build"
        );
        for r in &results[1..] {
            assert!(Arc::ptr_eq(&results[0], r), "all 8 threads must share the single deduplicated Arc");
        }
        let one_bytes = brick_entry_bytes(&results[0]);
        assert!(one_bytes >= 480 * 1024, "exact CoarseBrick payload must be >= 480 KiB (got {one_bytes})");

        // Single-variable failing control (`dedupe_in_flight = false`):
        let ctrl_memo = Arc::new(SharedCoarseMemo::default());
        let ctrl_barrier = Arc::new(std::sync::Barrier::new(8));
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let ctrl_memo = Arc::clone(&ctrl_memo);
                let world = Arc::clone(&world);
                let ctrl_barrier = Arc::clone(&ctrl_barrier);
                scope.spawn(move || {
                    ctrl_barrier.wait();
                    let _ = ctrl_memo.get_brick_inner(&world, 1, target_key, false).unwrap();
                });
            }
        });
        let ctrl_builds = ctrl_memo.brick_builds.load(std::sync::atomic::Ordering::Relaxed);
        assert_eq!(ctrl_builds, 8, "control: disabling in-flight dedupe must build 8 times");

        // Dynamic byte-budget eviction: load 4 distinct non-empty L1 bricks, then shrink `max_bytes` so
        // `brick_cap = max_bytes * 3 / 4` fits at most 2 bricks, then 0!
        for kx in -2..=1 {
            let _ = memo.get_brick(&world, 1, ChunkKey::new(kx, 0, -1)).unwrap();
        }
        let held_before = memo.inner.lock().unwrap().bricks.len();
        assert!(held_before >= 4, "expected >= 4 cached bricks before trim, got {held_before}");
        let cap_for_two = 2 * one_bytes + 1024;
        memo.set_max_bytes(cap_for_two);
        {
            let g = memo.inner.lock().unwrap();
            assert!(
                g.bricks.len() <= 2,
                "shrinking max_bytes must evict LRU down to <= 2 bricks (got {})",
                g.bricks.len()
            );
            assert!(g.brick_bytes + g.parent_bytes <= cap_for_two);
        }
        memo.set_max_bytes(0);
        {
            let g = memo.inner.lock().unwrap();
            assert_eq!(g.bricks.len(), 0);
            assert_eq!(g.brick_bytes, 0);
            assert_eq!(g.parent_surfaces.len(), 0);
            assert_eq!(g.parent_bytes, 0);
        }

        // Chunk memo accounting: `chunk_bytes` must always reflect all entries in `chunks` even
        // when external callers (`LiveCut`, `frame.chunks`) hold clones when `trim_chunks` runs.
        let chunk_memo = SharedCoarseMemo::default();
        let mut ext_refs = Vec::new();
        let mut chunk_count = 0usize;
        let mut one_chunk_bytes = 0usize;
        for kx in -3..=3 {
            let k = ChunkKey::new(kx, 0, -1);
            if let Ok(Some(c)) = chunk_memo.get_or_build_chunk(&world, k) {
                one_chunk_bytes = one_chunk_bytes.max(chunk_entry_bytes(&c));
                ext_refs.push(c);
                chunk_count += 1;
            }
        }
        assert!(chunk_count >= 2 && one_chunk_bytes > 0);
        let one_cap = one_chunk_bytes * 4;
        chunk_memo.set_max_bytes(one_cap);
        drop(ext_refs);
        {
            let g = chunk_memo.inner.lock().unwrap();
            assert!(
                g.chunk_bytes <= one_cap / 4,
                "chunk_bytes {} exceeded max_chunk_bytes {}",
                g.chunk_bytes,
                one_cap / 4
            );
            let actual_sum: usize = g.chunks.values().map(|(c, _)| chunk_entry_bytes(c)).sum();
            assert_eq!(g.chunk_bytes, actual_sum);
        }
        chunk_memo.set_max_bytes(0);
        {
            let g = chunk_memo.inner.lock().unwrap();
            assert_eq!(g.chunks.len(), 0);
            assert_eq!(g.chunk_bytes, 0);
        }
    }

    #[test]
    fn town_settle_is_bit_identical_across_thread_counts_and_brick_sink_exchange() {
        // `I5`: Settle `town` (`cut_down(&dev::town(), 40.0)`) under all four combinations of:
        //   (a) single-worker synchronous streaming (`background = false`) vs multi-threaded (`background = true`),
        //   (b) WITH `BrickSink` exchange (`disable_cut_sink = false`) vs WITHOUT (`disable_cut_sink = true`).
        // Assert identical `cuts.list`, `cuts.handover_drawn`, and resident coarse keys across all four
        // runs, and bit-for-bit identical `SurfaceMesh::pack_gpu()` words and `indices` across thread
        // counts both with and without the memo exchange!
        let mut spec = cav_sim::dev::cut_down(&cav_sim::dev::town(), 40.0);
        spec.array.towers.clear();
        spec.world.as_mut().unwrap().lod.error_px = 3.0;
        let view = view_above([6.0, -8.0, 0.0], 55.0);
        let contents = [PaneContent::Scene];

        let run_case = |background: bool, disable_sink: bool, target_v: &ViewSpec| {
            let mut s = Streaming { use_cut: true, disable_cut_sink: disable_sink, ..Streaming::default() };
            s.set_surface_min_level(1);
            s.set_background(background);
            let vs = std::slice::from_ref(target_v);
            s.refresh(&spec, vs, &contents);
            settle_cut(&mut s, &spec, vs, &contents);
            s.refresh(&spec, vs, &contents);
            let list = s.cuts.list(0).unwrap().to_vec();
            let drawn = s.cuts.handover_drawn(0).unwrap();
            let frame = s.frame().unwrap();
            let packed_surfaces: BTreeMap<_, _> =
                frame.surfaces.iter().map(|(&k, sm)| (k, (sm.pack_gpu(), sm.indices.clone()))).collect();
            (list, drawn, packed_surfaces)
        };

        let (list_1, drawn_1, surf_1) = run_case(false, false, &view);
        let (list_bg, drawn_bg, surf_bg) = run_case(true, false, &view);
        let (list_no_sink_1, drawn_no_sink_1, surf_no_sink_1) = run_case(false, true, &view);
        let (list_no_sink_bg, drawn_no_sink_bg, surf_no_sink_bg) = run_case(true, true, &view);

        assert!(!surf_1.is_empty(), "town cut at 55 m must populate smooth coarse SurfaceMesh entries");
        assert_eq!(
            list_1, list_bg,
            "I5: cut list differed between single-worker and multi-thread background settle"
        );
        assert_eq!(list_1, list_no_sink_1, "I5: cut list differed with vs without BrickSink exchange");
        assert_eq!(list_1, list_no_sink_bg, "I5: cut list differed for background settle without BrickSink");
        assert_eq!(
            drawn_1, drawn_bg,
            "I5: handover drawn set differed between 1-thread and background settle"
        );
        assert_eq!(
            drawn_1, drawn_no_sink_1,
            "I5: handover drawn set differed with vs without BrickSink exchange"
        );
        assert_eq!(
            drawn_1, drawn_no_sink_bg,
            "I5: handover drawn set differed for background settle without BrickSink"
        );
        assert_eq!(
            surf_1, surf_bg,
            "I5: packed SurfaceMesh words/indices differed across thread modes (with BrickSink)"
        );
        assert_eq!(
            surf_1, surf_no_sink_1,
            "I5: packed SurfaceMesh words/indices differed with vs without BrickSink"
        );
        assert_eq!(
            surf_no_sink_1, surf_no_sink_bg,
            "I5: packed SurfaceMesh words/indices differed across thread modes (without BrickSink)"
        );

        // Control: moving the camera changes the cut and surface set.
        let other_view = view_above([6.0, -8.0, 0.0], 180.0);
        let (list_far, _, surf_far) = run_case(false, false, &other_view);
        assert_ne!(list_1, list_far, "control: moving camera from 55 m to 180 m must change the cut");
        assert_ne!(surf_1.keys().collect::<Vec<_>>(), surf_far.keys().collect::<Vec<_>>());
    }

    #[test]
    fn default_surface_min_level_routes_mid_lods_to_bricks_and_far_lods_to_surfaces() {
        let mut spec = cav_sim::dev::cut_down(&cav_sim::dev::town(), 40.0);
        spec.array.towers.clear();
        spec.world.as_mut().unwrap().lod.error_px = 4.0;
        let contents = [PaneContent::Scene];
        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        assert_eq!(s.surface_min_level(), DEFAULT_SURFACE_MIN_LEVEL);
        assert_eq!(s.surface_min_level(), 4);

        // Include a high-altitude view so the cut includes L4+ far terrain alongside L1..L3 mid LODs.
        let view_far = view_above([0.0, 0.0, 0.0], 1500.0);
        let view_mid = view_above([0.0, 0.0, 0.0], 120.0);
        for v in [view_mid.clone(), view_far] {
            let vs = [v];
            s.refresh(&spec, &vs, &contents);
            settle_cut(&mut s, &spec, &vs, &contents);
            s.refresh(&spec, &vs, &contents);
            let frame = s.frame().unwrap();
            assert!(
                frame.surfaces.keys().all(|&(lvl, _)| lvl >= 4),
                "L1..L3 must never emit SurfaceMesh entries under default surface_min_level=4"
            );
            assert!(
                frame.bricks.keys().any(|&(lvl, _)| (1..=3).contains(&lvl))
                    || frame.surfaces.keys().any(|&(lvl, _)| lvl >= 4),
                "settled cut must populate mid-LOD bricks or L4+ surfaces"
            );
            assert_eq!(frame.surface_min_level, 4);
        }

        // Toggling `set_surface_min_level(1)` mid-session evicts stale coarse bricks/surfaces and
        // updates `frame.surface_min_level`.
        s.set_surface_min_level(1);
        assert_eq!(s.surface_min_level(), 1);
        let cleared = s.frame().unwrap();
        assert_eq!(cleared.surface_min_level, 1);
        assert!(cleared.bricks.is_empty() && cleared.surfaces.is_empty());
        let vs = [view_mid];
        s.refresh(&spec, &vs, &contents);
        settle_cut(&mut s, &spec, &vs, &contents);
        s.refresh(&spec, &vs, &contents);
        let after_toggle = s.frame().unwrap();
        assert_eq!(after_toggle.surface_min_level, 1);
        assert!(!after_toggle.surfaces.is_empty());
    }

    #[test]
    fn streaming_bumps_frame_revision_on_content_changes_only() {
        let spec = cut_spec();
        let contents = [PaneContent::Scene];
        let view_a = [view_above([5.0, 5.0, 0.0], 12.0)];
        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        s.refresh(&spec, &view_a, &contents);
        let rev_initial = s.frame().unwrap().revision;
        assert!(rev_initial >= 1, "initial frame revision must be nonzero");

        // Orbiting within the same chunk/cut changes nothing resident: revision must stay steady.
        let mut view_orbit = view_a[0].clone();
        view_orbit.yaw += 15.0;
        s.refresh(&spec, &[view_orbit], &contents);
        assert_eq!(s.frame().unwrap().revision, rev_initial, "steady camera orbit keeps revision");

        // Stepping streaming to make chunks/bricks must bump revision whenever content arrives.
        let mut prev_rev = rev_initial;
        let mut bumped = false;
        for _ in 0..8 {
            let before_counts = s.frame().map(|f| (f.chunks.len(), f.bricks.len(), f.empty.len()));
            let _ = s.step(4, 16.0);
            let after = s.frame().unwrap();
            let after_counts = Some((after.chunks.len(), after.bricks.len(), after.empty.len()));
            assert!(after.revision >= prev_rev);
            if after_counts != before_counts {
                assert!(after.revision > prev_rev, "resident map change must bump revision");
                bumped = true;
            }
            prev_rev = after.revision;
        }
        assert!(bumped, "streaming step must have changed resident maps at least once");

        // Control: changing material density alters `WorldSpec::hash()` and bumps revision.
        let mut altered_spec = spec.clone();
        altered_spec.world.as_mut().unwrap().materials[0].density += 100.0;
        s.refresh(&altered_spec, &view_a, &contents);
        let after_world = s.frame().unwrap().revision;
        assert!(after_world > prev_rev, "world spec change must bump revision");

        // Control: changing `surface_min_level` bumps revision too.
        s.set_surface_min_level(2);
        let after_min_level = s.frame().unwrap().revision;
        assert!(after_min_level > after_world, "surface_min_level change must bump revision");

        // Some(A) -> None -> Some(A) transition must remain strictly monotonic (zero ABA repeat).
        let mut no_world = altered_spec.clone();
        no_world.world = None;
        s.refresh(&no_world, &view_a, &contents);
        assert!(s.frame().is_none());
        s.refresh(&altered_spec, &view_a, &contents);
        let after_reload = s.frame().unwrap().revision;
        assert!(
            after_reload > after_min_level,
            "reload after None must advance revision past {after_min_level}"
        );

        // A brand-new Streaming instance loading the original spec gets a strictly newer revision.
        let mut fresh = Streaming { use_cut: true, ..Streaming::default() };
        fresh.refresh(&spec, &view_a, &contents);
        let rev_fresh = fresh.frame().unwrap().revision;
        assert!(rev_fresh > after_reload, "fresh Streaming instance must not reuse earlier revision");
    }

    #[test]
    fn refused_chunk_is_noted_once_and_never_requeued() {
        let spec = cut_spec();
        let contents = [PaneContent::Scene];
        let view_a = [view_above([5.0, 5.0, 0.0], 12.0)];
        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        s.refresh(&spec, &view_a, &contents);
        let (hash, world) = s.world().expect("world loaded");
        let grid = world.grid;
        let world_arc = Arc::clone(world);
        let bad_want = s.queue.front().copied().expect("queued want");

        assert!(!s.take(hash, &grid, bad_want, Made::Refused("poisoned brick".to_owned())));
        assert_eq!(s.take_notes().len(), 1);
        assert!(!s.take(hash, &grid, bad_want, Made::Refused("poisoned brick".to_owned())));
        assert!(s.take_notes().is_empty(), "duplicate refusal must not leak notes");

        s.sync_cut_wants(&world_arc, true, false, false, false);
        assert!(
            !s.queue.contains(&bad_want),
            "refused want {bad_want:?} must never be re-queued on steady frames"
        );
    }

    #[test]
    fn maker_web_cut_errors_recall_nonblockingly_and_handle_refusals() {
        use std::cell::RefCell;
        use std::rc::Rc;

        use super::maker_web_test as web_maker;

        struct MockCutRemote {
            queue: RefCell<VecDeque<(u64, Vec<u8>)>>,
            ready: RefCell<HashMap<u64, Vec<u8>>>,
            cancelled: RefCell<Vec<u64>>,
            next_ticket: std::cell::Cell<u64>,
            fail_next: std::cell::Cell<bool>,
        }

        impl MockCutRemote {
            fn new() -> Self {
                Self {
                    queue: RefCell::new(VecDeque::new()),
                    ready: RefCell::new(HashMap::new()),
                    cancelled: RefCell::new(Vec::new()),
                    next_ticket: std::cell::Cell::new(1),
                    fail_next: std::cell::Cell::new(false),
                }
            }
            fn complete_one(&self) -> bool {
                let Some((ticket, req)) = self.queue.borrow_mut().pop_front() else {
                    return false;
                };
                let ans = if self.fail_next.replace(false) {
                    Vec::new()
                } else {
                    let wire_req = if let Some(hash) = wire::needs_world(&req) {
                        if let Some(spec) = wire::world_bytes(hash) {
                            wire::with_world(&req, hash, &spec)
                        } else {
                            req
                        }
                    } else {
                        req
                    };
                    wire::serve(&wire_req)
                };
                self.ready.borrow_mut().insert(ticket, ans);
                true
            }
        }

        impl wire::Remote for MockCutRemote {
            fn send(&self, request: Vec<u8>) -> u64 {
                let t = self.next_ticket.get();
                self.next_ticket.set(t + 1);
                self.queue.borrow_mut().push_back((t, request));
                t
            }
            fn take(&self, ticket: u64) -> Option<Vec<u8>> {
                self.ready.borrow_mut().remove(&ticket)
            }
            fn cancel(&self, ticket: u64) {
                self.cancelled.borrow_mut().push(ticket);
                self.queue.borrow_mut().retain(|(t, _)| *t != ticket);
                self.ready.borrow_mut().remove(&ticket);
            }
            fn workers(&self) -> usize {
                2
            }
        }

        let spec = cut_spec();
        let world_spec = spec.world.as_ref().unwrap();
        let world_arc = Arc::new(World::new(world_spec));
        let wire_key = wire::spec_cache_key(world_spec);
        wire::hold_world(wire_key, world_spec);
        let mock = Rc::new(MockCutRemote::new());
        wire::install(mock.clone() as Rc<dyn wire::Remote>);

        let view = view_above([7.0, 6.0, 0.0], 60.0);
        let views = [view];
        let contents = [PaneContent::Scene];

        // Reference settled cut via synchronous `complete()`.
        let mut ref_cuts = cuts::PaneCuts::default();
        ref_cuts.refresh(&world_arc, world_spec.lod.cut_tau_px(), &views, &contents, |_| true);
        ref_cuts.complete();
        ref_cuts.refresh(&world_arc, world_spec.lod.cut_tau_px(), &views, &contents, |_| true);
        let expected_list = ref_cuts.list(0).unwrap().to_vec();

        // Off-thread cut evaluation using `web_maker::Maker` + `CutMemory::recall` + `refresh_known`.
        let mut bg_cuts = cuts::PaneCuts::default();
        bg_cuts.refresh(&world_arc, world_spec.lod.cut_tau_px(), &views, &contents, |_| true);
        assert!(bg_cuts.provisional() > 0, "must start with unknown provisional nodes");
        let memo = Arc::new(SharedCoarseMemo::default());
        let mut maker = web_maker::Maker::new(
            world_spec.hash(),
            wire_key,
            true,
            4,
            Arc::clone(&world_arc),
            None,
            memo,
            2,
        );

        let mut refused = HashSet::new();
        for _ in 0..500 {
            if bg_cuts.provisional() == 0 {
                break;
            }
            let answers = maker.take_cut_errors();
            if !answers.is_empty() {
                let mut delta = CutMemory::default();
                let mut count = 0u64;
                for (w, res) in answers {
                    match res {
                        Ok((info, geom, app, _)) => {
                            delta.insert(w, info, geom, app);
                            count += 1;
                        }
                        Err(_) => {
                            refused.insert(w);
                            delta.insert(
                                w,
                                cav_sim::world::cut::NodeInfo { empty: false, error: 0, cost: 1 },
                                0,
                                0,
                            );
                        }
                    }
                }
                bg_cuts.recall(&delta);
                bg_cuts.record_external_builds(count);
            }
            let _ = bg_cuts.refresh_known();
            for w in bg_cuts.provisional_nodes(4) {
                if !maker.cut_in_flight.contains(&w) && !refused.contains(&w) {
                    maker.send_cut_error(w);
                }
            }
            assert!(
                mock.complete_one() || bg_cuts.provisional() == 0,
                "workers must make forward progress until provisional == 0"
            );
        }
        assert_eq!(bg_cuts.provisional(), 0);
        bg_cuts.refresh(&world_arc, world_spec.lod.cut_tau_px(), &views, &contents, |_| true);
        assert_eq!(
            bg_cuts.list(0).unwrap(),
            expected_list.as_slice(),
            "worker cut-error recall must converge to bit-identical cut list"
        );

        // Refusal + Drop cancellation control: an empty worker answer inserts fallback so the node
        // is never retried infinitely, and dropping `Maker` cancels pending cut tickets.
        let bad_node = (2u8, ChunkKey::new(0, 0, 0));
        mock.fail_next.set(true);
        maker.send_cut_error(bad_node);
        assert!(maker.cut_in_flight.contains(&bad_node));
        assert!(mock.complete_one());
        let refused_ans = maker.take_cut_errors();
        assert_eq!(refused_ans.len(), 1);
        assert!(refused_ans[0].1.is_err());
        assert!(!maker.cut_in_flight.contains(&bad_node));

        maker.send_cut_error((3u8, ChunkKey::new(0, 0, 0)));
        drop(maker);
        assert_eq!(mock.cancelled.borrow().len(), 1, "Drop must cancel pending cut tickets");
    }

    #[test]
    #[ignore = "paired Wave 7 release CPU microbenchmark (cut evaluation & alpine-valley load)"]
    fn opt_wave7_bench_cut_and_load() {
        let t_load = web_time::Instant::now();
        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let load_ron_ms = t_load.elapsed().as_secs_f64() * 1e3;

        let world_spec = spec.world.as_ref().expect("alpine-valley world");
        let t_world = web_time::Instant::now();
        let world_arc = Arc::new(World::new(world_spec));
        let world_new_ms = t_world.elapsed().as_secs_f64() * 1e3;

        let t_validate = web_time::Instant::now();
        spec.validate().expect("alpine-valley valid");
        let spec_validate_ms = t_validate.elapsed().as_secs_f64() * 1e3;

        let t_wval = web_time::Instant::now();
        world_spec.validate().expect("world valid");
        let world_val_ms = t_wval.elapsed().as_secs_f64() * 1e3;

        let t_rigval = web_time::Instant::now();
        for (i, body) in spec.bodies.iter().enumerate() {
            if let Some(rig) = &body.rig {
                rig.validate(&format!("bodies[{i}].rig"), &spec.materials).expect("rig valid");
            }
        }
        let rig_val_ms = t_rigval.elapsed().as_secs_f64() * 1e3;

        let t_compiled = web_time::Instant::now();
        for body in &spec.bodies {
            if let Some(rig) = &body.rig {
                let _ = rig.compiled().expect("rig compiled");
            }
        }
        let rig_compiled_ms = t_compiled.elapsed().as_secs_f64() * 1e3;

        let t_key = web_time::Instant::now();
        let wire_key = wire::spec_cache_key(world_spec);
        let spec_key_ms = t_key.elapsed().as_secs_f64() * 1e3;

        let t_ron_only = web_time::Instant::now();
        let raw_ron = cav_sim::LIBRARY.iter().find(|s| s.name == "alpine-valley").unwrap().ron;
        let parsed_only: SceneSpec = ron::from_str(raw_ron).unwrap();
        let ron_parse_ms = t_ron_only.elapsed().as_secs_f64() * 1e3;

        let mut expanded = parsed_only;
        let t_exp = web_time::Instant::now();
        expanded.expand_trees().unwrap();
        let expand_trees_ms = t_exp.elapsed().as_secs_f64() * 1e3;

        let view = view_above([10.0, -92.0, 18.0], 60.0);
        let views = [view];
        let contents = [PaneContent::Scene];

        // Synchronous step(6.0) on first unknown cut nodes (the old browser main-thread path).
        let mut sync_cuts = cuts::PaneCuts::default();
        sync_cuts.refresh(&world_arc, world_spec.lod.cut_tau_px(), &views, &contents, |_| true);
        let initial_prov = sync_cuts.provisional();
        let t_sync = web_time::Instant::now();
        let _ = sync_cuts.step(6.0);
        let sync_cut_step_ms = t_sync.elapsed().as_secs_f64() * 1e3;

        // Async worker step: enqueue provisional_nodes via wire + recall + refresh_known(allowance=0).
        let mut bg_cuts = cuts::PaneCuts::default();
        bg_cuts.refresh(&world_arc, world_spec.lod.cut_tau_px(), &views, &contents, |_| true);
        let t_ui = web_time::Instant::now();
        let nodes = bg_cuts.provisional_nodes(8);
        let mut reqs = Vec::with_capacity(nodes.len());
        for &n in &nodes {
            reqs.push(wire::cut_error_request(wire_key, n));
        }
        let ui_dispatch_us = t_ui.elapsed().as_secs_f64() * 1e6;

        // Simulate worker evaluation + recall + allowance=0 refresh.
        let spec_json = serde_json::to_vec(world_spec).unwrap();
        let _ = wire::serve(&wire::with_world(&reqs[0], wire_key, &spec_json));
        let mut answers = Vec::with_capacity(nodes.len());
        for &n in &nodes {
            let req = wire::cut_error_request(wire_key, n);
            answers.push((n, wire::decode_cut_error_answer(&wire::serve(&req)).unwrap().unwrap()));
        }
        let t_recall = web_time::Instant::now();
        let mut delta = CutMemory::default();
        for (n, (info, geom, app)) in answers {
            delta.insert(n, info, geom, app);
        }
        bg_cuts.recall(&delta);
        bg_cuts.record_external_builds(nodes.len() as u64);
        let _ = bg_cuts.refresh_known();
        let ui_recall_refresh_us = t_recall.elapsed().as_secs_f64() * 1e6;

        eprintln!(
            "OPT_WAVE7_CUT_LOAD alpine-valley: from_ron={load_ron_ms:.2} ms (ron_parse={ron_parse_ms:.2} ms, expand_trees={expand_trees_ms:.2} ms) | \
             spec_validate={spec_validate_ms:.2} ms (world={world_val_ms:.2} ms, rig_val={rig_val_ms:.2} ms, compiled_rigs={rig_compiled_ms:.2} ms) | \
             World::new={world_new_ms:.2} ms | spec_cache_key={spec_key_ms:.2} ms | \
             initial_provisional={initial_prov} | sync_cuts_step={sync_cut_step_ms:.2} ms | \
             bg_dispatch={ui_dispatch_us:.1} us | bg_recall_refresh={ui_recall_refresh_us:.1} us"
        );
    }

    #[test]
    #[ignore = "paired Wave 8D release CPU microbenchmark (simulated 6-worker web world load)"]
    fn opt_wave8d_bench_web_world_load() {
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::mpsc;

        use super::maker_web_test as web_maker;

        struct WorkerPoolRemote {
            txs: Vec<mpsc::Sender<(u64, Vec<u8>)>>,
            rx: mpsc::Receiver<(u64, Vec<u8>)>,
            ready: RefCell<HashMap<u64, Vec<u8>>>,
            next_ticket: std::cell::Cell<u64>,
            next_worker: std::cell::Cell<usize>,
            sent_world: RefCell<Vec<HashSet<u64>>>,
            joins: Vec<std::thread::JoinHandle<()>>,
        }

        impl WorkerPoolRemote {
            fn new(workers: usize) -> Self {
                let (ans_tx, rx) = mpsc::channel();
                let mut txs = Vec::with_capacity(workers);
                let mut joins = Vec::with_capacity(workers);
                for _ in 0..workers {
                    let (job_tx, job_rx) = mpsc::channel::<(u64, Vec<u8>)>();
                    let ans_tx = ans_tx.clone();
                    joins.push(std::thread::spawn(move || {
                        while let Ok((ticket, req)) = job_rx.recv() {
                            let ans = wire::serve(&req);
                            if ans_tx.send((ticket, ans)).is_err() {
                                break;
                            }
                        }
                    }));
                    txs.push(job_tx);
                }
                Self {
                    txs,
                    rx,
                    ready: RefCell::new(HashMap::new()),
                    next_ticket: std::cell::Cell::new(1),
                    next_worker: std::cell::Cell::new(0),
                    sent_world: RefCell::new(vec![HashSet::new(); workers]),
                    joins,
                }
            }
            fn drain_ready(&self) {
                while let Ok((ticket, ans)) = self.rx.try_recv() {
                    self.ready.borrow_mut().insert(ticket, ans);
                }
            }
            fn wait_one(&self) {
                self.drain_ready();
                if self.ready.borrow().is_empty()
                    && let Ok((ticket, ans)) = self.rx.recv()
                {
                    self.ready.borrow_mut().insert(ticket, ans);
                }
                self.drain_ready();
            }
        }

        impl Drop for WorkerPoolRemote {
            fn drop(&mut self) {
                self.txs.clear();
                for j in self.joins.drain(..) {
                    let _ = j.join();
                }
            }
        }

        impl wire::Remote for WorkerPoolRemote {
            fn send(&self, request: Vec<u8>) -> u64 {
                let ticket = self.next_ticket.get();
                self.next_ticket.set(ticket + 1);
                let slot = if let Some(aff) = wire::request_affinity(&request) {
                    (aff as usize) % self.txs.len()
                } else {
                    let s = self.next_worker.get() % self.txs.len();
                    self.next_worker.set(s + 1);
                    s
                };
                let wire_req = if let Some(h) = wire::needs_world(&request)
                    && self.sent_world.borrow_mut()[slot].insert(h)
                    && let Some(spec_json) = wire::world_bytes(h)
                {
                    wire::with_world(&request, h, &spec_json)
                } else {
                    request
                };
                self.txs[slot].send((ticket, wire_req)).expect("worker alive");
                ticket
            }
            fn flush(&self) {
                self.drain_ready();
            }
            fn take(&self, ticket: u64) -> Option<Vec<u8>> {
                self.drain_ready();
                self.ready.borrow_mut().remove(&ticket)
            }
            fn workers(&self) -> usize {
                self.txs.len()
            }
        }

        for (scene_name, eye_pos, target_pos) in [
            ("alpine-valley", [10.0, -92.0, 18.0], [-6.0, 14.0, 20.0]),
            ("aegean-village", [44.0, -76.0, 20.0], [0.0, 10.0, 14.0]),
        ] {
            let spec = cav_sim::load(scene_name).expect(scene_name);
            let world_spec = spec.world.as_ref().expect("world");
            let world_arc = Arc::new(World::new(world_spec));
            let wire_key = wire::spec_cache_key(world_spec);
            wire::hold_world(wire_key, world_spec);

            // 1. Per-level single-node `KIND_CUT_ERROR` latency on a fresh worker thread.
            let spec_json = serde_json::to_vec(world_spec).unwrap();
            let top = cav_sim::world::cut::WorldCut::new(&world_arc)
                .map_or(4, |c| cav_sim::world::cut::CutSource::top_level(&c));
            let eye_v = Vec3::from_array(eye_pos);
            let mut level_reqs = Vec::new();
            for lvl in (1..=top).rev() {
                let (lo, hi) = world_arc.grid.bricks_of(lvl, &world_arc.extent().unwrap());
                let mut best = None;
                let mut best_d = f64::INFINITY;
                for z in lo.z..=hi.z {
                    for y in lo.y..=hi.y {
                        for x in lo.x..=hi.x {
                            let k = ChunkKey::new(x, y, z);
                            if world_arc.reaches_brick(lvl, k) {
                                let d = (world_arc.grid.brick_box(lvl, k).centre() - eye_v).length();
                                if d < best_d {
                                    best_d = d;
                                    best = Some(k);
                                }
                            }
                        }
                    }
                }
                if let Some(k) = best {
                    level_reqs.push((lvl, wire::cut_error_request(wire_key, (lvl, k))));
                }
            }
            let level_ms = std::thread::spawn(move || {
                let init_req =
                    wire::cut_error_request(wire_key, (0, ChunkKey::new(999_999, 999_999, 999_999)));
                let _ = wire::serve(&wire::with_world(&init_req, wire_key, &spec_json));
                let mut out = Vec::new();
                for (lvl, req) in level_reqs {
                    let t0 = web_time::Instant::now();
                    let ans = wire::serve(&req);
                    let ms = t0.elapsed().as_secs_f64() * 1e3;
                    let _ = wire::decode_cut_error_answer(&ans).unwrap().unwrap();
                    out.push((lvl, ms));
                }
                out
            })
            .join()
            .unwrap();
            let level_str: Vec<String> = level_ms.iter().map(|(l, ms)| format!("L{l}={ms:.2}ms")).collect();

            // 2. Simulated 6-worker web load until `PaneCuts` settles + first 32 visible items made.
            let pool = Rc::new(WorkerPoolRemote::new(6));
            wire::install(pool.clone() as Rc<dyn wire::Remote>);
            let mut view =
                ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
            let dir = Vec3::from_array(target_pos) - eye_v;
            view.target = target_pos;
            view.distance = dir.length();
            let horiz = dir.x.hypot(dir.y);
            view.yaw = (-dir.x).atan2(-dir.y).to_degrees();
            view.pitch = (-dir.z).atan2(horiz).to_degrees();
            let views = [view];
            let contents = [PaneContent::Scene];

            let t_load = web_time::Instant::now();
            let mut bg_cuts = cuts::PaneCuts::default();
            bg_cuts.refresh(&world_arc, world_spec.lod.cut_tau_px(), &views, &contents, |_| true);
            let memo = Arc::new(SharedCoarseMemo::default());
            let mut maker = web_maker::Maker::new(
                world_spec.hash(),
                wire_key,
                true,
                DEFAULT_SURFACE_MIN_LEVEL,
                Arc::clone(&world_arc),
                None,
                memo,
                6,
            );
            let mut resident: HashSet<Want> = HashSet::new();
            let mut refused: HashSet<Want> = HashSet::new();
            let mut empty_set: HashSet<Want> = HashSet::new();
            let mut cut_settled_ms = None;
            let mut first_visible_ms = None;
            let mut thirty_two_ms = None;
            let mut cut_jobs = 0usize;
            let mut make_jobs = 0usize;

            loop {
                if t_load.elapsed().as_secs_f64() > 60.0 {
                    break;
                }
                let cut_answers = maker.take_cut_errors();
                if !cut_answers.is_empty() {
                    let mut delta = CutMemory::default();
                    let mut count = 0u64;
                    let mut piggybacked = Vec::new();
                    for (w, res) in cut_answers {
                        match res {
                            Ok((info, geom, app, opt_brick)) => {
                                delta.insert(w, info, geom, app);
                                if let Some(b) = opt_brick {
                                    piggybacked.push((w, b));
                                }
                                count += 1;
                            }
                            Err(_) => {
                                refused.insert(w);
                                delta.insert(
                                    w,
                                    cav_sim::world::cut::NodeInfo { empty: false, error: 0, cost: 1 },
                                    0,
                                    0,
                                );
                            }
                        }
                    }
                    bg_cuts.recall(&delta);
                    bg_cuts.record_external_builds(count);
                    let _ = bg_cuts.refresh_known();
                    let cut_set: HashSet<Want> = bg_cuts.list(0).unwrap_or(&[]).iter().copied().collect();
                    for (w, _) in piggybacked {
                        if cut_set.contains(&w) {
                            resident.insert(w);
                        }
                    }
                }
                for (w, made) in maker.done(false) {
                    match made {
                        Made::Chunk(Some(_)) | Made::Brick(Some(_)) | Made::Coarse(Some(_)) => {
                            resident.insert(w);
                        }
                        Made::Chunk(None) | Made::Brick(None) | Made::Coarse(None) => {
                            empty_set.insert(w);
                        }
                        Made::Refused(_) => {
                            refused.insert(w);
                        }
                        _ => {}
                    }
                }
                let visible_ready = {
                    let cut_list = bg_cuts.list(0).unwrap_or(&[]);
                    cut_list.iter().filter(|w| resident.contains(w)).count()
                };
                if first_visible_ms.is_none() && visible_ready >= 1 {
                    first_visible_ms = Some(t_load.elapsed().as_secs_f64() * 1e3);
                }
                if thirty_two_ms.is_none() && visible_ready >= 32 {
                    thirty_two_ms = Some(t_load.elapsed().as_secs_f64() * 1e3);
                }
                if bg_cuts.provisional() == 0 && cut_settled_ms.is_none() {
                    cut_settled_ms = Some(t_load.elapsed().as_secs_f64() * 1e3);
                }
                if cut_settled_ms.is_some() && thirty_two_ms.is_some() {
                    break;
                }
                let cut_list = bg_cuts.list(0).unwrap_or(&[]);
                let mut wants: Vec<(Want, f64)> = cut_list
                    .iter()
                    .copied()
                    .filter(|w| {
                        !resident.contains(w)
                            && !empty_set.contains(w)
                            && !refused.contains(w)
                            && !maker.in_flight.contains(w)
                            && !(w.0 > 0 && !bg_cuts.is_known(*w))
                    })
                    .map(|w| {
                        let d = (world_arc.grid.brick_box(w.0, w.1).centre() - eye_v).length()
                            / world_arc.grid.brick_side(w.0);
                        (w, d)
                    })
                    .collect();
                wants.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
                let cut_cap = if wants.is_empty() { 12usize } else { 6usize };
                let room = cut_cap.saturating_sub(maker.cut_in_flight.len());
                if room > 0 && bg_cuts.provisional() > 0 {
                    for w in bg_cuts.provisional_nodes(room + maker.cut_in_flight.len() + refused.len()) {
                        if maker.cut_in_flight.len() >= cut_cap {
                            break;
                        }
                        if !maker.cut_in_flight.contains(&w) && !refused.contains(&w) {
                            maker.send_cut_error(w);
                            cut_jobs += 1;
                        }
                    }
                }
                for (w, _) in wants {
                    if maker.in_flight.len() >= 12 {
                        break;
                    }
                    maker.send(w, cav_prof::context());
                    make_jobs += 1;
                }
                pool.wait_one();
            }
            eprintln!(
                "OPT_WAVE8D_BENCH scene={scene_name} cut_levels=[{}] cut_settled_ms={:.1} \
                 first_visible_ms={:.1} visible_32_ms={:.1} cut_jobs={cut_jobs} make_jobs={make_jobs} \
                 cut_nodes={}",
                level_str.join(", "),
                cut_settled_ms.unwrap_or(-1.0),
                first_visible_ms.unwrap_or(-1.0),
                thirty_two_ms.unwrap_or(-1.0),
                bg_cuts.list(0).map_or(0, |l| l.len()),
            );
        }
    }

    #[test]
    fn alpine_valley_web_worker_cut_prioritizes_near_camera_and_piggybacks_bricks() {
        use std::cell::RefCell;
        use std::rc::Rc;

        use super::maker_web_test as web_maker;

        struct DirectWireRemote {
            queue: RefCell<VecDeque<(u64, Vec<u8>)>>,
            ready: RefCell<HashMap<u64, Vec<u8>>>,
            next_ticket: std::cell::Cell<u64>,
        }

        impl DirectWireRemote {
            fn new() -> Self {
                Self {
                    queue: RefCell::new(VecDeque::new()),
                    ready: RefCell::new(HashMap::new()),
                    next_ticket: std::cell::Cell::new(1),
                }
            }
            fn serve_all(&self) -> usize {
                let mut count = 0;
                while let Some((ticket, req)) = self.queue.borrow_mut().pop_front() {
                    let wire_req = if let Some(h) = wire::needs_world(&req)
                        && let Some(spec) = wire::world_bytes(h)
                    {
                        wire::with_world(&req, h, &spec)
                    } else {
                        req
                    };
                    self.ready.borrow_mut().insert(ticket, wire::serve(&wire_req));
                    count += 1;
                }
                count
            }
        }

        impl wire::Remote for DirectWireRemote {
            fn send(&self, request: Vec<u8>) -> u64 {
                let t = self.next_ticket.get();
                self.next_ticket.set(t + 1);
                self.queue.borrow_mut().push_back((t, request));
                t
            }
            fn take(&self, ticket: u64) -> Option<Vec<u8>> {
                self.ready.borrow_mut().remove(&ticket)
            }
            fn workers(&self) -> usize {
                6
            }
        }

        let spec = cav_sim::load("alpine-valley").expect("alpine-valley");
        let world_spec = spec.world.as_ref().expect("world");
        let world_arc = Arc::new(World::new(world_spec));
        let wire_key = wire::spec_cache_key(world_spec);
        wire::hold_world(wire_key, world_spec);
        let remote = Rc::new(DirectWireRemote::new());
        wire::install(remote.clone() as Rc<dyn wire::Remote>);

        let eye_pos = [10.0, -92.0, 18.0];
        let target_pos = [-6.0, 14.0, 20.0];
        let to_eye = Vec3::from_array(eye_pos) - Vec3::from_array(target_pos);
        let mut view = ViewSpec::framing(&spec, NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
        view.target = target_pos;
        view.distance = to_eye.length();
        view.yaw = to_eye.y.atan2(to_eye.x).to_degrees();
        view.pitch = to_eye.z.atan2(to_eye.x.hypot(to_eye.y)).to_degrees();
        let eye_v = cav_sim::world::clipmap::lod_centre(&view);

        let mut cuts = cuts::PaneCuts::default();
        cuts.refresh(&world_arc, world_spec.lod.cut_tau_px(), &[view], &[PaneContent::Scene], |_| true);
        let mut maker = web_maker::Maker::new(
            world_spec.hash(),
            wire_key,
            true,
            DEFAULT_SURFACE_MIN_LEVEL,
            Arc::clone(&world_arc),
            None,
            Arc::new(SharedCoarseMemo::default()),
            6,
        );

        // Provisional nodes must be ordered nearest-to-camera (normalized by brick side) first.
        let prov = cuts.provisional_nodes(64);
        assert!(!prov.is_empty());
        let norms: Vec<f64> = prov
            .iter()
            .map(|&(lvl, k)| {
                let b = world_arc.grid.brick_box(lvl, k);
                let dx = (b.lo.x - eye_v.x).max(eye_v.x - b.hi.x).max(0.0);
                let dy = (b.lo.y - eye_v.y).max(eye_v.y - b.hi.y).max(0.0);
                let dz = (b.lo.z - eye_v.z).max(eye_v.z - b.hi.z).max(0.0);
                (dx * dx + dy * dy + dz * dz).sqrt() / world_arc.grid.brick_side(lvl)
            })
            .collect();
        for w in norms.windows(2) {
            assert!(w[0] <= w[1] + 1e-12, "provisional nodes must be sorted nearest-first: {norms:?}");
        }

        // Run a few fast cut-error waves until L0..L3 nodes near the camera appear, verifying
        // `L4+` evaluates rapidly via `sample_pieces`, `L1..L3` piggybacks `Brick`s, and `L0`
        // chunks around the hero camera return valid occupied matter.
        let mut piggybacked_bricks = 0usize;
        let mut l0_built = 0usize;
        for _wave in 0..8 {
            for w in cuts.provisional_nodes(12) {
                if !maker.cut_in_flight.contains(&w) {
                    maker.send_cut_error(w);
                }
            }
            assert!(remote.serve_all() > 0);
            let mut delta = CutMemory::default();
            let mut count = 0u64;
            for (w, res) in maker.take_cut_errors() {
                let (info, geom, app, opt_brick) = res.expect("cut-error valid");
                if opt_brick.is_some() {
                    piggybacked_bricks += 1;
                }
                delta.insert(w, info, geom, app);
                count += 1;
            }
            cuts.recall(&delta);
            cuts.record_external_builds(count);
            let _ = cuts.refresh_known();
            let list = cuts.list(0).unwrap_or(&[]);
            if list.iter().any(|&(l, _)| l == 0) {
                for &(l, k) in list.iter().filter(|&&(l, _)| l == 0).take(4) {
                    maker.send((l, k), cav_prof::context());
                }
                remote.serve_all();
                for (_w, made) in maker.done(false) {
                    if let Made::Chunk(Some(cells)) = made
                        && !cells.leaves.is_empty()
                    {
                        l0_built += 1;
                    }
                }
                if l0_built > 0 && piggybacked_bricks > 0 {
                    break;
                }
            }
        }
        assert!(piggybacked_bricks > 0, "L1..L3 cut-error jobs must piggyback visual Bricks");
        assert!(l0_built > 0, "near-camera alpine-valley L0 terrain/forest chunks must load rapidly");
    }

    #[test]
    fn non_cut_wants_are_not_starved_when_skip_provisional_is_active() {
        let mut spec = cut_spec();
        if let Some(world) = spec.world.as_mut() {
            world.pieces.push(cav_sim::world::PieceSpec {
                label: "distant_beacon".into(),
                material: 0,
                kind: cav_sim::world::PieceKind::Box { centre: [100.0, 100.0, 0.0], size: [6.0, 6.0, 6.0] },
            });
        }
        let view = view_above([5.0, 5.0, 0.0], 80.0);
        let views = [view];
        let contents = [PaneContent::Scene];
        let non_cut_l1: Want = (1, ChunkKey::new(1, 1, 0));
        let non_cut_list = [non_cut_l1];
        let lists = [Some(non_cut_list.as_slice())];

        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        s.refresh_with(&spec, &views, &contents, &lists);
        let (_, world) = s.world().expect("world loaded");
        let world_arc = Arc::clone(world);
        let prov_cut =
            s.cuts.provisional_nodes(16).into_iter().find(|w| w.0 > 0).expect("provisional cut node");
        assert_ne!(prov_cut, non_cut_l1);
        assert!(!s.cuts.is_known(prov_cut));

        // When `skip_provisional` is true (interactive web frames), provisional cut nodes `w.0 > 0`
        // wait for background `KIND_CUT_ERROR`, while `non_cut_wants` `level > 0` entries must stay
        // queued so tower `LodView` / non-cut panes are never starved.
        s.sync_cut_wants_inner(&world_arc, true, false, false, true);
        assert!(
            s.queue.contains(&non_cut_l1),
            "level > 0 entry in non_cut_wants must NOT be skipped when skip_provisional is true"
        );
        assert!(
            !s.queue.contains(&prov_cut),
            "provisional cut node must be deferred when skip_provisional is true"
        );

        // Control (`skip_provisional == false`, matching `settle_step` where `infinite == true`):
        // provisional cut nodes are NOT deferred.
        s.sync_cut_wants_inner(&world_arc, true, false, false, false);
        assert!(
            s.queue.contains(&prov_cut) && s.queue.contains(&non_cut_l1),
            "when skip_provisional is false, both provisional cut nodes and non_cut_wants must be queued"
        );
    }

    #[test]
    fn incremental_resident_world_bytes_estimate_matches_reference_scan() {
        let spec = cut_spec();
        let views = [view_above([5.0, 5.0, 0.0], 80.0)];
        let contents = [PaneContent::Scene];
        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        s.refresh(&spec, &views, &contents);
        assert_eq!(s.resident_world_bytes_estimate(), s.resident_world_bytes_estimate_slow());
        for _ in 0..200 {
            s.step(MAX_BUILDS_PER_POLL, f64::INFINITY);
            assert_eq!(
                s.resident_world_bytes_estimate(),
                s.resident_world_bytes_estimate_slow(),
                "incremental estimate diverged mid-stream"
            );
            if s.pending() == 0 {
                break;
            }
        }
        // Toggle surface_min_level to exercise fallback brick <-> smooth surface transitions & evictions.
        s.set_surface_min_level(1);
        assert_eq!(s.resident_world_bytes_estimate(), s.resident_world_bytes_estimate_slow());
        s.refresh(&spec, &views, &contents);
        settle_cut(&mut s, &spec, &views, &contents);
        assert_eq!(s.resident_world_bytes_estimate(), s.resident_world_bytes_estimate_slow());

        // Move view far away so retain_resident evicts chunks, bricks, and surfaces.
        let moved = [view_above([120.0, 120.0, 0.0], 20.0)];
        s.refresh(&spec, &moved, &contents);
        assert_eq!(s.resident_world_bytes_estimate(), s.resident_world_bytes_estimate_slow());
    }

    #[test]
    fn scratch_sync_cut_wants_is_deterministic_across_repeated_invocations() {
        let spec = cut_spec();
        let views = [view_above([5.0, 5.0, 0.0], 20.0)];
        let contents = [PaneContent::Scene];
        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        s.refresh(&spec, &views, &contents);
        for _ in 0..10 {
            s.step(MAX_BUILDS_PER_POLL, f64::INFINITY);
        }
        let (_, world_arc) = s.world().expect("world");
        let world_arc = Arc::clone(world_arc);
        s.sync_cut_wants_inner(&world_arc, true, false, false, true);
        let q1 = s.queue.clone();
        let keep1 = s.keep.clone();
        let waiting1 = s.frame.waiting.clone();
        let bytes1 = s.resident_world_bytes_estimate();

        // Repeated invocation reusing SyncScratch must yield identical queue, keep, waiting, and bytes.
        s.sync_cut_wants_inner(&world_arc, true, false, false, true);
        assert_eq!(s.queue, q1);
        assert_eq!(s.keep, keep1);
        assert_eq!(s.frame.waiting, waiting1);
        assert_eq!(s.resident_world_bytes_estimate(), bytes1);
    }

    #[test]
    fn coalesced_cut_refresh_and_in_place_sync_lods_cuts_match_full_refresh() {
        let spec = cut_spec();
        let views = [view_above([5.0, 5.0, 0.0], 80.0), view_above([20.0, 10.0, 0.0], 120.0)];
        let contents = [PaneContent::Scene, PaneContent::Scene];

        let mut s = Streaming { use_cut: true, ..Streaming::default() };
        s.refresh(&spec, &views, &contents);
        // Step with finite budget so cuts stay provisional across multiple panes, then exercise
        // `refresh_known_until` + `handover_frame_into` + `Lods::set_cuts_stamped_in_place`.
        let mut lods_in_place = crate::lod::Lods::default();
        let mut lods_ref = crate::lod::Lods::default();
        lods_in_place.refresh(&views, &contents, None, true);
        lods_ref.refresh(&views, &contents, None, true);

        let sync_both = |s: &Streaming, lods_a: &mut crate::lod::Lods, lods_b: &mut crate::lod::Lods| {
            lods_a.set_cuts_stamped_in_place(
                |p| s.cut_stamp(p),
                |p, h| s.cut_tree_matches(p, h),
                |p, c, h| s.sync_cut_handover_into(p, c, h),
            );
            lods_b.set_cuts_stamped(
                |p| s.cut_stamp(p),
                |p| (s.cut_list(p).map(<[_]>::to_vec), s.cut_handover(p)),
            );
            for pane in 0..views.len() {
                assert_eq!(lods_a.frame(pane), lods_b.frame(pane), "pane {pane} frame mismatch");
            }
        };

        sync_both(&s, &mut lods_in_place, &mut lods_ref);
        // Zero-budget deadline must process at least 1 provisional pane and report `completed_all == false`
        // when multiple panes are provisional, then finish cleanly on the follow-up call.
        let past_deadline = Some(web_time::Instant::now() - web_time::Duration::from_millis(1));
        assert!(s.cuts.provisional() >= 2, "expected multiple provisional panes across views");
        let (_, done_all) = s.cuts.refresh_known_until(past_deadline);
        assert!(!done_all, "expired deadline across multiple provisional panes must yield early");
        let (_, done_rest) = s.cuts.refresh_known_until(None);
        assert!(done_rest, "unbounded follow-up refresh must complete all provisional panes");
        while s.pending() > 0 {
            s.step(MAX_BUILDS_PER_POLL, 3.0);
            sync_both(&s, &mut lods_in_place, &mut lods_ref);
        }
        settle_cut(&mut s, &spec, &views, &contents);
        sync_both(&s, &mut lods_in_place, &mut lods_ref);
    }
}
