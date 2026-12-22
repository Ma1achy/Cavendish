//! The cut of a world kept from one frame to the next, for an application that draws it
//! (S25, `TASK-S25-63`; `docs/research/lod-transitions.md` §5.1, §10).
//!
//! [`super::cut::WorldCut`] makes every node's `E` the moment the cut asks for it, which is right
//! for a test and a read and wrong for a frame: a node's `E` is a coarse brick built from the finest
//! chunks under it (`World::coarse_brick`, 1 to 250 ms), and the frame may not wait for the first
//! cut of a world. A [`LiveCut`] keeps what the cuts have learnt (a small [`NodeInfo`] a node; the
//! bricks themselves are not kept past a bounded memo) and **spends a stated number of builds a
//! call** ([`LiveCut::cut`]'s `allowance`). A node that is not known and cannot be made within the
//! allowance is drawn **as a leaf with `E = 0`**, the way a node that cannot be made at all is
//! ([`CutSource::failures`]): the cut stays a partition, the region is drawn by the node it has,
//! and the node is counted in [`LiveRun::provisional`] so that the caller asks again next frame.
//! A node that cannot be made at all is counted once in [`CutSource::failures`] and kept as an exact
//! leaf: it is not provisional, and nothing waits for it.
//! With enough allowance the cut is exactly [`super::cut::select`] over a [`super::cut::WorldCut`]
//! (the test `a_live_cut_with_all_it_needs_is_the_world_cut`).
//!
//! **Cost.** A node costs 1 in the [`Budget`]: the renderer's limits are in items (a chunk's mesh
//! slot, a brick's slot: [`MAX_CUT_NODES`]), and the surface cells a smooth-mesh renderer would
//! count (`WorldCut`) are not what the present renderer pays. A level-0 node (a chunk) is
//! `empty` when no piece reaches its box and otherwise has `E = 0`, with no brick made for it: the
//! chunk's own matter is the streaming's to make.
//!
//! Frames and units: as [`super::cut`] (the world's frame, units of `1/Q` finest cell).
//!
//! Allowed dependencies: `std`, `cav-core`, the world module.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

#[derive(Clone, Default)]
struct FxBuildHasher;

struct FxHasher(u64);

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }

    #[inline]
    fn write_i64(&mut self, i: i64) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> Self::Hasher {
        FxHasher(0)
    }
}

type NodeMap = HashMap<NodeKey, (NodeInfo, u64, u64), FxBuildHasher>;

use cav_core::voxel::coarse::{BuildOutcome, CoarseBrick, CoarseCache, CoarseSource, Probe};
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};

use super::World;
use super::coarse::CoarseWorld;
use super::cut::{
    Budget, Cut, CutOptions, CutSource, CutState, NodeInfo, NodeKey, View, WorldCut, to_error_units,
};

/// The most nodes a cut for a window may draw: half the renderer's chunk slots and brick slots
/// (`cav_render::world::MAX_CHUNK_SLOTS`, `MAX_BRICK_SLOTS`, each 16,384; the test
/// `crates/cav/tests/cut_budget.rs` holds it within them), so a cut within it never asks a
/// renderer for more than it has room for. In-progress handover replacements and other panes'
/// partitions take slots too: the budget is one pane's cut, not the pool's whole use.
pub const MAX_CUT_NODES: u64 = 8192;

/// The most coarse bricks the memo keeps between builds (each about 400 KB while held): the
/// pyramid of one batch of builds is shared, then let go.
const MAX_KEPT_BRICKS: usize = 48;
/// The most the pyramid holds **during** a call (a settle makes hundreds of builds in one).
const MAX_BRICKS_IN_A_BATCH: usize = 4096;
/// The most retained level-0 [`ChunkCells`] kept across build waves during one live cut.
const MAX_LIVE_CHUNKS: usize = 12_288;
/// Byte cap for retained level-0 [`ChunkCells`] across build waves during one live cut.
const MAX_LIVE_CHUNK_BYTES: usize = 64 << 20;
/// The most retained level-0 [`ChunkCells`] kept across frames while the cut is still settling.
const MAX_KEPT_CHUNKS: usize = 2048;
/// Byte cap for retained level-0 [`ChunkCells`] across frames while the cut is still settling.
const MAX_KEPT_CHUNK_BYTES: usize = 32 << 20;

type ChunkMap = HashMap<ChunkKey, Option<Arc<ChunkCells>>, FxBuildHasher>;

fn chunk_memo_entry_bytes(val: &Option<Arc<ChunkCells>>) -> usize {
    match val {
        Some(c) => 16 + c.bytes(),
        None => 0,
    }
}

#[derive(Default)]
struct ChunkCellMemo {
    entries: ChunkMap,
    order: VecDeque<ChunkKey>,
    pending_flush: HashSet<ChunkKey, FxBuildHasher>,
    bytes: usize,
}

impl ChunkCellMemo {
    fn insert(&mut self, key: ChunkKey, val: Option<Arc<ChunkCells>>, count_cap: usize, byte_cap: usize) {
        if self.entries.contains_key(&key) {
            return;
        }
        self.bytes += chunk_memo_entry_bytes(&val);
        self.entries.insert(key, val);
        self.order.push_back(key);
        self.pending_flush.insert(key);
        self.trim_to(count_cap, byte_cap);
    }

    fn take_all(&mut self) -> (ChunkMap, HashSet<ChunkKey, FxBuildHasher>) {
        self.order.clear();
        self.bytes = 0;
        (std::mem::take(&mut self.entries), std::mem::take(&mut self.pending_flush))
    }

    fn clear_all(&mut self) {
        self.entries.clear();
        self.order.clear();
        self.pending_flush.clear();
        self.bytes = 0;
    }

    fn trim_to(&mut self, count_cap: usize, byte_cap: usize) {
        while self.order.len() > count_cap || self.bytes > byte_cap {
            let Some(old) = self.order.pop_front() else {
                self.bytes = 0;
                break;
            };
            if let Some(removed) = self.entries.remove(&old) {
                self.bytes = self.bytes.saturating_sub(chunk_memo_entry_bytes(&removed));
            }
            self.pending_flush.remove(&old);
        }
    }
}

struct LiveSeqSource<'a> {
    world: &'a World,
    inner: CoarseWorld<'a>,
    chunks: &'a RefCell<ChunkCellMemo>,
}

impl CoarseSource for LiveSeqSource<'_> {
    fn grid(&self) -> &WorldGrid {
        &self.world.grid
    }
    fn densities(&self) -> &[f64] {
        &self.world.densities
    }
    fn colours(&self) -> &[[u8; 3]] {
        &self.world.colours
    }
    fn probe(&self, level: u8, key: ChunkKey) -> Probe {
        self.inner.probe(level, key)
    }
    fn chunk(&self, key: ChunkKey) -> Result<Option<CoarseBrick>, String> {
        if let Some(hit) = self.chunks.borrow().entries.get(&key) {
            return Ok(hit
                .as_deref()
                .map(|c| CoarseBrick::of_chunk_cells(c, &self.world.grid, &self.world.densities)));
        }
        let made = self.world.chunk(key)?.map(|c| Arc::new(ChunkCells::of(&c)));
        let brick =
            made.as_deref().map(|c| CoarseBrick::of_chunk_cells(c, &self.world.grid, &self.world.densities));
        self.chunks.borrow_mut().insert(key, made, MAX_LIVE_CHUNKS, MAX_LIVE_CHUNK_BYTES);
        Ok(brick)
    }
    fn sample(&self, level: u8, key: ChunkKey) -> Option<CoarseBrick> {
        self.inner.sample(level, key)
    }
}

struct LiveBatchSource<'a> {
    world: &'a World,
    inner: CoarseWorld<'a>,
    seed_chunks: &'a ChunkMap,
    local_chunks: RefCell<Vec<(ChunkKey, Option<Arc<ChunkCells>>)>>,
}

impl CoarseSource for LiveBatchSource<'_> {
    fn grid(&self) -> &WorldGrid {
        &self.world.grid
    }
    fn densities(&self) -> &[f64] {
        &self.world.densities
    }
    fn colours(&self) -> &[[u8; 3]] {
        &self.world.colours
    }
    fn probe(&self, level: u8, key: ChunkKey) -> Probe {
        self.inner.probe(level, key)
    }
    fn chunk(&self, key: ChunkKey) -> Result<Option<CoarseBrick>, String> {
        if let Some(hit) = self.seed_chunks.get(&key) {
            return Ok(hit
                .as_deref()
                .map(|c| CoarseBrick::of_chunk_cells(c, &self.world.grid, &self.world.densities)));
        }
        let made = self.world.chunk(key)?.map(|c| Arc::new(ChunkCells::of(&c)));
        let brick =
            made.as_deref().map(|c| CoarseBrick::of_chunk_cells(c, &self.world.grid, &self.world.densities));
        self.local_chunks.borrow_mut().push((key, made));
        Ok(brick)
    }
    fn chunks_batch(&self, keys: &[ChunkKey]) -> Result<Vec<Option<CoarseBrick>>, String> {
        if keys.len() <= 1 {
            return keys.iter().map(|&k| self.chunk(k)).collect();
        }
        let mut out: Vec<Option<Option<CoarseBrick>>> = vec![None; keys.len()];
        let mut missing_indices: Vec<usize> = Vec::with_capacity(keys.len());
        for (i, &k) in keys.iter().enumerate() {
            if let Some(hit) = self.seed_chunks.get(&k) {
                out[i] = Some(
                    hit.as_deref()
                        .map(|c| CoarseBrick::of_chunk_cells(c, &self.world.grid, &self.world.densities)),
                );
            } else {
                missing_indices.push(i);
            }
        }
        let threads = crate::read::threads().min(missing_indices.len());
        if threads <= 1 {
            for i in missing_indices {
                out[i] = Some(self.chunk(keys[i])?);
            }
        } else {
            type BatchChunkResult = Result<(ChunkKey, Option<Arc<ChunkCells>>), String>;
            let built: Vec<BatchChunkResult> = crate::pool::map(threads, missing_indices.len(), &|j| {
                let k = keys[missing_indices[j]];
                self.world.chunk(k).map(|opt| (k, opt.map(|c| Arc::new(ChunkCells::of(&c)))))
            });
            let mut local = self.local_chunks.borrow_mut();
            for (i, res) in missing_indices.into_iter().zip(built) {
                let (k, made) = res?;
                let brick = made
                    .as_deref()
                    .map(|c| CoarseBrick::of_chunk_cells(c, &self.world.grid, &self.world.densities));
                local.push((k, made));
                out[i] = Some(brick);
            }
        }
        Ok(out.into_iter().map(|opt| opt.flatten()).collect())
    }
    fn sample(&self, level: u8, key: ChunkKey) -> Option<CoarseBrick> {
        self.inner.sample(level, key)
    }
}

/// What one [`LiveCut::cut`] did.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveRun {
    /// The cut, a partition of the matter the world has.
    pub cut: Cut,
    /// Reached appearance threshold `τ_app,eff` in thousandths of a pixel (`§10.7`).
    pub tau_app_eff_milli: u64,
    /// How many of its drawn nodes are drawn only because their `E` is not known yet (the
    /// allowance ran out before they were made): 0 when the cut is the rule's. The caller asks
    /// again while this is not 0.
    pub provisional: u64,
    /// Exact unknown `level > 0` nodes (`(level, key)`) whose missing `E` affected this cut, in
    /// coarsest-first query order (`provisional == provisional_nodes.len() as u64`).
    pub provisional_nodes: Vec<NodeKey>,
    /// How many coarse bricks this call built (at most the allowance, unless one node's build
    /// itself made others: the pyramid under it is made once and kept for the batch).
    pub built: u64,
}

/// What a [`LiveCut`] has learnt of a world's nodes (`E` and emptiness, a few bytes each), to hand to
/// another live cut of **the same world** ([`LiveCut::remember`], [`LiveCut::recall`]). A node's `E` is a
/// function of the world and the node alone, so adopting it changes how many bricks a settle makes
/// and not what it settles to (`a_recalled_cut_settles_with_no_builds_to_the_same_list`). Made for the
/// gpu flight tests, which fly one world many times and would each pay the town's 1,692 builds (28 s)
/// to settle its first view (TASK-S25-63).
#[derive(Clone, Debug, Default)]
pub struct CutMemory(BTreeMap<NodeKey, (NodeInfo, u64, u64)>);

impl CutMemory {
    /// How many nodes are known.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether nothing is known.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Records `(info, geom_error, app_error)` for `node` in this memory.
    pub fn insert(&mut self, node: NodeKey, info: NodeInfo, geom_error: u64, app_error: u64) {
        self.0.insert(node, (info, geom_error, app_error));
    }

    /// Returns the stored `(NodeInfo, geom_error, app_error)` for `node`, if known.
    #[must_use]
    pub fn get(&self, node: NodeKey) -> Option<(NodeInfo, u64, u64)> {
        self.0.get(&node).copied()
    }

    /// Adds what `other` knows of nodes this does not.
    pub fn merge(&mut self, other: &Self) {
        for (&node, &info) in &other.0 {
            self.0.entry(node).or_insert(info);
        }
    }
}

/// A read-only snapshot of a [`LiveCut`]'s octree domain (`top_level`, `roots`, and which nodes
/// hold no matter), implementing [`CutSource`] without ever building a brick (`TASK-S25-64`).
/// Handed to the renderer inside [`super::lod_view::CutHandover`] so [`super::handover::Handover`]
/// and [`super::handover::Coverage`] run against the same empty-node domain on the GPU side.
#[derive(Clone)]
pub struct CutTree {
    world: Arc<World>,
    top: u8,
    roots: Vec<ChunkKey>,
    /// Nodes where `world.reaches_brick` was true yet `LiveCut` built them and found no matter.
    empty: Arc<BTreeSet<NodeKey>>,
}

impl std::fmt::Debug for CutTree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CutTree")
            .field("top", &self.top)
            .field("roots", &self.roots)
            .field("empty_len", &self.empty.len())
            .finish()
    }
}

impl PartialEq for CutTree {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.world, &other.world)
            && self.top == other.top
            && self.roots == other.roots
            && (Arc::ptr_eq(&self.empty, &other.empty) || self.empty == other.empty)
    }
}

impl Eq for CutTree {}

impl CutSource for CutTree {
    fn top_level(&self) -> u8 {
        self.top
    }

    fn roots(&self) -> Vec<ChunkKey> {
        self.roots.clone()
    }

    fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
        let is_empty = (level..=self.top)
            .any(|m| self.empty.contains(&(m, super::clipmap::ancestor(level, key, m))))
            || !self.world.reaches_brick(level, key);
        NodeInfo { empty: is_empty, error: 0, cost: u64::from(!is_empty) }
    }
}

/// Optional one-way shared brick deposit hook invoked with newly built `level >= 1` coarse bricks
/// (`Some(brick)` or `None` when empty) before [`LiveCut`] prunes its transient pyramid (`TASK-S25-59`).
/// Strictly one-way (`LiveCut` -> streaming memo) so [`LiveCut::info`] never reads worker-cached bricks
/// and cut evaluation remains 100 % independent of worker thread count and scheduling (`I5`).
pub type BrickSink = Arc<dyn Fn(NodeKey, Option<Arc<cav_core::voxel::coarse::CoarseBrick>>) + Send + Sync>;

/// Optional one-way shared chunk deposit hook invoked with level-0 [`ChunkCells`] made during cut
/// evaluation (`I5`), so streaming does not re-voxelise chunks already evaluated by [`LiveCut`].
pub type ChunkSink = Arc<dyn Fn(ChunkKey, Option<Arc<ChunkCells>>) + Send + Sync>;

/// A world's cut with its memory. One per world (a different world is a new one).
pub struct LiveCut {
    world: Arc<World>,
    top: u8,
    roots: Vec<ChunkKey>,
    /// What is known of each node: `E`, separate `(geom_err, app_err)` and emptiness, a few bytes each.
    memo: RefCell<NodeMap>,
    /// Nodes where `reaches_brick` was true yet building found no matter, and their shared snapshot.
    empty_nodes: RefCell<BTreeSet<NodeKey>>,
    empty_snapshot: RefCell<Option<Arc<BTreeSet<NodeKey>>>>,
    /// The pyramid of the builds of one batch, cleared when it passes [`MAX_KEPT_BRICKS`].
    cache: RefCell<CoarseCache>,
    /// Bounded level-0 [`ChunkCells`] reused across waves inside a batch/cut when `world.base.is_none()`.
    chunk_cache: RefCell<ChunkCellMemo>,
    failed: Cell<u64>,
    /// What the call in progress may still build.
    allowance: Cell<u64>,
    built: Cell<u64>,
    /// Unknown `level > 0` nodes queried via [`CutSource::info`] when `allowance == 0` during the
    /// current `select_with_app` pass.
    provisional_misses: RefCell<Vec<NodeKey>>,
    /// The most the pyramid may hold during a call ([`MAX_BRICKS_IN_A_BATCH`]; a test lowers it).
    bound: Cell<usize>,
    /// The most bricks the pyramid has held, after a build (the memory's high-water mark).
    held_most: Cell<usize>,
    sink: Option<BrickSink>,
    chunk_sink: Option<ChunkSink>,
}

impl LiveCut {
    /// What this cut has learnt so far (a copy).
    #[must_use]
    pub fn remember(&self) -> CutMemory {
        CutMemory(self.memo.borrow().iter().map(|(&k, &v)| (k, v)).collect())
    }

    /// Adopts what `memory` knows of nodes this cut does not know yet. `memory` must be of the same
    /// world (the caller's word: a node's `E` is of its world).
    pub fn recall(&self, memory: &CutMemory) {
        let mut memo = self.memo.borrow_mut();
        let mut empty_nodes = self.empty_nodes.borrow_mut();
        let mut changed_empty = false;
        for (&node, &(info, geom, app)) in &memory.0 {
            memo.entry(node).or_insert_with(|| {
                if info.empty && self.world.reaches_brick(node.0, node.1) && empty_nodes.insert(node) {
                    changed_empty = true;
                }
                (info, geom, app)
            });
        }
        if changed_empty {
            *self.empty_snapshot.borrow_mut() = None;
        }
    }

    /// A lightweight, non-building [`CutTree`] snapshot of this world's roots and known-empty nodes.
    #[must_use]
    pub fn tree(&self) -> CutTree {
        let empty = {
            let mut snap = self.empty_snapshot.borrow_mut();
            if let Some(arc) = snap.as_ref() {
                Arc::clone(arc)
            } else {
                let arc = Arc::new(self.empty_nodes.borrow().clone());
                *snap = Some(Arc::clone(&arc));
                arc
            }
        };
        CutTree { world: Arc::clone(&self.world), top: self.top, roots: self.roots.clone(), empty }
    }

    /// The live cut of `world`, or `None` when it holds nothing.
    #[must_use]
    pub fn new(world: Arc<World>) -> Option<Self> {
        let (top, roots) = {
            let source = WorldCut::new(&world)?;
            (source.top_level(), source.roots())
        };
        Some(Self {
            world,
            top,
            roots,
            memo: RefCell::default(),
            empty_nodes: RefCell::default(),
            empty_snapshot: RefCell::default(),
            cache: RefCell::new(CoarseCache::new()),
            chunk_cache: RefCell::default(),
            failed: Cell::new(0),
            allowance: Cell::new(0),
            built: Cell::new(0),
            provisional_misses: RefCell::default(),
            bound: Cell::new(MAX_BRICKS_IN_A_BATCH),
            held_most: Cell::new(0),
            sink: None,
            chunk_sink: None,
        })
    }

    /// Connects an optional one-way shared brick deposit hook (`TASK-S25-59`, `I5`) so coarse bricks
    /// built during cut evaluation are forwarded to streaming's surface mesher without allowing worker
    /// scheduling to influence [`Self::info`].
    pub fn set_brick_sink(&mut self, sink: Option<BrickSink>) {
        self.sink = sink;
    }

    /// Connects an optional one-way shared chunk deposit hook (`I5`) so level-0 [`ChunkCells`] made
    /// during cut evaluation are forwarded to streaming's memo.
    pub fn set_chunk_sink(&mut self, sink: Option<ChunkSink>) {
        self.chunk_sink = sink;
    }

    /// The world it cuts.
    #[must_use]
    pub fn world(&self) -> &Arc<World> {
        &self.world
    }

    /// The most bricks the pyramid has held at once since this was made (the memory's high-water
    /// mark: about 4 MB a brick at the town's pitch).
    #[must_use]
    pub fn most_bricks_held(&self) -> usize {
        self.held_most.get()
    }

    /// How many nodes are known (for the memory ledger and the tests).
    #[must_use]
    pub fn known(&self) -> usize {
        self.memo.borrow().len()
    }

    /// Top octree level of this live cut.
    #[must_use]
    pub const fn top_level(&self) -> u8 {
        self.top
    }

    /// Whether `node`'s error metrics have already been memoized (or adopted via [`Self::recall`]).
    #[must_use]
    pub fn is_known(&self, node: NodeKey) -> bool {
        self.memo.borrow().contains_key(&node)
    }

    /// Computes `(NodeInfo, geom_error, app_error)` from `grid` and a coarse brick build result
    /// (`None` when the node holds no matter). Shared between synchronous builds and off-thread
    /// worker cut-error answers so both emit bit-identical values.
    #[must_use]
    pub fn node_error_from_brick(
        grid: &cav_core::voxel::world::WorldGrid,
        brick: Option<&cav_core::voxel::coarse::CoarseBrick>,
    ) -> (NodeInfo, u64, u64) {
        Self::node_error_from_parts(grid, 0, brick, true)
    }

    /// As [`Self::node_error_from_brick`], distinguishing a proven-empty `None` (`exact == true`)
    /// from an over-budget `sample_pieces` miss on a non-empty subtree (`exact == false`): the
    /// latter is never marked `empty: true` (so [`CutTree`] cannot permanently prune finer thin/sparse
    /// structures below it) and instead carries single-cell error for level `level`.
    #[must_use]
    pub fn node_error_from_parts(
        grid: &cav_core::voxel::world::WorldGrid,
        level: u8,
        brick: Option<&cav_core::voxel::coarse::CoarseBrick>,
        exact: bool,
    ) -> (NodeInfo, u64, u64) {
        match brick {
            Some(brick) => (
                NodeInfo {
                    empty: false,
                    error: to_error_units(grid, f64::from(brick.error.total())),
                    cost: 1,
                },
                to_error_units(grid, f64::from(brick.error.geom_total())),
                to_error_units(grid, f64::from(brick.error.app_total())),
            ),
            None if exact => (NodeInfo { empty: true, error: 0, cost: 0 }, 0, 0),
            None => {
                let cell_err = to_error_units(grid, grid.pitch * f64::from(1u32 << level));
                (NodeInfo { empty: false, error: cell_err, cost: 1 }, cell_err, cell_err)
            }
        }
    }

    /// Heap bytes held: the memo, the empty-node set and any coarse bricks uniquely held in the
    /// transient pyramid (`PR-M2b`, `I4`).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_core::voxel::coarse::CoarseBrick;
        use cav_prof::memory::{btreemap_heap_bytes, hashmap_heap_bytes};
        let cache = self.cache.borrow();
        let unique_bricks: usize = cache
            .values()
            .flatten()
            .filter(|b| Arc::strong_count(b) == 1)
            .map(|b| 16 + size_of::<CoarseBrick>() + b.resident_bytes())
            .sum();
        let chunk_cache = self.chunk_cache.borrow();
        let kept_chunks = chunk_cache.bytes;
        hashmap_heap_bytes::<NodeKey, (NodeInfo, u64, u64)>(self.memo.borrow().capacity())
            + btreemap_heap_bytes::<NodeKey, ()>(self.empty_nodes.borrow().len())
            + self.empty_snapshot.borrow().as_ref().map_or(0, |arc| {
                16 + size_of::<BTreeSet<NodeKey>>() + btreemap_heap_bytes::<NodeKey, ()>(arc.len())
            })
            + btreemap_heap_bytes::<NodeKey, Option<Arc<CoarseBrick>>>(cache.len())
            + unique_bricks
            + hashmap_heap_bytes::<ChunkKey, Option<Arc<ChunkCells>>>(chunk_cache.entries.capacity())
            + kept_chunks
    }

    /// This frame's cut for `view` ([`super::cut::select`] over the nodes this has made and at most
    /// `allowance` it makes now), given last frame's `state`. `budget` is in nodes
    /// ([`MAX_CUT_NODES`] at most).
    #[must_use]
    pub fn cut(
        &self,
        view: &View,
        budget: Option<Budget>,
        options: CutOptions,
        state: &CutState,
        allowance: u64,
    ) -> LiveRun {
        self.cut_until(view, budget, options, state, allowance, None)
    }

    /// As [`Self::cut`], stopping between build waves if `max_duration` elapses (after building at
    /// least one wave).
    #[must_use]
    pub fn cut_until(
        &self,
        view: &View,
        budget: Option<Budget>,
        options: CutOptions,
        state: &CutState,
        allowance: u64,
        max_duration: Option<std::time::Duration>,
    ) -> LiveRun {
        self.cut_with_app_until(
            view,
            view.tau_milli,
            state.tau_eff_milli,
            budget,
            options,
            state,
            allowance,
            max_duration,
        )
    }

    /// As [`Self::cut_until`], with separate first-order appearance threshold degrade up to
    /// `app_cap_milli` (`1 -> 2 px`, `lod-transitions.md` §10.7).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn cut_with_app_until(
        &self,
        view: &View,
        app_cap_milli: u64,
        prev_tau_app_milli: u64,
        budget: Option<Budget>,
        options: CutOptions,
        state: &CutState,
        allowance: u64,
        max_duration: Option<std::time::Duration>,
    ) -> LiveRun {
        if allowance > 1 && self.bound.get() >= MAX_BRICKS_IN_A_BATCH {
            let deadline = max_duration.map(|d| web_time::Instant::now() + d);
            let mut left = allowance;
            let mut total_built = 0u64;
            while left > 0 {
                if total_built > 0 && deadline.is_some_and(|d| web_time::Instant::now() >= d) {
                    break;
                }
                self.allowance.set(0);
                self.built.set(0);
                self.provisional_misses.borrow_mut().clear();
                let probe = super::cut::select_with_app(
                    self,
                    view,
                    app_cap_milli,
                    prev_tau_app_milli,
                    budget,
                    options,
                    state,
                );
                let all_provisional = self.collect_provisional(&probe.cut);
                let pending: Vec<NodeKey> = all_provisional.iter().copied().take(left as usize).collect();
                if pending.is_empty() {
                    let provisional = all_provisional.len() as u64;
                    self.trim_cache(provisional == 0);
                    return LiveRun {
                        cut: probe.cut,
                        tau_app_eff_milli: probe.tau_app_eff_milli,
                        provisional,
                        provisional_nodes: all_provisional,
                        built: total_built,
                    };
                }
                if pending.len() == 1 {
                    self.allowance.set(left);
                    self.built.set(0);
                    self.provisional_misses.borrow_mut().clear();
                    let app_cut = super::cut::select_with_app(
                        self,
                        view,
                        app_cap_milli,
                        prev_tau_app_milli,
                        budget,
                        options,
                        state,
                    );
                    self.allowance.set(0);
                    let built = self.built.get();
                    total_built += built;
                    left = left.saturating_sub(built);
                    if built == 0 || left == 0 {
                        let provisional_nodes = self.collect_provisional(&app_cut.cut);
                        let provisional = provisional_nodes.len() as u64;
                        self.trim_cache(provisional == 0);
                        return LiveRun {
                            cut: app_cut.cut,
                            tau_app_eff_milli: app_cut.tau_app_eff_milli,
                            provisional,
                            provisional_nodes,
                            built: total_built,
                        };
                    }
                    continue;
                }
                let built = self.build_batch_parallel(&pending, deadline, total_built);
                total_built += built;
                left = left.saturating_sub(built);
                if built == 0 {
                    break;
                }
            }
            self.allowance.set(0);
            self.built.set(0);
            self.provisional_misses.borrow_mut().clear();
            let app_cut = super::cut::select_with_app(
                self,
                view,
                app_cap_milli,
                prev_tau_app_milli,
                budget,
                options,
                state,
            );
            let provisional_nodes = self.collect_provisional(&app_cut.cut);
            let provisional = provisional_nodes.len() as u64;
            self.trim_cache(provisional == 0);
            return LiveRun {
                cut: app_cut.cut,
                tau_app_eff_milli: app_cut.tau_app_eff_milli,
                provisional,
                provisional_nodes,
                built: total_built,
            };
        }
        self.allowance.set(allowance);
        self.built.set(0);
        self.provisional_misses.borrow_mut().clear();
        let app_cut = super::cut::select_with_app(
            self,
            view,
            app_cap_milli,
            prev_tau_app_milli,
            budget,
            options,
            state,
        );
        self.allowance.set(0);
        let provisional_nodes = self.collect_provisional(&app_cut.cut);
        let provisional = provisional_nodes.len() as u64;
        self.trim_cache(provisional == 0);
        LiveRun {
            cut: app_cut.cut,
            tau_app_eff_milli: app_cut.tau_app_eff_milli,
            provisional,
            provisional_nodes,
            built: self.built.get(),
        }
    }

    fn collect_provisional(&self, cut: &Cut) -> Vec<NodeKey> {
        let memo = self.memo.borrow();
        let misses = self.provisional_misses.borrow();
        let mut out = Vec::with_capacity(misses.len().min(64));
        let mut seen = HashSet::with_hasher(FxBuildHasher);
        for &(level, key) in misses.iter().chain(cut.drawn.iter()) {
            if level > 0
                && !memo.contains_key(&(level, key))
                && self.world.reaches_brick(level, key)
                && seen.insert((level, key))
            {
                out.push((level, key));
            }
        }
        out
    }

    fn trim_cache(&self, settled: bool) {
        if let Some(sink) = &self.sink {
            for (&k, v) in self.cache.borrow().range((1u8, ChunkKey::new(i64::MIN, i64::MIN, i64::MIN))..) {
                sink(k, v.clone());
            }
        }
        let to_flush: Vec<(ChunkKey, Option<Arc<ChunkCells>>)> = {
            let mut chunk_cache = self.chunk_cache.borrow_mut();
            if settled {
                if self.chunk_sink.is_some() {
                    let (mut entries, pending) = chunk_cache.take_all();
                    pending.into_iter().filter_map(|k| entries.remove(&k).map(|v| (k, v))).collect()
                } else {
                    chunk_cache.clear_all();
                    Vec::new()
                }
            } else {
                let flushed = if self.chunk_sink.is_some() {
                    let pending = std::mem::take(&mut chunk_cache.pending_flush);
                    pending
                        .into_iter()
                        .filter_map(|k| chunk_cache.entries.get(&k).cloned().map(|v| (k, v)))
                        .collect()
                } else {
                    chunk_cache.pending_flush.clear();
                    Vec::new()
                };
                chunk_cache.trim_to(MAX_KEPT_CHUNKS, MAX_KEPT_CHUNK_BYTES);
                flushed
            }
        };
        if let Some(chunk_sink) = &self.chunk_sink {
            for (k, val) in to_flush {
                chunk_sink(k, val);
            }
        }
        if self.cache.borrow().len() > MAX_KEPT_BRICKS {
            self.cache.borrow_mut().clear();
        }
    }

    fn build_brick_sequential(&self, level: u8, key: ChunkKey) -> Result<BuildOutcome, String> {
        let mut cache = self.cache.borrow_mut();
        if self.bound.get() >= MAX_BRICKS_IN_A_BATCH && self.world.base.is_none() {
            let source = LiveSeqSource {
                world: &self.world,
                inner: CoarseWorld::new(&self.world),
                chunks: &self.chunk_cache,
            };
            self.world.coarse_brick_with_source_status(&source, level, key, &mut cache)
        } else {
            self.world.coarse_brick_status(level, key, &mut cache)
        }
    }

    fn record_brick_result(&self, level: u8, key: ChunkKey, made: Result<BuildOutcome, String>) -> NodeInfo {
        let (info, geom_error, app_error) = match made {
            Ok(outcome) => {
                Self::node_error_from_parts(&self.world.grid, level, outcome.brick.as_deref(), outcome.exact)
            }
            Err(_) => {
                // Drawn as it is, counted once and remembered: the caller must not wait for a node
                // that cannot be made (a world over its caps does not heal).
                self.failed.set(self.failed.get() + 1);
                (NodeInfo { empty: false, error: 0, cost: 1 }, 0, 0)
            }
        };
        if info.empty && self.empty_nodes.borrow_mut().insert((level, key)) {
            *self.empty_snapshot.borrow_mut() = None;
        }
        self.memo.borrow_mut().insert((level, key), (info, geom_error, app_error));
        info
    }

    fn trim_cache_after_build(&self, bound: usize) {
        // Finest first (the map is ordered by level): the coarse bricks are what the next builds share.
        let mut cache = self.cache.borrow_mut();
        if bound >= MAX_BRICKS_IN_A_BATCH {
            cache.retain(|&(lvl, _), _| lvl >= 1);
        }
        while cache.len() > bound {
            if let Some((k, v)) = cache.pop_first()
                && k.0 >= 1
                && let Some(sink) = &self.sink
            {
                sink(k, v);
            }
        }
        self.held_most.set(self.held_most.get().max(cache.len()));
    }

    fn build_batch_parallel(
        &self,
        pending: &[NodeKey],
        deadline: Option<web_time::Instant>,
        total_built: u64,
    ) -> u64 {
        let threads = if crate::pool::asked().is_some() {
            crate::read::threads()
        } else {
            std::thread::available_parallelism().map_or(4, |n| n.get()).min(12)
        }
        .min(pending.len())
        .max(1);
        let bound = self.bound.get();
        if threads == 1 {
            // On a single thread (including single-threaded wasm32), build directly in-place
            // against `self.cache` and check `deadline` between bricks to avoid cloning `seed_cache`
            // per brick and stalling the frame mid-wave.
            let mut built = 0u64;
            for &(level, key) in pending {
                if (total_built + built) > 0 && deadline.is_some_and(|d| web_time::Instant::now() >= d) {
                    break;
                }
                let made = self.build_brick_sequential(level, key);
                if let (Some(sink), Ok(outcome)) = (&self.sink, &made)
                    && (outcome.brick.is_some() || outcome.exact)
                {
                    sink((level, key), outcome.brick.clone());
                }
                self.trim_cache_after_build(bound);
                self.record_brick_result(level, key, made);
                built += 1;
            }
            return built;
        }
        type BrickEntry = (NodeKey, Option<Arc<cav_core::voxel::coarse::CoarseBrick>>);
        type BrickBuildResult = Result<BuildOutcome, String>;
        type ChunkEntry = (ChunkKey, Option<Arc<ChunkCells>>);
        type TaskOutput = (BrickBuildResult, Vec<BrickEntry>, Vec<ChunkEntry>, usize);
        let results: Vec<std::sync::Mutex<Option<TaskOutput>>> =
            (0..pending.len()).map(|_| std::sync::Mutex::new(None)).collect();
        let world = &self.world;
        let use_chunk_cache = bound >= MAX_BRICKS_IN_A_BATCH && world.base.is_none();
        {
            let seed_guard = self.cache.borrow();
            let seed_cache: &CoarseCache = &seed_guard;
            let chunk_guard = self.chunk_cache.borrow();
            let seed_chunks: &ChunkMap = &chunk_guard.entries;
            let seed_len = seed_cache.len();
            crate::pool::run(threads, pending.len(), &|idx| {
                // Each task reads the immutable wave snapshot `seed_cache` without cloning it and
                // records only newly built entries in `local_delta`, keeping build results invariant
                // across thread count and completion order.
                let mut local_delta = CoarseCache::new();
                let (level, key) = pending[idx];
                let (made, local_chunks) = if use_chunk_cache {
                    let source = LiveBatchSource {
                        world,
                        inner: CoarseWorld::new(world),
                        seed_chunks,
                        local_chunks: RefCell::new(Vec::new()),
                    };
                    let made = world.coarse_brick_with_seed_and_source_status(
                        &source,
                        level,
                        key,
                        seed_cache,
                        &mut local_delta,
                    );
                    let chunks = source.local_chunks.into_inner();
                    (made, chunks)
                } else {
                    (
                        world.coarse_brick_with_seed_status(level, key, seed_cache, &mut local_delta),
                        Vec::new(),
                    )
                };
                let local_held = seed_len + local_delta.len();
                let keep_fine = bound < MAX_BRICKS_IN_A_BATCH;
                let delta: Vec<BrickEntry> =
                    local_delta.into_iter().filter(|(k, _)| keep_fine || k.0 >= 1).collect();
                *results[idx].lock().expect("result lock") = Some((made, delta, local_chunks, local_held));
            });
        }
        let mut built = 0u64;
        let mut peak = self.held_most.get();
        {
            let mut cache = self.cache.borrow_mut();
            let mut chunk_cache = self.chunk_cache.borrow_mut();
            for (i, &(level, key)) in pending.iter().enumerate() {
                let Some((made, delta, local_chunks, local_held)) = results[i].lock().expect("result").take()
                else {
                    continue;
                };
                peak = peak.max(local_held);
                for (ck, cells) in local_chunks {
                    chunk_cache.insert(ck, cells, MAX_LIVE_CHUNKS, MAX_LIVE_CHUNK_BYTES);
                }
                for (k, v) in delta {
                    match cache.get(&k) {
                        None => {
                            cache.insert(k, v);
                        }
                        Some(Some(existing)) if !existing.exact => {
                            if v.as_ref().is_some_and(|b| b.exact) {
                                cache.insert(k, v);
                            }
                        }
                        Some(_) => {}
                    }
                }
                built += 1;
                self.record_brick_result(level, key, made);
            }
            while cache.len() > bound {
                if let Some((k, v)) = cache.pop_first()
                    && k.0 >= 1
                    && let Some(sink) = &self.sink
                {
                    sink(k, v);
                }
            }
            self.held_most.set(peak.max(cache.len()));
        }
        built
    }
}

impl CutSource for LiveCut {
    fn top_level(&self) -> u8 {
        self.top
    }

    fn roots(&self) -> Vec<ChunkKey> {
        self.roots.clone()
    }

    fn info(&self, level: u8, key: ChunkKey) -> NodeInfo {
        if let Some(&(info, _, _)) = self.memo.borrow().get(&(level, key)) {
            return info;
        }
        if !self.world.reaches_brick(level, key) {
            let empty = NodeInfo { empty: true, error: 0, cost: 0 };
            self.memo.borrow_mut().insert((level, key), (empty, 0, 0));
            return empty;
        }
        if level == 0 {
            let chunk = NodeInfo { empty: false, error: 0, cost: 1 };
            self.memo.borrow_mut().insert((level, key), (chunk, 0, 0));
            return chunk;
        }
        let left = self.allowance.get();
        if left == 0 {
            // Not known and not to be made now: drawn as it is, asked again later (not kept).
            self.provisional_misses.borrow_mut().push((level, key));
            return NodeInfo { empty: false, error: 0, cost: 1 };
        }
        self.allowance.set(left - 1);
        self.built.set(self.built.get() + 1);
        let made = self.build_brick_sequential(level, key);
        if let (Some(sink), Ok(outcome)) = (&self.sink, &made)
            && (outcome.brick.is_some() || outcome.exact)
        {
            sink((level, key), outcome.brick.clone());
        }
        // Let go of the pyramid as it passes a bound **between builds**, not only between calls: a
        // settle of 256 builds in one call held about 960 MB of it (the PC ran out of memory over the
        // flights, TASK-S25-63). It is only a memo, so this changes no result; the bound is a
        // balance between the memory and the neighbours' shared children (see the module notes).
        self.trim_cache_after_build(self.bound.get());
        self.record_brick_result(level, key, made)
    }

    fn geom_error(&self, level: u8, key: ChunkKey) -> u64 {
        let _ = self.info(level, key);
        self.memo.borrow().get(&(level, key)).map_or(0, |&(_, geom, _)| geom)
    }

    fn app_error(&self, level: u8, key: ChunkKey) -> u64 {
        let _ = self.info(level, key);
        self.memo.borrow().get(&(level, key)).map_or(0, |&(_, _, app)| app)
    }

    fn errors(&self, level: u8, key: ChunkKey) -> (NodeInfo, u64, u64) {
        if let Some(&entry) = self.memo.borrow().get(&(level, key)) {
            return entry;
        }
        let info = self.info(level, key);
        self.memo.borrow().get(&(level, key)).copied().unwrap_or((info, info.error, 0))
    }

    fn failures(&self) -> u64 {
        self.failed.get()
    }
}

#[cfg(test)]
mod tests;
