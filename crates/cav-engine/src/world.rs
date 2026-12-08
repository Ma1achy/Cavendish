//! Streaming the world volume (S4): which chunks and bricks are resident, made from the world's
//! pieces or read from the region-file cache, around every scene pane's camera **and** around
//! every tower (the instrument always has its neighbourhood: `plan/REBUILD.md` §5.3).
//!
//! What is wanted is worked out when the scene or a view changes ([`Streaming::refresh`]): for
//! each pane that shows the scene, its camera's clipmap (`cav_sim::world::clipmap`), level 0 as
//! chunks and the levels above as bricks; for each tower, every chunk within
//! `world.stream.tower_radius` of its atoms' path. Residents no longer wanted are dropped; the
//! rest wait in a queue, nearest first. What is resident and no longer wanted but overlaps
//! something wanted and waiting (a coarser brick round finer chunks not yet made, or finer ones
//! inside a coarser brick) is kept until that is made, so that the renderer has something to draw
//! there ([`Streaming::standing`], the stand-in rule of TASK-S25-17). Each [`Streaming::step`] (once a frame, from
//! `Engine::poll`) makes at most a stated number of them within a stated time, so the frame is
//! never held for long and the work is the same in a page, which has one thread.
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

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::sync::Arc;

use cav_core::Vec3;
use cav_core::voxel::world::{ChunkCells, ChunkKey};
use cav_sim::world::World;
use cav_sim::world::clipmap::{WorldFrame, level_count_with, levels, lod_centre, ring, stand_ins};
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

#[path = "world/save.rs"]
mod save;

#[path = "world/cuts.rs"]
mod cuts;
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
pub const STEP_MILLISECONDS: f64 = 6.0;
/// The most keys known to be empty that are remembered (past it they are forgotten and made
/// again if wanted).
pub const MAX_KNOWN_EMPTY: usize = 1 << 20;

/// One thing to make: a chunk (level 0) or a brick of a level above.
type Want = (u8, ChunkKey);

/// What making one thing gave.
enum Made {
    /// A chunk read from the cache (`None`: made empty before).
    Cached(Option<ChunkCells>),
    /// A chunk made now.
    Chunk(Option<ChunkCells>),
    /// A chunk made now and already written to the cache (by a background thread).
    #[allow(dead_code)] // made only by the native threads (`world/maker_native.rs`)
    Stored(Option<ChunkCells>),
    /// A brick made now.
    Brick(Option<cav_core::voxel::world::Brick>),
    /// A chunk that could not be made, and why.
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
    known_empty: HashSet<Want>,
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
    /// Whether the bytes cap stopped the making since the last refresh (said once).
    full: bool,
    /// How many chunks and bricks have been made, and how many read from the cache.
    pub made: u64,
    /// See `made`.
    pub cached: u64,
    /// How many things made on the background threads were let go on arrival, the camera having
    /// moved on (for tests: the late arrival's path is taken).
    pub let_go: u64,
    /// What is resident though no longer wanted, kept because something wanted that overlaps
    /// its box is not yet made (the stand-in rule, TASK-S25-17): dropped when nothing it stands
    /// in for is waiting any more.
    standing: HashSet<Want>,
    /// The control of `gpu_no_holes_while_flying_controls` (TASK-S25-17): drop what is no
    /// longer wanted at once, as S4 did, so that a region whose new level is not made yet holds
    /// nothing the renderer has not drawn before. Never set it in the application.
    pub without_stand_ins: bool,
    /// Whether chunks and bricks are made on threads of their own ([`Streaming::set_background`]).
    background: bool,
    /// The control of `gpu_no_holes_while_flying_off_the_frame` (the S25 interim review's I1):
    /// a stand-in let go as soon as what it covers is handed to a background thread, as the first
    /// build of TASK-S25-10 did. Never set it in the application.
    pub stand_ins_go_when_handed_out: bool,
    /// The control of `gpu_the_seams_dither_does_not_crawl` (TASK-S25-27): the levels counted
    /// as before, the last one covering the world to its box's edge, so that the next coarser
    /// level, and the seams' band it fades to, comes into being at a snap over the world. Never set
    /// it in the application.
    pub levels_to_the_edge: bool,
    /// Whether the camera's panes want and draw the cut (`TASK-S25-63`, [`cuts::PaneCuts`]) and not
    /// the clipmap (`cav_sim::world::clipmap`: levels in snapped boxes, the seams' band), which is
    /// the control. Off in a bare `Streaming` (the tests of the machinery under it are the
    /// clipmap's, and the gpu tests hand the renderer no cut); the engine turns it on
    /// ([`crate::Engine::set_clipmap`] turns it off again, for the controls).
    pub use_cut: bool,
    /// Each camera pane's cut (the nodes it wants and the renderer draws), and what is not yet known
    /// of it ([`Self::step`] makes it).
    cuts: cuts::PaneCuts,
    /// Whether a step changed a pane's cut: the engine asks again ([`Self::take_cut_dirty`]).
    cut_dirty: bool,
    /// What the last refresh wanted (and kept standing): something made after the camera moved on
    /// is let go when it arrives.
    keep: HashSet<Want>,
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

    /// The caps it holds itself to.
    #[must_use]
    pub fn caps(&self) -> Caps {
        self.caps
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
        } else if self.known_empty.contains(&(0, key)) {
            ChunkLookup::Empty
        } else {
            ChunkLookup::Missing
        }
    }

    /// What streaming has said since it was last asked; taken once.
    pub fn take_notes(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notes)
    }

    /// How many resident chunks and bricks are held only as stand-ins (no longer wanted, kept
    /// until what they stand in for is made).
    #[must_use]
    pub fn standing(&self) -> usize {
        self.standing.len()
    }

    /// How many are waiting to be made, and how many nodes of the cameras' cuts are drawn only
    /// because their error is not made yet (`TASK-S25-63`).
    #[must_use]
    pub fn pending(&self) -> usize {
        self.queue.len() + self.in_flight().len() + self.cuts.provisional() as usize
    }

    /// Pane `pane`'s cut: the nodes its camera draws of the world and the streaming wants,
    /// `(level, key)` (`cav_sim::world::cut`, a partition of the world's matter); `None` for a pane
    /// that takes none (a LOD view's, a scene with no world, [`Self::use_cut`] off).
    #[must_use]
    pub fn cut_list(&self, pane: usize) -> Option<&[Entry]> {
        self.cuts.list(pane)
    }

    /// The largest `τ_eff` over the cameras' cuts, thousandths of a pixel, and whether a node
    /// budget set a cut (`cav_sim::world::cut::Cut::tau_eff_milli`).
    #[must_use]
    pub fn cut_tau_eff(&self) -> (u64, bool) {
        self.cuts.tau_eff_milli()
    }

    /// Whether a step changed a cut since this was last asked (taken once): the cameras want
    /// something else now, so [`Self::refresh_with`] must be asked again.
    pub fn take_cut_dirty(&mut self) -> bool {
        std::mem::take(&mut self.cut_dirty)
    }

    /// Bytes resident.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Total heap bytes currently held by this `Streaming` instance (`frame`, `world`, `known_empty`,
    /// `queue`, `standing`, `keep`, `notes`, `asked`).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_prof::memory::hashset_heap_bytes;
        let world_bytes =
            self.world.as_ref().map_or(0, |(_, w)| 16 + size_of::<World>() + w.resident_bytes());
        let notes_bytes = self.notes.capacity() * size_of::<String>()
            + self.notes.iter().map(String::capacity).sum::<usize>();
        world_bytes
            + self.frame.resident_bytes()
            + self.cuts.resident_bytes()
            + hashset_heap_bytes::<Want>(self.known_empty.capacity())
            + self.queue.capacity() * size_of::<Want>()
            + hashset_heap_bytes::<Want>(self.standing.capacity())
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
        let Some(world_spec) = &spec.world else {
            self.maker.take();
            let (without_stand_ins, background) = (self.without_stand_ins, self.background);
            let stand_ins_go_when_handed_out = self.stand_ins_go_when_handed_out;
            let levels_to_the_edge = self.levels_to_the_edge;
            let use_cut = self.use_cut;
            *self = Self {
                cache: self.cache.take(),
                caps: self.caps,
                without_stand_ins,
                background,
                stand_ins_go_when_handed_out,
                levels_to_the_edge,
                use_cut,
                ..Self::default()
            };
            return;
        };
        let hash = world_spec.hash();
        if self.world.as_ref().is_none_or(|(h, _)| *h != hash) {
            self.maker.take();
            let cache = self.cache.take();
            *self = Self {
                cache,
                caps: self.caps,
                without_stand_ins: self.without_stand_ins,
                background: self.background,
                stand_ins_go_when_handed_out: self.stand_ins_go_when_handed_out,
                levels_to_the_edge: self.levels_to_the_edge,
                use_cut: self.use_cut,
                ..Self::default()
            };
            self.world = Some((hash, Arc::new(World::new(world_spec))));
        }
        let Some((_, world)) = &self.world else { return };
        let Some(extent) = world.extent() else {
            self.frame = WorldFrame { grid: Some(world.grid), world: hash, ..WorldFrame::default() };
            return;
        };
        let grid = world.grid;
        let n = ring(world_spec.lod.error_px);
        // A camera pane draws the cut (`TASK-S25-63`) unless a LOD view names its list or the clipmap
        // is asked for (the control): its list is wanted below, and its clipmap is not.
        let cut_changed = if !self.use_cut {
            self.cuts = cuts::PaneCuts::default();
            false
        } else {
            self.cuts.refresh(world, world_spec.lod.error_px, views, contents, |pane| {
                lists.get(pane).is_none_or(Option::is_none)
                    && views.get(pane).is_some_and(|v| v.lod_view.is_camera())
            })
        };
        self.cut_dirty |= cut_changed;
        let with_cuts: Vec<Option<&[Entry]>> = (0..views.len().max(lists.len()))
            .map(|pane| lists.get(pane).copied().flatten().or_else(|| self.cuts.list(pane)))
            .collect();
        let lists = &with_cuts[..];
        // Every camera, and the levels enough for the farthest of them to see the whole world.
        let centres: Vec<Vec3> = views
            .iter()
            .zip(contents)
            .enumerate()
            .filter(|(pane, (_, c))| **c == PaneContent::Scene && self.cuts.list(*pane).is_none())
            .map(|(_, (v, _))| lod_centre(v))
            .collect();
        let band = !self.levels_to_the_edge;
        let count = centres.iter().map(|c| level_count_with(&grid, &extent, *c, n, band)).max().unwrap_or(1);
        // The same boxes and towers as last time: nothing to do (a camera moving inside its
        // chunk, or a command that is not about the world).
        let mut asked = vec![hash, n as u64, u64::from(count)];
        for centre in &centres {
            for level in levels(&grid, *centre, n, count) {
                asked.extend(level.lo.iter().map(|v| *v as u64));
            }
        }
        for (n, tower) in spec.array.towers.iter().enumerate() {
            asked.extend(tower.position.map(f64::to_bits));
            asked.push(spec.array.instrument_of(n).tower_height.to_bits());
        }
        asked.push(world_spec.stream.tower_radius.to_bits());
        for list in lists.iter().flatten() {
            asked.push(list.len() as u64);
            asked.extend(list.iter().map(|(l, k)| {
                (u64::from(*l) << 56)
                    ^ ((k.x as u64 & 0xf_ffff) << 36)
                    ^ ((k.y as u64 & 0xf_ffff) << 16)
                    ^ (k.z as u64 & 0xffff)
            }));
        }
        if asked == self.asked {
            return;
        }
        cav_prof::span!(L1, "stream.refresh");
        self.asked = asked;
        let mut wanted: BTreeMap<Want, f64> = BTreeMap::new();
        let mut want = |what: Want, distance: f64| {
            let entry = wanted.entry(what).or_insert(distance);
            *entry = entry.min(distance);
        };
        // Each in the order it matters to the picture: its distance in its own level's bricks
        // (a coarse brick far away is as urgent as a chunk near by), and only where some piece
        // may have matter.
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
        // The panes that draw a tower's cut: its entries (chunks at level 0, bricks above).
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
        for (n, tower) in spec.array.towers.iter().enumerate() {
            let base = Vec3::from_array(tower.position);
            let top = base + Vec3::new(0.0, 0.0, spec.array.instrument_of(n).tower_height);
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
        let mut wanted: Vec<(Want, f64)> = wanted.into_iter().collect();
        wanted.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
        let most = self.caps.resident;
        // What is wanted and not yet resident: the queue below. What is resident and no longer
        // wanted but overlaps some of it stays, standing in for it until it is made (the stand-in
        // rule): its room is taken from the farthest wanted when the cap binds (a hole near the
        // camera is worse than a far brick made later), at most half the cap; the rest is dropped.
        let resident_now = |w: &Want| {
            if w.0 == 0 { self.frame.chunks.contains_key(&w.1) } else { self.frame.bricks.contains_key(w) }
        };
        self.standing = if self.without_stand_ins {
            HashSet::new()
        } else {
            let first: HashSet<Want> = wanted.iter().take(most).map(|(w, _)| *w).collect();
            let unready = wanted
                .iter()
                .take(most)
                .map(|(w, _)| *w)
                .filter(|w| !resident_now(w) && !self.known_empty.contains(w));
            let unwanted = self
                .frame
                .chunks
                .keys()
                .map(|k| (0, *k))
                .chain(self.frame.bricks.keys().copied())
                .filter(|w| !first.contains(w));
            stand_ins(unready, unwanted).into_iter().take(most / 2).collect()
        };
        let room = most - self.standing.len();
        if wanted.len() > room {
            // The towers' chunks are wanted at distance 0, so they are the last to go.
            self.notes.push(format!(
                "the world's cameras and towers want {} chunks and bricks; the {room} that matter most are kept",
                wanted.len()
            ));
            wanted.truncate(room);
        }
        let mut keep: HashSet<Want> = wanted.iter().map(|(w, _)| *w).collect();
        keep.extend(self.standing.iter().copied());
        // Drop what is no longer wanted.
        let mut freed = 0usize;
        self.frame.chunks.retain(|key, cells| {
            let stays = keep.contains(&(0, *key));
            if !stays {
                freed += cells.bytes();
            }
            stays
        });
        self.frame.bricks.retain(|want, _| {
            let stays = keep.contains(want);
            if !stays {
                freed += BRICK_BYTES;
            }
            stays
        });
        self.bytes -= freed.min(self.bytes);
        self.full = false;
        let resident = |w: &Want| {
            if w.0 == 0 { self.frame.chunks.contains_key(&w.1) } else { self.frame.bricks.contains_key(w) }
        };
        let in_flight = self.in_flight();
        self.queue = wanted
            .iter()
            .map(|(w, _)| *w)
            .filter(|w| !resident(w) && !self.known_empty.contains(w) && !in_flight.contains(w))
            .collect();
        self.keep = keep;
        self.frame.grid = Some(grid);
        self.frame.colours.clone_from(&world.colours);
        self.frame.glow.clone_from(&world.glow);
        self.frame.ring = n;
        self.frame.levels = count;
        self.frame.extent = Some(extent);
        self.frame.world = hash;
        self.frame.waiting = self.queue.iter().copied().collect();
        // What is being made for the camera is waiting too; what it no longer wants is not.
        self.frame.waiting.extend(in_flight.iter().filter(|w| self.keep.contains(w)));
        self.frame.pending = self.frame.waiting.len();
        self.sample_gauges();
    }

    fn sample_gauges(&self) {
        cav_prof::gauge!("gauge.stream_queue", self.frame.pending as f64);
        cav_prof::gauge!("gauge.stream_resident_bytes", self.bytes as f64);
        cav_prof::gauge!("gauge.stream_standing", self.standing.len() as f64);
    }

    /// Whether chunks and bricks are made on threads of their own, natively (the engine's
    /// streaming): a step then never waits for them (TASK-S25-10). Off by default, and always off
    /// in a page (one thread): a step makes them itself, so that what is resident after a step is
    /// the same on every machine, which tests need.
    pub fn set_background(&mut self, on: bool) {
        self.background = on && maker::AVAILABLE;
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
        // The cut's unknown nodes first (`TASK-S25-63`): what the cameras want follows from them.
        self.cut_dirty |= if milliseconds.is_infinite() {
            self.cuts.complete()
        } else {
            self.cuts.step(milliseconds.min(STEP_MILLISECONDS))
        };
        // Taken out while it is used, so that the rest of `self` can change; put back below.
        let Some((hash, world)) = self.world.take() else { return false };
        let changed = if self.background {
            self.hand_out(hash, &world, most, milliseconds)
        } else {
            self.make(hash, &world, most, milliseconds)
        };
        self.world = Some((hash, world));
        self.sample_gauges();
        changed
    }

    /// The background step: what has been made taken in, what is queued handed out.
    fn hand_out(&mut self, hash: u64, world: &Arc<World>, most: usize, milliseconds: f64) -> bool {
        let started = web_time::Instant::now();
        if self.maker.as_ref().is_none_or(|m| m.hash != hash) {
            let cache = self.cache.clone();
            self.maker = Some(maker::Maker::new(hash, Arc::clone(world), cache, cav_sim::read::threads()));
        }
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
        // The cache's notes, when no thread holds it (the frame never waits for a file).
        if let Some(note) = self.cache.as_ref().and_then(|c| c.try_lock().ok().and_then(|mut c| c.note())) {
            self.notes.push(note);
        }
        // Handed out: up to `most`, keeping the threads busy (twice as many in flight as
        // threads); the threads read and write the cache themselves.
        let mut left = most.min(MAX_BUILDS_PER_POLL);
        while left > 0 && started.elapsed().as_secs_f64() * 1e3 <= milliseconds {
            let Some(maker) = self.maker.as_ref() else { break };
            if maker.in_flight.len() >= 2 * maker.threads {
                break;
            }
            let Some(want) = self.queue.pop_front() else { break };
            left -= 1;
            if let Some(maker) = self.maker.as_mut() {
                maker.send(want, cav_prof::context());
            }
        }
        self.frame.pending = self.queue.len() + self.maker.as_ref().map_or(0, |m| m.in_flight.len());
        changed | self.let_stand_ins_go()
    }

    /// Takes in one thing made: resident (or remembered empty, or its refusal said), the region
    /// cache written for a chunk made now. True when it became resident.
    fn take(&mut self, hash: u64, grid: &cav_core::voxel::world::WorldGrid, want: Want, made: Made) -> bool {
        let (level, key) = want;
        match made {
            Made::Cached(cells) => {
                self.cached += 1;
                cav_prof::count!(state, "stream.cache_hits", 1);
                self.keep_chunk(want, cells)
            }
            Made::Chunk(cells) => {
                self.made += 1;
                cav_prof::count!(work, "stream.made", 1);
                if self.cache.is_some() {
                    cav_prof::count!(state, "stream.cache_misses", 1);
                }
                if let Some(Ok(mut cache)) = self.cache.as_ref().map(|c| c.lock()) {
                    cache.store(hash, grid, key, cells.as_ref());
                    self.notes.extend(cache.note());
                }
                self.keep_chunk(want, cells)
            }
            Made::Stored(cells) => {
                self.made += 1;
                cav_prof::count!(work, "stream.made", 1);
                cav_prof::count!(state, "stream.cache_misses", 1);
                self.keep_chunk(want, cells)
            }
            Made::Brick(brick) => {
                self.made += 1;
                cav_prof::count!(work, "stream.made", 1);
                match brick {
                    Some(brick) if self.fits(BRICK_BYTES) => {
                        self.bytes += BRICK_BYTES;
                        self.frame.bricks.insert((level, key), Arc::new(brick));
                        true
                    }
                    Some(_) => false,
                    None => {
                        self.forget_empty(want);
                        false
                    }
                }
            }
            Made::Refused(why) => {
                self.notes.push(why);
                false
            }
        }
    }

    fn make(&mut self, hash: u64, world: &World, most: usize, milliseconds: f64) -> bool {
        let started = web_time::Instant::now();
        let mut changed = false;
        let mut left = most.min(MAX_BUILDS_PER_POLL);
        // Batches as wide as the read's threads (one in a page): each thread makes its share of
        // a batch, and the batch is put in the queue's order, so what is resident does not depend
        // on the thread count.
        let threads = cav_sim::read::threads();
        // The longest batch so far this step: a batch that would likely pass the step's time is
        // not started (TASK-S4-27: the step had run a whole batch, 3 to 6 ms natively, past it).
        let mut longest = 0.0f64;
        while left > 0 && !self.queue.is_empty() {
            let spent = started.elapsed().as_secs_f64() * 1e3;
            if spent > milliseconds || (longest > 0.0 && spent + longest > milliseconds) {
                break;
            }
            let batch_started = web_time::Instant::now();
            let width = threads.min(left);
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
                        .map(Made::Cached)
                })
                .collect();
            let make_one = |want: &Want| make_one(world, *want);
            let missing: Vec<usize> = (0..batch.len()).filter(|&i| found[i].is_none()).collect();
            if missing.len() > 1 {
                let prof_ctx = cav_prof::context();
                let results: Vec<(usize, Made)> = std::thread::scope(|scope| {
                    let handles: Vec<_> = missing
                        .iter()
                        .map(|&i| {
                            let want = batch[i];
                            let make_one = &make_one;
                            scope.spawn(move || {
                                let _adopted = cav_prof::adopt(prof_ctx);
                                (i, make_one(&want))
                            })
                        })
                        .collect();
                    handles.into_iter().filter_map(|h| h.join().ok()).collect()
                });
                for (i, made) in results {
                    found[i] = Some(made);
                }
            } else if let Some(&i) = missing.first() {
                found[i] = Some(make_one(&batch[i]));
            }
            for (want, made) in batch.into_iter().zip(found) {
                if let Some(made) = made {
                    changed |= self.take(hash, &world.grid, want, made);
                }
            }
            longest = longest.max(batch_started.elapsed().as_secs_f64() * 1e3);
        }
        self.frame.pending = self.queue.len();
        changed | self.let_stand_ins_go()
    }

    /// Drops the stand-ins (`standing`) that no longer stand in for anything waiting. True when
    /// one went.
    fn let_stand_ins_go(&mut self) -> bool {
        if self.standing.is_empty() {
            return false;
        }
        // Waiting: what is queued, and what is being made on the background threads for what is
        // still wanted (the S25 interim review's I1: counting the queue alone let a stand-in go
        // the step its region was handed to a thread, a hole until it came back).
        let in_flight = if self.stand_ins_go_when_handed_out { HashSet::new() } else { self.in_flight() };
        let waiting =
            self.queue.iter().copied().chain(in_flight.into_iter().filter(|w| self.keep.contains(w)));
        let still: HashSet<Want> = stand_ins(waiting, self.standing.iter().copied()).into_iter().collect();
        let gone: Vec<Want> = self.standing.iter().filter(|w| !still.contains(w)).copied().collect();
        for want in &gone {
            let freed = if want.0 == 0 {
                self.frame.chunks.remove(&want.1).map_or(0, |c| c.bytes())
            } else {
                self.frame.bricks.remove(want).map_or(0, |_| BRICK_BYTES)
            };
            self.bytes -= freed.min(self.bytes);
        }
        self.standing = still;
        !gone.is_empty()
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
    fn keep_chunk(&mut self, want: Want, cells: Option<ChunkCells>) -> bool {
        match cells {
            Some(cells) if !self.fits(cells.bytes()) => false,
            Some(cells) => {
                self.bytes += cells.bytes();
                self.frame.chunks.insert(want.1, Arc::new(cells));
                true
            }
            None => {
                self.forget_empty(want);
                false
            }
        }
    }

    fn forget_empty(&mut self, what: Want) {
        if self.known_empty.len() >= MAX_KNOWN_EMPTY {
            self.known_empty.clear();
        }
        self.known_empty.insert(what);
    }
}

/// Makes one chunk (level 0) or brick of `world`, as wanted.
fn make_one(world: &World, (level, key): Want) -> Made {
    cav_prof::span!(L2, "stream.make", u32::from(level));
    if level == 0 {
        match world.chunk(key) {
            Ok(chunk) => Made::Chunk(chunk.as_ref().map(ChunkCells::of)),
            Err(why) => Made::Refused(format!("chunk {:?} is not drawn: {why}", key.to_array())),
        }
    } else {
        Made::Brick(world.brick(level, key))
    }
}

/// What a resident brick weighs: its bits, mask and materials.
const BRICK_BYTES: usize = cav_core::voxel::world::Brick::WORDS * 4 + 8 + 64 + 64;

#[cfg(test)]
mod tests {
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
    fn settle_cut(
        streaming: &mut Streaming,
        spec: &SceneSpec,
        views: &[ViewSpec],
        contents: &[PaneContent],
    ) {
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

    /// The world the cut tests use: terrain 60 m across at 0.2 m, a house and a wall on it (about
    /// 100 chunks, five levels), no towers (their chunks are wanted by every view), and `τ` of 1 px
    /// so that the cut has levels near and far.
    fn cut_spec() -> SceneSpec {
        use cav_sim::world::{PieceKind, PieceSpec};
        let piece =
            |label: &str, material: usize, kind: PieceKind| PieceSpec { label: label.into(), material, kind };
        let mut spec = SceneSpec::room();
        spec.world = Some(cav_sim::world::WorldSpec {
            pitch: 0.2,
            supersample: 1,
            origin: [0.0; 3],
            materials: vec![
                cav_sim::MaterialSpec::plain("soil", 1800.0, "#78b45a"),
                cav_sim::MaterialSpec::plain("concrete", 2400.0, "#c8bebb"),
            ],
            pieces: vec![
                piece("house", 1, PieceKind::Box { centre: [7.0, 6.0, 1.3], size: [3.4, 3.6, 2.6] }),
                piece(
                    "ground",
                    0,
                    PieceKind::Terrain {
                        lo: [-30.0, -30.0],
                        hi: [30.0, 30.0],
                        bottom: -2.0,
                        level: 0.5,
                        relief: 0.4,
                        wavelength: 9.0,
                        seed: 5,
                    },
                ),
            ],
            stream: cav_sim::world::StreamSpec::default(),
            read: cav_sim::world::WorldReadSpec::default(),
            lod: cav_sim::world::LodSpec { error_px: 1.0 },
            base: cav_sim::world::BaseSpec::Patch,
            hills_frame: [0.0; 2],
            recipe: None,
        });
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
        assert!(!resident_in_cut(clip.frame().unwrap(), &nodes), "the clipmap's wants are the cut's: the control is dead");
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
        assert!(s.cut_list(0).unwrap() != &before[..], "a climb to 3 km changed nothing: the control is dead");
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
    fn a_stand_in_stays_while_its_region_is_made_off_the_frame() {
        // The S25 interim review's I1: natively, what is handed to a background thread is still
        // waiting, so no stand-in goes while something it stands in for is queued or in flight.
        // The camera comes down over the ground (coarse bricks kept as stand-ins for the finer
        // chunks now wanted) and the streaming is stepped until nothing waits: at every step, each
        // stand-in let go has nothing it covers waiting. Control: letting a stand-in go when what
        // it covers is handed out lets some go with their regions still in flight.
        let mut spec = cav_sim::dev::stress_1e10();
        spec.world.as_mut().unwrap().lod.error_px = 32.0;
        let contents = [PaneContent::Scene];
        let mut early = Vec::new();
        for control in [false, true] {
            let mut s = Streaming::default();
            s.set_background(true);
            s.stand_ins_go_when_handed_out = control;
            s.refresh(&spec, &[view_above([300.0, 0.0, 0.0], 400.0)], &contents);
            settle(&mut s);
            s.refresh(&spec, &[view_above([300.0, 0.0, 0.0], 4.0)], &contents);
            assert!(s.standing() > 0, "the camera's descent keeps stand-ins");
            let mut gone_early = 0;
            for _ in 0..100_000 {
                if s.pending() == 0 {
                    break;
                }
                let before = s.standing.clone();
                s.step(MAX_BUILDS_PER_POLL, 1.0);
                let waiting: Vec<Want> = s
                    .queue
                    .iter()
                    .copied()
                    .chain(s.in_flight().into_iter().filter(|w| s.keep.contains(w)))
                    .collect();
                for gone in before.difference(&s.standing) {
                    if !stand_ins(waiting.iter().copied(), [*gone]).is_empty() {
                        gone_early += 1;
                    }
                }
            }
            assert_eq!(s.pending(), 0);
            early.push(gone_early);
        }
        assert_eq!(early[0], 0, "a stand-in went while what it covers was still waiting");
        assert!(early[1] > 0, "the control: the old rule lets some go early: {early:?}");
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
        // Moving the camera drops what it no longer wants, but never a tower's chunks. Since
        // TASK-S25-17 a chunk no longer wanted stays while it stands in for the coarser bricks
        // now wanted over it (no hole as the camera leaves); so at once, every one left there is
        // a stand-in, and once the streaming settles none is left.
        let moved = view_above([-300.0, 200.0, 0.0], 4.0);
        streaming.refresh(&spec, std::slice::from_ref(&moved), &contents);
        let left_behind: Vec<ChunkKey> = streaming
            .frame()
            .unwrap()
            .chunks
            .keys()
            .filter(|k| grid.chunk_box(**k).centre().x > 250.0)
            .copied()
            .collect();
        assert!(
            left_behind.iter().all(|k| streaming.standing.contains(&(0, *k))),
            "a chunk kept that stands in for nothing"
        );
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
}
