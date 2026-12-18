//! The world as one octree of summaries: its chunks (level 0) merged upward into coarser nodes
//! (level 1, 2, …), each node a [`Summary`] of its matter about its own geometric centre
//! (`docs/slices/S5.md` §2 "The world octree"; `docs/research/s5-world-octree.md` §2, §3).
//!
//! **Keys.** Node [`NodeKey`] `(level, key)` is S4's brick key: a cube of `32·2^level` cells
//! ([`WorldGrid::brick_box`]); its parent is `(level + 1, key.parent())`
//! ([`super::clipmap::ancestor`] for several levels at once) and its octant is the low bit of each
//! coordinate (bit 0 +x, bit 1 +y, bit 2 +z, as a voxel tree's nodes).
//!
//! **The build** ([`Octree::build`]). The chunks that may hold matter are found top-down from the
//! world's extent: from the coarsest level at which the extent is at most two bricks a side, each
//! brick that [`World::reaches`] is split into the eight below it, down to chunks
//! ([`chunk_keys`]). Those are voxelised in parallel, a chunk to a thread at a time, on
//! [`crate::read::threads`] threads; each chunk's summary is summed from its cubes about the
//! chunk's centre; the chunk itself is then dropped. Chunks with no matter are left out. Levels
//! are made upward, each parent the [`Summary::sum`] of its children in octant order, until a
//! level has at most [`MAX_ROOTS`] nodes: those are the roots (a world that straddles the
//! lattice's planes through the origin keeps up to eight roots at every level, so a single root
//! is not asked for). The result is the same bits whatever the number of threads: each chunk's
//! summary depends on its key alone, and everything above is made in key order.
//!
//! **After an edit** ([`Octree::update_with`], `docs/slices/S25.md` §2, E2, `WL-O4`). Only the
//! pre-edit ∪ post-edit AABBs of the changed pieces are searched again ([`chunk_keys_within`]);
//! chunks outside those boxes are kept untouched, only the chunks whose matter changed (their tree
//! key changed) are summarised again, and only their ancestors are summed again. Since each
//! summary is a function of its chunk's matter or of its children's, summed in key order, the
//! result is the same bits as a fresh build.
//!
//! **What it keeps.** Summaries and leaf counts only (360 bytes a node, [`Octree::bytes`]); no chunk's
//! cells. Built alone ([`Octree::build`]), the walk ([`super::walk`]) makes again the chunks it
//! opens, by key ([`chunk_cubes`]); built through the world store ([`Octree::build_with`],
//! `super::store::WorldStore::octree_of`), each chunk's tree is made in the same pass and handed
//! to the walk, so that a read voxelises each chunk once.
//!
//! **Caps** (`docs/slices/S5.md` §3.1, X3), counted before anything is reserved: at most
//! [`MAX_READ_CHUNKS_WHOLE`] chunks that may hold matter (and as many bricks at any level of the
//! search), and at most [`MAX_WORLD_NODES`] nodes, refused with words that name the number.
//!
//! Frames and units: the world's frame (x east, y north, z up), metres, kilograms.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};

use cav_core::voxel::Aabb;
use cav_core::voxel::summary::Summary;
use cav_core::voxel::world::{ChunkKey, WorldGrid};

use super::{Cube, World};

/// The most chunks a whole-world octree is made from (chunks that may hold matter), and the
/// most bricks of any one level its search for them keeps. `town` searches 5,454 and has 5,350
/// with matter (`docs/slices/S5.md` §7.2); 2^17 is 24 times that. Their summaries, held while
/// the levels are made, are at most 43 MB (328 bytes each).
pub const MAX_READ_CHUNKS_WHOLE: usize = 131_072;
/// The most nodes of all levels a whole-world octree may have. A world that is one layer of
/// chunks (terrain) has `1 + 1/4 + 1/16 + … = 4/3` nodes a chunk (`town`: 7,064 for 5,350, 1.32),
/// a solid one `8/7`; so `4/3` of [`MAX_READ_CHUNKS_WHOLE`] (174,763) and some room, at most 65 MB
/// at [`Octree::NODE_BYTES`] (360) each.
pub const MAX_WORLD_NODES: usize = 180_000;
/// Levels are made upward until one has at most this many nodes: the roots.
pub const MAX_ROOTS: usize = 8;
/// The coarsest level a node may have: a key's coordinate halved 30 times is 0 or −1.
pub const MAX_LEVEL: u8 = 30;

/// A node of the world's octree: its level (0 a chunk) and its key at that level (S4's brick key).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeKey {
    /// 0 for a chunk; a node of level `l` is `2^l` chunks a side.
    pub level: u8,
    /// Where it is, in units of its own side from the world's origin.
    pub key: ChunkKey,
}

impl NodeKey {
    /// The chunk `key` as a node.
    #[must_use]
    pub const fn chunk(key: ChunkKey) -> Self {
        Self { level: 0, key }
    }

    /// The node of the next level that holds this one.
    #[must_use]
    pub const fn parent(self) -> Self {
        Self { level: self.level + 1, key: self.key.parent() }
    }

    /// Which of its parent's eight it is: bit 0 for +x, bit 1 for +y, bit 2 for +z.
    #[must_use]
    pub fn octant(self) -> u8 {
        let bit = |v: i64| v.rem_euclid(2) as u8;
        bit(self.key.x) | bit(self.key.y) << 1 | bit(self.key.z) << 2
    }

    /// Its child in `octant` (of a node of level 1 or more). In range: a node of level `l ≥ 1`
    /// on a world's grid has coordinates within ±[`cav_core::voxel::world::MAX_KEY`]` / 2^l`, so
    /// `2·k + 1` is within the bound of level `l − 1`.
    #[must_use]
    pub fn child(self, octant: u8) -> Self {
        let bit = |b: u8| i64::from((octant >> b) & 1);
        let k = self.key;
        Self {
            level: self.level.saturating_sub(1),
            key: ChunkKey::new(2 * k.x + bit(0), 2 * k.y + bit(1), 2 * k.z + bit(2)),
        }
    }
}

/// One node: its key, its summary about its own centre, and where its children are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OctNode {
    /// Where it is.
    pub key: NodeKey,
    /// Its matter about the centre of its box ([`Octree::boxed`]).
    pub summary: Summary,
    /// Which octants hold a child with matter (0 for a chunk).
    pub mask: u8,
    /// Where its children start in the octree's child list; as many as bits in `mask`.
    pub first_child: u32,
    /// How many leaf cubes its chunks hold in all: what opening every chunk under it would cost
    /// the kernel (the walk's work cap counts it before a chunk is made).
    pub leaves: u64,
}

/// The world's octree: nodes level by level from the chunks up, each level sorted by key.
#[derive(Clone, Debug, PartialEq)]
pub struct Octree {
    grid: WorldGrid,
    nodes: Vec<OctNode>,
    /// Level `l`'s nodes are `starts[l]..starts[l + 1]`.
    starts: Vec<usize>,
    /// Each node's children, as indices into `nodes`, a run per node in octant order.
    children: Vec<u32>,
}

impl Octree {
    /// The bytes one node takes.
    pub const NODE_BYTES: usize = size_of::<OctNode>();

    /// The octree of `world`'s matter, made on [`crate::read::threads`] threads. `cancelled` is
    /// asked between chunks; `Ok(None)` when it said so.
    ///
    /// # Errors
    /// When the world has more chunks or nodes than the caps, or a chunk cannot be voxelised.
    pub fn build(world: &World, cancelled: &(dyn Fn() -> bool + Sync)) -> Result<Option<Self>, String> {
        Self::build_on(crate::read::threads(), world, cancelled)
    }

    /// [`Self::build`] on `threads` threads (at least one). The result does not depend on it.
    ///
    /// # Errors
    /// As [`Self::build`].
    pub fn build_on(
        threads: usize,
        world: &World,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<Self>, String> {
        Self::build_with(threads, world, cancelled, &|key| chunk_summary(world, key))
    }

    /// [`Self::build_on`] with each chunk's summary and leaf count made by `summary_of` (what
    /// [`chunk_summary`] gives, bit for bit, or the build is not this world's): how the world store
    /// (`super::store`) makes each chunk's tree in the same pass and sums the summary from it, so
    /// that a read voxelises each chunk once. Called once a chunk that may hold matter, on
    /// `threads` threads, in no fixed order; the octree does not depend on that order.
    ///
    /// # Errors
    /// As [`Self::build`], and what `summary_of` refuses.
    pub fn build_with(
        threads: usize,
        world: &World,
        cancelled: &(dyn Fn() -> bool + Sync),
        summary_of: &(dyn Fn(ChunkKey) -> Result<(Summary, u64), String> + Sync),
    ) -> Result<Option<Self>, String> {
        Ok(Self::build_searched(threads, world, cancelled, summary_of)?.map(|(octree, _)| octree))
    }

    /// [`Self::build_with`], and the chunks its search found (sorted): what a later
    /// [`Self::update_with`] is handed as `searched`.
    ///
    /// # Errors
    /// As [`Self::build_with`].
    pub fn build_searched(
        threads: usize,
        world: &World,
        cancelled: &(dyn Fn() -> bool + Sync),
        summary_of: &(dyn Fn(ChunkKey) -> Result<(Summary, u64), String> + Sync),
    ) -> Result<Option<(Self, Vec<ChunkKey>)>, String> {
        cav_prof::span!(L1, "octree.build");
        let Some(keys) = chunk_keys(world, cancelled)? else { return Ok(None) };
        check_nodes(&keys)?;
        let Some(chunks) = summaries(threads, &keys, cancelled, summary_of)? else { return Ok(None) };
        let octree = Self::from_chunks(world.grid, chunks)?;
        cav_prof::count!(work, "octree.nodes_built", octree.nodes.len() as u64);
        Ok(Some((octree, keys)))
    }

    /// The octree over the chunk summaries `chunks` (each `(key, summary about the chunk's
    /// centre, how many leaf cubes it has)`; empty ones dropped; any order, each key once) on
    /// `grid`: what [`Self::build`] makes once the chunks are summarised, and how a test or a base
    /// (TASK-S5-13) makes one from its own.
    ///
    /// # Errors
    /// When a key comes twice or there would be more than [`MAX_WORLD_NODES`] nodes.
    pub fn from_chunks(grid: WorldGrid, chunks: Vec<Counted>) -> Result<Self, String> {
        Self::assemble(grid, chunks, None).map(|(octree, _)| octree)
    }

    /// The octree of `world` after an edit, made from `self`, the octree of the world before it
    /// (on the same grid), whose chunk search found `searched` (sorted): when `dirty` is
    /// `Some(regions)` (the pre-edit ∪ post-edit AABBs of every added, moved, resized, reordered
    /// or deleted piece), [`chunk_keys_within`] searches only `regions` and keeps all chunks
    /// outside `regions` untouched; when `dirty` is `None`, falls back to full [`chunk_keys`].
    /// Only the chunks that changed are summarised again and only their ancestors summed again;
    /// the rest is taken from `self`. `unchanged(key)` says that chunk `key` holds the same matter
    /// as before the edit (`super::store::WorldKeys::tree`); `summary_of` is
    /// [`Self::build_with`]'s. The same bits as [`Self::build_with`] on `world` whenever `dirty`
    /// covers every changed piece's pre-edit and post-edit bounds and `unchanged` is true only of
    /// chunks whose summary and leaf count are what they were
    /// (`the_octree_after_an_edit_is_a_fresh_build`).
    ///
    /// Returns the octree, the chunks the search found now (sorted; the `searched` of the next
    /// update) and what was made again. `Ok(None)` when cancelled.
    ///
    /// # Errors
    /// As [`Self::build_with`].
    #[allow(clippy::too_many_arguments)]
    pub fn update_with(
        &self,
        searched: &[ChunkKey],
        dirty: Option<&[Aabb]>,
        threads: usize,
        world: &World,
        cancelled: &(dyn Fn() -> bool + Sync),
        unchanged: &(dyn Fn(ChunkKey) -> bool + Sync),
        summary_of: &(dyn Fn(ChunkKey) -> Result<(Summary, u64), String> + Sync),
    ) -> Result<Option<(Self, Vec<ChunkKey>, Remade)>, String> {
        cav_prof::span!(L1, "octree.update");
        if let Some(regions) = dirty {
            let ranges: Vec<(ChunkKey, ChunkKey)> =
                regions.iter().filter_map(|r| chunks_overlapping(&world.grid, r)).collect();
            if ranges.is_empty() {
                return Ok(Some((self.clone(), searched.to_vec(), Remade::default())));
            }
            let in_dirty = |k: ChunkKey| {
                ranges.iter().any(|&(lo, hi)| {
                    lo.x <= k.x && k.x <= hi.x && lo.y <= k.y && k.y <= hi.y && lo.z <= k.z && k.z <= hi.z
                })
            };
            let mut within = Vec::new();
            for region in regions {
                let Some(part) = chunk_keys_within(world, region, cancelled)? else { return Ok(None) };
                within.extend(part);
            }
            within.sort_unstable();
            within.dedup();
            let mut keys: Vec<ChunkKey> = searched.iter().copied().filter(|&k| !in_dirty(k)).collect();
            keys.extend(&within);
            keys.sort_unstable();
            check_nodes(&keys)?;
            let mut kept = Vec::with_capacity(self.level(0).len());
            for id in self.level(0) {
                let node = &self.nodes[id];
                let key = node.key.key;
                if !in_dirty(key) && searched.binary_search(&key).is_ok() {
                    kept.push((key, node.summary, node.leaves));
                }
            }
            let mut make = Vec::new();
            for &key in &within {
                if searched.binary_search(&key).is_ok() && unchanged(key) {
                    if let Some(id) = self.find(NodeKey::chunk(key)) {
                        let node = &self.nodes[id];
                        kept.push((key, node.summary, node.leaves));
                    }
                } else {
                    make.push(key);
                }
            }
            let Some(made) = summaries(threads, &make, cancelled, summary_of)? else { return Ok(None) };
            let mut dirty_chunks = make.clone();
            dirty_chunks.extend(
                self.level(0)
                    .map(|id| self.nodes[id].key.key)
                    .filter(|&k| !in_dirty(k) && keys.binary_search(&k).is_err()),
            );
            dirty_chunks.extend(
                self.level(0)
                    .map(|id| self.nodes[id].key.key)
                    .filter(|&k| in_dirty(k) && within.binary_search(&k).is_err()),
            );
            let gone = dirty_chunks.len() - make.len();
            let remade_chunks = made.len();
            kept.extend(made);
            let (octree, ancestors) = Self::assemble(world.grid, kept, Some((self, &dirty_chunks)))?;
            cav_prof::count!(work, "octree.nodes_built", (remade_chunks + ancestors) as u64);
            return Ok(Some((octree, keys, Remade { chunks: make.len(), gone, ancestors })));
        }
        let Some(keys) = chunk_keys(world, cancelled)? else { return Ok(None) };
        check_nodes(&keys)?;
        let mut kept = Vec::new();
        let mut make = Vec::new();
        for &key in &keys {
            // A chunk searched before and holding the same matter is what it was: its node, or
            // nothing when it was empty. One not searched before is made, whatever its key says.
            if searched.binary_search(&key).is_ok() && unchanged(key) {
                if let Some(id) = self.find(NodeKey::chunk(key)) {
                    let node = &self.nodes[id];
                    kept.push((key, node.summary, node.leaves));
                }
            } else {
                make.push(key);
            }
        }
        let Some(made) = summaries(threads, &make, cancelled, summary_of)? else { return Ok(None) };
        // The chunks whose ancestors are summed again: those made, and those that had matter and
        // are no longer searched (empty now).
        let mut dirty: Vec<ChunkKey> = make.clone();
        dirty.extend(
            self.level(0).map(|id| self.nodes[id].key.key).filter(|k| keys.binary_search(k).is_err()),
        );
        let gone = dirty.len() - make.len();
        let remade_chunks = made.len();
        kept.extend(made);
        let (octree, ancestors) = Self::assemble(world.grid, kept, Some((self, &dirty)))?;
        cav_prof::count!(work, "octree.nodes_built", (remade_chunks + ancestors) as u64);
        Ok(Some((octree, keys, Remade { chunks: make.len(), gone, ancestors })))
    }

    /// The octree over `chunks` (as [`Self::from_chunks`]); with `before` (an octree on the same
    /// grid and the chunks changed since it), each node above the chunks none of whose
    /// descendants changed is taken from it, the rest summed again. Also how many nodes above
    /// the chunks were summed.
    fn assemble(
        grid: WorldGrid,
        mut chunks: Vec<Counted>,
        before: Option<(&Self, &[ChunkKey])>,
    ) -> Result<(Self, usize), String> {
        chunks.retain(|(_, s, _)| !s.is_empty());
        chunks.sort_by_key(|(key, _, _)| *key);
        if let Some(twice) = chunks.windows(2).find(|w| w[0].0 == w[1].0) {
            return Err(format!("chunk {:?} is given twice", twice[0].0.to_array()));
        }
        let keys: Vec<ChunkKey> = chunks.iter().map(|(k, _, _)| *k).collect();
        let total = check_nodes(&keys)?;
        let mut nodes = Vec::with_capacity(total);
        nodes.extend(chunks.into_iter().map(|(key, summary, leaves)| OctNode {
            key: NodeKey::chunk(key),
            summary,
            mask: 0,
            first_child: 0,
            leaves,
        }));
        let mut starts = vec![0, nodes.len()];
        let mut children = Vec::with_capacity(total.saturating_sub(keys.len()));
        let mut level = 0u8;
        // The changed nodes of the level below, sorted: their parents are summed again.
        let mut changed: Vec<ChunkKey> = before.map(|(_, dirty)| dirty.to_vec()).unwrap_or_default();
        changed.sort_unstable();
        changed.dedup();
        let mut summed = 0;
        while starts[starts.len() - 1] - starts[starts.len() - 2] > MAX_ROOTS && level < MAX_LEVEL {
            let below = starts[starts.len() - 2]..starts[starts.len() - 1];
            let mut parents: Vec<ChunkKey> = changed.iter().map(|k| k.parent()).collect();
            parents.sort_unstable();
            parents.dedup();
            // Each child under its parent, in octant order; parents then come in key order.
            let mut order: Vec<(ChunkKey, u8, u32)> =
                below.map(|i| (nodes[i].key.key.parent(), nodes[i].key.octant(), i as u32)).collect();
            order.sort_unstable();
            let mut at = 0;
            while at < order.len() {
                let parent = order[at].0;
                let end = at + order[at..].iter().take_while(|o| o.0 == parent).count();
                let key = NodeKey { level: level + 1, key: parent };
                let first_child = children.len() as u32;
                let mask = order[at..end].iter().fold(0u8, |m, o| m | 1 << o.1);
                // Taken as it was when nothing under it changed (then its children are the same
                // nodes with the same summaries, and so is its sum); else summed.
                let was = before
                    .filter(|_| parents.binary_search(&parent).is_err())
                    .and_then(|(old, _)| old.find(key).map(|id| old.nodes[id]))
                    .filter(|old| old.mask == mask);
                let (summary, leaves) = if let Some(old) = was {
                    (old.summary, old.leaves)
                } else {
                    let mut parts = [Summary::empty(cav_core::Vec3::ZERO); 8];
                    let count = end - at;
                    assert!(count <= 8);
                    for (slot, o) in parts[..count].iter_mut().zip(&order[at..end]) {
                        *slot = nodes[o.2 as usize].summary;
                    }
                    let centre = grid.brick_box(key.level, key.key).centre();
                    summed += 1;
                    (
                        Summary::sum(centre, &parts[..count]),
                        order[at..end].iter().map(|o| nodes[o.2 as usize].leaves).sum(),
                    )
                };
                children.extend(order[at..end].iter().map(|o| o.2));
                nodes.push(OctNode { key, summary, mask, first_child, leaves });
                at = end;
            }
            starts.push(nodes.len());
            changed = parents;
            level += 1;
        }
        Ok((Self { grid, nodes, starts, children }, summed))
    }

    /// The world's grid.
    #[must_use]
    pub const fn grid(&self) -> &WorldGrid {
        &self.grid
    }

    /// How many nodes it has, of all levels.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Whether it has no nodes (a world with no matter).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// How many levels it has (0 for an empty octree; 1 when the chunks are the roots).
    #[must_use]
    pub fn levels(&self) -> usize {
        if self.nodes.is_empty() { 0 } else { self.starts.len() - 1 }
    }

    /// The nodes of level `level`, as a range of node indices (empty past the top).
    #[must_use]
    pub fn level(&self, level: usize) -> Range<usize> {
        match (self.starts.get(level), self.starts.get(level + 1)) {
            (Some(&a), Some(&b)) => a..b,
            _ => 0..0,
        }
    }

    /// The roots: the top level's nodes, at most [`MAX_ROOTS`] (more only when the keys ran out
    /// of levels, which no world within the caps does).
    #[must_use]
    pub fn roots(&self) -> Range<usize> {
        self.level(self.levels().saturating_sub(1))
    }

    /// Node `id`.
    ///
    /// # Panics
    /// When `id` is not one of its nodes.
    #[must_use]
    pub fn node(&self, id: usize) -> &OctNode {
        &self.nodes[id]
    }

    /// Node `id`'s summary, about the centre of [`Self::boxed`].
    ///
    /// # Panics
    /// As [`Self::node`].
    #[must_use]
    pub fn summary(&self, id: usize) -> &Summary {
        &self.nodes[id].summary
    }

    /// Node `id`'s box, metres, the world's frame.
    ///
    /// # Panics
    /// As [`Self::node`].
    #[must_use]
    pub fn boxed(&self, id: usize) -> Aabb {
        let key = self.nodes[id].key;
        self.grid.brick_box(key.level, key.key)
    }

    /// Node `id`'s children with matter, as node indices, in octant order (empty for a chunk).
    ///
    /// # Panics
    /// As [`Self::node`].
    #[must_use]
    pub fn children(&self, id: usize) -> &[u32] {
        let node = &self.nodes[id];
        let first = node.first_child as usize;
        &self.children[first..first + node.mask.count_ones() as usize]
    }

    /// The chunk key of node `id` when it is a chunk (level 0).
    ///
    /// # Panics
    /// As [`Self::node`].
    #[must_use]
    pub fn chunk(&self, id: usize) -> Option<ChunkKey> {
        let key = self.nodes[id].key;
        (key.level == 0).then_some(key.key)
    }

    /// The index of the node `key`, if it has matter.
    #[must_use]
    pub fn find(&self, key: NodeKey) -> Option<usize> {
        let range = self.level(usize::from(key.level));
        let start = range.start;
        self.nodes[range].binary_search_by_key(&key.key, |n| n.key.key).ok().map(|i| start + i)
    }

    /// Nodes in each level, from the chunks up.
    #[must_use]
    pub fn per_level(&self) -> Vec<usize> {
        (0..self.levels()).map(|l| self.level(l).len()).collect()
    }

    /// The bytes it holds: its nodes, its child list and its level table.
    #[must_use]
    pub fn bytes(&self) -> usize {
        self.nodes.len() * Self::NODE_BYTES
            + self.children.len() * size_of::<u32>()
            + self.starts.len() * size_of::<usize>()
            + size_of::<Self>()
    }

    /// Resident heap bytes allocated by this octree's vectors (`nodes`, `children`, and `starts`
    /// capacities).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.nodes.capacity() * Self::NODE_BYTES
            + self.children.capacity() * size_of::<u32>()
            + self.starts.capacity() * size_of::<usize>()
    }

    /// Reports this octree's resident heap footprint into `ledger` under `"octree"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("octree", self.resident_bytes() as u64, None);
    }
}

/// Chunk `key`'s leaves as uniform cubes (empty when it holds nothing), made again from the
/// world's pieces ([`World::read_leaves`]: on a base, its signed departures): what the walk reads
/// leaf by leaf when it opens a chunk, since the octree keeps only summaries.
///
/// # Errors
/// When voxelising it passes its caps.
pub fn chunk_cubes(world: &World, key: ChunkKey) -> Result<Vec<Cube>, String> {
    Ok(world.read_leaves(key)?.map(|read| read.cubes).unwrap_or_default())
}

/// Chunk `key`'s summary about its centre (empty when it holds nothing), and how many leaf cubes
/// it has.
///
/// # Errors
/// As [`chunk_cubes`].
pub fn chunk_summary(world: &World, key: ChunkKey) -> Result<(Summary, u64), String> {
    let centre = world.grid.chunk_box(key).centre();
    let cubes = chunk_cubes(world, key)?;
    let leaves = cubes.len() as u64;
    Ok((Summary::of_cubes(centre, cubes), leaves))
}

/// Exact inclusive range `(lo, hi)` of level-0 [`ChunkKey`]s within ±[`cav_core::voxel::world::MAX_KEY`]
/// whose [`WorldGrid::chunk_box`] overlaps `boxed`, or `None` when none does.
pub(crate) fn chunks_overlapping(grid: &WorldGrid, boxed: &Aabb) -> Option<(ChunkKey, ChunkKey)> {
    use cav_core::voxel::world::MAX_KEY;
    if boxed.lo.x > boxed.hi.x || boxed.lo.y > boxed.hi.y || boxed.lo.z > boxed.hi.z {
        return None;
    }
    let side = grid.chunk_side();
    let origin = grid.origin.to_array();
    let b_lo = boxed.lo.to_array();
    let b_hi = boxed.hi.to_array();
    let (raw_lo, raw_hi) = grid.bricks_of(0, boxed);
    let mut lo = raw_lo.to_array();
    let mut hi = raw_hi.to_array();
    for a in 0..3 {
        let touches = |k: i64| {
            let c_lo = origin[a] + (k as f64) * side;
            let c_hi = c_lo + side;
            c_lo <= b_hi[a] && b_lo[a] <= c_hi
        };
        while lo[a] > -MAX_KEY && touches(lo[a] - 1) {
            lo[a] -= 1;
        }
        while lo[a] <= hi[a] && !touches(lo[a]) {
            lo[a] += 1;
        }
        while hi[a] < MAX_KEY && touches(hi[a] + 1) {
            hi[a] += 1;
        }
        while hi[a] >= lo[a] && !touches(hi[a]) {
            hi[a] -= 1;
        }
        if lo[a] > hi[a] {
            return None;
        }
    }
    Some((ChunkKey::new(lo[0], lo[1], lo[2]), ChunkKey::new(hi[0], hi[1], hi[2])))
}

/// The keys, sorted, of the chunks of `world` whose [`WorldGrid::chunk_box`] overlaps `region` and
/// that may hold matter: found top-down from the coarsest level at which the overlapped chunk span
/// is at most two bricks a side, keeping each brick that [`World::reaches`] and splitting it into
/// the eight below. Conservative: every chunk in `region` with matter is among them, and some may
/// turn out empty. `cancelled` is asked between levels.
///
/// # Errors
/// When some level of the search would keep more than [`MAX_READ_CHUNKS_WHOLE`] bricks.
pub fn chunk_keys_within(
    world: &World,
    region: &Aabb,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Option<Vec<ChunkKey>>, String> {
    let Some(extent) = world.extent() else { return Ok(Some(Vec::new())) };
    let grid = &world.grid;
    let Some((r_lo, r_hi)) = chunks_overlapping(grid, region) else { return Ok(Some(Vec::new())) };
    let Some((e_lo, e_hi)) = chunks_overlapping(grid, &extent) else { return Ok(Some(Vec::new())) };
    let lo = ChunkKey::new(r_lo.x.max(e_lo.x), r_lo.y.max(e_lo.y), r_lo.z.max(e_lo.z));
    let hi = ChunkKey::new(r_hi.x.min(e_hi.x), r_hi.y.min(e_hi.y), r_hi.z.min(e_hi.z));
    if lo.x > hi.x || lo.y > hi.y || lo.z > hi.z {
        return Ok(Some(Vec::new()));
    }
    let span = |level: u8| {
        let step = 1i64 << level;
        let blo = ChunkKey::new(lo.x.div_euclid(step), lo.y.div_euclid(step), lo.z.div_euclid(step));
        let bhi = ChunkKey::new(hi.x.div_euclid(step), hi.y.div_euclid(step), hi.z.div_euclid(step));
        (blo, bhi, [bhi.x - blo.x, bhi.y - blo.y, bhi.z - blo.z].into_iter().all(|d| d <= 1))
    };
    let mut top = 0u8;
    while !span(top).2 && top < MAX_LEVEL {
        top += 1;
    }
    let cells = (hi.x - lo.x + 1).saturating_mul(hi.y - lo.y + 1).saturating_mul(hi.z - lo.z + 1);
    if cells <= 256 {
        top = top.min(1);
    }
    let (blo, bhi, _) = span(top);
    let mut kept = Vec::new();
    for x in blo.x..=bhi.x {
        for y in blo.y..=bhi.y {
            for z in blo.z..=bhi.z {
                let key = ChunkKey::new(x, y, z);
                if world.reaches(&grid.brick_box(top, key)) {
                    kept.push(key);
                }
            }
        }
    }
    for level in (0..top).rev() {
        if cancelled() {
            return Ok(None);
        }
        let step = 1i64 << level;
        let overlaps_target = |k: ChunkKey| {
            let c_lo = [k.x * step, k.y * step, k.z * step];
            let c_hi = [c_lo[0] + step - 1, c_lo[1] + step - 1, c_lo[2] + step - 1];
            c_lo[0] <= hi.x
                && lo.x <= c_hi[0]
                && c_lo[1] <= hi.y
                && lo.y <= c_hi[1]
                && c_lo[2] <= hi.z
                && lo.z <= c_hi[2]
        };
        let mut next = Vec::new();
        for key in &kept {
            for octant in 0..8 {
                let child = NodeKey { level: level + 1, key: *key }.child(octant).key;
                if !overlaps_target(child) {
                    continue;
                }
                let boxed = grid.brick_box(level, child);
                if world.reaches(&boxed) {
                    if next.len() == MAX_READ_CHUNKS_WHOLE {
                        return Err(too_many(level));
                    }
                    next.push(child);
                }
            }
        }
        next.sort_unstable();
        kept = next;
    }
    Ok(Some(kept))
}

/// The keys, sorted, of the chunks of `world` that may hold matter: found top-down from the
/// coarsest level at which the world's extent is at most two bricks a side, keeping each brick
/// that [`World::reaches`] and splitting it into the eight below. Conservative: every chunk with
/// matter is among them, and some may turn out empty. `cancelled` is asked between levels.
///
/// # Errors
/// When some level of the search would keep more than [`MAX_READ_CHUNKS_WHOLE`] bricks.
pub fn chunk_keys(
    world: &World,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Option<Vec<ChunkKey>>, String> {
    let Some(extent) = world.extent() else { return Ok(Some(Vec::new())) };
    chunk_keys_within(world, &extent, cancelled)
}

/// What a refusal of the search says.
fn too_many(level: u8) -> String {
    let what = if level == 0 { "chunks".to_owned() } else { format!("bricks of level {level}") };
    format!(
        "the world has more than {MAX_READ_CHUNKS_WHOLE} {what} that may hold matter: a whole-world read is made \
         from at most {MAX_READ_CHUNKS_WHOLE} chunks; use a coarser world.pitch or a smaller world"
    )
}

/// How many nodes an octree over the chunks `keys` (sorted, each once) has, levels made upward
/// until one has at most [`MAX_ROOTS`].
///
/// # Errors
/// When that is more than [`MAX_WORLD_NODES`], in words.
fn check_nodes(keys: &[ChunkKey]) -> Result<usize, String> {
    let mut level: Vec<ChunkKey> = keys.to_vec();
    let mut total = level.len();
    let mut depth = 0u8;
    while level.len() > MAX_ROOTS && depth < MAX_LEVEL {
        for key in &mut level {
            *key = key.parent();
        }
        level.dedup();
        // Parents of sorted keys need not be sorted along y and z: sort, then drop repeats again.
        level.sort_unstable();
        level.dedup();
        total += level.len();
        depth += 1;
        if total > MAX_WORLD_NODES {
            break;
        }
    }
    if total > MAX_WORLD_NODES {
        return Err(format!(
            "the world's octree would have more than {MAX_WORLD_NODES} nodes ({} chunks at its finest level); use a \
             coarser world.pitch or a smaller world",
            keys.len()
        ));
    }
    Ok(total)
}

/// A chunk's key, its summary about its centre and how many leaf cubes it has.
pub type Counted = (ChunkKey, Summary, u64);

/// What [`Octree::update_with`] made again after an edit: what it cost, for the record and the
/// tests (`docs/slices/S25.md` §3.1, X2: at most the chunks the search finds, within
/// [`MAX_READ_CHUNKS_WHOLE`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Remade {
    /// Chunks summarised again (each made by the update's `summary_of`).
    pub chunks: usize,
    /// Chunks that held matter before and are no longer searched (empty now): their ancestors are
    /// summed again too.
    pub gone: usize,
    /// Nodes above the chunks summed again: at most `chunks + gone` times the levels above the
    /// chunks.
    pub ancestors: usize,
}

/// One chunk's summary and leaf count, or why it could not be made, by the key's index.
type Found = (usize, Result<(Summary, u64), String>);

/// The summaries of the chunks `keys` that hold matter (each made by `summary_of`), in key order,
/// made on `threads` threads;
/// `Ok(None)` when cancelled. Keys are handed out in order, so when one fails every earlier key
/// has been made too, and the failure reported (the first by key) is the same on any number of
/// threads.
fn summaries(
    threads: usize,
    keys: &[ChunkKey],
    cancelled: &(dyn Fn() -> bool + Sync),
    summary_of: &(dyn Fn(ChunkKey) -> Result<(Summary, u64), String> + Sync),
) -> Result<Option<Vec<Counted>>, String> {
    let next = AtomicUsize::new(0);
    let stop = AtomicBool::new(false);
    let was_cancelled = AtomicBool::new(false);
    let found: Mutex<Vec<Found>> = Mutex::new(Vec::with_capacity(keys.len()));
    let work = || {
        let mut mine: Vec<Found> = Vec::new();
        while !stop.load(Ordering::Relaxed) {
            let first = next.fetch_add(1, Ordering::Relaxed);
            if first >= keys.len() {
                break;
            }
            cav_prof::span!(L2, "chunk.voxelise");
            let mut cur = Some(first);
            for _ in 0..16 {
                let at = match cur.take() {
                    Some(a) => a,
                    None => {
                        if stop.load(Ordering::Relaxed) {
                            break;
                        }
                        let a = next.fetch_add(1, Ordering::Relaxed);
                        if a >= keys.len() {
                            break;
                        }
                        a
                    }
                };
                if cancelled() {
                    was_cancelled.store(true, Ordering::Relaxed);
                    stop.store(true, Ordering::Relaxed);
                    break;
                }
                let made = summary_of(keys[at]);
                if made.is_err() {
                    stop.store(true, Ordering::Relaxed);
                }
                mine.push((at, made));
            }
        }
        found.lock().unwrap_or_else(PoisonError::into_inner).extend(mine);
    };
    let workers = threads.clamp(1, keys.len().max(1));
    // Each block runs the queue's loop; a block that starts late finds it empty.
    crate::pool::run(workers, workers, &|_| work());
    if was_cancelled.load(Ordering::Relaxed) {
        return Ok(None);
    }
    let mut found = found.into_inner().unwrap_or_else(PoisonError::into_inner);
    found.sort_by_key(|(at, _)| *at);
    let mut out = Vec::with_capacity(found.len());
    for (at, made) in found {
        let (summary, leaves) = made.map_err(|why| format!("chunk {:?}: {why}", keys[at].to_array()))?;
        if !summary.is_empty() {
            out.push((keys[at], summary, leaves));
        }
    }
    Ok(Some(out))
}

#[cfg(test)]
mod edit_tests;
#[cfg(test)]
mod tests;
