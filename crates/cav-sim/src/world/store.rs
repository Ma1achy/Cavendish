//! The world store (`docs/slices/S25.md` §2 "The engine's world store"): what a read of the world
//! makes that a later read can use again, kept by a hash of what each thing depends on.
//!
//! **What is kept.** The [`Octree`] of a world (keyed by [`WorldKeys::octree`]: the grid, the base
//! and every piece, not the read's settings), each chunk's [`ChunkTree`] (keyed by the chunk's key
//! and the hash of the grid, the base and the pieces whose boxes reach it, in their order: what
//! the voxeliser reads), and each tower's [`TowerRead`] (keyed by the octree's hash, the tower's
//! aim, its reader's instrument bits, the read's settings and its share of the kernel's work). A
//! read ([`super::read_world_in`]) looks each up before it makes it, and keeps what it made. So
//! the playhead's reading of a static world after its signal, a second run and a seek take the
//! towers' reads as they are, the same bits; a world whose pieces changed misses its octree and
//! its towers' reads but keeps the trees of the chunks no changed piece reaches.
//!
//! **An edit** (`docs/slices/S25.md` §2, E2). A world whose octree is not held but whose grid and
//! base are those of one held (the world before an edit: a piece moved, resized, added or taken
//! away) has its octree made from that one ([`Octree::update_with`]): the chunks whose tree key
//! changed are made again and their ancestors summed again, the rest taken as they were; the same
//! bits as a fresh build. Each tower's read is then patched from its read before, where that is
//! held (TASK-S25-25, the owner's ruling of 1 Dec 2026 on E2b): the changed chunks, after less
//! before, read alone and added ([`WorldStore::edited_from`], [`super::patch_tower`]). A patched
//! read is not the bits of a fresh one (the quadrature, adaptive on the whole sum, is not a sum of
//! parts) but agrees with it within the two reads' ledgers and estimates; an edit of the grid or
//! the base, or one that changes more than [`MAX_PATCH_CHUNKS`] chunks, is read afresh.
//!
//! **Each chunk voxelised once.** When the octree is made with the store keeping, its pass makes
//! each chunk's tree as it voxelises the chunk and sums the chunk's summary from the same cubes
//! (the arithmetic of [`super::octree::chunk_summary`], so the same bits); the walks then open
//! those trees instead of voxelising the chunk again. A store that keeps nothing
//! ([`WorldStore::new`] with a cap of 0) is S5's read: summaries only, each opened chunk made
//! again.
//!
//! **Bounded.** The bytes held are counted (each entry by its own `bytes`) and held to the cap
//! ([`MAX_WORLD_STORE_BYTES`] for the process's store) by dropping whole entries: chunks' trees
//! first, then octrees and towers' reads, each least recently used first; an entry larger than
//! the cap is not kept. A world whose trees do not all fit (`town`'s natively) keeps its octree
//! and its towers' reads, so a second read of it still makes nothing. What a read holds while it
//! runs (its octree and the trees it opened) is the read's, as in S5, and is not counted here.
//!
//! **Who holds one.** This crate keeps nothing between calls: a store is made by its caller and
//! handed to the read ([`super::read_world_in`], `crate::read::contribution_in`,
//! `crate::read::reading_in`); the plain reads make one for the call alone. The engine holds the
//! process's (`cav_engine::forward::world_store`); in a page each Web Worker is its own process,
//! with its own.
//!
//! **What it must not be used for:** anything but the read's own values. An entry is the bits a
//! read made; the keys say what they depend on, and nothing outside the scene's spec may change
//! them (a change of the read's arithmetic is a new build, whose store starts empty).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use cav_core::voxel::Aabb;
use cav_core::voxel::summary::Summary;
use cav_core::voxel::world::{ChunkKey, Solid, WorldGrid};

use super::inner::{ChunkTree, Tightness};
use super::octree::{Octree, Remade};
use super::{TowerRead, World, WorldReadSpec, WorldSpec, walk};

// The platform seam: the cap natively and in a page.
#[cfg(not(target_arch = "wasm32"))]
#[path = "store/cap_native.rs"]
mod cap;
#[cfg(target_arch = "wasm32")]
#[path = "store/cap_web.rs"]
mod cap;
pub use cap::MAX_WORLD_STORE_BYTES;

/// FNV-1a, fed by parts.
struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn bytes(&mut self, bytes: &[u8]) -> &mut Self {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
        self
    }

    fn word(&mut self, word: u64) -> &mut Self {
        self.bytes(&word.to_le_bytes())
    }

    fn float(&mut self, value: f64) -> &mut Self {
        self.word(value.to_bits())
    }
}

/// The most chunks an edit may change for the towers' reads to be patched rather than made again
/// (TASK-S25-25): past it a fresh read is cheaper than reading the change twice.
pub const MAX_PATCH_CHUNKS: usize = 4096;

impl WorldKeys {
    /// The world these are the keys of.
    #[must_use]
    pub fn spec(&self) -> &WorldSpec {
        &self.spec
    }
}

/// The hashes a world's things are kept by: of its grid and base, and of each piece.
#[derive(Clone, Debug)]
pub struct WorldKeys {
    /// The grid (origin, pitch, supersample) and the base: what every chunk depends on besides
    /// the pieces that reach it.
    ground: u64,
    /// Each piece's box and hash (its material's index and density, and its solid; not its
    /// label), in order of precedence.
    pieces: Vec<(Aabb, u64)>,
    octree: u64,
    /// The world these are the keys of: what a read patched after an edit voxelises the chunks
    /// before the edit from (TASK-S25-25). Not hashed.
    spec: Arc<WorldSpec>,
}

/// The version of what the keys hash: a change of what a key covers is a new number.
const KEYS_VERSION: u64 = 2;

impl WorldKeys {
    /// The keys of `spec` (which [`WorldSpec::validate`] has passed).
    #[must_use]
    pub fn of(spec: &WorldSpec) -> Self {
        let mut ground = Fnv::new();
        ground.word(KEYS_VERSION);
        for v in spec.origin {
            ground.float(v);
        }
        ground.float(spec.pitch).word(u64::from(spec.supersample));
        ground.bytes(serde_json::to_string(&spec.base).unwrap_or_default().as_bytes());
        ground.word(u64::from(spec.recipe.is_some()));
        let ground = ground.0;
        let world = World::new(spec);
        let mut pieces: Vec<(Aabb, u64)> = spec
            .pieces
            .iter()
            .zip(&world.solids)
            .map(|(piece, (solid, _))| {
                let density = spec.materials.get(piece.material).map_or(0.0, |m| m.density);
                let mut hash = Fnv::new();
                hash.word(piece.material as u64).float(density);
                hash.bytes(serde_json::to_string(&piece.kind).unwrap_or_default().as_bytes());
                (solid.bounds(), hash.0)
            })
            .collect();
        if let Some(prefab_index) = &world.prefab_index {
            for (idx, (inst_spec, inst_solid)) in
                spec.instances.iter().zip(prefab_index.instances()).enumerate()
            {
                let mut hash = Fnv::new();
                hash.bytes(b"prefab-instance").word(idx as u64);
                if let Ok(prefab_spec) = crate::world::prefab::load_prefab(&inst_spec.prefab, &spec.prefabs) {
                    hash.bytes(serde_json::to_string(&prefab_spec).unwrap_or_default().as_bytes());
                }
                hash.bytes(serde_json::to_string(inst_spec).unwrap_or_default().as_bytes());
                for &mat in inst_solid.materials() {
                    let density = spec.materials.get(usize::from(mat)).map_or(0.0, |m| m.density);
                    hash.word(u64::from(mat)).float(density);
                }
                pieces.push((inst_solid.bounds(), hash.0));
            }
        }
        if let (Some(recipe_spec), Some(generator)) = (&spec.recipe, &world.generator) {
            let core_recipe = recipe_spec.recipe();
            for ((idx, layer), solid) in core_recipe.layers.iter().enumerate().zip(generator.solids()) {
                let mat = usize::from(solid.material());
                let density = spec.materials.get(mat).map_or(0.0, |m| m.density);
                let one_layer =
                    cav_core::recipe::Recipe { seed: core_recipe.seed, layers: vec![layer.clone()] };
                let mut hash = Fnv::new();
                hash.bytes(b"recipe-layer")
                    .word(u64::from(recipe_spec.version))
                    .word(idx as u64)
                    .word(mat as u64)
                    .float(density)
                    .bytes(&one_layer.to_bytes());
                if let cav_core::recipe::Layer::Forest {
                    foliage_material,
                    foliage_shade_material,
                    foliage_tip_material,
                    ..
                } = layer
                {
                    let fol = usize::from(*foliage_material);
                    let fol_density = spec.materials.get(fol).map_or(0.0, |m| m.density);
                    hash.word(fol as u64).float(fol_density);
                    for opt_m in [*foliage_shade_material, *foliage_tip_material].into_iter().flatten() {
                        let m = usize::from(opt_m);
                        let d = spec.materials.get(m).map_or(0.0, |mat| mat.density);
                        hash.word(m as u64).float(d);
                    }
                }
                pieces.push((solid.bounds(), hash.0));
            }
        }
        let mut octree = Fnv::new();
        octree.word(ground).word(pieces.len() as u64);
        for (_, hash) in &pieces {
            octree.word(*hash);
        }
        Self { ground, pieces, octree: octree.0, spec: Arc::new(spec.clone()) }
    }

    /// The octree's key: the grid, the base and every piece, in order.
    #[must_use]
    pub const fn octree(&self) -> u64 {
        self.octree
    }

    /// The key of chunk `key`'s tree on `grid` (the world's): the grid and base, and the pieces
    /// whose boxes reach the chunk's box, in order, which is what the voxeliser reads of them
    /// (`cav_core::voxel::world::voxelise_chunk` filters by the same test; on a base, the
    /// pieces' overlap with it is read inside the chunk only).
    #[must_use]
    pub fn tree(&self, grid: &WorldGrid, key: ChunkKey) -> u64 {
        let boxed = grid.chunk_box(key);
        let mut hash = Fnv::new();
        hash.word(self.ground);
        for (bounds, piece) in &self.pieces {
            if bounds.overlaps(&boxed) {
                hash.word(*piece);
            }
        }
        hash.0
    }

    /// The key of a tower's read: the octree's, the tower's aim (every field by its bits), its
    /// reader's instrument ([`crate::read::instrument_key`]), the read's settings and its share
    /// of the kernel's work. Not the readout: a static world's read does not depend on it.
    #[must_use]
    pub fn tower(
        &self,
        aim: &walk::Aim,
        reader: &cav_core::forward::Reader,
        read: &WorldReadSpec,
        share: u64,
    ) -> u64 {
        // Every field by name, with no `..`: a field added to the aim does not compile here until
        // it is in the key.
        let walk::Aim { base, height, per, tolerance, bubble, max_work, max_nodes, rule } = *aim;
        let mut hash = Fnv::new();
        hash.word(self.octree);
        for v in base.to_array() {
            hash.float(v);
        }
        hash.float(height).float(per).float(tolerance).float(bubble).word(max_work).word(max_nodes as u64);
        hash.word(match rule {
            walk::Rule::Multipole => 0,
            walk::Rule::Broken => 1,
            walk::Rule::Octupole => 2,
        });
        for word in crate::read::instrument_key(reader.instrument()) {
            hash.word(word);
        }
        let WorldReadSpec { radius, tolerance, walk } = *read;
        hash.float(radius).float(tolerance).word(match walk {
            super::WalkKind::Ledger => 0,
            super::WalkKind::Rings => 1,
        });
        hash.word(share);
        hash.0
    }

    /// Pre-edit ∪ post-edit AABBs of the pieces that differ between `self` (before the edit) and
    /// `after` (after the edit), preserving relative piece precedence via longest common
    /// subsequence and merging boxes within `merge_gap` metres of one another. Returns `None` when
    /// `ground` differs (pitch, origin, supersample or base changed) or when every piece in a
    /// non-empty world changed at once (falling back to full [`super::octree::chunk_keys`]).
    #[must_use]
    pub fn dirty_regions(&self, after: &Self, merge_gap: f64) -> Option<Vec<Aabb>> {
        if self.ground != after.ground {
            return None;
        }
        let same = |(ba, ha): &(Aabb, u64), (bb, hb): &(Aabb, u64)| {
            ha == hb
                && ba.lo.to_array().map(f64::to_bits) == bb.lo.to_array().map(f64::to_bits)
                && ba.hi.to_array().map(f64::to_bits) == bb.hi.to_array().map(f64::to_bits)
        };
        let (a, b) = (&self.pieces, &after.pieces);
        let mut pre = 0;
        while pre < a.len() && pre < b.len() && same(&a[pre], &b[pre]) {
            pre += 1;
        }
        let mut a_end = a.len();
        let mut b_end = b.len();
        while a_end > pre && b_end > pre && same(&a[a_end - 1], &b[b_end - 1]) {
            a_end -= 1;
            b_end -= 1;
        }
        let (a_mid, b_mid) = (&a[pre..a_end], &b[pre..b_end]);
        if a_mid.is_empty() && b_mid.is_empty() {
            return Some(Vec::new());
        }
        let (m, n) = (a_mid.len(), b_mid.len());
        let cols = n + 1;
        let mut dp = vec![0u16; (m + 1) * cols];
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[i * cols + j] = if same(&a_mid[i], &b_mid[j]) {
                    dp[(i + 1) * cols + j + 1] + 1
                } else {
                    dp[(i + 1) * cols + j].max(dp[i * cols + j + 1])
                };
            }
        }
        // Global material/world rewrite where nothing from before survived: fall back to full scan.
        if pre == 0 && a_end == a.len() && b_end == b.len() && !a.is_empty() && !b.is_empty() && dp[0] == 0 {
            return None;
        }
        let mut raw_boxes = Vec::with_capacity(m + n);
        let (mut i, mut j) = (0, 0);
        while i < m && j < n {
            if same(&a_mid[i], &b_mid[j]) {
                i += 1;
                j += 1;
            } else if dp[(i + 1) * cols + j] >= dp[i * cols + j + 1] {
                raw_boxes.push(a_mid[i].0);
                i += 1;
            } else {
                raw_boxes.push(b_mid[j].0);
                j += 1;
            }
        }
        while i < m {
            raw_boxes.push(a_mid[i].0);
            i += 1;
        }
        while j < n {
            raw_boxes.push(b_mid[j].0);
            j += 1;
        }
        Some(merge_boxes(raw_boxes, merge_gap))
    }
}

/// Merges AABBs that overlap when grown by `gap * 0.5` (`a.grown(gap).overlaps(&b)`).
fn merge_boxes(mut boxes: Vec<Aabb>, gap: f64) -> Vec<Aabb> {
    let mut i = 0;
    while i < boxes.len() {
        let mut merged = false;
        let mut j = i + 1;
        while j < boxes.len() {
            if boxes[i].grown(gap).overlaps(&boxes[j]) {
                boxes[i] = boxes[i].union(&boxes[j]);
                boxes.swap_remove(j);
                merged = true;
            } else {
                j += 1;
            }
        }
        if !merged {
            i += 1;
        }
    }
    boxes
}

/// The keys of the towers' reads of `spec`'s world, in the towers' order, as
/// [`super::read_world`] makes them (at readout 0: they do not depend on it); empty without a
/// world. For saying whether a read is held ([`WorldStore::tower_hits`]).
#[must_use]
pub fn tower_keys(spec: &crate::SceneSpec) -> Vec<u64> {
    let Some(world_spec) = &spec.world else { return Vec::new() };
    let keys = WorldKeys::of(world_spec);
    let readers = crate::read::Readers::new(spec);
    let share = super::work_share(spec);
    (0..spec.array.towers.len())
        .map(|at| {
            let aim = super::aim_of(spec, world_spec, readers.of(at), at, 0.0, share);
            keys.tower(&aim, readers.of(at), &world_spec.read, share)
        })
        .collect()
}

/// A world's octree as the store keeps it: with the keys of the world it is of and the chunks
/// its search found, so that the octree of an edited world can be made from it
/// ([`Octree::update_with`]).
struct Built {
    octree: Arc<Octree>,
    keys: WorldKeys,
    searched: Vec<ChunkKey>,
}

impl Built {
    fn bytes(&self) -> usize {
        self.octree.bytes()
            + self.searched.capacity() * size_of::<ChunkKey>()
            + self.keys.pieces.capacity() * size_of::<(Aabb, u64)>()
            + self.keys.spec.pieces.capacity() * size_of::<super::PieceSpec>()
            + size_of::<Self>()
    }

    fn metadata_resident_bytes(&self) -> usize {
        16 + size_of::<Self>()
            + 16
            + size_of::<Octree>()
            + self.searched.capacity() * size_of::<ChunkKey>()
            + self.keys.pieces.capacity() * size_of::<(Aabb, u64)>()
            + 16
            + size_of::<WorldSpec>()
            + self.keys.spec.materials.capacity() * size_of::<crate::MaterialSpec>()
            + self.keys.spec.pieces.capacity() * size_of::<super::PieceSpec>()
    }
}

/// What an entry is kept by.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Key {
    Octree(u64),
    Tree(u64, ChunkKey),
    Tower(u64),
}

/// What an entry holds.
#[derive(Clone)]
enum Value {
    Octree(Arc<Built>),
    Tree(Arc<ChunkTree>),
    Tower(Arc<TowerRead>),
}

struct Entry {
    value: Value,
    bytes: usize,
    /// When it was last used: its place in its class's order (`Entries::order`).
    used: u64,
    /// How many times it has been taken.
    hits: u64,
}

/// Which order an entry is dropped in: chunks' trees (class 0) before octrees and towers' reads
/// (class 1). A world's trees are most of its bytes (`town`'s are more than the native cap) and
/// the cheapest to make again (one chunk each), while an octree or a tower's read stands for the
/// whole world's: so no tree ever pushes out a read.
const fn class(key: &Key) -> usize {
    match key {
        Key::Tree(..) => 0,
        Key::Octree(_) | Key::Tower(_) => 1,
    }
}

#[derive(Default)]
struct Entries {
    entries: HashMap<Key, Entry>,
    /// Each class's entries by when they were last used, oldest first.
    order: [BTreeMap<u64, Key>; 2],
    bytes: usize,
    clock: u64,
}

impl Entries {
    fn take(&mut self, key: &Key) -> Option<Value> {
        let entry = self.entries.get_mut(key)?;
        let order = &mut self.order[class(key)];
        order.remove(&entry.used);
        self.clock += 1;
        entry.used = self.clock;
        entry.hits += 1;
        order.insert(self.clock, *key);
        Some(entry.value.clone())
    }

    fn put(&mut self, key: Key, value: Value, bytes: usize, cap: usize) {
        if bytes > cap {
            return;
        }
        self.clock += 1;
        if let Some(old) = self.entries.insert(key, Entry { value, bytes, used: self.clock, hits: 0 }) {
            self.order[class(&key)].remove(&old.used);
            self.bytes -= old.bytes;
        }
        self.order[class(&key)].insert(self.clock, key);
        self.bytes += bytes;
        // Whole entries go, the trees first, each class least recently used first (a new tree
        // may itself go before an older octree or read: trees are one chunk's work).
        while self.bytes > cap {
            let Some((_, oldest)) = self.order.iter_mut().find_map(BTreeMap::pop_first) else { break };
            if let Some(gone) = self.entries.remove(&oldest) {
                self.bytes -= gone.bytes;
            }
        }
    }
}

/// What a world store holds now, for the record and the tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Held {
    /// Octrees held.
    pub octrees: usize,
    /// Chunks' trees held.
    pub trees: usize,
    /// Towers' reads held.
    pub towers: usize,
    /// Bytes held, as counted: never more than the cap.
    pub bytes: usize,
}

/// The octrees, chunks' trees and towers' reads of the worlds read, by the hashes of
/// [`WorldKeys`], within a cap of bytes.
pub struct WorldStore {
    cap: usize,
    held: Mutex<Entries>,
    /// The worlds (by octree key) being read now, and the signal that one has finished.
    busy: Mutex<HashSet<u64>>,
    freed: Condvar,
    /// What the last octree made cost, when made from one before an edit.
    remade: Mutex<Option<Remade>>,
}

/// A world being read ([`WorldStore::claim`]): another read of it waits until this is dropped.
pub struct Claim<'a> {
    store: &'a WorldStore,
    key: u64,
}

impl Drop for Claim<'_> {
    fn drop(&mut self) {
        self.store.busy.lock().unwrap_or_else(PoisonError::into_inner).remove(&self.key);
        self.store.freed.notify_all();
    }
}

impl WorldStore {
    /// An empty store that holds at most `cap` bytes; 0 keeps nothing (S5's read, for the
    /// controls).
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            held: Mutex::new(Entries::default()),
            busy: Mutex::new(HashSet::new()),
            freed: Condvar::new(),
            remade: Mutex::new(None),
        }
    }

    /// Whether it keeps anything.
    #[must_use]
    pub const fn keeps(&self) -> bool {
        self.cap > 0
    }

    /// The most bytes it holds.
    #[must_use]
    pub const fn cap(&self) -> usize {
        self.cap
    }

    /// What it holds now.
    #[must_use]
    pub fn held(&self) -> Held {
        let held = self.lock();
        let mut out = Held { bytes: held.bytes, ..Held::default() };
        for key in held.entries.keys() {
            match key {
                Key::Octree(_) => out.octrees += 1,
                Key::Tree(..) => out.trees += 1,
                Key::Tower(_) => out.towers += 1,
            }
        }
        out
    }

    /// Resident heap bytes held across this store's tables and entries (`(octree_bytes, store_bytes)`).
    #[must_use]
    pub fn resident_split_bytes(&self) -> (usize, usize) {
        use cav_prof::memory::{btreemap_heap_bytes, hashmap_heap_bytes, hashset_heap_bytes};
        let held = self.lock();
        let busy_cap = self.busy.lock().unwrap_or_else(PoisonError::into_inner).capacity();
        let mut octree_bytes = 0usize;
        let mut store_bytes = hashmap_heap_bytes::<Key, Entry>(held.entries.capacity())
            + btreemap_heap_bytes::<u64, Key>(held.order[0].len())
            + btreemap_heap_bytes::<u64, Key>(held.order[1].len())
            + hashset_heap_bytes::<u64>(busy_cap);
        for entry in held.entries.values() {
            match &entry.value {
                Value::Octree(built) => {
                    octree_bytes += built.octree.resident_bytes();
                    store_bytes += built.metadata_resident_bytes();
                }
                Value::Tree(tree) => {
                    store_bytes += 16 + tree.bytes();
                }
                Value::Tower(tower) => {
                    store_bytes += 16 + tower.bytes();
                }
            }
        }
        (octree_bytes, store_bytes)
    }

    /// Total resident heap bytes held by this store (including any cached octrees).
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        let (oct, rest) = self.resident_split_bytes();
        oct + rest
    }

    /// Reports cached octrees under `"octree"` and chunk trees / tower reads / index tables under
    /// `"world_store"` (with cap `self.cap`, single source of truth for `PR-M4`).
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        let (oct_bytes, store_bytes) = self.resident_split_bytes();
        if oct_bytes > 0 {
            ledger.record("octree", oct_bytes as u64, None);
        }
        ledger.record("world_store", store_bytes as u64, Some(self.cap as u64));
    }

    /// How many times the tower read kept under `key` ([`WorldKeys::tower`]) has been taken;
    /// `None` when it is not held.
    #[must_use]
    pub fn tower_hits(&self, key: u64) -> Option<u64> {
        self.lock().entries.get(&Key::Tower(key)).map(|e| e.hits)
    }

    /// Drops everything it holds.
    pub fn clear(&self) {
        *self.lock() = Entries::default();
        *self.remade.lock().unwrap_or_else(PoisonError::into_inner) = None;
        cav_prof::gauge!("gauge.store_bytes", 0.0);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Entries> {
        self.held.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Marks the world `octree` (its [`WorldKeys::octree`]) as being read, first waiting while
    /// another read of it is under way, so that the second takes what the first kept instead of
    /// making it again beside it (natively the signal and the playhead's reading are asked for at
    /// once, on two threads).
    #[must_use]
    pub fn claim(&self, octree: u64) -> Claim<'_> {
        let mut busy = self.busy.lock().unwrap_or_else(PoisonError::into_inner);
        while busy.contains(&octree) {
            busy = self.freed.wait(busy).unwrap_or_else(PoisonError::into_inner);
        }
        busy.insert(octree);
        Claim { store: self, key: octree }
    }

    /// The tower read kept under `key`, if held.
    #[must_use]
    pub fn tower(&self, key: u64) -> Option<Arc<TowerRead>> {
        match self.lock().take(&Key::Tower(key)) {
            Some(Value::Tower(read)) => Some(read),
            _ => None,
        }
    }

    /// Keeps `read` under `key` ([`WorldKeys::tower`]).
    pub fn keep_tower(&self, key: u64, read: Arc<TowerRead>) {
        let bytes = read.bytes();
        let total = {
            let mut held = self.lock();
            held.put(Key::Tower(key), Value::Tower(read), bytes, self.cap);
            held.bytes
        };
        cav_prof::gauge!("gauge.store_bytes", total as f64);
    }

    fn tree(&self, key: u64, chunk: ChunkKey) -> Option<Arc<ChunkTree>> {
        match self.lock().take(&Key::Tree(key, chunk)) {
            Some(Value::Tree(tree)) => Some(tree),
            _ => None,
        }
    }

    /// Keeps each of `trees` (chunks of the world `keys` describes, on its `grid`) that it does
    /// not hold yet.
    pub fn keep_trees(&self, keys: &WorldKeys, grid: &WorldGrid, trees: &[Arc<ChunkTree>]) {
        if !self.keeps() {
            return;
        }
        let total = {
            let mut held = self.lock();
            for tree in trees {
                let key = Key::Tree(keys.tree(grid, tree.key), tree.key);
                if !held.entries.contains_key(&key) {
                    held.put(key, Value::Tree(Arc::clone(tree)), tree.bytes(), self.cap);
                }
            }
            held.bytes
        };
        cav_prof::gauge!("gauge.store_bytes", total as f64);
    }

    /// The octree of `world` (whose keys are `keys`) and the trees held of its chunks (sorted by
    /// key): from the store when held, else made and kept. Made with the store keeping, the
    /// octree's pass makes every chunk's tree as it voxelises it (or takes the tree held) and
    /// sums the chunk's summary from the tree's cubes: the same bits as [`Octree::build`], and
    /// each chunk voxelised once. `Ok(None)` when cancelled.
    ///
    /// # Errors
    /// As [`Octree::build`].
    #[allow(clippy::type_complexity)]
    pub fn octree_of(
        &self,
        world: &World,
        keys: &WorldKeys,
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<(Arc<Octree>, Vec<Arc<ChunkTree>>)>, String> {
        let grid = world.grid;
        // Taken first, so that the lock is let go before the trees are looked up.
        let held = self.lock().take(&Key::Octree(keys.octree));
        if let Some(Value::Octree(built)) = held {
            let octree = Arc::clone(&built.octree);
            let trees = self.held_trees(&octree, keys, &[]);
            return Ok(Some((octree, trees)));
        }
        if !self.keeps() {
            return Ok(Octree::build(world, cancelled)?.map(|octree| (Arc::new(octree), Vec::new())));
        }
        let made: Mutex<Vec<Arc<ChunkTree>>> = Mutex::new(Vec::new());
        let summary_of = |chunk: ChunkKey| -> Result<(Summary, u64), String> {
            let centre = grid.chunk_box(chunk).centre();
            let tree = match self.tree(keys.tree(&grid, chunk), chunk) {
                Some(tree) => tree,
                None => match world.read_leaves(chunk)? {
                    Some(read) => Arc::new(ChunkTree::of_leaves(&grid, read, Tightness::default())),
                    // No matter: the empty summary `chunk_summary` gives, and no tree.
                    None => return Ok((Summary::of_cubes(centre, std::iter::empty()), 0)),
                },
            };
            // `chunk_summary`'s arithmetic on the same cubes in the same order.
            let summary = Summary::of_cubes(centre, tree.cubes.iter().copied());
            let leaves = tree.cubes.len() as u64;
            made.lock().unwrap_or_else(PoisonError::into_inner).push(tree);
            Ok((summary, leaves))
        };
        let threads = crate::read::threads();
        let built = match self.before(keys) {
            // An edit of a world held: the chunks whose tree key changed made again, their
            // ancestors summed again, the rest taken from the octree before.
            Some(before) => {
                let dirty = before.keys.dirty_regions(keys, grid.chunk_side());
                let unchanged = |chunk: ChunkKey| before.keys.tree(&grid, chunk) == keys.tree(&grid, chunk);
                let Some((octree, searched, remade)) = before.octree.update_with(
                    &before.searched,
                    dirty.as_deref(),
                    threads,
                    world,
                    cancelled,
                    &unchanged,
                    &summary_of,
                )?
                else {
                    return Ok(None);
                };
                *self.remade.lock().unwrap_or_else(PoisonError::into_inner) = Some(remade);
                (octree, searched)
            }
            None => {
                let Some(built) = Octree::build_searched(threads, world, cancelled, &summary_of)? else {
                    return Ok(None);
                };
                *self.remade.lock().unwrap_or_else(PoisonError::into_inner) = None;
                built
            }
        };
        let (octree, searched) = built;
        let mut made = made.into_inner().unwrap_or_else(PoisonError::into_inner);
        made.sort_unstable_by_key(|t| t.key);
        self.keep_trees(keys, &grid, &made);
        let octree = Arc::new(octree);
        // The chunks not made now (taken from the octree before an edit) by their trees held.
        let trees = self.held_trees(&octree, keys, &made);
        let built = Built { octree: Arc::clone(&octree), keys: keys.clone(), searched };
        let bytes = built.bytes();
        let total = {
            let mut held = self.lock();
            held.put(Key::Octree(keys.octree), Value::Octree(Arc::new(built)), bytes, self.cap);
            held.bytes
        };
        cav_prof::gauge!("gauge.store_bytes", total as f64);
        Ok(Some((octree, trees)))
    }

    /// The trees of `octree`'s chunks: those of `made` (sorted by key), and for the rest those
    /// held, by key.
    fn held_trees(&self, octree: &Octree, keys: &WorldKeys, made: &[Arc<ChunkTree>]) -> Vec<Arc<ChunkTree>> {
        let grid = *octree.grid();
        octree
            .level(0)
            .filter_map(|id| octree.chunk(id))
            .filter_map(|chunk| match made.binary_search_by_key(&chunk, |t| t.key) {
                Ok(at) => Some(Arc::clone(&made[at])),
                Err(_) => self.tree(keys.tree(&grid, chunk), chunk),
            })
            .collect()
    }

    /// The octree held of a world on the same grid and base as `keys`' (the most recently used
    /// such), to make the octree of `keys`' world from: the world before an edit.
    fn before(&self, keys: &WorldKeys) -> Option<Arc<Built>> {
        let held = self.lock();
        held.entries
            .values()
            .filter_map(|entry| match &entry.value {
                Value::Octree(built) if built.keys.ground == keys.ground => Some((entry.used, built)),
                _ => None,
            })
            .max_by_key(|(used, _)| *used)
            .map(|(_, built)| Arc::clone(built))
    }

    /// The world before an edit, for patching the towers' reads of `keys`' world (TASK-S25-25):
    /// the most recently used octree held on the same grid and base as `keys`' but of another
    /// world, with its keys and the chunks whose trees differ between the two (sorted), when they
    /// are at most [`MAX_PATCH_CHUNKS`]. `octree` is `keys`' world's.
    #[must_use]
    pub fn edited_from(&self, keys: &WorldKeys, octree: &Octree) -> Option<(WorldKeys, Vec<ChunkKey>)> {
        let before = {
            let held = self.lock();
            held.entries
                .values()
                .filter_map(|entry| match &entry.value {
                    Value::Octree(built)
                        if built.keys.ground == keys.ground && built.keys.octree != keys.octree =>
                    {
                        Some((entry.used, Arc::clone(built)))
                    }
                    _ => None,
                })
                .max_by_key(|(used, _)| *used)
                .map(|(_, built)| built)?
        };
        let grid = *octree.grid();
        let dirty = before.keys.dirty_regions(keys, grid.chunk_side());
        let ranges: Option<Vec<(ChunkKey, ChunkKey)>> =
            dirty.map(|rs| rs.iter().filter_map(|r| super::octree::chunks_overlapping(&grid, r)).collect());
        let may_differ = |c: ChunkKey| match &ranges {
            Some(rs) => rs.iter().any(|&(lo, hi)| {
                lo.x <= c.x && c.x <= hi.x && lo.y <= c.y && c.y <= hi.y && lo.z <= c.z && c.z <= hi.z
            }),
            None => true,
        };
        let chunks = |o: &Octree| {
            o.level(0).filter_map(|id| o.chunk(id)).filter(|&c| may_differ(c)).collect::<Vec<_>>()
        };
        let mut all: Vec<ChunkKey> = chunks(octree);
        all.extend(chunks(&before.octree));
        all.sort_unstable();
        all.dedup();
        let changed: Vec<ChunkKey> =
            all.into_iter().filter(|&c| before.keys.tree(&grid, c) != keys.tree(&grid, c)).collect();
        (changed.len() <= MAX_PATCH_CHUNKS).then(|| (before.keys.clone(), changed))
    }

    /// What the last octree this store made cost, when it was made from the octree before an edit
    /// ([`Octree::update_with`]); `None` when it was built afresh or none was made. For the record
    /// and the tests.
    #[must_use]
    pub fn remade(&self) -> Option<Remade> {
        *self.remade.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests;
