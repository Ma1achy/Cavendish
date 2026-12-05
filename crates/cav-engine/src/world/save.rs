//! An edited world's chunks held by region in memory, with per-region dirty and content-hash
//! tracking (`S25`, `TASK-S25-14`, row `K7`).
//!
//! Pure bytes and memory (no threads or file system here, so native and `wasm32` share this code):
//! chunks are stored in their region's 512 slots ([`cav_core::voxel::region::SLOTS`]) as canonical
//! [`cav_core::voxel::packed`] records. Editing one chunk re-packs that slot alone, refreshes its
//! 8³-chunk region's canonical [`region_hash`], and marks that region dirty; unchanged regions keep
//! their cached hash and `dirty == false`, so [`super::RegionSaver`] never rewrites them on disk.
//!
//! Units and frames: [`ChunkKey`] coordinates are integer chunk indices on [`WorldGrid`] (whose
//! `origin` and `pitch` are in metres in the world frame).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cav_core::voxel::VoxelError;
use cav_core::voxel::packed;
use cav_core::voxel::region::{SLOTS, checked_chunk_of_slot, chunk_of_slot, region_hash, region_of};
use cav_core::voxel::world::{Chunk, ChunkCells, ChunkKey, MAX_KEY, WorldGrid};
use cav_sim::world::octree::chunk_keys;
use cav_sim::world::saved::{DecodeControl, EncodeControl, MAX_WORLD_FILE_BYTES, SavedWorld};
use cav_sim::world::store::WorldKeys;
use cav_sim::world::{World, WorldSpec};

/// The most bytes of canonical packed chunk records a [`WorldSave`] holds at once (512 MiB).
pub const MAX_WORLD_SAVE_BYTES: usize = 512 << 20;

/// One 8³-chunk region's canonical packed records, cached content hash, and dirty state.
#[derive(Clone, Debug)]
pub(crate) struct RegionSlots {
    pub(crate) slots: Box<[Option<Arc<[u8]>>; SLOTS]>,
    pub(crate) dirty: bool,
    pub(crate) bytes: usize,
    pub(crate) present: usize,
    pub(crate) hash: u64,
}

impl RegionSlots {
    pub(crate) fn empty(region: ChunkKey) -> Self {
        let slots: Box<[Option<Arc<[u8]>>; SLOTS]> = Box::new(std::array::from_fn(|_| None));
        let hash = region_hash(region, &slots);
        Self { slots, dirty: false, bytes: 0, present: 0, hash }
    }
}

/// A world's chunks grouped into 8³-chunk regions for off-frame saving and reloading.
#[derive(Clone, Debug)]
pub struct WorldSave {
    grid: WorldGrid,
    pub(crate) regions: BTreeMap<ChunkKey, RegionData>,
    pub(crate) vacated_dirty: BTreeSet<ChunkKey>,
    bytes: usize,
    cap: usize,
}

pub(crate) type RegionData = RegionSlots;

impl WorldSave {
    /// An empty world save on `grid`, held to [`MAX_WORLD_SAVE_BYTES`].
    #[must_use]
    pub fn new(grid: WorldGrid) -> Self {
        Self {
            grid,
            regions: BTreeMap::new(),
            vacated_dirty: BTreeSet::new(),
            bytes: 0,
            cap: MAX_WORLD_SAVE_BYTES,
        }
    }

    /// An empty world save held to at most `cap` bytes (clamped to [`MAX_WORLD_SAVE_BYTES`]): for
    /// tests that exercise the memory cap on small worlds.
    #[must_use]
    pub fn with_cap(grid: WorldGrid, cap: usize) -> Self {
        Self { cap: cap.min(MAX_WORLD_SAVE_BYTES), ..Self::new(grid) }
    }

    #[allow(dead_code)] // called by `cache_native::load_world_save`; `cache_web` refuses path loads
    pub(crate) fn from_loaded_regions(
        grid: WorldGrid,
        cap: usize,
        regions: BTreeMap<ChunkKey, RegionData>,
        bytes: usize,
    ) -> Self {
        Self { grid, regions, vacated_dirty: BTreeSet::new(), bytes, cap: cap.min(MAX_WORLD_SAVE_BYTES) }
    }

    /// Builds a [`WorldSave`] from every chunk `world` reaches (discovered top-down via
    /// [`chunk_keys`], bounded by [`cav_sim::world::octree::MAX_READ_CHUNKS_WHOLE`]), marking each
    /// populated region dirty ready for its first save.
    ///
    /// # Errors
    /// When the octree chunk search, voxelising, or packing fails, or the world's packed bytes pass
    /// the cap.
    pub fn from_world(world: &World) -> Result<Self, VoxelError> {
        let mut out = Self::new(world.grid);
        let keys = chunk_keys(world, &|| false).map_err(VoxelError)?.unwrap_or_default();
        for key in keys {
            let chunk = world.chunk(key).map_err(VoxelError)?;
            out.edit_chunk(key, chunk.as_ref())?;
        }
        Ok(out)
    }

    /// The world's grid (origin and pitch in metres, world frame).
    #[must_use]
    pub const fn grid(&self) -> &WorldGrid {
        &self.grid
    }

    /// Total bytes of packed chunk records currently held.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }

    /// Configured byte ceiling on packed chunk records (`PR-M4` single source of truth).
    #[must_use]
    pub const fn cap(&self) -> usize {
        self.cap
    }

    /// Resident heap bytes owned by this `WorldSave`: `BTreeMap` node spine, per-region 512-slot
    /// `Box<[Option<Arc<[u8]>>; SLOTS]>` tables (`8 KiB` per region), and `Arc<[u8]>` headers +
    /// payload bytes for every stored chunk.
    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        use cav_prof::memory::btreemap_heap_bytes;
        let region_tables = self.regions.len() * size_of::<[Option<Arc<[u8]>>; SLOTS]>();
        let chunk_arcs: usize = self.regions.values().map(|r| r.present * 16 + r.bytes).sum();
        btreemap_heap_bytes::<ChunkKey, RegionData>(self.regions.len())
            + btreemap_heap_bytes::<ChunkKey, ()>(self.vacated_dirty.len())
            + region_tables
            + chunk_arcs
    }

    /// Reports resident heap bytes and `self.cap` into `ledger` under `"world_save"`.
    pub fn memory(&self, ledger: &mut cav_prof::memory::MemoryLedger) {
        ledger.record("world_save", self.resident_bytes() as u64, Some(self.cap as u64));
    }

    /// How many 8³-chunk regions hold at least one recorded chunk.
    #[must_use]
    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    /// How many regions have unsaved chunk edits (including regions whose last recorded chunk was
    /// cleared since the previous save).
    #[must_use]
    pub fn dirty_region_count(&self) -> usize {
        self.regions.values().filter(|r| r.dirty).count() + self.vacated_dirty.len()
    }

    /// Every region key currently held, in ascending [`ChunkKey`] order.
    #[must_use]
    pub fn region_keys(&self) -> Vec<ChunkKey> {
        self.regions.keys().copied().collect()
    }

    /// Whether `region` is currently marked dirty (modified or newly vacated).
    #[must_use]
    pub fn is_region_dirty(&self, region: ChunkKey) -> bool {
        self.regions.get(&region).is_some_and(|r| r.dirty) || self.vacated_dirty.contains(&region)
    }

    /// Canonical 64-bit content hash ([`region_hash`]) of `region`, or `None` if `region` is not
    /// held.
    #[must_use]
    pub fn hash_of_region(&self, region: ChunkKey) -> Option<u64> {
        self.regions.get(&region).map(|r| r.hash)
    }

    /// Stores `chunk` (`None` for a chunk known to be empty) at `key`. Marks only `key`'s region
    /// dirty when the slot's canonical packed bytes actually change; returns `Ok(true)` when they
    /// changed and `Ok(false)` when the slot already held identical bytes.
    ///
    /// # Errors
    /// When `key` is outside `±MAX_KEY`, `chunk` fails [`packed::encode_chunk`], or the save would
    /// pass its byte cap.
    pub fn edit_chunk(&mut self, key: ChunkKey, chunk: Option<&Chunk>) -> Result<bool, VoxelError> {
        if ChunkKey::checked(key.x, key.y, key.z).is_none() {
            return Err(VoxelError(format!("world save: key {:?} is outside ±{MAX_KEY}", key.to_array())));
        }
        let record = packed::encode_chunk(key, self.grid.supersample, chunk)?;
        self.put_packed(key, record, true)
    }

    /// [`Self::edit_chunk`] from [`ChunkCells`]: writes identical packed bytes and marks only
    /// `key`'s region dirty when the bytes change.
    ///
    /// # Errors
    /// As [`Self::edit_chunk`].
    pub fn edit_cells(&mut self, key: ChunkKey, cells: Option<&ChunkCells>) -> Result<bool, VoxelError> {
        if ChunkKey::checked(key.x, key.y, key.z).is_none() {
            return Err(VoxelError(format!("world save: key {:?} is outside ±{MAX_KEY}", key.to_array())));
        }
        let record = packed::encode_cells(key, self.grid.supersample, cells)?;
        self.put_packed(key, record, true)
    }

    /// Clears chunk `key`'s slot back to unrecorded (`None`), removing its 8³-chunk region if no
    /// recorded slots remain in that region. Returns `true` when `key` held a recorded slot.
    pub fn clear_chunk(&mut self, key: ChunkKey) -> bool {
        let (region, slot) = region_of(key);
        let Some(entry) = self.regions.get_mut(&region) else { return false };
        let Some(old) = entry.slots[slot].take() else { return false };
        let old_len = old.len();
        entry.bytes -= old_len;
        entry.present -= 1;
        self.bytes -= old_len;
        if entry.present == 0 {
            self.regions.remove(&region);
            self.vacated_dirty.insert(region);
        } else {
            entry.hash = region_hash(region, &entry.slots);
            entry.dirty = true;
        }
        true
    }

    /// Updates this save in place from `before` (`WorldKeys` of the world before an edit) to
    /// `after_spec` (on the same [`WorldGrid`]), discovering reached chunks sparsely via
    /// [`chunk_keys`], re-voxelising only chunks whose [`WorldKeys::tree`] hash changed, clearing
    /// slots no longer reached by any piece, and marking only changed regions dirty. Returns how
    /// many chunks were updated.
    ///
    /// # Errors
    /// When `after_spec`'s grid differs from `self.grid`, or chunk search/voxelising/packing fails.
    pub fn update_from_spec(
        &mut self,
        before: &WorldKeys,
        after_spec: &WorldSpec,
    ) -> Result<usize, VoxelError> {
        let after_grid = after_spec.grid();
        if after_grid != self.grid {
            return Err(VoxelError("world save: the world's grid changed; build a fresh WorldSave".into()));
        }
        let after = WorldKeys::of(after_spec);
        let old_world = World::new(before.spec());
        let new_world = World::new(after_spec);
        let old_keys = chunk_keys(&old_world, &|| false).map_err(VoxelError)?.unwrap_or_default();
        let new_keys = chunk_keys(&new_world, &|| false).map_err(VoxelError)?.unwrap_or_default();
        let new_reached: BTreeSet<ChunkKey> = new_keys.iter().copied().collect();
        let mut candidates: BTreeSet<ChunkKey> = old_keys.into_iter().collect();
        candidates.extend(new_keys);

        let mut remade = 0usize;
        for key in candidates {
            let was_present = self.packed_record(key).is_some();
            let now_reached = new_reached.contains(&key);
            if before.tree(&self.grid, key) != after.tree(&self.grid, key) || was_present != now_reached {
                remade += 1;
                if now_reached {
                    let chunk = new_world.chunk(key).map_err(VoxelError)?;
                    self.edit_chunk(key, chunk.as_ref())?;
                } else {
                    self.clear_chunk(key);
                }
            }
        }
        Ok(remade)
    }

    /// Reads chunk `key` back as a [`Chunk`] (`None` when the slot was never recorded;
    /// `Some(None)` when recorded as empty).
    ///
    /// # Errors
    /// If the stored bytes fail [`packed::decode_chunk`].
    pub fn chunk(&self, key: ChunkKey) -> Result<Option<Option<Chunk>>, VoxelError> {
        let Some(bytes) = self.packed_record(key) else { return Ok(None) };
        packed::decode_chunk(bytes, &self.grid, key).map(Some)
    }

    /// Reads chunk `key` back as [`ChunkCells`] without building [`Chunk`]'s tree moments (`None`
    /// when the slot was never recorded; `Some(None)` when recorded as empty).
    ///
    /// # Errors
    /// If the stored bytes fail [`packed::decode_cells`].
    pub fn cells(&self, key: ChunkKey) -> Result<Option<Option<ChunkCells>>, VoxelError> {
        let Some(bytes) = self.packed_record(key) else { return Ok(None) };
        packed::decode_cells(bytes, self.grid.supersample, key).map(Some)
    }

    /// The canonical [`packed`] bytes stored for chunk `key`, if its slot has been recorded.
    #[must_use]
    pub fn packed_record(&self, key: ChunkKey) -> Option<&[u8]> {
        let (region, slot) = region_of(key);
        self.regions.get(&region)?.slots[slot].as_deref()
    }

    /// Reloads a [`WorldSave`] written by [`super::RegionSaver`] from `folder` onto `grid`,
    /// verifying `manifest.cavr` and every region file's header, sealed records and canonical
    /// [`region_hash`]. Every loaded region begins clean (`dirty == false`).
    ///
    /// # Errors
    /// When `folder` cannot be read (including in a browser page), or any file is missing, past its
    /// cap, damaged, or mismatched.
    pub fn load(folder: &std::path::Path, grid: &WorldGrid) -> Result<Self, String> {
        Self::load_with_cap(folder, grid, MAX_WORLD_SAVE_BYTES)
    }

    /// [`Self::load`] held to at most `cap` bytes of canonical packed chunk records (clamped to
    /// [`MAX_WORLD_SAVE_BYTES`]), refusing before `cap` is exceeded without silent truncation: for
    /// tests that exercise the load cap on small worlds.
    ///
    /// # Errors
    /// As [`Self::load`], or when the saved world's packed records exceed `cap`.
    pub fn load_with_cap(folder: &std::path::Path, grid: &WorldGrid, cap: usize) -> Result<Self, String> {
        super::cache::load_world_save(folder, grid, cap.min(MAX_WORLD_SAVE_BYTES))
    }

    /// Every recorded chunk key and its decoded [`Chunk`], in ascending [`ChunkKey`] order.
    ///
    /// # Errors
    /// If any stored record fails [`packed::decode_chunk`].
    pub fn all_chunks(&self) -> Result<BTreeMap<ChunkKey, Option<Chunk>>, VoxelError> {
        let mut out = BTreeMap::new();
        for (&region, data) in &self.regions {
            for (slot, entry) in data.slots.iter().enumerate() {
                if let Some(bytes) = entry {
                    let key =
                        checked_chunk_of_slot(region, slot).unwrap_or_else(|| chunk_of_slot(region, slot));
                    out.insert(key, packed::decode_chunk(bytes, &self.grid, key)?);
                }
            }
        }
        Ok(out)
    }

    pub(crate) fn put_packed(
        &mut self,
        key: ChunkKey,
        record: Vec<u8>,
        mark_dirty: bool,
    ) -> Result<bool, VoxelError> {
        if ChunkKey::checked(key.x, key.y, key.z).is_none() {
            return Err(VoxelError(format!("world save: key {:?} is outside ±{MAX_KEY}", key.to_array())));
        }
        let (region, slot) = region_of(key);
        if let Some(existing) = self.regions.get(&region).and_then(|r| r.slots[slot].as_deref())
            && existing == record.as_slice()
        {
            return Ok(false);
        }
        let was_present = self.regions.get(&region).is_some_and(|r| r.slots[slot].is_some());
        let old_len = self.regions.get(&region).and_then(|r| r.slots[slot].as_ref()).map_or(0, |b| b.len());
        let next_bytes = self
            .bytes
            .checked_sub(old_len)
            .and_then(|b| b.checked_add(record.len()))
            .filter(|&b| b <= self.cap)
            .ok_or_else(|| {
                VoxelError(format!(
                    "world save: {} bytes exceeds its {} byte cap",
                    self.bytes.saturating_sub(old_len).saturating_add(record.len()),
                    self.cap
                ))
            })?;
        self.vacated_dirty.remove(&region);
        let entry = self.regions.entry(region).or_insert_with(|| RegionSlots::empty(region));
        entry.bytes = entry.bytes - old_len + record.len();
        if !was_present {
            entry.present += 1;
        }
        entry.slots[slot] = Some(Arc::from(record));
        entry.hash = region_hash(region, &entry.slots);
        if mark_dirty {
            entry.dirty = true;
        }
        self.bytes = next_bytes;
        Ok(true)
    }
}

// ---------------------------------------------------------------------------------------------
// Saved worlds as recipe + canonical sparse edit delta (`TASK-S24-07`, `K6`, `X6`)

/// Encodes `saved` as canonical `"CAVW"` bytes (`TASK-S24-07`, `K6`): stores the recipe, seed and
/// grid once, plus **only** the chunks that differ from what the recipe generates — automatically
/// selecting per-cell sparse deltas ([`cav_core::voxel::packed::CELL_DELTA_VERSION`]) when smaller,
/// or column-packed / deflate-sealed ([`crate::sealed::seal`]) chunks when shorter.
///
/// Works identically in memory natively and in `wasm32`.
///
/// # Errors
/// When encoding any chunk fails or the encoded file exceeds [`MAX_WORLD_FILE_BYTES`].
pub fn encode_saved_world(saved: &SavedWorld) -> Result<Vec<u8>, String> {
    encode_saved_world_with_control(saved, EncodeControl::default())
}

/// [`encode_saved_world`] with an explicit test [`EncodeControl`] (used only by `K6`'s deterministic
/// failing-control tests; production callers always use [`encode_saved_world`]).
///
/// # Errors
/// As [`encode_saved_world`].
pub fn encode_saved_world_with_control(
    saved: &SavedWorld,
    control: EncodeControl,
) -> Result<Vec<u8>, String> {
    saved.encode_with(&crate::sealed::seal, control)
}

/// Decodes a `"CAVW"` saved world written by [`encode_saved_world`] or [`SavedWorld::to_bytes`],
/// checking every header field, count and byte bound **before** reserving memory (`X6`), inflating
/// any [`crate::sealed`] chunk records, regenerating base chunks on demand for per-cell deltas, and
/// verifying `recipe_hash` and `content_hash`.
///
/// Works identically in memory natively and in `wasm32`.
///
/// # Errors
/// When the bytes are damaged, of another version, non-canonical, or pass any cap.
pub fn decode_saved_world(bytes: &[u8]) -> Result<SavedWorld, String> {
    decode_saved_world_with_cap(bytes, MAX_WORLD_FILE_BYTES)
}

/// [`decode_saved_world`] held to at most `cap` bytes of decoded delta records (clamped to
/// [`MAX_WORLD_FILE_BYTES`]), refusing before `cap` is exceeded without silent truncation.
///
/// # Errors
/// As [`decode_saved_world`], or when decoded delta memory exceeds `cap`.
pub fn decode_saved_world_with_cap(bytes: &[u8], cap: usize) -> Result<SavedWorld, String> {
    decode_saved_world_with_control(bytes, cap, DecodeControl::default())
}

/// [`decode_saved_world_with_cap`] with an explicit test [`DecodeControl`] (used only by `K6`'s
/// `skip_delta` failing-control test; production callers always use [`decode_saved_world`]).
///
/// # Errors
/// As [`decode_saved_world_with_cap`].
pub fn decode_saved_world_with_control(
    bytes: &[u8],
    cap: usize,
    control: DecodeControl,
) -> Result<SavedWorld, String> {
    SavedWorld::decode_with(bytes, cap, &crate::sealed::unseal, control)
}

/// Encodes `saved` via [`encode_saved_world`] and writes it atomically to `path` (`.partial` +
/// `sync_all` + `rename` natively; refused in a browser page). Returns the exact file size in bytes.
///
/// # Errors
/// When encoding fails, `path` cannot be written, or called in a browser page.
pub fn save_world_file(path: &std::path::Path, saved: &SavedWorld) -> Result<usize, String> {
    let bytes = encode_saved_world(saved)?;
    super::cache::write_world_file(path, &bytes)?;
    Ok(bytes.len())
}

/// Reads `path` (checking file length `<= MAX_WORLD_FILE_BYTES` before reading) and decodes its
/// `"CAVW"` [`SavedWorld`] via [`decode_saved_world`].
///
/// # Errors
/// When `path` cannot be read (including in a browser page), exceeds [`MAX_WORLD_FILE_BYTES`], or
/// fails [`decode_saved_world`].
pub fn load_world_file(path: &std::path::Path) -> Result<SavedWorld, String> {
    load_world_file_with_cap(path, MAX_WORLD_FILE_BYTES)
}

/// [`load_world_file`] held to at most `cap` bytes of decoded delta records.
///
/// # Errors
/// As [`load_world_file`], or when decoded delta memory exceeds `cap`.
pub fn load_world_file_with_cap(path: &std::path::Path, cap: usize) -> Result<SavedWorld, String> {
    let bytes = super::cache::read_world_file(path, MAX_WORLD_FILE_BYTES)?;
    decode_saved_world_with_cap(&bytes, cap)
}
