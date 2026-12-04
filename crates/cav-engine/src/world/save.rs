//! An edited world's chunks held by region in memory, with per-region dirty tracking (`S25`,
//! `TASK-S25-14`, row `K7`).
//!
//! Pure bytes and memory (no threads or file system here, so native and `wasm32` share this code):
//! chunks are stored in their region's 512 slots ([`cav_core::voxel::region::SLOTS`]) as canonical
//! [`cav_core::voxel::packed`] records. Editing one chunk re-packs that slot alone and marks only
//! its 8³-chunk region dirty; unchanged regions keep `dirty == false` and are never queued or
//! rewritten when [`super::RegionSaver`] saves behind the frame.
//!
//! Units and frames: [`ChunkKey`] coordinates are integer chunk indices on [`WorldGrid`] (whose
//! `origin` and `pitch` are in metres in the world frame).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cav_core::voxel::VoxelError;
use cav_core::voxel::packed;
use cav_core::voxel::region::{SLOTS, chunk_of_slot, region_hash, region_of};
use cav_core::voxel::world::{Chunk, ChunkCells, ChunkKey, WorldGrid};
use cav_sim::world::store::WorldKeys;
use cav_sim::world::{World, WorldSpec};

/// The most bytes of canonical packed chunk records a [`WorldSave`] holds at once (512 MiB).
pub const MAX_WORLD_SAVE_BYTES: usize = 512 << 20;

/// One 8³-chunk region's canonical packed records and dirty state.
#[derive(Clone, Debug)]
pub(crate) struct RegionSlots {
    pub(crate) slots: Box<[Option<Arc<[u8]>>; SLOTS]>,
    pub(crate) dirty: bool,
    pub(crate) bytes: usize,
}

impl RegionSlots {
    pub(crate) fn empty() -> Self {
        Self { slots: Box::new(std::array::from_fn(|_| None)), dirty: false, bytes: 0 }
    }
}

/// A world's chunks grouped into 8³-chunk regions for off-frame saving and reloading.
#[derive(Clone, Debug)]
pub struct WorldSave {
    grid: WorldGrid,
    pub(crate) regions: BTreeMap<ChunkKey, RegionData>,
    bytes: usize,
    cap: usize,
}

pub(crate) type RegionData = RegionSlots;

impl WorldSave {
    /// An empty world save on `grid`, held to [`MAX_WORLD_SAVE_BYTES`].
    #[must_use]
    pub fn new(grid: WorldGrid) -> Self {
        Self { grid, regions: BTreeMap::new(), bytes: 0, cap: MAX_WORLD_SAVE_BYTES }
    }

    /// An empty world save held to at most `cap` bytes (clamped to [`MAX_WORLD_SAVE_BYTES`]): for
    /// tests that exercise the memory cap on small worlds.
    #[must_use]
    pub fn with_cap(grid: WorldGrid, cap: usize) -> Self {
        Self { cap: cap.min(MAX_WORLD_SAVE_BYTES), ..Self::new(grid) }
    }

    /// Builds a [`WorldSave`] from every chunk in `world`'s extent whose box `world` reaches
    /// (solid chunks and chunks voxelised empty alike), marking each populated region dirty ready
    /// for its first save.
    ///
    /// # Errors
    /// When voxelising or packing a chunk fails, or the world's packed bytes pass the cap.
    pub fn from_world(world: &World) -> Result<Self, VoxelError> {
        let mut out = Self::new(world.grid);
        let Some(extent) = world.extent() else { return Ok(out) };
        let (lo, hi) = world.grid.bricks_of(0, &extent);
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let key = ChunkKey::new(x, y, z);
                    if world.reaches(&world.grid.chunk_box(key)) {
                        let chunk = world.chunk(key).map_err(VoxelError)?;
                        out.edit_chunk(key, chunk.as_ref())?;
                    }
                }
            }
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

    /// How many 8³-chunk regions hold at least one recorded chunk.
    #[must_use]
    pub fn region_count(&self) -> usize {
        self.regions.len()
    }

    /// How many regions have unsaved chunk edits (`dirty == true`).
    #[must_use]
    pub fn dirty_region_count(&self) -> usize {
        self.regions.values().filter(|r| r.dirty).count()
    }

    /// Every region key currently held, in ascending [`ChunkKey`] order.
    #[must_use]
    pub fn region_keys(&self) -> Vec<ChunkKey> {
        self.regions.keys().copied().collect()
    }

    /// Whether `region` is currently marked dirty.
    #[must_use]
    pub fn is_region_dirty(&self, region: ChunkKey) -> bool {
        self.regions.get(&region).is_some_and(|r| r.dirty)
    }

    /// Canonical 64-bit content hash ([`region_hash`]) of `region`, or `None` if `region` is not
    /// held.
    #[must_use]
    pub fn hash_of_region(&self, region: ChunkKey) -> Option<u64> {
        self.regions.get(&region).map(|r| region_hash(region, &r.slots))
    }

    /// Stores `chunk` (`None` for a chunk known to be empty) at `key`. Marks only `key`'s region
    /// dirty when the slot's canonical packed bytes actually change; returns `Ok(true)` when they
    /// changed and `Ok(false)` when the slot already held identical bytes.
    ///
    /// # Errors
    /// When `chunk` fails [`packed::encode_chunk`] or the save would pass its byte cap.
    pub fn edit_chunk(&mut self, key: ChunkKey, chunk: Option<&Chunk>) -> Result<bool, VoxelError> {
        let record = packed::encode_chunk(key, self.grid.supersample, chunk)?;
        self.put_packed(key, record, true)
    }

    /// [`Self::edit_chunk`] from [`ChunkCells`]: writes identical packed bytes and marks only
    /// `key`'s region dirty when the bytes change.
    ///
    /// # Errors
    /// As [`Self::edit_chunk`].
    pub fn edit_cells(&mut self, key: ChunkKey, cells: Option<&ChunkCells>) -> Result<bool, VoxelError> {
        let record = packed::encode_cells(key, self.grid.supersample, cells)?;
        self.put_packed(key, record, true)
    }

    /// Updates this save in place from `before` (`WorldKeys` of the world before an edit) to
    /// `after_spec` (on the same [`WorldGrid`]), re-voxelising only chunks whose [`WorldKeys::tree`]
    /// hash changed and marking only regions whose packed bytes changed as dirty. Returns how many
    /// chunks were re-voxelised.
    ///
    /// # Errors
    /// When `after_spec`'s grid differs from `self.grid`, or voxelising/packing a chunk fails.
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
        let mut candidates = BTreeSet::new();
        for w in [&old_world, &new_world] {
            if let Some(extent) = w.extent() {
                let (lo, hi) = self.grid.bricks_of(0, &extent);
                for z in lo.z..=hi.z {
                    for y in lo.y..=hi.y {
                        for x in lo.x..=hi.x {
                            let key = ChunkKey::new(x, y, z);
                            if w.reaches(&self.grid.chunk_box(key)) {
                                candidates.insert(key);
                            }
                        }
                    }
                }
            }
        }
        let mut remade = 0usize;
        for key in candidates {
            if before.tree(&self.grid, key) != after.tree(&self.grid, key) {
                remade += 1;
                if new_world.reaches(&self.grid.chunk_box(key)) {
                    let chunk = new_world.chunk(key).map_err(VoxelError)?;
                    self.edit_chunk(key, chunk.as_ref())?;
                } else {
                    self.edit_chunk(key, None)?;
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
        super::cache::load_world_save(folder, grid)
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
                    let key = chunk_of_slot(region, slot);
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
        let (region, slot) = region_of(key);
        if let Some(existing) = self.regions.get(&region).and_then(|r| r.slots[slot].as_deref())
            && existing == record.as_slice()
        {
            return Ok(false);
        }
        let old_len = self.regions.get(&region).and_then(|r| r.slots[slot].as_ref()).map_or(0, |b| b.len());
        let next_bytes = self.bytes - old_len + record.len();
        if next_bytes > self.cap {
            return Err(VoxelError(format!(
                "world save: {next_bytes} bytes exceeds its {} byte cap",
                self.cap
            )));
        }
        let entry = self.regions.entry(region).or_insert_with(RegionSlots::empty);
        entry.bytes = entry.bytes - old_len + record.len();
        entry.slots[slot] = Some(Arc::from(record));
        if mark_dirty {
            entry.dirty = true;
        }
        self.bytes = next_bytes;
        Ok(true)
    }
}
