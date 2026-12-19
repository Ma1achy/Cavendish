//! A saved world as its recipe plus a canonical sparse edit delta (`S25`, `TASK-S24-07`, rows `K6`
//! and `X6`).
//!
//! Nothing generated is the source of truth (`docs/research/worlds.md` §1): a saved world file
//! (`"CAVW"`, version [`WORLD_FILE_VERSION`]) holds the world's grid, materials and
//! [`super::RecipeSpec`] (including its format version, seed and [`cav_core::recipe::Recipe::hash`]),
//! followed **only** by the chunks whose `32³` finest cells differ from what the recipe (and any
//! explicit `WorldSpec::pieces`) generates:
//!
//! ```text
//! "CAVW" · version u32 (1) · flags u8 (0) · supersample u8 · materials_len u8 · reserved u8 (0) ·
//! content_hash u64 · recipe_hash u64 · origin [f64; 3] · pitch f64 ·
//! materials · recipe_len u32 · recipe_bytes · extras_len u32 · extras_bytes ·
//! delta_count u32 · delta_count × (key i64×3 · record_len u32 · record)
//! ```
//!
//! `extras_bytes` is empty (`extras_len == 0`) when `stream`, `read`, `lod`, `base` and `pieces`
//! take their defaults and no material sets [`MaterialSpec::damping`]; otherwise it holds the
//! fixed `stream`/`read`/`lod`/`base`/`pieces` block followed, when any material carries
//! [`MaterialSpec::damping`], by the tagged tail `EXTRAS_TAG_DAMPING (1u8) · count u8 · count ×
//! (material_idx u8 · damping f64)` in strictly ascending `material_idx` order (`TASK-S6-31`).
//!
//! Each delta `record` is self-describing by its leading version byte:
//! - [`cav_core::voxel::packed::CELL_DELTA_VERSION`] (`3`): compact per-cell sparse delta against
//!   the recipe-generated chunk ([`cav_core::voxel::delta`]), chosen automatically when smaller;
//! - [`cav_core::voxel::packed::PACKED_VERSION`] (`1`): column-packed whole chunk
//!   ([`cav_core::voxel::packed`]);
//! - [`cav_core::voxel::packed::SEALED_VERSION`] (`2`): deflate-sealed packed chunk
//!   (`cav-engine::sealed`), chosen automatically by `cav-engine::world::encode_saved_world` when
//!   deflate shortens a large edited chunk.
//!
//! **Canonicality (`K6`).** Edits in [`SavedWorld`] are reduced per chunk against what the recipe
//! generates:
//! 1. Editing a cell (or chunk) and reverting it back to what the recipe generates removes that
//!    chunk from the delta completely, so an unedited or reverted world saves with `0` delta chunks
//!    (under 300 bytes regardless of world extent).
//! 2. Applying the same net edits in any order yields the exact same `BTreeMap<ChunkKey, _>` in
//!    ascending [`ChunkKey`] order and the exact same canonical file bytes.
//! 3. `content_hash` is FNV-1a over the canonical spec bytes and each delta chunk's canonical
//!    un-deflated [`packed`](cav_core::voxel::packed) record, so compressor implementation details
//!    never shift the world's content hash.
//!
//! **Checked before reserving (`X6`).** Every length and count (`materials_len`, `recipe_len`,
//! `extras_len`, `delta_count <= MAX_DELTA_CHUNKS`, `record_len <= MAX_PACKED_BYTES`, and minimum
//! remaining byte budgets) is verified against its cap and against the input slice **before**
//! reserving memory, and cumulative decoded cell memory is held to `cap`
//! (`<= MAX_WORLD_FILE_BYTES`).
//!
//! Units and frames: world coordinates (`origin`, `pitch`, layer boxes) are in metres in the world
//! frame (`x` east, `y` north, `z` up); densities in `kg/m³`; [`ChunkKey`] and global cell indices
//! are signed 64-bit integers on [`WorldGrid`].

use std::borrow::Cow;
use std::collections::BTreeMap;

use cav_core::recipe::Recipe;
use cav_core::voxel::delta::{
    canonical_cells, canonicalise, decode_cell_delta, encode_cell_delta, expand_morton,
};
use cav_core::voxel::packed::{self, CELL_DELTA_VERSION, MAX_PACKED_BYTES, PACKED_VERSION, SEALED_VERSION};
use cav_core::voxel::world::{CHUNK_SIDE, Chunk, ChunkCells, ChunkKey, MAX_KEY, MAX_MATERIALS, WorldGrid};
use cav_core::voxel::{MAX_SUPERSAMPLE, VoxelError, morton};

use super::base::{BaseSpec, LayerSpec as PlanetLayerSpec, MAX_LAYERS};
use super::octree::chunk_keys;
use super::recipe::RecipeSpec;
use super::{
    LodSpec, MAX_PIECES, MIN_PITCH, MaterialSpec, PieceKind, PieceSpec, StreamSpec, WalkKind, World,
    WorldReadSpec, WorldSpec,
};
use crate::materials::{BlendFaces, BlendSpec, ColourRuleSpec, GlowMode, GlowSpec};
use crate::spec::limits;

/// Magic bytes of a saved recipe+delta world file.
pub const WORLD_FILE_MAGIC: [u8; 4] = *b"CAVW";

/// Format version of a `"CAVW"` saved world file.
pub const WORLD_FILE_VERSION: u32 = 1;

/// Maximum number of edited chunks a saved world delta may hold (`docs/slices/S25.md` §3.1, row X6).
pub const MAX_DELTA_CHUNKS: usize = 65_536;

/// Maximum byte length of the recipe or extra-spec section in a saved world header (256 KiB).
pub const MAX_WORLD_SPEC_BYTES: usize = 256 << 10;

/// Maximum byte length of an entire saved world file or decoded delta memory (512 MiB, row X6).
pub const MAX_WORLD_FILE_BYTES: usize = 512 << 20;

/// Maximum cells one [`SavedWorld::fill_cells`] call may touch at once (`256³`).
pub const MAX_FILL_CELLS: u64 = 1 << 24;

/// Fixed prefix bytes before variable-length materials:
/// magic (4) + version (4) + flags/k/mat_len/rsv (4) + content_hash (8) + recipe_hash (8) + origin (24) + pitch (8) = 60.
const FIXED_HEADER_BYTES: usize = 60;

/// Minimum bytes one delta entry occupies in the file: `ChunkKey` (`24`) + `record_len` (`4`) + `1` byte record.
const MIN_DELTA_ENTRY_BYTES: usize = 29;

/// Maximum UTF-8 bytes of a label or source string (`limits::LABEL` chars × 4 bytes/char).
const MAX_STRING_BYTES: usize = limits::LABEL * 4;

const FLAG_CANONICAL: u8 = 0;
const FLAG_CONTROL_UNCANONICAL: u8 = 1;
const FLAG_CONTROL_ALL_CHUNKS: u8 = 2;

/// Test-only encoder overrides for `K6`'s deterministic failing-control arms. Production callers
/// always use [`EncodeControl::default`]; never enable either flag in application code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeControl {
    /// Failing control arm 1 (`K6`): write every chunk the world reaches instead of diffing against
    /// the recipe (fails the `0`-delta-chunk unedited check and edit-size proportionality).
    pub save_all_chunks: bool,
    /// Failing control arm 2 (`K6`): emit raw edit records in arrival order without sorting keys or
    /// eliding reverted chunks (fails order-independence and revert-to-recipe elision).
    pub uncanonical_log: bool,
}

/// Test-only decoder override for `K6`'s deterministic failing-control arm. Production callers
/// always use [`DecodeControl::default`]; never enable in application code.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeControl {
    /// Failing control arm 3 (`K6`): load the recipe and ignore all delta entries (fails bit-identity
    /// against the edited world's chunks and gravity signal).
    pub skip_delta: bool,
}

/// A recipe-backed world paired with its canonical sparse edit delta (`K6`).
pub struct SavedWorld {
    spec: WorldSpec,
    base_world: World,
    edits: BTreeMap<ChunkKey, Option<ChunkCells>>,
    /// Raw arrival-order log kept bounded (`<= 4096`) solely so [`EncodeControl::uncanonical_log`]
    /// can demonstrate what an un-canonicalised append log produces in tests.
    raw_log: Vec<(ChunkKey, Option<ChunkCells>)>,
    bytes: usize,
    cap: usize,
}

impl Clone for SavedWorld {
    fn clone(&self) -> Self {
        let base_world = World::new(&self.spec);
        Self {
            spec: self.spec.clone(),
            base_world,
            edits: self.edits.clone(),
            raw_log: self.raw_log.clone(),
            bytes: self.bytes,
            cap: self.cap,
        }
    }
}

impl std::fmt::Debug for SavedWorld {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SavedWorld")
            .field("grid", &self.base_world.grid)
            .field("delta_chunks", &self.edits.len())
            .field("delta_bytes", &self.bytes)
            .field("cap", &self.cap)
            .finish_non_exhaustive()
    }
}

impl SavedWorld {
    /// Creates an unedited [`SavedWorld`] from `spec` (which must pass [`WorldSpec::validate`] and
    /// carry `Some(recipe)`), held to [`MAX_WORLD_FILE_BYTES`].
    ///
    /// # Errors
    /// When `spec` fails [`WorldSpec::validate`] or `spec.recipe` is `None`.
    pub fn new(spec: WorldSpec) -> Result<Self, String> {
        Self::with_cap(spec, MAX_WORLD_FILE_BYTES)
    }

    /// Creates an unedited [`SavedWorld`] held to at most `cap` bytes of decoded delta records
    /// (clamped to [`MAX_WORLD_FILE_BYTES`]).
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn with_cap(spec: WorldSpec, cap: usize) -> Result<Self, String> {
        spec.validate().map_err(|e| e.0)?;
        if spec.recipe.is_none() {
            return Err("saved world: world.recipe is required to save as recipe + delta".into());
        }
        let base_world = World::new(&spec);
        Ok(Self {
            spec,
            base_world,
            edits: BTreeMap::new(),
            raw_log: Vec::new(),
            bytes: 0,
            cap: cap.min(MAX_WORLD_FILE_BYTES),
        })
    }

    /// The world's validated [`WorldSpec`] (including its [`RecipeSpec`]).
    #[must_use]
    pub const fn spec(&self) -> &WorldSpec {
        &self.spec
    }

    /// The world's [`RecipeSpec`].
    #[must_use]
    pub fn recipe(&self) -> &RecipeSpec {
        self.spec.recipe.as_ref().expect("SavedWorld always carries a RecipeSpec")
    }

    /// The world's [`WorldGrid`].
    #[must_use]
    pub fn grid(&self) -> WorldGrid {
        self.base_world.grid
    }

    /// Number of chunks that currently differ from what the recipe generates (`0` when unedited or
    /// when all edits have been reverted).
    #[must_use]
    pub fn delta_chunk_count(&self) -> usize {
        self.edits.len()
    }

    /// Sorted keys of every chunk that currently differs from what the recipe generates.
    #[must_use]
    pub fn delta_keys(&self) -> Vec<ChunkKey> {
        self.edits.keys().copied().collect()
    }

    /// Approximate in-memory bytes held by the canonical delta chunks.
    #[must_use]
    pub const fn delta_bytes(&self) -> usize {
        self.bytes
    }

    /// Canonical sparse override map (`Some(cells)` for a modified non-empty chunk, `None` for a
    /// chunk cleared to empty air).
    #[must_use]
    pub const fn edits(&self) -> &BTreeMap<ChunkKey, Option<ChunkCells>> {
        &self.edits
    }

    /// Builds a runnable [`World`] combining the recipe generator with this sparse edit delta,
    /// ready for [`Octree::build`](super::octree::Octree::build), [`super::read_world_of`] and
    /// streaming.
    #[must_use]
    pub fn to_world(&self) -> World {
        World::new(&self.spec).with_overrides(self.edits.clone())
    }

    /// Regenerates chunk `key` purely from the recipe (and any `spec.pieces`), ignoring edits.
    ///
    /// # Errors
    /// When chunk generation fails.
    pub fn generated_chunk(&self, key: ChunkKey) -> Result<Option<Chunk>, String> {
        self.base_world.generated_chunk(key)
    }

    /// Regenerates chunk `key`'s [`ChunkCells`] purely from the recipe, ignoring edits.
    ///
    /// # Errors
    /// When chunk generation fails.
    pub fn generated_cells(&self, key: ChunkKey) -> Result<Option<ChunkCells>, String> {
        Ok(self.generated_chunk(key)?.as_ref().map(ChunkCells::of))
    }

    /// Returns chunk `key`'s current [`ChunkCells`] (from the delta if edited, else regenerated
    /// from the recipe).
    ///
    /// # Errors
    /// When chunk generation fails.
    pub fn cells(&self, key: ChunkKey) -> Result<Option<ChunkCells>, String> {
        if let Some(entry) = self.edits.get(&key) {
            return Ok(entry.clone());
        }
        self.generated_cells(key)
    }

    /// Returns chunk `key`'s current [`Chunk`] (rebuilt from the delta if edited, else regenerated
    /// from the recipe).
    ///
    /// # Errors
    /// When chunk generation or tree building fails.
    pub fn chunk(&self, key: ChunkKey) -> Result<Option<Chunk>, String> {
        if let Some(entry) = self.edits.get(&key) {
            return match entry {
                Some(cells) => cells.to_chunk(&self.base_world.grid).map(Some).map_err(|e| e.0),
                None => Ok(None),
            };
        }
        self.generated_chunk(key)
    }

    /// Sets one finest global cell `world_cell` (`[x, y, z]` in cells from `grid.origin`) to `None`
    /// (empty air) or `Some((count, world_material))` (`1 <= count <= supersample³`,
    /// `world_material < materials.len()`), re-canonicalising its chunk against the recipe.
    ///
    /// Returns `Ok(true)` if the chunk's state changed. If the edit restores the chunk to match
    /// what the recipe generates, the chunk is removed from the delta.
    ///
    /// # Errors
    /// When `world_cell`'s chunk lies outside `±MAX_KEY`, `count` or `world_material` is out of
    /// range, or the delta passes [`MAX_DELTA_CHUNKS`] or its memory cap.
    pub fn set_cell(&mut self, world_cell: [i64; 3], state: Option<(u8, u8)>) -> Result<bool, String> {
        let changed = self.fill_cells(world_cell, world_cell, state)?;
        Ok(changed > 0)
    }

    /// Sets every finest global cell in the inclusive box `lo ..= hi` to `state` (`None` for empty
    /// air, `Some((count, world_material))` for matter), grouping by chunk and canonicalising each
    /// touched chunk against the recipe. Returns how many chunks changed state.
    ///
    /// # Errors
    /// When `lo > hi`, the box spans more than [`MAX_FILL_CELLS`] cells, a chunk lies outside
    /// `±MAX_KEY`, `state` is out of range, or the delta passes [`MAX_DELTA_CHUNKS`] or its cap.
    pub fn fill_cells(
        &mut self,
        lo: [i64; 3],
        hi: [i64; 3],
        state: Option<(u8, u8)>,
    ) -> Result<usize, String> {
        if !(0..3).all(|a| lo[a] <= hi[a]) {
            return Err(format!("saved world: fill_cells lo {lo:?} must be <= hi {hi:?}"));
        }
        let full = u32::from(self.spec.supersample).pow(3);
        let (target_count, target_mat) = match state {
            None => (0u8, 0u8),
            Some((count, mat)) => {
                if count == 0 || u32::from(count) > full {
                    return Err(format!("saved world: cell count {count} must be from 1 to {full}"));
                }
                if usize::from(mat) >= self.spec.materials.len() {
                    return Err(format!(
                        "saved world: material {mat} is not one of the world's {} materials",
                        self.spec.materials.len()
                    ));
                }
                (count, mat)
            }
        };
        let mut total_cells = 1u64;
        for a in 0..3 {
            let span = (i128::from(hi[a]) - i128::from(lo[a]) + 1) as u64;
            total_cells = total_cells.saturating_mul(span);
            if total_cells > MAX_FILL_CELLS {
                return Err(format!("saved world: fill_cells box covers more than {MAX_FILL_CELLS} cells"));
            }
        }

        let side = i64::from(CHUNK_SIDE);
        let chunk_lo = lo.map(|c| c.div_euclid(side));
        let chunk_hi = hi.map(|c| c.div_euclid(side));
        for c in chunk_lo.into_iter().chain(chunk_hi) {
            if c.unsigned_abs() > MAX_KEY as u64 {
                return Err(format!("saved world: cell box reaches chunk {c}, outside ±{MAX_KEY}"));
            }
        }

        let mut chunks_changed = 0usize;
        for cz in chunk_lo[2]..=chunk_hi[2] {
            for cy in chunk_lo[1]..=chunk_hi[1] {
                for cx in chunk_lo[0]..=chunk_hi[0] {
                    let key = ChunkKey::new(cx, cy, cz);
                    let base = self.generated_cells(key)?;
                    let current = self.edits.get(&key).cloned().unwrap_or_else(|| base.clone());
                    let (mut counts, mut mats) =
                        expand_morton(key, self.spec.supersample, current.as_ref()).map_err(|e| e.0)?;
                    let x0 = (lo[0] - cx * side).max(0) as u32;
                    let x1 = (hi[0] - cx * side).min(side - 1) as u32;
                    let y0 = (lo[1] - cy * side).max(0) as u32;
                    let y1 = (hi[1] - cy * side).min(side - 1) as u32;
                    let z0 = (lo[2] - cz * side).max(0) as u32;
                    let z1 = (hi[2] - cz * side).min(side - 1) as u32;
                    let mut modified = false;
                    for lz in z0..=z1 {
                        for ly in y0..=y1 {
                            for lx in x0..=x1 {
                                let m = morton::encode([lx, ly, lz]) as usize;
                                if counts[m] != target_count || (target_count > 0 && mats[m] != target_mat) {
                                    counts[m] = target_count;
                                    mats[m] = target_mat;
                                    modified = true;
                                }
                            }
                        }
                    }
                    if modified {
                        let next =
                            canonical_cells(key, self.spec.supersample, &counts, &mats).map_err(|e| e.0)?;
                        self.record_canonical(key, base.as_ref(), next)?;
                        chunks_changed += 1;
                    }
                }
            }
        }
        Ok(chunks_changed)
    }

    /// Replaces chunk `key` with `chunk` (`None` to clear the chunk to empty air), canonicalising
    /// against what the recipe generates for `key`. Returns `Ok(true)` if the chunk's effective
    /// cells changed.
    ///
    /// # Errors
    /// When `key` is outside `±MAX_KEY`, `chunk` has an invalid palette/leaf, or caps are exceeded.
    pub fn edit_chunk(&mut self, key: ChunkKey, chunk: Option<&Chunk>) -> Result<bool, String> {
        let cells = chunk.map(ChunkCells::of);
        self.edit_cells(key, cells.as_ref())
    }

    /// Replaces chunk `key` with `cells` (`None` to clear the chunk to empty air), canonicalising
    /// against what the recipe generates for `key`. If `cells` equals what the recipe generates,
    /// `key` is omitted from the delta (`0` bytes stored for it).
    ///
    /// # Errors
    /// When `key` is outside `±MAX_KEY`, `cells` fails validation or names a material outside
    /// `spec.materials`, or caps are exceeded.
    pub fn edit_cells(&mut self, key: ChunkKey, cells: Option<&ChunkCells>) -> Result<bool, String> {
        if ChunkKey::checked(key.x, key.y, key.z).is_none() {
            return Err(format!("saved world: key {:?} is outside ±{MAX_KEY}", key.to_array()));
        }
        let canonical = canonicalise(key, self.spec.supersample, cells).map_err(|e| e.0)?;
        if let Some(c) = &canonical
            && let Some(&bad_mat) = c.palette.iter().find(|&&m| usize::from(m) >= self.spec.materials.len())
        {
            return Err(format!(
                "saved world: chunk {:?} names material {bad_mat}, outside 0..{}",
                key.to_array(),
                self.spec.materials.len()
            ));
        }
        let base = self.generated_cells(key)?;
        let before = self.edits.get(&key).cloned().unwrap_or_else(|| base.clone());
        let changed = before != canonical;
        self.record_canonical(key, base.as_ref(), canonical)?;
        Ok(changed)
    }

    /// Reverts chunk `key` back to whatever the recipe generates, removing it from the delta.
    /// Returns `true` if `key` was in the delta.
    pub fn revert_chunk(&mut self, key: ChunkKey) -> bool {
        if let Some(old) = self.edits.remove(&key) {
            let old_w = entry_weight(old.as_ref());
            self.bytes = self.bytes.saturating_sub(old_w);
            if self.raw_log.len() < 4096 {
                let reverted = self.generated_cells(key).ok().flatten();
                self.raw_log.push((key, reverted));
            }
            true
        } else {
            false
        }
    }

    fn record_canonical(
        &mut self,
        key: ChunkKey,
        base: Option<&ChunkCells>,
        canonical: Option<ChunkCells>,
    ) -> Result<(), String> {
        if self.raw_log.len() < 4096 {
            self.raw_log.push((key, canonical.clone()));
        }
        if canonical == base.cloned() {
            if let Some(old) = self.edits.remove(&key) {
                self.bytes = self.bytes.saturating_sub(entry_weight(old.as_ref()));
            }
            return Ok(());
        }
        let new_w = entry_weight(canonical.as_ref());
        let old_w = self.edits.get(&key).map_or(0, |old| entry_weight(old.as_ref()));
        if !self.edits.contains_key(&key) && self.edits.len() >= MAX_DELTA_CHUNKS {
            return Err(format!("saved world: delta exceeds MAX_DELTA_CHUNKS ({MAX_DELTA_CHUNKS})"));
        }
        let next_bytes = self
            .bytes
            .saturating_sub(old_w)
            .checked_add(new_w)
            .filter(|&b| b <= self.cap)
            .ok_or_else(|| format!("saved world: delta memory exceeds its {} byte cap", self.cap))?;
        self.edits.insert(key, canonical);
        self.bytes = next_bytes;
        Ok(())
    }

    /// Canonical 64-bit FNV-1a content hash of the saved world (grid, materials, recipe, extras and
    /// sorted canonical `packed` bytes of every delta chunk; independent of deflate).
    #[must_use]
    pub fn content_hash(&self) -> u64 {
        let mut h = Fnv::new();
        h.u32(WORLD_FILE_VERSION);
        let recipe_bytes = self.recipe().recipe().to_bytes();
        let mat_bytes = encode_materials(&self.spec.materials);
        let extras = encode_extras(&self.spec);
        for v in self.spec.origin {
            h.f64(v);
        }
        h.f64(self.spec.pitch).byte(self.spec.supersample);
        h.u32(mat_bytes.len() as u32).bytes(&mat_bytes);
        h.u32(recipe_bytes.len() as u32).bytes(&recipe_bytes);
        h.u32(extras.len() as u32).bytes(&extras);
        h.u32(self.edits.len() as u32);
        for (&key, cells) in &self.edits {
            for c in key.to_array() {
                h.i64(c);
            }
            let packed_rec =
                packed::encode_cells(key, self.spec.supersample, cells.as_ref()).unwrap_or_default();
            h.u32(packed_rec.len() as u32).bytes(&packed_rec);
        }
        h.0
    }

    /// Encodes this world as canonical `"CAVW"` bytes using per-cell deltas (`CELL_DELTA_VERSION`)
    /// when small and column-packed chunks (`PACKED_VERSION`) when shorter.
    ///
    /// (`cav_engine::world::encode_saved_world` additionally considers `SEALED_VERSION` deflate
    /// compression on large edited chunks.)
    ///
    /// # Errors
    /// When encoding any chunk fails or the file would pass [`MAX_WORLD_FILE_BYTES`].
    pub fn to_bytes(&self) -> Result<Vec<u8>, String> {
        self.encode_with(&|plain| plain.to_vec(), EncodeControl::default())
    }

    /// Decodes a `"CAVW"` saved world written by [`Self::to_bytes`], checking every header field,
    /// count and byte bound before reserving memory, regenerating base chunks on demand for any
    /// per-cell deltas, and verifying `recipe_hash` and `content_hash`.
    ///
    /// # Errors
    /// When the bytes are damaged, of another version, carry a sealed record (use
    /// `cav_engine::world::decode_saved_world`), or pass any cap.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        Self::from_bytes_with_cap(bytes, MAX_WORLD_FILE_BYTES)
    }

    /// [`Self::from_bytes`] held to at most `cap` bytes of decoded delta records.
    ///
    /// # Errors
    /// As [`Self::from_bytes`], or when decoded delta records exceed `cap`.
    pub fn from_bytes_with_cap(bytes: &[u8], cap: usize) -> Result<Self, String> {
        Self::decode_with(
            bytes,
            cap,
            &|raw| {
                if raw.first() == Some(&SEALED_VERSION) {
                    Err(VoxelError(
                        "sealed chunk in saved world: decode with cav_engine::world::decode_saved_world"
                            .into(),
                    ))
                } else {
                    Ok(Cow::Borrowed(raw))
                }
            },
            DecodeControl::default(),
        )
    }

    /// Encodes this world with a custom chunk sealer (`seal_fn` maps a [`PACKED_VERSION`] record to
    /// either itself or a shorter [`SEALED_VERSION`] record) and optional test [`EncodeControl`].
    ///
    /// # Errors
    /// When chunk encoding fails or the output passes [`MAX_WORLD_FILE_BYTES`].
    pub fn encode_with(
        &self,
        seal_fn: &dyn Fn(&[u8]) -> Vec<u8>,
        control: EncodeControl,
    ) -> Result<Vec<u8>, String> {
        let k = self.spec.supersample;
        let core_recipe = self.recipe().recipe();
        let recipe_bytes = core_recipe.to_bytes();
        let recipe_hash = core_recipe.hash();
        let mat_bytes = encode_materials(&self.spec.materials);
        let extras = encode_extras(&self.spec);
        if recipe_bytes.len() > MAX_WORLD_SPEC_BYTES || extras.len() > MAX_WORLD_SPEC_BYTES {
            return Err("saved world: spec header exceeds MAX_WORLD_SPEC_BYTES".into());
        }

        let (flags, entries): (u8, Vec<(ChunkKey, Vec<u8>)>) = if control.uncanonical_log {
            let mut list = Vec::with_capacity(self.raw_log.len());
            for (key, cells) in &self.raw_log {
                let packed_rec = packed::encode_cells(*key, k, cells.as_ref()).map_err(|e| e.0)?;
                list.push((*key, seal_fn(&packed_rec)));
            }
            (FLAG_CONTROL_UNCANONICAL, list)
        } else if control.save_all_chunks {
            let world = self.to_world();
            let keys = chunk_keys(&world, &|| false)?.unwrap_or_default();
            if keys.len() > MAX_DELTA_CHUNKS {
                return Err(format!("saved world: {} chunks exceeds {MAX_DELTA_CHUNKS}", keys.len()));
            }
            let mut list = Vec::with_capacity(keys.len());
            for key in keys {
                let cells = self.cells(key)?;
                let packed_rec = packed::encode_cells(key, k, cells.as_ref()).map_err(|e| e.0)?;
                list.push((key, seal_fn(&packed_rec)));
            }
            (FLAG_CONTROL_ALL_CHUNKS, list)
        } else {
            let mut list = Vec::with_capacity(self.edits.len());
            for (&key, edited) in &self.edits {
                let base = self.generated_cells(key)?;
                let packed_rec = packed::encode_cells(key, k, edited.as_ref()).map_err(|e| e.0)?;
                let best_chunk = seal_fn(&packed_rec);
                let chosen =
                    match encode_cell_delta(key, k, base.as_ref(), edited.as_ref()).map_err(|e| e.0)? {
                        Some(cell_delta) if cell_delta.len() < best_chunk.len() => cell_delta,
                        _ => best_chunk,
                    };
                list.push((key, chosen));
            }
            (FLAG_CANONICAL, list)
        };

        let content_hash = self.content_hash();
        let body_bytes: usize = entries.iter().map(|(_, r)| 28 + r.len()).sum();
        let total =
            FIXED_HEADER_BYTES + mat_bytes.len() + 4 + recipe_bytes.len() + 4 + extras.len() + 4 + body_bytes;
        if total > MAX_WORLD_FILE_BYTES {
            return Err(format!("saved world: {total} bytes exceeds {MAX_WORLD_FILE_BYTES}"));
        }

        let mut out = Vec::with_capacity(total);
        out.extend(WORLD_FILE_MAGIC);
        out.extend(WORLD_FILE_VERSION.to_le_bytes());
        out.extend([flags, k, self.spec.materials.len() as u8, 0]);
        out.extend(content_hash.to_le_bytes());
        out.extend(recipe_hash.to_le_bytes());
        for v in self.spec.origin {
            out.extend(v.to_bits().to_le_bytes());
        }
        out.extend(self.spec.pitch.to_bits().to_le_bytes());
        out.extend(&mat_bytes);
        out.extend((recipe_bytes.len() as u32).to_le_bytes());
        out.extend(&recipe_bytes);
        out.extend((extras.len() as u32).to_le_bytes());
        out.extend(&extras);
        out.extend((entries.len() as u32).to_le_bytes());
        for (key, record) in &entries {
            for c in key.to_array() {
                out.extend(c.to_le_bytes());
            }
            out.extend((record.len() as u32).to_le_bytes());
            out.extend(record);
        }
        Ok(out)
    }

    /// Decodes a `"CAVW"` saved world using `unseal_fn` to inflate any [`SEALED_VERSION`] chunk
    /// records, checking every count, bound and slice length before reserving memory.
    ///
    /// # Errors
    /// When the header, recipe, materials, extras, delta records or hashes fail validation, or when
    /// decoded delta memory passes `cap`.
    #[allow(clippy::type_complexity)]
    pub fn decode_with(
        bytes: &[u8],
        cap: usize,
        unseal_fn: &dyn for<'a> Fn(&'a [u8]) -> Result<Cow<'a, [u8]>, VoxelError>,
        control: DecodeControl,
    ) -> Result<Self, String> {
        let cap = cap.min(MAX_WORLD_FILE_BYTES);
        let bad = |what: &str| format!("saved world: {what}");
        if bytes.len() > MAX_WORLD_FILE_BYTES {
            return Err(bad(&format!(
                "{} bytes exceeds MAX_WORLD_FILE_BYTES ({MAX_WORLD_FILE_BYTES})",
                bytes.len()
            )));
        }
        let mut cur = SliceCursor { bytes };
        let head = cur.take(FIXED_HEADER_BYTES).map_err(|e| bad(&e))?;
        if head[0..4] != WORLD_FILE_MAGIC {
            return Err(bad("not a CAVW saved world file"));
        }
        let version = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
        if version != WORLD_FILE_VERSION {
            return Err(bad(&format!("version {version} is not this build's {WORLD_FILE_VERSION}")));
        }
        let flags = head[8];
        if flags != FLAG_CANONICAL {
            return Err(bad(&format!("non-canonical flags byte {flags} refused")));
        }
        let supersample = head[9];
        if !(1..=MAX_SUPERSAMPLE).contains(&supersample) {
            return Err(bad(&format!("supersample {supersample} is not from 1 to {MAX_SUPERSAMPLE}")));
        }
        let materials_len = usize::from(head[10]);
        if materials_len == 0 || materials_len > MAX_MATERIALS {
            return Err(bad(&format!("materials count {materials_len} must be from 1 to {MAX_MATERIALS}")));
        }
        if head[11] != 0 {
            return Err(bad("reserved header byte is not zero"));
        }
        let expected_content_hash = u64::from_le_bytes(head[12..20].try_into().unwrap_or_default());
        let expected_recipe_hash = u64::from_le_bytes(head[20..28].try_into().unwrap_or_default());
        let origin = [28, 36, 44]
            .map(|at| f64::from_bits(u64::from_le_bytes(head[at..at + 8].try_into().unwrap_or_default())));
        let pitch = f64::from_bits(u64::from_le_bytes(head[52..60].try_into().unwrap_or_default()));
        if !(pitch.is_finite() && (MIN_PITCH..=100.0).contains(&pitch))
            || !origin.iter().all(|v| v.is_finite())
        {
            return Err(bad("grid origin or pitch is out of range"));
        }

        let mut materials = decode_materials(&mut cur, materials_len).map_err(|e| bad(&e))?;
        let recipe_len = cur.u32().map_err(|e| bad(&e))? as usize;
        if recipe_len > MAX_WORLD_SPEC_BYTES {
            return Err(bad(&format!("recipe length {recipe_len} exceeds {MAX_WORLD_SPEC_BYTES}")));
        }
        let recipe_slice = cur.take(recipe_len).map_err(|e| bad(&e))?;
        let core_recipe = Recipe::from_bytes(recipe_slice).map_err(|e| bad(&e.0))?;
        if core_recipe.hash() != expected_recipe_hash {
            return Err(bad("recipe hash does not match header"));
        }
        let recipe_spec = RecipeSpec::from(&core_recipe);

        let extras_len = cur.u32().map_err(|e| bad(&e))? as usize;
        if extras_len > MAX_WORLD_SPEC_BYTES {
            return Err(bad(&format!("extras length {extras_len} exceeds {MAX_WORLD_SPEC_BYTES}")));
        }
        let extras_slice = cur.take(extras_len).map_err(|e| bad(&e))?;
        let (pieces, stream, read, lod, base) =
            decode_extras(extras_slice, &mut materials).map_err(|e| bad(&e))?;

        let spec = WorldSpec {
            pitch,
            supersample,
            origin,
            materials,
            pieces,
            stream,
            read,
            lod,
            base,
            recipe: Some(recipe_spec),
            hills_frame: [0.0; 2],
            prefabs: BTreeMap::new(),
            instances: Vec::new(),
        };
        let mut out = Self::with_cap(spec, cap)?;

        let delta_count = cur.u32().map_err(|e| bad(&e))? as usize;
        if delta_count > MAX_DELTA_CHUNKS {
            return Err(bad(&format!(
                "delta chunk count {delta_count} exceeds MAX_DELTA_CHUNKS ({MAX_DELTA_CHUNKS})"
            )));
        }
        // Check against the remaining input slice BEFORE any loop or allocation:
        if delta_count.saturating_mul(MIN_DELTA_ENTRY_BYTES) > cur.bytes.len() {
            return Err(bad(&format!(
                "{delta_count} delta entries need at least {} bytes; {} remain",
                delta_count.saturating_mul(MIN_DELTA_ENTRY_BYTES),
                cur.bytes.len()
            )));
        }

        let mut prev_key: Option<ChunkKey> = None;
        for _ in 0..delta_count {
            let key_raw = cur.take(24).map_err(|e| bad(&e))?;
            let coords =
                [0, 8, 16].map(|o| i64::from_le_bytes(key_raw[o..o + 8].try_into().unwrap_or_default()));
            let key = ChunkKey::checked(coords[0], coords[1], coords[2])
                .ok_or_else(|| bad(&format!("delta chunk key {coords:?} is outside ±{MAX_KEY}")))?;
            if prev_key.is_some_and(|prev| key <= prev) {
                return Err(bad("delta chunk keys are not in strictly ascending order"));
            }
            prev_key = Some(key);

            let rec_len = cur.u32().map_err(|e| bad(&e))? as usize;
            if rec_len == 0 || rec_len > MAX_PACKED_BYTES {
                return Err(bad(&format!("delta record length {rec_len} is not in 1..={MAX_PACKED_BYTES}")));
            }
            let rec_bytes = cur.take(rec_len).map_err(|e| bad(&e))?;
            if control.skip_delta {
                continue;
            }
            let base_cells = out.generated_cells(key)?;
            let decoded = match rec_bytes[0] {
                CELL_DELTA_VERSION => decode_cell_delta(rec_bytes, supersample, key, base_cells.as_ref())
                    .map_err(|e| bad(&e.0))?,
                PACKED_VERSION | SEALED_VERSION => {
                    let plain = unseal_fn(rec_bytes).map_err(|e| bad(&e.0))?;
                    let cells = packed::decode_cells(&plain, supersample, key).map_err(|e| bad(&e.0))?;
                    let canon = canonicalise(key, supersample, cells.as_ref()).map_err(|e| bad(&e.0))?;
                    if cells != canon {
                        return Err(bad(&format!(
                            "chunk {:?} is not canonical (unmerged octants or unused palette entry)",
                            key.to_array()
                        )));
                    }
                    cells
                }
                ver => return Err(bad(&format!("unknown delta record version {ver}"))),
            };
            if let Some(c) = &decoded
                && let Some(&m) = c.palette.iter().find(|&&m| usize::from(m) >= out.spec.materials.len())
            {
                return Err(bad(&format!(
                    "chunk {:?} names material {m}, outside 0..{}",
                    key.to_array(),
                    out.spec.materials.len()
                )));
            }
            if decoded == base_cells {
                return Err(bad(&format!(
                    "chunk {:?} equals what the recipe generates (non-canonical redundant delta)",
                    key.to_array()
                )));
            }
            let w = entry_weight(decoded.as_ref());
            let next_bytes = out
                .bytes
                .checked_add(w)
                .filter(|&b| b <= out.cap)
                .ok_or_else(|| bad(&format!("decoded delta exceeds its {} byte cap", out.cap)))?;
            out.edits.insert(key, decoded);
            out.bytes = next_bytes;
        }

        if !cur.bytes.is_empty() {
            return Err(bad(&format!("{} trailing byte(s) after delta entries", cur.bytes.len())));
        }
        if !control.skip_delta && out.content_hash() != expected_content_hash {
            return Err(bad("saved world content hash does not match header"));
        }
        Ok(out)
    }
}

fn entry_weight(cells: Option<&ChunkCells>) -> usize {
    cells.map_or(size_of::<ChunkKey>() + 8, ChunkCells::bytes)
}

struct Fnv(u64);

impl Fnv {
    const fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
    fn byte(&mut self, b: u8) -> &mut Self {
        self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        self
    }
    fn bytes(&mut self, data: &[u8]) -> &mut Self {
        for &b in data {
            self.byte(b);
        }
        self
    }
    fn u32(&mut self, v: u32) -> &mut Self {
        self.bytes(&v.to_le_bytes())
    }
    fn i64(&mut self, v: i64) -> &mut Self {
        self.bytes(&v.to_le_bytes())
    }
    fn f64(&mut self, v: f64) -> &mut Self {
        self.bytes(&v.to_bits().to_le_bytes())
    }
}

struct SliceCursor<'a> {
    bytes: &'a [u8],
}

impl<'a> SliceCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.bytes.len() {
            return Err("the file is cut short".into());
        }
        let (head, tail) = self.bytes.split_at(n);
        self.bytes = tail;
        Ok(head)
    }

    fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f64(&mut self) -> Result<f64, String> {
        let b = self.take(8)?;
        Ok(f64::from_bits(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])))
    }

    fn string(&mut self, max_bytes: usize) -> Result<String, String> {
        let len = usize::from(self.u16()?);
        if len > max_bytes {
            return Err(format!("string length {len} exceeds {max_bytes}"));
        }
        let raw = self.take(len)?;
        std::str::from_utf8(raw).map(str::to_owned).map_err(|_| "invalid UTF-8 string".to_string())
    }

    fn opt_f64(&mut self, mask: u8, bit: u8) -> Result<Option<f64>, String> {
        if mask & (1 << bit) != 0 { self.f64().map(Some) } else { Ok(None) }
    }
}

fn put_string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u16).to_le_bytes());
    out.extend(s.as_bytes());
}

fn encode_materials(materials: &[MaterialSpec]) -> Vec<u8> {
    let mut out = Vec::with_capacity(materials.len() * 24);
    for m in materials {
        put_string(&mut out, &m.label);
        out.extend(m.density.to_bits().to_le_bytes());
        put_string(&mut out, &m.colour);
        let mask = u8::from(m.young.is_some())
            | (u8::from(m.poisson.is_some()) << 1)
            | (u8::from(m.conductivity.is_some()) << 2)
            | (u8::from(m.heat_capacity.is_some()) << 3)
            | (u8::from(m.expansion.is_some()) << 4)
            | (u8::from(m.source.is_some()) << 5)
            | (u8::from(m.glow.is_some()) << 6)
            | (u8::from(m.colour_rule.is_some()) << 7);
        out.push(mask);
        for opt in [m.young, m.poisson, m.conductivity, m.heat_capacity, m.expansion].into_iter().flatten() {
            out.extend(opt.to_bits().to_le_bytes());
        }
        if let Some(src) = &m.source {
            put_string(&mut out, src);
        }
        // TASK-S21-07: the glow, after the source (mask bit 6): hue text, radiance, mode.
        if let Some(g) = &m.glow {
            put_string(&mut out, &g.colour);
            out.extend(g.radiance.to_bits().to_le_bytes());
            out.push(match g.mode {
                GlowMode::Surface => 0,
                GlowMode::Volume => 1,
            });
        }
        // TASK-S21-05: the colour rule, after the glow (mask bit 7): jitter, a flags byte (bit 0 a
        // blend, bit 1 its height range, bits 2 and 3 its faces), then the blend's target text and
        // its two heights where it has them.
        if let Some(rule) = &m.colour_rule {
            out.extend(rule.jitter.to_bits().to_le_bytes());
            let blend = rule.blend.as_ref();
            let faces = match blend.map_or(BlendFaces::All, |b| b.faces) {
                BlendFaces::All => 0u8,
                BlendFaces::Steep => 1,
                BlendFaces::Flat => 2,
            };
            let height = blend.and_then(|b| b.height);
            out.push(u8::from(blend.is_some()) | (u8::from(height.is_some()) << 1) | (faces << 2));
            if let Some(b) = blend {
                put_string(&mut out, &b.to);
                for h in height.into_iter().flatten() {
                    out.extend(h.to_bits().to_le_bytes());
                }
            }
        }
    }
    out
}

fn decode_materials(cur: &mut SliceCursor<'_>, count: usize) -> Result<Vec<MaterialSpec>, String> {
    // Each material needs at least label_len (2) + density (8) + colour_len (2) + mask (1) = 13 bytes.
    if count.saturating_mul(13) > cur.bytes.len() {
        return Err("materials table is cut short".into());
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let label = cur.string(MAX_STRING_BYTES)?;
        let density = cur.f64()?;
        let colour = cur.string(16)?;
        let mask = cur.byte()?;
        let young = cur.opt_f64(mask, 0)?;
        let poisson = cur.opt_f64(mask, 1)?;
        let conductivity = cur.opt_f64(mask, 2)?;
        let heat_capacity = cur.opt_f64(mask, 3)?;
        let expansion = cur.opt_f64(mask, 4)?;
        let source = if mask & (1 << 5) != 0 { Some(cur.string(MAX_STRING_BYTES)?) } else { None };
        let glow = if mask & (1 << 6) != 0 {
            let colour = cur.string(16)?;
            let radiance = cur.f64()?;
            let mode = match cur.byte()? {
                0 => GlowMode::Surface,
                1 => GlowMode::Volume,
                _ => return Err("material glow mode is unknown".into()),
            };
            Some(GlowSpec { colour, radiance, mode })
        } else {
            None
        };
        let colour_rule = if mask & (1 << 7) != 0 {
            let jitter = cur.f64()?;
            let flags = cur.byte()?;
            if flags & !0x0F != 0 || (flags >> 2) & 3 == 3 {
                return Err("material colour rule has unknown flags".into());
            }
            let blend = if flags & 1 != 0 {
                let to = cur.string(MAX_STRING_BYTES)?;
                let height = if flags & 2 != 0 { Some([cur.f64()?, cur.f64()?]) } else { None };
                let faces = match (flags >> 2) & 3 {
                    0 => BlendFaces::All,
                    1 => BlendFaces::Steep,
                    _ => BlendFaces::Flat,
                };
                Some(BlendSpec { to, height, faces })
            } else if flags != 0 {
                return Err("material colour rule has a height or faces without a blend".into());
            } else {
                None
            };
            Some(ColourRuleSpec { jitter, blend })
        } else {
            None
        };
        out.push(MaterialSpec {
            label,
            density,
            colour,
            young,
            poisson,
            conductivity,
            heat_capacity,
            expansion,
            source,
            field: None,
            glow,
            colour_rule,
            // The saved format (TASK-S24-07) has no slot for friction, restitution (S7) or
            // acoustic surface fields (S31): a saved world's materials read back with the defaults.
            // `plan/IDEAS.md` has the format change.
            friction: None,
            restitution: None,
            absorption: None,
            scattering: None,
            loss_factor: None,
            max_tl: None,
            damping: None,
            sway: None,
        });
    }
    Ok(out)
}

const EXTRAS_TAG_DAMPING: u8 = 1;

fn encode_extras(spec: &WorldSpec) -> Vec<u8> {
    let damp_entries: Vec<(u8, f64)> =
        spec.materials.iter().enumerate().filter_map(|(i, m)| m.damping.map(|d| (i as u8, d))).collect();
    if spec.pieces.is_empty()
        && spec.stream == StreamSpec::default()
        && spec.read == WorldReadSpec::default()
        && spec.lod == LodSpec::default()
        && spec.base.is_patch()
        && damp_entries.is_empty()
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    out.extend(spec.stream.tower_radius.to_bits().to_le_bytes());
    out.extend(spec.read.radius.to_bits().to_le_bytes());
    out.extend(spec.read.tolerance.to_bits().to_le_bytes());
    out.push(match spec.read.walk {
        WalkKind::Ledger => 0,
        WalkKind::Rings => 1,
    });
    out.extend(spec.lod.error_px.to_bits().to_le_bytes());
    match &spec.base {
        BaseSpec::Patch => out.push(0),
        BaseSpec::Plane { surface, density, thickness } => {
            out.push(1);
            for v in [*surface, *density, *thickness] {
                out.extend(v.to_bits().to_le_bytes());
            }
        }
        BaseSpec::Sphere { radius, layers } => {
            out.push(2);
            out.extend(radius.to_bits().to_le_bytes());
            out.extend((layers.len() as u16).to_le_bytes());
            for l in layers {
                out.extend(l.thickness.to_bits().to_le_bytes());
                out.extend(l.density.to_bits().to_le_bytes());
            }
        }
    }
    out.extend((spec.pieces.len() as u16).to_le_bytes());
    for p in &spec.pieces {
        put_string(&mut out, &p.label);
        out.extend((p.material as u16).to_le_bytes());
        match &p.kind {
            PieceKind::Box { centre, size } => {
                out.push(0);
                for v in centre.iter().chain(size.iter()) {
                    out.extend(v.to_bits().to_le_bytes());
                }
            }
            PieceKind::Terrain { lo, hi, bottom, level, relief, wavelength, seed } => {
                out.push(1);
                for v in lo.iter().chain(hi.iter()).chain([bottom, level, relief, wavelength]) {
                    out.extend(v.to_bits().to_le_bytes());
                }
                out.extend(seed.to_le_bytes());
            }
        }
    }
    if !damp_entries.is_empty() {
        out.push(EXTRAS_TAG_DAMPING);
        out.push(damp_entries.len() as u8);
        for (idx, d) in damp_entries {
            out.push(idx);
            out.extend(d.to_bits().to_le_bytes());
        }
    }
    out
}

#[allow(clippy::type_complexity)]
fn decode_extras(
    bytes: &[u8],
    materials: &mut [MaterialSpec],
) -> Result<(Vec<PieceSpec>, StreamSpec, WorldReadSpec, LodSpec, BaseSpec), String> {
    if bytes.is_empty() {
        return Ok((
            Vec::new(),
            StreamSpec::default(),
            WorldReadSpec::default(),
            LodSpec::default(),
            BaseSpec::Patch,
        ));
    }
    let mut cur = SliceCursor { bytes };
    let tower_radius = cur.f64()?;
    let radius = cur.f64()?;
    let tolerance = cur.f64()?;
    let walk = match cur.byte()? {
        0 => WalkKind::Ledger,
        1 => WalkKind::Rings,
        w => return Err(format!("unknown walk kind {w}")),
    };
    let error_px = cur.f64()?;
    let base = match cur.byte()? {
        0 => BaseSpec::Patch,
        1 => BaseSpec::Plane { surface: cur.f64()?, density: cur.f64()?, thickness: cur.f64()? },
        2 => {
            let r = cur.f64()?;
            let n = usize::from(cur.u16()?);
            if n == 0 || n > MAX_LAYERS || n.saturating_mul(16) > cur.bytes.len() {
                return Err(format!("planet base layer count {n} is invalid or cut short"));
            }
            let mut layers = Vec::with_capacity(n);
            for _ in 0..n {
                layers.push(PlanetLayerSpec { thickness: cur.f64()?, density: cur.f64()? });
            }
            BaseSpec::Sphere { radius: r, layers }
        }
        b => return Err(format!("unknown base tag {b}")),
    };
    let piece_count = usize::from(cur.u16()?);
    if piece_count > MAX_PIECES || piece_count.saturating_mul(53) > cur.bytes.len() {
        return Err(format!("piece count {piece_count} is invalid or cut short"));
    }
    let mut pieces = Vec::with_capacity(piece_count);
    for _ in 0..piece_count {
        let label = cur.string(MAX_STRING_BYTES)?;
        let material = usize::from(cur.u16()?);
        let kind = match cur.byte()? {
            0 => PieceKind::Box {
                centre: [cur.f64()?, cur.f64()?, cur.f64()?],
                size: [cur.f64()?, cur.f64()?, cur.f64()?],
            },
            1 => PieceKind::Terrain {
                lo: [cur.f64()?, cur.f64()?],
                hi: [cur.f64()?, cur.f64()?],
                bottom: cur.f64()?,
                level: cur.f64()?,
                relief: cur.f64()?,
                wavelength: cur.f64()?,
                seed: cur.u32()?,
            },
            k => return Err(format!("unknown piece kind tag {k}")),
        };
        pieces.push(PieceSpec { label, material, kind });
    }
    if !cur.bytes.is_empty() {
        let tag = cur.byte()?;
        if tag != EXTRAS_TAG_DAMPING {
            return Err("trailing bytes in extras section".into());
        }
        let n_damp = usize::from(cur.byte()?);
        if n_damp == 0 || n_damp > materials.len() || n_damp.saturating_mul(9) > cur.bytes.len() {
            return Err("invalid material damping table in extras section".into());
        }
        let mut prev_idx: Option<usize> = None;
        for _ in 0..n_damp {
            let idx = usize::from(cur.byte()?);
            if idx >= materials.len() || prev_idx.is_some_and(|p| idx <= p) {
                return Err("material damping index out of order or out of range".into());
            }
            materials[idx].damping = Some(cur.f64()?);
            prev_idx = Some(idx);
        }
    }
    if !cur.bytes.is_empty() {
        return Err("trailing bytes in extras section".into());
    }
    Ok((
        pieces,
        StreamSpec { tower_radius },
        WorldReadSpec { radius, tolerance, walk },
        LodSpec { error_px, cut_error_px: None },
        base,
    ))
}
