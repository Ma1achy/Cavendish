//! Chunks as bytes, and region files: 8³ chunks to a file, as Minecraft keeps its world
//! (`plan/REBUILD.md` §5.3), so that a world made or edited once is read back rather than
//! voxelised again, and an unchanged region is never rewritten (`docs/slices/S25.md` K7).
//!
//! Pure bytes: nothing here touches a disk (the engine's cache and world saver do, natively only).
//! A region file is a header and the chunks' records after it:
//!
//! ```text
//! "CAVR" · version u32 (3) · world or region hash u64 · region key i64×3 · 512 × (offset u32, length u32)
//! slot:   a packed chunk record (`super::packed`, version 1) or one sealed with deflate (`cav-engine::sealed`, version 2)
//! ```
//!
//! little-endian throughout. A slot of length 0 holds nothing (not yet made); an empty chunk is a
//! record with no palette and no leaves, so "made, and empty" is remembered too.
//!
//! **Everything read is checked before anything is reserved**: the magic, the version, the expected
//! hash (a file of another world or another build of the format is never read), every count
//! against its cap ([`MAX_RECORD_BYTES`], [`MAX_REGION_BYTES`], [`MAX_MANIFEST_REGIONS`]) and
//! against the bytes there, and the leaves by [`VoxTree::build`]'s and [`super::packed`]'s own
//! checks (aligned, inside, not overlapping, counts in range). Must not be used to exchange chunks
//! between versions: the version is the format's, and a new one is a new number.
//!
//! **Version 3** (S25, TASK-S25-14) holds compressed chunk records ([`super::packed`], or sealed
//! by `cav-engine::sealed`) under 64-bit [`ChunkKey`]s. Version 2 (TASK-S24-02) held unpacked
//! seven-byte leaves under 64-bit keys, and S5's version 1 held them under `i32` keys
//! ([`encode_chunk`], [`decode_chunk`], kept as the unpacked reference for K5's ratio and memory
//! checks). Neither old version is read directly as version 3: [`convert_v1`] and [`convert_v2`]
//! read a whole old file, check every record as [`decode_chunk`] does, and pack its chunks into a
//! version-3 region.
//!
//! **Manifests and region hashes** ([`region_hash`], [`Manifest`]). A region's content hash is
//! FNV-1a over its 512 slots' canonical [`super::packed`] bytes (never the deflate stream, which
//! belongs to the compressor's version), and a [`Manifest`] lists the regions of a saved world
//! with those hashes so a background save skips any region whose hash matches what is already on
//! disk.

use std::collections::BTreeMap;

use super::morton;
use super::packed::{MAX_PACKED_BYTES, PACKED_VERSION};
use super::tree::{Leaf, VoxTree};
use super::world::{CHUNK_CELLS, Chunk, ChunkCells, ChunkKey, MAX_KEY, MAX_MATERIALS, WorldGrid};
use super::{Budget, MAX_SUPERSAMPLE, VoxelError};

/// Chunks along each side of a region.
pub const REGION_SIDE: i64 = 8;
/// Largest magnitude a region coordinate may have (`MAX_KEY / REGION_SIDE`, `2^44`).
pub const MAX_REGION_KEY: i64 = MAX_KEY / REGION_SIDE;
/// Chunks in a region.
pub const SLOTS: usize = (REGION_SIDE * REGION_SIDE * REGION_SIDE) as usize;
/// The region file format's version: 64-bit keys and compressed (`packed` / `sealed`) records.
pub const VERSION: u32 = 3;
const MAGIC: [u8; 4] = *b"CAVR";
/// Magic bytes of a saved world's region manifest ([`Manifest`]).
const MANIFEST_MAGIC: [u8; 4] = *b"CAVM";
/// The region manifest format's version.
pub const MANIFEST_VERSION: u32 = 1;
/// Bytes of a manifest's header: magic, version, supersample + 3 zero bytes, region count.
pub const MANIFEST_HEADER_BYTES: usize = 4 + 4 + 4 + 4;
/// Bytes of one entry in a [`Manifest`]: `region` (`i64×3`) and `hash` (`u64`).
const MANIFEST_ENTRY_BYTES: usize = KEY_BYTES + 8;
/// The most regions a [`Manifest`] may list (checked before anything is reserved).
pub const MAX_MANIFEST_REGIONS: usize = 65_536;
/// Bytes of a region's header: magic, version, hash, key, then the slots.
pub const HEADER_BYTES: usize = 4 + 4 + 8 + KEY_BYTES + SLOTS * 8;
/// Bytes of a key on disk: three `i64`.
const KEY_BYTES: usize = 24;
/// Bytes of one leaf in S5's unpacked record ([`encode_chunk`]).
const LEAF_BYTES: usize = 7;
/// The most bytes one S5 unpacked chunk record ([`encode_chunk`]) can be: key, supersample,
/// palette, leaves.
pub const MAX_CHUNK_BYTES: usize = KEY_BYTES + 1 + 1 + MAX_MATERIALS + 4 + CHUNK_CELLS * LEAF_BYTES;
/// The most bytes one compressed slot record in a version-3 region file can be.
pub const MAX_RECORD_BYTES: usize = MAX_PACKED_BYTES;
/// The most bytes a region file can be: its header and every slot at its largest.
pub const MAX_REGION_BYTES: usize = HEADER_BYTES + SLOTS * MAX_RECORD_BYTES;

/// Region key `[x, y, z]` if each coordinate is within `±MAX_REGION_KEY` (`±2^44`), else `None`.
#[must_use]
pub const fn checked_region_key(x: i64, y: i64, z: i64) -> Option<ChunkKey> {
    if -MAX_REGION_KEY <= x
        && x <= MAX_REGION_KEY
        && -MAX_REGION_KEY <= y
        && y <= MAX_REGION_KEY
        && -MAX_REGION_KEY <= z
        && z <= MAX_REGION_KEY
    {
        Some(ChunkKey::new(x, y, z))
    } else {
        None
    }
}

/// The chunk key that occupies `slot` (`0 .. SLOTS`) of `region`, checked against [`SLOTS`],
/// [`MAX_REGION_KEY`], and [`MAX_KEY`].
#[must_use]
pub fn checked_chunk_of_slot(region: ChunkKey, slot: usize) -> Option<ChunkKey> {
    if slot >= SLOTS {
        return None;
    }
    let region = checked_region_key(region.x, region.y, region.z)?;
    let side = REGION_SIDE as usize;
    ChunkKey::checked(
        region.x * REGION_SIDE + (slot % side) as i64,
        region.y * REGION_SIDE + (slot / side % side) as i64,
        region.z * REGION_SIDE + (slot / (side * side)) as i64,
    )
}

/// The chunk key that occupies `slot` (`0 .. SLOTS`) of `region`: the inverse of [`region_of`].
/// Uses saturating arithmetic so out-of-range inputs never overflow; untrusted callers reading
/// files must validate with [`checked_chunk_of_slot`].
#[must_use]
pub const fn chunk_of_slot(region: ChunkKey, slot: usize) -> ChunkKey {
    let side = REGION_SIDE as usize;
    let s = if slot < SLOTS { slot } else { SLOTS - 1 };
    ChunkKey::new(
        region.x.saturating_mul(REGION_SIDE).saturating_add((s % side) as i64),
        region.y.saturating_mul(REGION_SIDE).saturating_add((s / side % side) as i64),
        region.z.saturating_mul(REGION_SIDE).saturating_add((s / (side * side)) as i64),
    )
}

/// Canonical 64-bit FNV-1a content hash of `region`'s 512 slots from their [`super::packed`]
/// records (`None` for an unwritten slot; `Some(bytes)` for a chunk made, empty or non-empty).
///
/// Hashed over the [`super::packed`] bytes rather than a deflate stream, so the hash never
/// depends on a compressor library's version. Two regions have the same hash when every slot is
/// identically absent or holds the same canonical packed bytes.
#[must_use]
pub fn region_hash<B: AsRef<[u8]>>(region: ChunkKey, packed_slots: &[Option<B>; SLOTS]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    feed(&VERSION.to_le_bytes());
    feed(&[PACKED_VERSION]);
    for c in region.to_array() {
        feed(&c.to_le_bytes());
    }
    for slot in packed_slots {
        match slot {
            None => feed(&u32::MAX.to_le_bytes()),
            Some(bytes) => {
                let b = bytes.as_ref();
                feed(&(b.len() as u32).to_le_bytes());
                feed(b);
            }
        }
    }
    hash
}

/// A saved world's manifest of region hashes (`manifest.cavr`), in ascending [`ChunkKey`] order,
/// so that saving again skips any region whose [`region_hash`] matches what is already on disk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    /// The world's `supersample` (`1 ..= MAX_SUPERSAMPLE`).
    pub supersample: u8,
    /// Each saved region's key and its [`region_hash`].
    pub regions: BTreeMap<ChunkKey, u64>,
}

impl Manifest {
    /// An empty manifest for a world sampled `supersample` times along each cell side.
    #[must_use]
    pub const fn new(supersample: u8) -> Self {
        Self { supersample, regions: BTreeMap::new() }
    }

    /// As canonical bytes.
    ///
    /// # Errors
    /// When `supersample` is out of `1 ..= MAX_SUPERSAMPLE` or `regions` passes
    /// [`MAX_MANIFEST_REGIONS`].
    pub fn encode(&self) -> Result<Vec<u8>, VoxelError> {
        if !(1..=MAX_SUPERSAMPLE).contains(&self.supersample) {
            return Err(VoxelError(format!(
                "manifest: supersample {} is not from 1 to {MAX_SUPERSAMPLE}",
                self.supersample
            )));
        }
        if self.regions.len() > MAX_MANIFEST_REGIONS {
            return Err(VoxelError(format!(
                "manifest: {} regions is more than {MAX_MANIFEST_REGIONS}",
                self.regions.len()
            )));
        }
        for region in self.regions.keys() {
            if checked_region_key(region.x, region.y, region.z).is_none() {
                return Err(VoxelError(format!(
                    "manifest: region {:?} is outside ±{MAX_REGION_KEY}",
                    region.to_array()
                )));
            }
        }
        let mut out = Vec::with_capacity(MANIFEST_HEADER_BYTES + self.regions.len() * MANIFEST_ENTRY_BYTES);
        out.extend(MANIFEST_MAGIC);
        out.extend(MANIFEST_VERSION.to_le_bytes());
        out.extend([self.supersample, 0, 0, 0]);
        out.extend((self.regions.len() as u32).to_le_bytes());
        for (region, hash) in &self.regions {
            for c in region.to_array() {
                out.extend(c.to_le_bytes());
            }
            out.extend(hash.to_le_bytes());
        }
        Ok(out)
    }

    /// Reads a manifest from `bytes`, checking every count and bound before reserving anything.
    ///
    /// # Errors
    /// When the magic, version, supersample, reserved bytes, count, length or key order is wrong.
    pub fn decode(bytes: &[u8]) -> Result<Self, VoxelError> {
        let bad = |what: &str| VoxelError(format!("manifest: {what}"));
        let head = bytes.get(..MANIFEST_HEADER_BYTES).ok_or_else(|| bad("the header is cut short"))?;
        if head[..4] != MANIFEST_MAGIC {
            return Err(bad("not a region manifest"));
        }
        let version = u32::from_le_bytes([head[4], head[5], head[6], head[7]]);
        if version != MANIFEST_VERSION {
            return Err(bad(&format!("version {version} is not this build's {MANIFEST_VERSION}")));
        }
        let supersample = head[8];
        if !(1..=MAX_SUPERSAMPLE).contains(&supersample) {
            return Err(bad(&format!("supersample {supersample} is not from 1 to {MAX_SUPERSAMPLE}")));
        }
        if head[9..12] != [0, 0, 0] {
            return Err(bad("reserved header bytes are not zero"));
        }
        let count = u32::from_le_bytes([head[12], head[13], head[14], head[15]]) as usize;
        if count > MAX_MANIFEST_REGIONS {
            return Err(bad(&format!("{count} regions is more than {MAX_MANIFEST_REGIONS}")));
        }
        let expected = MANIFEST_HEADER_BYTES + count * MANIFEST_ENTRY_BYTES;
        if bytes.len() != expected {
            return Err(bad(&format!("{count} regions need {expected} bytes; {} are there", bytes.len())));
        }
        let mut regions = BTreeMap::new();
        let mut previous: Option<ChunkKey> = None;
        for i in 0..count {
            let at = MANIFEST_HEADER_BYTES + i * MANIFEST_ENTRY_BYTES;
            let raw = &bytes[at..at + MANIFEST_ENTRY_BYTES];
            let coords = [0, 8, 16].map(|o| i64::from_le_bytes(raw[o..o + 8].try_into().unwrap_or_default()));
            let key = checked_region_key(coords[0], coords[1], coords[2])
                .ok_or_else(|| bad("a region key out of range"))?;
            if previous.is_some_and(|prev| key <= prev) {
                return Err(bad("regions are not in ascending order"));
            }
            let hash = u64::from_le_bytes(raw[24..32].try_into().unwrap_or_default());
            regions.insert(key, hash);
            previous = Some(key);
        }
        Ok(Self { supersample, regions })
    }
}

/// The region holding chunk `key`, and the chunk's slot in it.
#[must_use]
pub fn region_of(key: ChunkKey) -> (ChunkKey, usize) {
    let region = ChunkKey::new(
        key.x.div_euclid(REGION_SIDE),
        key.y.div_euclid(REGION_SIDE),
        key.z.div_euclid(REGION_SIDE),
    );
    let [x, y, z] = [key.x, key.y, key.z].map(|c| c.rem_euclid(REGION_SIDE) as usize);
    (region, x + REGION_SIDE as usize * (y + REGION_SIDE as usize * z))
}

/// Where slot `slot`'s entry is in the header, in bytes from the file's start.
#[must_use]
pub const fn slot_position(slot: usize) -> u64 {
    (HEADER_BYTES - SLOTS * 8 + slot * 8) as u64
}

/// Chunk `key`'s record: `chunk`'s leaves and palette, or an empty record for `None` (made, and
/// holding nothing).
#[must_use]
pub fn encode_chunk(key: ChunkKey, supersample: u8, chunk: Option<&Chunk>) -> Vec<u8> {
    match chunk {
        Some(c) => encode(key, supersample, &c.tree.leaves, &c.palette),
        None => encode(key, supersample, &[], &[]),
    }
}

/// [`encode_chunk`] from what the picture keeps of a chunk: the same bytes.
#[must_use]
pub fn encode_cells(key: ChunkKey, supersample: u8, cells: Option<&ChunkCells>) -> Vec<u8> {
    match cells {
        Some(c) => encode(key, supersample, &c.leaves, &c.palette),
        None => encode(key, supersample, &[], &[]),
    }
}

fn encode(key: ChunkKey, supersample: u8, leaves: &[Leaf], palette: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(KEY_BYTES + 2 + palette.len() + 4 + leaves.len() * LEAF_BYTES);
    for c in key.to_array() {
        out.extend(c.to_le_bytes());
    }
    out.push(supersample);
    out.push(palette.len() as u8);
    out.extend(palette);
    out.extend((leaves.len() as u32).to_le_bytes());
    for leaf in leaves {
        out.extend(leaf.key.to_le_bytes());
        out.extend([leaf.level, leaf.count, leaf.material]);
    }
    out
}

/// Reads chunk `key`'s record on `grid`: the chunk, or `None` for one made empty.
///
/// # Errors
/// When the bytes are not a whole record of `key` at `grid`'s supersampling, a count passes its
/// cap or the bytes there, the palette is not ascending world materials, or the leaves are not a
/// tree ([`VoxTree::build`]'s checks), with what was wrong.
pub fn decode_chunk(bytes: &[u8], grid: &WorldGrid, key: ChunkKey) -> Result<Option<Chunk>, VoxelError> {
    let bad = |what: &str| VoxelError(format!("chunk {:?}: {what}", key.to_array()));
    if bytes.len() > MAX_CHUNK_BYTES {
        return Err(bad(&format!("{} bytes is more than a chunk can be, {MAX_CHUNK_BYTES}", bytes.len())));
    }
    let mut cursor = Cursor { bytes, at: 0 };
    let mut take = |n: usize| cursor.take(n).ok_or_else(|| bad("the record is cut short"));
    let mut ints = [0i64; 3];
    for c in &mut ints {
        *c = i64::from_le_bytes(take(8)?.try_into().unwrap_or_default());
    }
    if ints != key.to_array() {
        return Err(bad(&format!("the record is of chunk {ints:?}")));
    }
    let k = take(1)?[0];
    if k != grid.supersample {
        return Err(bad(&format!("sampled {k} times a side, not the world's {}", grid.supersample)));
    }
    let palette_len = usize::from(take(1)?[0]);
    let palette = take(palette_len)?.to_vec();
    if palette.windows(2).any(|w| w[0] >= w[1]) || palette.iter().any(|&m| usize::from(m) >= MAX_MATERIALS) {
        return Err(bad("the palette is not ascending world materials"));
    }
    let count = u32::from_le_bytes(take(4)?.try_into().unwrap_or_default()) as usize;
    if count > CHUNK_CELLS {
        return Err(bad(&format!("{count} leaves is more than a chunk's {CHUNK_CELLS} cells")));
    }
    // Palette and leaves follow the fixed bytes of key, supersample, lengths and count.
    let rest = bytes.len() - (KEY_BYTES + 6 + palette_len);
    if rest != count * LEAF_BYTES {
        return Err(bad(&format!("{count} leaves need {} bytes; {rest} are there", count * LEAF_BYTES)));
    }
    if count == 0 {
        return if palette.is_empty() { Ok(None) } else { Err(bad("a palette with no leaves")) };
    }
    let mut leaves = Vec::with_capacity(count);
    for _ in 0..count {
        let raw = take(LEAF_BYTES)?;
        let leaf = Leaf {
            key: u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
            level: raw[4],
            count: raw[5],
            material: raw[6],
        };
        if usize::from(leaf.material) >= palette.len() {
            return Err(bad(&format!("a leaf names palette entry {} of {}", leaf.material, palette.len())));
        }
        if leaf.key >= morton::span(super::world::CHUNK_DEPTH) {
            return Err(bad("a leaf lies outside the chunk"));
        }
        leaves.push(leaf);
    }
    build_chunk(grid, key, palette, leaves).map(Some)
}

/// The chunk of `leaves` (each already checked to lie inside the chunk and to name a palette
/// entry) on `grid`, by [`VoxTree::build_within`]'s checks: aligned, not overlapping, counts in
/// range. What [`decode_chunk`] and the packed format ([`super::packed`]) both end with.
pub(super) fn build_chunk(
    grid: &WorldGrid,
    key: ChunkKey,
    palette: Vec<u8>,
    leaves: Vec<Leaf>,
) -> Result<Chunk, VoxelError> {
    let bad = |what: &str| VoxelError(format!("chunk {:?}: {what}", key.to_array()));
    let count = leaves.len();
    let samples: u64 = leaves.iter().map(Leaf::samples).sum();
    let tree = VoxTree::build_within(grid.chunk_grid(key), leaves, samples as f64, Budget::DEFAULT)
        .map_err(|e| bad(&e.0))?;
    if tree.leaves.len() != count {
        return Err(bad("the leaves are not a tree"));
    }
    Ok(Chunk { key, tree, palette })
}

/// Bytes read from the front.
struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let part = self.bytes.get(self.at..self.at + n)?;
        self.at += n;
        Some(part)
    }
}

/// A region's header: which world and region it is, and where each slot's record is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    /// The hash of the world it belongs to (whatever the world's spec hashes to).
    pub world: u64,
    /// The region's key, in units of [`REGION_SIDE`] chunks.
    pub region: ChunkKey,
    /// Each slot's `(offset, length)` in bytes from the file's start; length 0 for none.
    pub slots: Vec<(u32, u32)>,
}

impl Header {
    /// The header of an empty region.
    #[must_use]
    pub fn new(world: u64, region: ChunkKey) -> Self {
        Self { world, region, slots: vec![(0, 0); SLOTS] }
    }

    /// As bytes, [`HEADER_BYTES`] of them.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_BYTES);
        out.extend(MAGIC);
        out.extend(VERSION.to_le_bytes());
        out.extend(self.world.to_le_bytes());
        for c in self.region.to_array() {
            out.extend(c.to_le_bytes());
        }
        for (offset, length) in &self.slots {
            out.extend(offset.to_le_bytes());
            out.extend(length.to_le_bytes());
        }
        out
    }

    /// Reads a header of world `world`'s region `region` from the first [`HEADER_BYTES`] of
    /// `bytes`; `file_len` is the whole file's length, which every slot must lie within.
    ///
    /// # Errors
    /// When the magic, the version, the world, the region or a slot is wrong, with which.
    pub fn decode(bytes: &[u8], world: u64, region: ChunkKey, file_len: u64) -> Result<Self, VoxelError> {
        let bad = |what: &str| VoxelError(format!("region {:?}: {what}", region.to_array()));
        if file_len > MAX_REGION_BYTES as u64 {
            return Err(bad(&format!("{file_len} bytes is more than a region can be, {MAX_REGION_BYTES}")));
        }
        let head = bytes.get(..HEADER_BYTES).ok_or_else(|| bad("the header is cut short"))?;
        if head[..4] != MAGIC {
            return Err(bad("not a region file"));
        }
        let word = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
        if word(4) == 1 {
            return Err(bad("version 1 (S5's 32-bit keys): read it with convert_v1"));
        }
        if word(4) == 2 {
            return Err(bad("version 2 (unpacked 64-bit keys): read it with convert_v2"));
        }
        if word(4) != VERSION {
            return Err(bad(&format!("version {} is not this build's {VERSION}", word(4))));
        }
        let hash = u64::from(word(8)) | u64::from(word(12)) << 32;
        if hash != world {
            return Err(bad("the file is of another world"));
        }
        let key = [16, 24, 32].map(|at| i64::from_le_bytes(head[at..at + 8].try_into().unwrap_or_default()));
        if key != region.to_array() {
            return Err(bad(&format!("the file is of region {key:?}")));
        }
        if checked_region_key(key[0], key[1], key[2]).is_none() {
            return Err(bad("region key out of range"));
        }
        let mut slots = Vec::with_capacity(SLOTS);
        for slot in 0..SLOTS {
            let at = slot_position(slot) as usize;
            let (offset, length) = (word(at), word(at + 4));
            if length > 0 {
                if u64::from(offset) < HEADER_BYTES as u64
                    || u64::from(offset) + u64::from(length) > file_len
                    || length as usize > MAX_RECORD_BYTES
                {
                    return Err(bad(&format!("slot {slot} points outside the file")));
                }
                if checked_chunk_of_slot(region, slot).is_none() {
                    return Err(bad(&format!("slot {slot} chunk key out of range")));
                }
            }
            slots.push((offset, length));
        }
        Ok(Self { world, region, slots })
    }
}

/// A whole region in memory: its header and its bytes. Built in one go when writing a region file
/// atomically (under a `.partial` name, then renamed) and in tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Region {
    /// Its header.
    pub header: Header,
    /// The whole file, header first.
    pub bytes: Vec<u8>,
}

impl Region {
    /// An empty region of world `world`.
    #[must_use]
    pub fn new(world: u64, region: ChunkKey) -> Self {
        let header = Header::new(world, region);
        let bytes = header.encode();
        Self { header, bytes }
    }

    /// Builds a compact region file of `world` and `region` from `slots` in slot order (`0 .. SLOTS`),
    /// reserving the exact output buffer once.
    ///
    /// # Errors
    /// When a present record is empty or passes [`MAX_RECORD_BYTES`], or the file would pass
    /// [`MAX_REGION_BYTES`].
    pub fn from_slots<B: AsRef<[u8]>>(
        world: u64,
        region: ChunkKey,
        slots: &[Option<B>; SLOTS],
    ) -> Result<Self, VoxelError> {
        if checked_region_key(region.x, region.y, region.z).is_none() {
            return Err(VoxelError(format!("region {:?} is outside ±{MAX_REGION_KEY}", region.to_array())));
        }
        let mut body_len = 0usize;
        for (slot, entry) in slots.iter().enumerate() {
            let Some(record) = entry else { continue };
            if checked_chunk_of_slot(region, slot).is_none() {
                return Err(VoxelError(format!("slot {slot} chunk key is outside ±{MAX_KEY}")));
            }
            let len = record.as_ref().len();
            if len == 0 || len > MAX_RECORD_BYTES {
                return Err(VoxelError(format!("a record of {len} bytes does not fit")));
            }
            body_len = body_len
                .checked_add(len)
                .filter(|&total| HEADER_BYTES + total <= MAX_REGION_BYTES)
                .ok_or_else(|| VoxelError("region exceeds MAX_REGION_BYTES".into()))?;
        }
        let mut header = Header::new(world, region);
        let mut offset = HEADER_BYTES;
        for (slot, entry) in slots.iter().enumerate() {
            if let Some(record) = entry {
                let len = record.as_ref().len();
                header.slots[slot] = (offset as u32, len as u32);
                offset += len;
            }
        }
        let mut bytes = Vec::with_capacity(HEADER_BYTES + body_len);
        bytes.extend(header.encode());
        for record in slots.iter().flatten() {
            bytes.extend(record.as_ref());
        }
        Ok(Self { header, bytes })
    }

    /// Writes `record` into slot `slot`, at the end.
    ///
    /// # Errors
    /// When the slot is written already, the record is larger than [`MAX_RECORD_BYTES`], or the
    /// file would pass [`MAX_REGION_BYTES`].
    pub fn put(&mut self, slot: usize, record: &[u8]) -> Result<(), VoxelError> {
        if slot >= SLOTS || checked_chunk_of_slot(self.header.region, slot).is_none() {
            return Err(VoxelError(format!("slot {slot} chunk key is out of range")));
        }
        if self.header.slots[slot].1 != 0 {
            return Err(VoxelError(format!("slot {slot} is written already")));
        }
        if record.is_empty()
            || record.len() > MAX_RECORD_BYTES
            || self.bytes.len() + record.len() > MAX_REGION_BYTES
        {
            return Err(VoxelError(format!("a record of {} bytes does not fit", record.len())));
        }
        self.header.slots[slot] = (self.bytes.len() as u32, record.len() as u32);
        self.bytes.extend(record);
        let at = slot_position(slot) as usize;
        self.bytes[at..at + 4].copy_from_slice(&self.header.slots[slot].0.to_le_bytes());
        self.bytes[at + 4..at + 8].copy_from_slice(&(record.len() as u32).to_le_bytes());
        Ok(())
    }

    /// Reads a whole region file of world `world`'s region `region`.
    ///
    /// # Errors
    /// As [`Header::decode`].
    pub fn decode(bytes: Vec<u8>, world: u64, region: ChunkKey) -> Result<Self, VoxelError> {
        let header = Header::decode(&bytes, world, region, bytes.len() as u64)?;
        Ok(Self { header, bytes })
    }

    /// Slot `slot`'s record, if it was written.
    #[must_use]
    pub fn get(&self, slot: usize) -> Option<&[u8]> {
        let (offset, length) = self.header.slots[slot];
        (length > 0).then(|| &self.bytes[offset as usize..(offset + length) as usize])
    }
}

/// Bytes of a version-1 (S5) region's header: its key was three `i32`.
pub const V1_HEADER_BYTES: usize = 4 + 4 + 8 + 12 + SLOTS * 8;

/// Reads a whole version-1 region file (S5's format: `i32` keys and unpacked seven-byte leaves) of
/// world `world`'s region `region` on `grid`, and gives the version-3 region holding the same
/// chunks packed ([`super::packed::encode_chunk`]) in the same slots. Every record is checked as
/// [`decode_chunk`] checks one, so a damaged file is refused and never half converted.
///
/// # Errors
/// When the file is not a version-1 region of this world and region (magic, version, hash, key,
/// a slot outside the file, past [`MAX_REGION_BYTES`]), or any record is not a chunk of its slot.
pub fn convert_v1(
    bytes: &[u8],
    world: u64,
    region: ChunkKey,
    grid: &WorldGrid,
) -> Result<Region, VoxelError> {
    let bad = |what: &str| VoxelError(format!("version-1 region {:?}: {what}", region.to_array()));
    if bytes.len() > MAX_REGION_BYTES {
        return Err(bad(&format!("{} bytes is more than a region can be, {MAX_REGION_BYTES}", bytes.len())));
    }
    let head = bytes.get(..V1_HEADER_BYTES).ok_or_else(|| bad("the header is cut short"))?;
    let word = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    if head[..4] != MAGIC {
        return Err(bad("not a region file"));
    }
    if word(4) != 1 {
        return Err(bad(&format!("version {} is not 1", word(4))));
    }
    if u64::from(word(8)) | u64::from(word(12)) << 32 != world {
        return Err(bad("the file is of another world"));
    }
    // An `i32` widens to the same `i64`: the comparison is exact for every key the file can hold.
    let key = [16, 20, 24].map(|at| i64::from(word(at) as i32));
    if key != region.to_array() {
        return Err(bad(&format!("the file is of region {key:?}")));
    }
    let mut out = Region::new(world, region);
    for slot in 0..SLOTS {
        let at = 28 + slot * 8;
        let (offset, length) = (word(at) as usize, word(at + 4) as usize);
        if length == 0 {
            continue;
        }
        let record = bytes
            .get(offset..offset + length)
            .filter(|_| offset >= V1_HEADER_BYTES && length > 12)
            .ok_or_else(|| bad(&format!("slot {slot} points outside the file")))?;
        let old = [0, 4, 8]
            .map(|at| i64::from(i32::from_le_bytes(record[at..at + 4].try_into().unwrap_or_default())));
        let chunk = ChunkKey::checked(old[0], old[1], old[2]).ok_or_else(|| bad("a key out of range"))?;
        if region_of(chunk) != (region, slot) {
            return Err(bad(&format!("slot {slot} holds chunk {old:?}, not one of its own")));
        }
        let mut wide = Vec::with_capacity(KEY_BYTES + length - 12);
        for c in old {
            wide.extend(c.to_le_bytes());
        }
        wide.extend(&record[12..]);
        let decoded = decode_chunk(&wide, grid, chunk).map_err(|e| bad(&e.0))?;
        let packed =
            super::packed::encode_chunk(chunk, grid.supersample, decoded.as_ref()).map_err(|e| bad(&e.0))?;
        out.put(slot, &packed)?;
    }
    Ok(out)
}

/// Reads a whole version-2 region file (TASK-S24-02's format: 64-bit keys and unpacked seven-byte
/// leaves) of world `world`'s region `region` on `grid`, checks every record as [`decode_chunk`]
/// does, and gives the version-3 region holding the same chunks packed
/// ([`super::packed::encode_chunk`]) in the same slots.
///
/// # Errors
/// When the file is not a version-2 region of this world and region, or any record is damaged.
pub fn convert_v2(
    bytes: &[u8],
    world: u64,
    region: ChunkKey,
    grid: &WorldGrid,
) -> Result<Region, VoxelError> {
    let bad = |what: &str| VoxelError(format!("version-2 region {:?}: {what}", region.to_array()));
    if bytes.len() > MAX_REGION_BYTES {
        return Err(bad(&format!("{} bytes is more than a region can be, {MAX_REGION_BYTES}", bytes.len())));
    }
    let head = bytes.get(..HEADER_BYTES).ok_or_else(|| bad("the header is cut short"))?;
    let word = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    if head[..4] != MAGIC {
        return Err(bad("not a region file"));
    }
    if word(4) != 2 {
        return Err(bad(&format!("version {} is not 2", word(4))));
    }
    if u64::from(word(8)) | u64::from(word(12)) << 32 != world {
        return Err(bad("the file is of another world"));
    }
    let key = [16, 24, 32].map(|at| i64::from_le_bytes(head[at..at + 8].try_into().unwrap_or_default()));
    if key != region.to_array() {
        return Err(bad(&format!("the file is of region {key:?}")));
    }
    if checked_region_key(key[0], key[1], key[2]).is_none() {
        return Err(bad("region key out of range"));
    }
    let mut out = Region::new(world, region);
    for slot in 0..SLOTS {
        let at = slot_position(slot) as usize;
        let (offset, length) = (word(at) as usize, word(at + 4) as usize);
        if length == 0 {
            continue;
        }
        let record = bytes
            .get(offset..offset + length)
            .filter(|_| offset >= HEADER_BYTES && length <= MAX_CHUNK_BYTES)
            .ok_or_else(|| bad(&format!("slot {slot} points outside the file")))?;
        let chunk = checked_chunk_of_slot(region, slot)
            .ok_or_else(|| bad(&format!("slot {slot} key out of range")))?;
        let decoded = decode_chunk(record, grid, chunk).map_err(|e| bad(&e.0))?;
        let packed =
            super::packed::encode_chunk(chunk, grid.supersample, decoded.as_ref()).map_err(|e| bad(&e.0))?;
        out.put(slot, &packed)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vec3;
    use crate::voxel::packed;
    use crate::voxel::shape::Cuboid;
    use crate::voxel::world::{Piece, Terrain, voxelise_chunk};

    fn world() -> (WorldGrid, Terrain, Cuboid) {
        let grid = WorldGrid { origin: Vec3::new(-3.0, -3.0, -1.0), pitch: 0.1, supersample: 2 };
        let terrain = Terrain {
            lo: [-3.0, -3.0],
            hi: [6.0, 6.0],
            bottom: -0.8,
            level: 0.4,
            relief: 0.5,
            wavelength: 4.0,
            seed: 3,
            frame: [0.0; 2],
        };
        let house = Cuboid { centre: Vec3::new(1.0, 0.5, 1.0), half: Vec3::new(0.7, 0.4, 0.9) };
        (grid, terrain, house)
    }

    #[test]
    fn a_region_round_trips_to_the_bit() {
        let (grid, terrain, house) = world();
        let pieces = [Piece { solid: &house, material: 3 }, Piece { solid: &terrain, material: 1 }];
        let mut region = Region::new(0xFEED, ChunkKey::new(0, 0, 0));
        let mut slots: [Option<Vec<u8>>; SLOTS] = std::array::from_fn(|_| None);
        let mut kept = Vec::new();
        for (x, y, z) in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (2, 2, 2)] {
            let key = ChunkKey::new(x, y, z);
            let chunk = voxelise_chunk(&pieces, &grid, key).unwrap();
            let (r, slot) = region_of(key);
            assert_eq!(chunk_of_slot(r, slot), key);
            let record = packed::encode_chunk(key, grid.supersample, chunk.as_ref()).unwrap();
            region.put(slot, &record).unwrap();
            slots[slot] = Some(record);
            kept.push((key, chunk));
        }
        assert!(
            kept.iter().any(|(_, c)| c.is_none()) && kept.iter().filter(|(_, c)| c.is_some()).count() >= 4
        );
        let compact = Region::from_slots(0xFEED, ChunkKey::new(0, 0, 0), &slots).unwrap();
        assert_eq!(compact, region);
        let read = Region::decode(region.bytes.clone(), 0xFEED, ChunkKey::new(0, 0, 0)).unwrap();
        assert_eq!(read, region);
        for (key, chunk) in &kept {
            let (_, slot) = region_of(*key);
            assert_eq!(
                &packed::decode_chunk(read.get(slot).unwrap(), &grid, *key).unwrap(),
                chunk,
                "{key:?}"
            );
        }
        // A slot never written is absent; a slot is written once.
        assert!(read.get(region_of(ChunkKey::new(7, 7, 7)).1).is_none());
        assert!(region.put(0, &[1]).is_err());
        // Control: a changed byte in a leaf is a changed chunk (or refused), never the same.
        let (key, chunk) = &kept[0];
        let mut record = packed::encode_chunk(*key, grid.supersample, chunk.as_ref()).unwrap();
        let last = record.len() - 1;
        record[last] ^= 1;
        assert_ne!(packed::decode_chunk(&record, &grid, *key).ok(), Some(chunk.clone()));
        // Region keys and slots: negative chunks fall in negative regions and invert cleanly.
        for candidate in [ChunkKey::new(-1, 8, 15), ChunkKey::new(-8, -9, 0), ChunkKey::new(1 << 40, -7, 3)] {
            let (r, slot) = region_of(candidate);
            assert_eq!(chunk_of_slot(r, slot), candidate);
        }
        assert_eq!(region_of(ChunkKey::new(-1, 8, 15)), (ChunkKey::new(-1, 1, 1), 7 + 8 * 8 * 7));
    }

    #[test]
    fn a_broken_region_is_refused() {
        let (grid, terrain, _) = world();
        let pieces = [Piece { solid: &terrain, material: 0 }];
        let key = ChunkKey::new(0, 0, 0);
        let chunk = voxelise_chunk(&pieces, &grid, key).unwrap();
        let packed_record = packed::encode_chunk(key, grid.supersample, chunk.as_ref()).unwrap();
        let record = encode_chunk(key, grid.supersample, chunk.as_ref());
        let mut region = Region::new(9, key);
        region.put(0, &packed_record).unwrap();
        let bytes = region.bytes.clone();
        // The good one reads.
        assert!(Region::decode(bytes.clone(), 9, key).is_ok());
        assert!(decode_chunk(&record, &grid, key).unwrap().is_some());
        // Controls, each refused: another world, another region, old/future versions, not a region,
        // cut short, a slot past the end; a record of another chunk, cut short, with a leaf count
        // past the bytes, a palette out of order, another supersampling, overlapping leaves.
        assert!(Region::decode(bytes.clone(), 10, key).is_err());
        assert!(Region::decode(bytes.clone(), 9, ChunkKey::new(1, 0, 0)).is_err());
        for ver in [1u8, 2, 99] {
            let mut v = bytes.clone();
            v[4] = ver;
            assert!(Region::decode(v, 9, key).is_err(), "version {ver}");
        }
        let mut v = bytes.clone();
        v[0] = b'X';
        assert!(Region::decode(v, 9, key).is_err());
        assert!(Region::decode(bytes[..HEADER_BYTES - 1].to_vec(), 9, key).is_err());
        assert!(Region::decode(bytes[..bytes.len() - 1].to_vec(), 9, key).is_err());
        assert!(decode_chunk(&record, &grid, ChunkKey::new(0, 0, 1)).is_err());
        assert!(decode_chunk(&record[..record.len() - 1], &grid, key).is_err());
        let mut v = record.clone();
        v[26 + 1..26 + 5].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_chunk(&v, &grid, key).is_err());
        let two = encode_chunk(key, grid.supersample, None);
        let mut v = two.clone();
        v[25] = 2;
        v.splice(26..26, [3, 1]);
        assert!(decode_chunk(&v, &grid, key).is_err(), "palette out of order");
        let other = WorldGrid { supersample: 3, ..grid };
        assert!(decode_chunk(&record, &other, key).is_err());
        let c = chunk.unwrap();
        let mut overlapping = c.clone();
        let mut extra = c.tree.leaves[0];
        extra.level = 0;
        overlapping.tree.leaves.push(extra);
        let bad = encode_chunk(key, grid.supersample, Some(&overlapping));
        assert!(decode_chunk(&bad, &grid, key).is_err());
        // An empty chunk is remembered as empty.
        assert_eq!(decode_chunk(&two, &grid, key).unwrap(), None);
        // The caps are what a full chunk needs.
        const {
            assert!(
                MAX_CHUNK_BYTES >= 24 + 2 + 255 + 4 + 32_768 * 7
                    && MAX_RECORD_BYTES >= MAX_CHUNK_BYTES
                    && MAX_REGION_BYTES < 192 << 20
            )
        };
    }

    /// Writes unpacked chunk records into a format-1 (`i32` keys) or format-2 (`i64` keys) file.
    fn old_region(world: u64, region: ChunkKey, unpacked: &[(usize, Vec<u8>)], v1: bool) -> Vec<u8> {
        let narrow = |k: [i64; 3]| {
            k.iter().flat_map(|c| i32::try_from(*c).unwrap().to_le_bytes()).collect::<Vec<u8>>()
        };
        let header_bytes = if v1 { V1_HEADER_BYTES } else { HEADER_BYTES };
        let mut out = Vec::new();
        out.extend(MAGIC);
        out.extend((if v1 { 1u32 } else { 2u32 }).to_le_bytes());
        out.extend(world.to_le_bytes());
        if v1 {
            out.extend(narrow(region.to_array()));
        } else {
            for c in region.to_array() {
                out.extend(c.to_le_bytes());
            }
        }
        let mut by_slot: [Option<&[u8]>; SLOTS] = [None; SLOTS];
        for (slot, r) in unpacked {
            by_slot[*slot] = Some(r.as_slice());
        }
        let mut records = Vec::new();
        let mut slots = Vec::new();
        for entry in by_slot {
            match entry {
                Some(r) => {
                    let record = if v1 {
                        let wide: [i64; 3] =
                            [0, 8, 16].map(|at| i64::from_le_bytes(r[at..at + 8].try_into().unwrap()));
                        [narrow(wide), r[KEY_BYTES..].to_vec()].concat()
                    } else {
                        r.to_vec()
                    };
                    slots.push(((header_bytes + records.len()) as u32, record.len() as u32));
                    records.extend(record);
                }
                None => slots.push((0, 0)),
            }
        }
        for (o, l) in slots {
            out.extend(o.to_le_bytes());
            out.extend(l.to_le_bytes());
        }
        out.extend(records);
        out
    }

    #[test]
    fn a_version_1_region_is_converted_to_the_same_chunks() {
        let (grid, terrain, house) = world();
        // The origin at 0: the region of negative keys below it holds the terrain's corner.
        let grid = WorldGrid { origin: Vec3::ZERO, ..grid };
        let pieces = [Piece { solid: &house, material: 3 }, Piece { solid: &terrain, material: 1 }];
        // A region of negative keys, so the widening of a negative `i32` is exercised.
        let at = ChunkKey::new(-1, -1, -1);
        let mut unpacked = Vec::new();
        let mut expected_packed = Region::new(0xBEEF, at);
        let mut kept = Vec::new();
        for (x, y, z) in [(-1, -1, -1), (-2, -1, -1), (-8, -8, -8), (-3, -5, -2)] {
            let key = ChunkKey::new(x, y, z);
            let chunk = voxelise_chunk(&pieces, &grid, key).unwrap();
            let (r, slot) = region_of(key);
            assert_eq!(r, at);
            unpacked.push((slot, encode_chunk(key, grid.supersample, chunk.as_ref())));
            expected_packed
                .put(slot, &packed::encode_chunk(key, grid.supersample, chunk.as_ref()).unwrap())
                .unwrap();
            kept.push((key, chunk));
        }
        assert!(kept.iter().any(|(_, c)| c.is_some()));
        let old_v1 = old_region(0xBEEF, at, &unpacked, true);
        let old_v2 = old_region(0xBEEF, at, &unpacked, false);
        // Neither version-1 nor version-2 is read directly as version 3; converted, both hold the
        // exact packed records and decode to the same chunks.
        assert!(Region::decode(old_v1.clone(), 0xBEEF, at).unwrap_err().0.contains("convert_v1"));
        assert!(Region::decode(old_v2.clone(), 0xBEEF, at).unwrap_err().0.contains("convert_v2"));
        for converted in
            [convert_v1(&old_v1, 0xBEEF, at, &grid).unwrap(), convert_v2(&old_v2, 0xBEEF, at, &grid).unwrap()]
        {
            assert_eq!(converted.header.region, at);
            for slot in 0..SLOTS {
                assert_eq!(converted.get(slot), expected_packed.get(slot), "slot {slot}");
            }
            for (key, chunk) in &kept {
                assert_eq!(
                    &packed::decode_chunk(converted.get(region_of(*key).1).unwrap(), &grid, *key).unwrap(),
                    chunk
                );
            }
        }
        // Controls, each refused: another world, another region, wrong version, a record cut
        // (its length one short), a record moved to another chunk's slot.
        assert!(convert_v1(&old_v1, 0xBEEE, at, &grid).is_err());
        assert!(convert_v1(&old_v1, 0xBEEF, ChunkKey::new(-1, -1, 0), &grid).is_err());
        assert!(convert_v1(&expected_packed.bytes, 0xBEEF, at, &grid).is_err());
        assert!(convert_v2(&old_v1, 0xBEEF, at, &grid).is_err());
        assert!(convert_v2(&expected_packed.bytes, 0xBEEF, at, &grid).is_err());
        let first = unpacked[0].0;
        let mut cut = old_v1.clone();
        let at_len = 28 + first * 8 + 4;
        let length = u32::from_le_bytes(cut[at_len..at_len + 4].try_into().unwrap());
        cut[at_len..at_len + 4].copy_from_slice(&(length - 1).to_le_bytes());
        assert!(convert_v1(&cut, 0xBEEF, at, &grid).is_err());
        let mut moved = old_v1;
        let entry = moved[28 + first * 8..28 + first * 8 + 8].to_vec();
        let other = (0..SLOTS).find(|&s| expected_packed.get(s).is_none()).unwrap();
        moved[28 + other * 8..28 + other * 8 + 8].copy_from_slice(&entry);
        assert!(convert_v1(&moved, 0xBEEF, at, &grid).is_err());
    }

    #[test]
    fn the_region_manifest_and_hash_round_trip_and_refuse_damage() {
        let mut slots: [Option<Vec<u8>>; SLOTS] = std::array::from_fn(|_| None);
        slots[0] = Some(vec![1, 2, 3]);
        slots[17] = Some(vec![4, 5]);
        let r0 = ChunkKey::new(0, 0, 0);
        let h0 = region_hash(r0, &slots);
        assert_eq!(region_hash(r0, &slots), h0, "canonical");
        // Control: changing a byte, moving a record to another slot, or changing the region key
        // changes the hash.
        assert_ne!(region_hash(ChunkKey::new(1, 0, 0), &slots), h0);
        let mut altered = slots.clone();
        altered[0].as_mut().unwrap()[2] ^= 1;
        assert_ne!(region_hash(r0, &altered), h0);
        let mut shifted = slots.clone();
        shifted[18] = shifted[17].take();
        assert_ne!(region_hash(r0, &shifted), h0);

        let mut manifest = Manifest::new(2);
        manifest.regions.insert(ChunkKey::new(-2, 0, 1), 0x1111);
        manifest.regions.insert(r0, h0);
        manifest.regions.insert(ChunkKey::new(3, -1, 0), 0x2222);
        let bytes = manifest.encode().unwrap();
        assert_eq!(Manifest::decode(&bytes).unwrap(), manifest);

        // Controls: wrong magic, version, supersample, reserved byte, planted count past cap or
        // past bytes, cut short, and keys out of order are each refused before reserving.
        let mut bad_magic = bytes.clone();
        bad_magic[0] = b'X';
        assert!(Manifest::decode(&bad_magic).is_err());
        let mut bad_ver = bytes.clone();
        bad_ver[4] = 9;
        assert!(Manifest::decode(&bad_ver).is_err());
        let mut bad_k = bytes.clone();
        bad_k[8] = 0;
        assert!(Manifest::decode(&bad_k).is_err());
        let mut bad_pad = bytes.clone();
        bad_pad[9] = 1;
        assert!(Manifest::decode(&bad_pad).is_err());
        let mut planted = bytes[..MANIFEST_HEADER_BYTES].to_vec();
        planted[12..16].copy_from_slice(&(MAX_MANIFEST_REGIONS as u32 + 1).to_le_bytes());
        assert!(Manifest::decode(&planted).unwrap_err().0.contains("more than"));
        planted[12..16].copy_from_slice(&500u32.to_le_bytes());
        assert!(Manifest::decode(&planted).unwrap_err().0.contains("need"));
        assert!(Manifest::decode(&bytes[..bytes.len() - 1]).is_err());
        // Swap the first two entries so keys are descending: refused.
        let mut unsorted = bytes.clone();
        let first = unsorted[16..48].to_vec();
        let second = unsorted[48..80].to_vec();
        unsorted[16..48].copy_from_slice(&second);
        unsorted[48..80].copy_from_slice(&first);
        assert!(Manifest::decode(&unsorted).unwrap_err().0.contains("ascending"));

        // Review I5: region keys beyond `±MAX_REGION_KEY` (`±2^44`) and boundary slots whose chunk
        // keys pass `MAX_KEY` (`2^47`) are refused by `Manifest`, `Region`, `checked_chunk_of_slot`,
        // and `convert_v2` (while slot 0 at `+MAX_REGION_KEY`, chunk `MAX_KEY`, is accepted).
        assert_eq!(
            checked_chunk_of_slot(ChunkKey::new(MAX_REGION_KEY, -MAX_REGION_KEY, 0), 0),
            Some(ChunkKey::new(MAX_KEY, -MAX_KEY, 0))
        );
        assert_eq!(checked_chunk_of_slot(ChunkKey::new(MAX_REGION_KEY, 0, 0), 1), None);
        assert_eq!(checked_chunk_of_slot(ChunkKey::new(MAX_REGION_KEY + 1, 0, 0), 0), None);
        assert_eq!(checked_chunk_of_slot(ChunkKey::new(0, 0, 0), SLOTS), None);
        // `chunk_of_slot` never overflows even on extreme inputs.
        let _ = chunk_of_slot(ChunkKey::new(i64::MAX, i64::MIN, MAX_KEY), usize::MAX);

        let mut out_of_range_manifest = Manifest::new(2);
        out_of_range_manifest.regions.insert(ChunkKey::new(MAX_KEY, 0, 0), 0x3333);
        assert!(out_of_range_manifest.encode().is_err());
        let mut raw_oob = Vec::new();
        raw_oob.extend(MANIFEST_MAGIC);
        raw_oob.extend(MANIFEST_VERSION.to_le_bytes());
        raw_oob.extend([2u8, 0, 0, 0]);
        raw_oob.extend(1u32.to_le_bytes());
        for c in [MAX_KEY, 0, 0] {
            raw_oob.extend(c.to_le_bytes());
        }
        raw_oob.extend(0x3333u64.to_le_bytes());
        assert!(Manifest::decode(&raw_oob).is_err());

        let (grid, _, _) = world();
        let edge_region = ChunkKey::new(MAX_REGION_KEY, 0, 0);
        let edge_slot0_key = ChunkKey::new(MAX_KEY, 0, 0);
        let edge_packed = packed::encode_chunk(edge_slot0_key, grid.supersample, None).unwrap();
        let mut edge_reg = Region::new(0x77, edge_region);
        assert!(edge_reg.put(0, &edge_packed).is_ok(), "slot 0 at +MAX_REGION_KEY is MAX_KEY");
        assert!(edge_reg.put(1, &edge_packed).is_err(), "slot 1 at +MAX_REGION_KEY exceeds MAX_KEY");
        assert!(Region::decode(edge_reg.bytes.clone(), 0x77, edge_region).is_ok());

        // Craft a raw version-2 region at `+MAX_REGION_KEY` with slot 1 populated (`x = MAX_KEY + 1`):
        // both `Region::decode` (if stamped v3) and `convert_v2` refuse it.
        let over_key = ChunkKey::new(MAX_KEY + 1, 0, 0);
        let over_unpacked = encode_chunk(over_key, grid.supersample, None);
        let v2_over = old_region(0x77, edge_region, &[(1, over_unpacked)], false);
        assert!(convert_v2(&v2_over, 0x77, edge_region, &grid).is_err());
    }
}
