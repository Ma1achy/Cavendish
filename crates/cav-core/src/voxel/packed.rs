//! A chunk as packed bytes (S25, TASK-S24-06): the chunk's palette, leaves and partial-fill counts
//! in columns, each as small as it can be made without a general compressor, so that a saved world
//! and the region cache weigh what the matter weighs rather than what the record's fields do.
//!
//! [`region`](super::region)'s record spends seven bytes a leaf and 24 on a key. This format
//! stores a leaf's four fields as five **columns**, one value per leaf, each of them written in
//! whichever of three ways is shortest for that chunk:
//!
//! | column | value | range |
//! |---|---|---|
//! | gaps | finest cells skipped since the previous leaf's end (the run of empty cells in Morton order) | `0 ..= 32 767` |
//! | levels | the leaf's level | `0 ..= 5` |
//! | materials | the leaf's palette index | `0 .. palette length` |
//! | full | 1 for a leaf whose finest cells all hold every sample point (`count = k³`), else 0 | `0 ..= 1` |
//! | partial counts | for each leaf with `full = 0`, in order: `count - 1`, the exact-skin side table | `0 ..= k³ - 2` |
//!
//! A column of `n` values is a mode byte and: **constant** (mode 0: the value as a varint),
//! **bit-packed** (mode 1: `n` values of `⌈log₂(max + 1)⌉` bits each, least significant bit
//! first, the last byte padded with zeros) or **run-length** (mode 2: a run count, then each run
//! as its length and its value, both varints). The writer takes the shortest, the first of those
//! on a tie. A column of no values has no bytes at all.
//!
//! ```text
//! chunk:  version u8 (1) · key 3×zigzag varint · supersample u8 · palette length u8 · palette ·
//!         leaf count varint · [gaps · levels · materials · full · partial counts]
//! ```
//!
//! A leaf's Morton key is the running end of the leaves before it plus its gap, so the leaves
//! come out in order, aligned, inside the chunk and not overlapping by construction; the
//! decoder checks the alignment and the end. The leaves of a chunk are whole and exact, so the
//! round trip is **to the bit**: [`decode_chunk`] of [`encode_chunk`] is the chunk it was given.
//! No floating-point number is written.
//!
//! **A general compressor was measured and does earn its place** (`docs/slices/S25.md` §7.29,
//! C6): deflate takes the columns' bytes to 0.26 to 0.57 of their length. It is not here: this
//! crate takes no outside crate. `cav-engine`'s `sealed` module deflates a packed record under
//! the version number [`SEALED_VERSION`] (a record that is `sealed` is not read here; it says so).
//!
//! **Everything read is checked before anything is reserved.** The version, the key, the
//! supersampling and the palette against the world's; the leaf count against [`CHUNK_CELLS`];
//! each column's bytes against the bytes there (a bit-packed column's length is a function of
//! its count, a run-length column's runs each need two bytes and must sum to the count, a value
//! passes its column's maximum); nothing is left over. Every reservation is then at most
//! [`CHUNK_CELLS`] values, whatever the file says: the largest buffer a hostile record can make
//! is the one a whole chunk of one-cell leaves needs, a few hundred kilobytes
//! ([`MAX_PACKED_BYTES`] is the longest record read at all).
//!
//! Units and frames: cell and Morton keys are integers in the chunk's own frame (`morton`); a
//! chunk's key is [`ChunkKey`]'s. No metres appear here. The version is the format's: a new layout
//! is a new number, and a record of another is refused, never half read. This module is bytes
//! only, as [`region`](super::region) is (version-3 region files hold these records, or ones
//! deflated by `cav-engine::sealed`).

use super::region::build_chunk;
use super::tree::Leaf;
use super::world::{CHUNK_CELLS, CHUNK_DEPTH, Chunk, ChunkCells, ChunkKey, MAX_MATERIALS, WorldGrid};
use super::{MAX_SUPERSAMPLE, VoxelError, morton};

/// The packed format's version, the first byte of a record.
pub const PACKED_VERSION: u8 = 1;

/// The version byte of a record deflated by `cav-engine::sealed`, which is not read here.
pub const SEALED_VERSION: u8 = 2;

/// The version byte of a per-cell sparse delta record ([`super::delta`]), applied against the
/// chunk generated from a world's recipe.
pub const CELL_DELTA_VERSION: u8 = 3;

/// The longest packed record that is read at all, bytes: the key, the counts and the palette,
/// and five columns at their longest. A column is never longer than its bit-packed form, at most
/// a mode byte and `⌈15 n / 8⌉` bytes (the gaps, 15 bits a value), which the writer's choice of the
/// shortest mode guarantees (a run-length column of long gaps would need more, and is not chosen).
pub const MAX_PACKED_BYTES: usize = 64 + MAX_MATERIALS + 5 * (1 + 2 * CHUNK_CELLS);

const MODE_CONSTANT: u8 = 0;
const MODE_PACKED: u8 = 1;
const MODE_RUNS: u8 = 2;

/// The bits a value up to `max` needs.
const fn width(max: u32) -> u32 {
    u32::BITS - max.leading_zeros()
}

/// Bytes of `n` values of `bits` bits each.
const fn packed_bytes(n: usize, bits: u32) -> usize {
    (n * bits as usize).div_ceil(8)
}

// ---------------------------------------------------------------------------------------------
// Writing

/// Chunk `key`'s packed record: `chunk`'s leaves and palette, or an empty record for `None`
/// (made, and holding nothing). `supersample` is the world's.
///
/// # Errors
/// When the chunk is not a chunk: leaves out of order, overlapping, unaligned or outside it,
/// a count past `supersample³`, a leaf naming a palette entry that is not there, or a palette
/// that is not ascending world materials.
pub fn encode_chunk(key: ChunkKey, supersample: u8, chunk: Option<&Chunk>) -> Result<Vec<u8>, VoxelError> {
    match chunk {
        Some(c) => encode(key, supersample, &c.tree.leaves, &c.palette),
        None => encode(key, supersample, &[], &[]),
    }
}

/// [`encode_chunk`] from what the picture keeps of a chunk: the same bytes.
///
/// # Errors
/// As [`encode_chunk`].
pub fn encode_cells(
    key: ChunkKey,
    supersample: u8,
    cells: Option<&ChunkCells>,
) -> Result<Vec<u8>, VoxelError> {
    match cells {
        Some(c) => encode(key, supersample, &c.leaves, &c.palette),
        None => encode(key, supersample, &[], &[]),
    }
}

fn encode(key: ChunkKey, supersample: u8, leaves: &[Leaf], palette: &[u8]) -> Result<Vec<u8>, VoxelError> {
    let bad = |what: String| VoxelError(format!("chunk {:?}: {what}", key.to_array()));
    if !(1..=MAX_SUPERSAMPLE).contains(&supersample) {
        return Err(bad(format!("supersample {supersample} is not from 1 to {MAX_SUPERSAMPLE}")));
    }
    if palette.len() > MAX_MATERIALS
        || palette.windows(2).any(|w| w[0] >= w[1])
        || palette.iter().any(|&m| usize::from(m) >= MAX_MATERIALS)
    {
        return Err(bad("the palette is not ascending world materials".into()));
    }
    if leaves.len() > CHUNK_CELLS {
        return Err(bad(format!("{} leaves is more than a chunk's {CHUNK_CELLS} cells", leaves.len())));
    }
    if leaves.is_empty() != palette.is_empty() {
        return Err(bad("a palette with no leaves, or leaves with no palette".into()));
    }
    let full = u32::from(supersample).pow(3);
    let mut columns = Columns::default();
    let mut end = 0u64;
    for leaf in leaves {
        let span = u64::from(morton::span(leaf.level.min(CHUNK_DEPTH)));
        let at = u64::from(leaf.key);
        if leaf.level > CHUNK_DEPTH || !at.is_multiple_of(span) || at < end || at + span > CHUNK_CELLS as u64
        {
            return Err(bad(format!(
                "a leaf at {at}, level {}, is out of order, unaligned or outside",
                leaf.level
            )));
        }
        if leaf.count == 0 || u32::from(leaf.count) > full {
            return Err(bad(format!("a count of {} is not from 1 to {full}", leaf.count)));
        }
        if usize::from(leaf.material) >= palette.len() {
            return Err(bad(format!("a leaf names palette entry {} of {}", leaf.material, palette.len())));
        }
        columns.gaps.push((at - end) as u32);
        columns.levels.push(u32::from(leaf.level));
        columns.materials.push(u32::from(leaf.material));
        let partial = u32::from(leaf.count) < full;
        columns.full.push(u32::from(!partial));
        if partial {
            columns.partial.push(u32::from(leaf.count) - 1);
        }
        end = at + span;
    }
    let mut out = Vec::with_capacity(48 + palette.len() + leaves.len() * 2);
    out.push(PACKED_VERSION);
    for c in key.to_array() {
        put_varint(&mut out, zigzag(c));
    }
    out.push(supersample);
    out.push(palette.len() as u8);
    out.extend(palette);
    put_varint(&mut out, leaves.len() as u64);
    put_column(&mut out, &columns.gaps, CHUNK_CELLS as u32 - 1);
    put_column(&mut out, &columns.levels, u32::from(CHUNK_DEPTH));
    put_column(&mut out, &columns.materials, (palette.len() as u32).saturating_sub(1));
    put_column(&mut out, &columns.full, 1);
    put_column(&mut out, &columns.partial, full.saturating_sub(2));
    Ok(out)
}

#[derive(Default)]
struct Columns {
    gaps: Vec<u32>,
    levels: Vec<u32>,
    materials: Vec<u32>,
    full: Vec<u32>,
    partial: Vec<u32>,
}

pub(super) const fn zigzag(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

pub(super) const fn unzigzag(v: u64) -> i64 {
    ((v >> 1) as i64) ^ -((v & 1) as i64)
}

pub(super) fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v & 0x7F) as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

const fn varint_len(v: u32) -> usize {
    ((u32::BITS - (v | 1).leading_zeros()) as usize).div_ceil(7)
}

/// Writes `values` (each at most `max`) in the shortest of the three modes.
pub(super) fn put_column(out: &mut Vec<u8>, values: &[u32], max: u32) {
    let Some(&first) = values.first() else { return };
    let bits = width(max);
    let constant = values.iter().all(|&v| v == first);
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &v in values {
        match runs.last_mut() {
            Some((len, value)) if *value == v => *len += 1,
            _ => runs.push((1, v)),
        }
    }
    let size_constant = 1 + varint_len(first);
    let size_packed = 1 + packed_bytes(values.len(), bits);
    let size_runs = 1
        + varint_len(runs.len() as u32)
        + runs.iter().map(|&(l, v)| varint_len(l) + varint_len(v)).sum::<usize>();
    if constant && size_constant <= size_packed && size_constant <= size_runs {
        out.push(MODE_CONSTANT);
        put_varint(out, u64::from(first));
    } else if size_packed <= size_runs {
        out.push(MODE_PACKED);
        let (mut acc, mut held) = (0u64, 0u32);
        for &v in values {
            acc |= u64::from(v) << held;
            held += bits;
            while held >= 8 {
                out.push(acc as u8);
                acc >>= 8;
                held -= 8;
            }
        }
        if held > 0 {
            out.push(acc as u8);
        }
    } else {
        out.push(MODE_RUNS);
        put_varint(out, runs.len() as u64);
        for (len, v) in runs {
            put_varint(out, u64::from(len));
            put_varint(out, u64::from(v));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Reading

/// Reads chunk `key`'s packed record on `grid`: the chunk, or `None` for one made empty.
///
/// # Errors
/// When the bytes are not a whole packed record of `key` at `grid`'s supersampling (version,
/// key, counts past their caps or the bytes there, a value past its column's maximum, a leaf
/// unaligned or outside the chunk, bytes left over, the palette not ascending world materials),
/// with what was wrong. Nothing is reserved for a count before it is checked.
pub fn decode_chunk(bytes: &[u8], grid: &WorldGrid, key: ChunkKey) -> Result<Option<Chunk>, VoxelError> {
    match parse(bytes, grid.supersample, key)? {
        None => Ok(None),
        Some((palette, leaves)) => build_chunk(grid, key, palette, leaves).map(Some),
    }
}

/// [`decode_chunk`] without building the tree: what the picture keeps of the chunk. Every check
/// of [`decode_chunk`] is made (the leaves are sorted, aligned, inside the chunk and do not
/// overlap, by the way they are read); the tree's moments, which the read needs and the picture
/// does not, are not made.
///
/// # Errors
/// As [`decode_chunk`].
pub fn decode_cells(bytes: &[u8], supersample: u8, key: ChunkKey) -> Result<Option<ChunkCells>, VoxelError> {
    Ok(parse(bytes, supersample, key)?.map(|(palette, leaves)| ChunkCells { key, leaves, palette }))
}

/// Bytes read from the front.
pub(super) struct Cursor<'a> {
    pub(super) bytes: &'a [u8],
}

impl<'a> Cursor<'a> {
    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.bytes.len() {
            return Err("the record is cut short".into());
        }
        let (head, tail) = self.bytes.split_at(n);
        self.bytes = tail;
        Ok(head)
    }

    pub(super) fn byte(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    /// A varint of at most `max_bytes` bytes (the shortest form is not required, a longer one
    /// than that is refused, as is one that overflows 64 bits).
    pub(super) fn varint(&mut self, max_bytes: usize) -> Result<u64, String> {
        let mut value = 0u64;
        for n in 0..max_bytes {
            let b = self.byte()?;
            let bits = u64::from(b & 0x7F);
            if n == 9 && bits > 1 {
                return Err("a number passes 64 bits".into());
            }
            value |= bits << (7 * n);
            if b & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err("a number is longer than its type".into())
    }

    pub(super) fn varint32(&mut self) -> Result<u32, String> {
        let v = self.varint(5)?;
        u32::try_from(v).map_err(|_| "a number passes 32 bits".to_string())
    }

    pub(super) fn column(&mut self, n: usize, max: u32, name: &str) -> Result<Vec<u32>, String> {
        let why = |s: &str| format!("the {name} column: {s}");
        if n == 0 {
            return Ok(Vec::new());
        }
        debug_assert!(n <= CHUNK_CELLS);
        match self.byte()? {
            MODE_CONSTANT => {
                let v = self.varint32()?;
                if v > max {
                    return Err(why(&format!("{v} passes its maximum {max}")));
                }
                Ok(vec![v; n])
            }
            MODE_PACKED => {
                let bits = width(max);
                let body = self.take(packed_bytes(n, bits)).map_err(|_| why("cut short"))?;
                // The padding of the last byte is zero: one record, one set of bytes.
                let padding = body.len() * 8 - n * bits as usize;
                if padding > 0 && body[body.len() - 1] >> (8 - padding) != 0 {
                    return Err(why("the padding bits are not zero"));
                }
                let mut values = Vec::with_capacity(n);
                let (mut acc, mut held, mut at) = (0u64, 0u32, 0usize);
                let mask = (1u64 << bits) - 1;
                for _ in 0..n {
                    while held < bits {
                        acc |= u64::from(body[at]) << held;
                        at += 1;
                        held += 8;
                    }
                    let v = (acc & mask) as u32;
                    acc >>= bits;
                    held -= bits;
                    if v > max {
                        return Err(why(&format!("{v} passes its maximum {max}")));
                    }
                    values.push(v);
                }
                Ok(values)
            }
            MODE_RUNS => {
                let runs = self.varint32().map_err(|e| why(&e))? as usize;
                // Each run is at least two bytes and holds at least one value.
                if runs == 0 || runs > n || runs * 2 > self.bytes.len() {
                    return Err(why(&format!("{runs} runs for {n} values and {} bytes", self.bytes.len())));
                }
                let mut values = Vec::with_capacity(n);
                for _ in 0..runs {
                    let len = self.varint32().map_err(|e| why(&e))? as usize;
                    let v = self.varint32().map_err(|e| why(&e))?;
                    if len == 0 || len > n - values.len() {
                        return Err(why(&format!("a run of {len} passes the {n} values")));
                    }
                    if v > max {
                        return Err(why(&format!("{v} passes its maximum {max}")));
                    }
                    values.extend(std::iter::repeat_n(v, len));
                }
                if values.len() != n {
                    return Err(why(&format!("the runs hold {} values, not {n}", values.len())));
                }
                Ok(values)
            }
            m => Err(why(&format!("mode {m} is not 0, 1 or 2"))),
        }
    }
}

/// A record read: its palette and its leaves.
type Parsed = (Vec<u8>, Vec<Leaf>);

/// Reads a record: the palette and the leaves, in Morton order, or `None` for an empty chunk.
fn parse(bytes: &[u8], supersample: u8, key: ChunkKey) -> Result<Option<Parsed>, VoxelError> {
    let bad = |what: &str| VoxelError(format!("chunk {:?}: {what}", key.to_array()));
    if bytes.len() > MAX_PACKED_BYTES {
        return Err(bad(&format!(
            "{} bytes is more than a packed chunk can be, {MAX_PACKED_BYTES}",
            bytes.len()
        )));
    }
    let mut cur = Cursor { bytes };
    let all = (|| -> Result<Option<Parsed>, String> {
        let version = cur.byte()?;
        if version == SEALED_VERSION {
            return Err("a sealed (deflated) record: unseal it first (cav-engine's sealed::unseal)".into());
        }
        if version == CELL_DELTA_VERSION {
            return Err(
                "a per-cell delta record: apply it against the generated chunk (voxel::delta::decode_cell_delta)"
                    .into(),
            );
        }
        if version != PACKED_VERSION {
            return Err(format!("packed version {version} is not this build's {PACKED_VERSION}"));
        }
        let mut ints = [0i64; 3];
        for c in &mut ints {
            *c = unzigzag(cur.varint(10)?);
        }
        if ints != key.to_array() {
            return Err(format!("the record is of chunk {ints:?}"));
        }
        let k = cur.byte()?;
        if k != supersample || !(1..=MAX_SUPERSAMPLE).contains(&k) {
            return Err(format!("sampled {k} times a side, not the world's {supersample}"));
        }
        let palette_len = usize::from(cur.byte()?);
        let palette = cur.take(palette_len)?.to_vec();
        if palette.windows(2).any(|w| w[0] >= w[1])
            || palette.iter().any(|&m| usize::from(m) >= MAX_MATERIALS)
        {
            return Err("the palette is not ascending world materials".into());
        }
        let count = cur.varint32()? as usize;
        if count > CHUNK_CELLS {
            return Err(format!("{count} leaves is more than a chunk's {CHUNK_CELLS} cells"));
        }
        if count == 0 {
            if !palette.is_empty() {
                return Err("a palette with no leaves".into());
            }
            return if cur.bytes.is_empty() {
                Ok(None)
            } else {
                Err("bytes left after an empty chunk".into())
            };
        }
        if palette.is_empty() {
            return Err("leaves with no palette".into());
        }
        let full = u32::from(k).pow(3);
        let gaps = cur.column(count, CHUNK_CELLS as u32 - 1, "gaps")?;
        let levels = cur.column(count, u32::from(CHUNK_DEPTH), "levels")?;
        let materials = cur.column(count, palette_len as u32 - 1, "materials")?;
        let flags = cur.column(count, 1, "full")?;
        let partials = flags.iter().filter(|&&f| f == 0).count();
        if partials > 0 && full < 2 {
            return Err("a partly filled leaf where each cell holds one sample point".into());
        }
        let counts = cur.column(partials, full.saturating_sub(2), "partial counts")?;
        if !cur.bytes.is_empty() {
            return Err(format!("{} bytes left after the last column", cur.bytes.len()));
        }
        let mut partial = counts.iter();
        let mut leaves = Vec::with_capacity(count);
        let mut end = 0u64;
        for i in 0..count {
            let level = levels[i] as u8;
            let span = u64::from(morton::span(level));
            let at = end + u64::from(gaps[i]);
            if !at.is_multiple_of(span) || at + span > CHUNK_CELLS as u64 {
                return Err(format!("a leaf at {at}, level {level}, is unaligned or outside the chunk"));
            }
            let count = if flags[i] == 1 { full } else { partial.next().map_or(0, |&c| c + 1) };
            leaves.push(Leaf { key: at as u32, level, count: count as u8, material: materials[i] as u8 });
            end = at + span;
        }
        Ok(Some((palette, leaves)))
    })();
    all.map_err(|what| bad(&what))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Vec3;
    use crate::voxel::Aabb;
    use crate::voxel::shape::{Cover, Cuboid};
    use crate::voxel::world::{Piece, Solid, Terrain, voxelise_chunk};

    /// The two worlds the format is measured on, as chunks: a smooth terrain with a building on
    /// it (the crossed sines of `Terrain`, as `town` is made), and a noise terrain (hashed value
    /// noise of six octaves down to one cell, a rough surface with partly filled cells at every
    /// step and no big flat runs).
    pub(crate) struct Noise {
        pub seed: u64,
        pub level: f64,
        pub amplitude: f64,
        pub lo: [f64; 2],
        pub hi: [f64; 2],
        pub bottom: f64,
    }

    impl Noise {
        fn lattice(&self, octave: u64, ix: i64, iy: i64) -> f64 {
            let mut z = self.seed ^ octave.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for v in [ix as u64, iy as u64] {
                z = (z ^ v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 29)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 32;
            }
            (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        }

        /// The surface height, metres: six octaves of smoothstepped value noise, each half the
        /// last in amplitude and wavelength, the finest 1.5 m (a few cells at 0.1 m).
        pub fn height(&self, x: f64, y: f64) -> f64 {
            let mut sum = 0.0;
            let mut norm = 0.0;
            for o in 0..6u64 {
                let wavelength = 48.0 / f64::from(1u32 << o);
                let (u, v) = (x / wavelength, y / wavelength);
                let (iu, iv) = (u.floor(), v.floor());
                let (fu, fv) = (u - iu, v - iv);
                let (su, sv) = (fu * fu * (3.0 - 2.0 * fu), fv * fv * (3.0 - 2.0 * fv));
                let (i, j) = (iu as i64, iv as i64);
                let a = self.lattice(o, i, j) * (1.0 - su) + self.lattice(o, i + 1, j) * su;
                let b = self.lattice(o, i, j + 1) * (1.0 - su) + self.lattice(o, i + 1, j + 1) * su;
                let weight = 0.5f64.powi(o as i32);
                sum += weight * (a * (1.0 - sv) + b * sv);
                norm += weight;
            }
            self.level + self.amplitude * sum / norm
        }
    }

    impl Solid for Noise {
        fn bounds(&self) -> Aabb {
            Aabb::new(
                Vec3::new(self.lo[0], self.lo[1], self.bottom),
                Vec3::new(self.hi[0], self.hi[1], self.level + self.amplitude),
            )
        }

        fn contains(&self, p: Vec3) -> bool {
            p.x >= self.lo[0]
                && p.x <= self.hi[0]
                && p.y >= self.lo[1]
                && p.y <= self.hi[1]
                && p.z >= self.bottom
                && p.z <= self.height(p.x, p.y)
        }

        /// Conservative from the amplitude bound alone: the surface is within `amplitude` of
        /// `level` everywhere (the weights' normalised sum of values in `[-1, 1]`).
        fn cover(&self, b: &Aabb) -> Cover {
            let whole = self.bounds();
            if !b.grown(1e-9).overlaps(&whole) {
                return Cover::Outside;
            }
            if b.lo.z > self.level + self.amplitude + 1e-9 {
                return Cover::Outside;
            }
            let within = b.lo.x > self.lo[0]
                && b.hi.x < self.hi[0]
                && b.lo.y > self.lo[1]
                && b.hi.y < self.hi[1]
                && b.lo.z > self.bottom;
            if within && b.hi.z < self.level - self.amplitude - 1e-9 { Cover::Inside } else { Cover::Mixed }
        }
    }

    /// A smooth terrain with a house on it, 3 chunks and a bit a side.
    pub(crate) fn smooth_world() -> (WorldGrid, Vec<(ChunkKey, Option<Chunk>)>) {
        let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.1, supersample: 2 };
        let terrain = Terrain {
            lo: [0.0, 0.0],
            hi: [10.0, 10.0],
            bottom: -1.0,
            level: 1.0,
            relief: 0.6,
            wavelength: 6.0,
            seed: 5,
            frame: [0.0; 2],
        };
        let house = Cuboid { centre: Vec3::new(4.0, 4.0, 2.0), half: Vec3::new(1.5, 1.2, 1.0) };
        let pieces = [Piece { solid: &house, material: 3 }, Piece { solid: &terrain, material: 1 }];
        (grid, every_chunk(&pieces, &grid, [0, 0, -1], [3, 3, 1]))
    }

    /// The noise terrain: 8 m of rough ground over a 20 m square, at 10 cm, `k = 3`.
    pub(crate) fn noise_world() -> (WorldGrid, Vec<(ChunkKey, Option<Chunk>)>) {
        let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.1, supersample: 3 };
        let noise =
            Noise { seed: 11, level: 0.5, amplitude: 1.0, lo: [0.0, 0.0], hi: [12.8, 12.8], bottom: -0.8 };
        let layer = Cuboid { centre: Vec3::new(6.4, 6.4, -0.9), half: Vec3::new(6.4, 6.4, 0.1) };
        let pieces = [Piece { solid: &layer, material: 2 }, Piece { solid: &noise, material: 0 }];
        (grid, every_chunk(&pieces, &grid, [0, 0, -1], [3, 3, 1]))
    }

    fn every_chunk(
        pieces: &[Piece<'_>],
        grid: &WorldGrid,
        lo: [i64; 3],
        hi: [i64; 3],
    ) -> Vec<(ChunkKey, Option<Chunk>)> {
        let mut out = Vec::new();
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    let key = ChunkKey::new(x, y, z);
                    out.push((key, voxelise_chunk(pieces, grid, key).unwrap()));
                }
            }
        }
        out
    }

    #[test]
    fn compressed_chunks_round_trip() {
        for (grid, chunks) in [smooth_world(), noise_world()] {
            let k = grid.supersample;
            assert!(chunks.iter().filter(|(_, c)| c.is_some()).count() >= 8);
            assert!(chunks.iter().any(|(_, c)| c.is_none()));
            for (key, chunk) in &chunks {
                let bytes = encode_chunk(*key, k, chunk.as_ref()).unwrap();
                assert_eq!(&decode_chunk(&bytes, &grid, *key).unwrap(), chunk, "{key:?}");
                let cells = chunk.as_ref().map(ChunkCells::of);
                assert_eq!(encode_cells(*key, k, cells.as_ref()).unwrap(), bytes);
                assert_eq!(decode_cells(&bytes, k, *key).unwrap(), cells);
            }
        }
    }

    #[test]
    fn the_packed_record_is_shorter() {
        // C2: in total at most 0.35 of S5's record, and no chunk longer than its record.
        for (name, (grid, chunks)) in [("smooth", smooth_world()), ("noise", noise_world())] {
            let (mut old, mut new) = (0usize, 0usize);
            for (key, chunk) in &chunks {
                let a = crate::voxel::region::encode_chunk(*key, grid.supersample, chunk.as_ref()).len();
                let b = encode_chunk(*key, grid.supersample, chunk.as_ref()).unwrap().len();
                assert!(b <= a, "{name} {key:?}: {b} against {a}");
                (old, new) = (old + a, new + b);
            }
            eprintln!("{name}: {new} of {old} bytes ({:.3})", new as f64 / old as f64);
            assert!(new as f64 <= 0.35 * old as f64, "{name}: {new} of {old}");
            // Control: the criterion is one S5's own record does not meet.
            assert!(old as f64 > 0.35 * old as f64);
        }
    }

    /// The ratio and the speed (release): `cargo test -p cav-core --release packed_measured --
    /// --ignored --nocapture`. With `CAV_PACKED_DUMP` set to a path, writes every world's packed
    /// records there, each after its length (u32, little-endian), for an outside compressor (C6).
    #[test]
    #[ignore = "a measurement, release"]
    fn packed_measured() {
        let mut dump = Vec::new();
        for (name, (grid, chunks)) in [("smooth", smooth_world()), ("noise", noise_world())] {
            let k = grid.supersample;
            let records: Vec<_> = chunks
                .iter()
                .map(|(key, c)| (*key, crate::voxel::region::encode_chunk(*key, k, c.as_ref())))
                .collect();
            let old: usize = records.iter().map(|(_, r)| r.len()).sum();
            let time = |f: &mut dyn FnMut()| {
                let start = std::time::Instant::now();
                let mut rounds = 0;
                while start.elapsed().as_secs_f64() < 0.5 {
                    f();
                    rounds += 1;
                }
                start.elapsed().as_secs_f64() / f64::from(rounds)
            };
            let encode_s = time(&mut || {
                for (key, c) in &chunks {
                    std::hint::black_box(encode_chunk(*key, k, c.as_ref()).unwrap());
                }
            });
            let packed: Vec<_> =
                chunks.iter().map(|(key, c)| encode_chunk(*key, k, c.as_ref()).unwrap()).collect();
            let new: usize = packed.iter().map(Vec::len).sum();
            let cells_s = time(&mut || {
                for ((key, _), p) in chunks.iter().zip(&packed) {
                    std::hint::black_box(decode_cells(p, k, *key).unwrap());
                }
            });
            let chunk_s = time(&mut || {
                for ((key, _), p) in chunks.iter().zip(&packed) {
                    std::hint::black_box(decode_chunk(p, &grid, *key).unwrap());
                }
            });
            let old_s = time(&mut || {
                for (key, r) in &records {
                    std::hint::black_box(crate::voxel::region::decode_chunk(r, &grid, *key).unwrap());
                }
            });
            let mb = |bytes: usize, s: f64| bytes as f64 / 1e6 / s;
            eprintln!(
                "{name}: {} chunks, {} non-empty; S5 {old} B, packed {new} B, ratio {:.3}; encode {:.0} MB/s, decode_cells {:.0} MB/s, decode_chunk {:.0} MB/s (S5's decode_chunk {:.0} MB/s); all of S5 bytes",
                chunks.len(),
                chunks.iter().filter(|(_, c)| c.is_some()).count(),
                new as f64 / old as f64,
                mb(old, encode_s),
                mb(old, cells_s),
                mb(old, chunk_s),
                mb(old, old_s)
            );
            for p in &packed {
                dump.extend((p.len() as u32).to_le_bytes());
                dump.extend(p);
            }
        }
        if let Ok(path) = std::env::var("CAV_PACKED_DUMP") {
            std::fs::write(path, dump).unwrap();
        }
    }

    #[test]
    fn a_changed_chunk_is_a_changed_record() {
        // Control for the round trip: every field of a leaf is in the bytes, so a chunk altered
        // in any one of them does not decode to the original.
        let (grid, chunks) = noise_world();
        let (key, chunk) =
            chunks.iter().find(|(_, c)| c.as_ref().is_some_and(|c| c.tree.leaves.len() > 50)).unwrap();
        let chunk = chunk.as_ref().unwrap();
        let k = grid.supersample;
        let original = encode_chunk(*key, k, Some(chunk)).unwrap();
        let at = chunk.tree.leaves.len() / 2;
        let mut count = chunk.clone();
        let leaf = &mut count.tree.leaves[at];
        leaf.count = if leaf.count > 1 { leaf.count - 1 } else { leaf.count + 1 };
        let mut material = chunk.clone();
        material.palette.push(200);
        material.tree.leaves[at].material = (material.palette.len() - 1) as u8;
        for altered in [count, material] {
            let bytes = encode_chunk(*key, k, Some(&altered)).unwrap();
            assert_ne!(bytes, original);
            assert_ne!(decode_chunk(&bytes, &grid, *key).unwrap().as_ref(), Some(chunk));
        }
        // Every bit of every byte of the record, flipped: refused or another chunk, never the same
        // one (the padding of a bit-packed column is refused unless zero).
        for i in 0..original.len() {
            for bit in 0..8 {
                let mut v = original.clone();
                v[i] ^= 1 << bit;
                if let Ok(c) = decode_chunk(&v, &grid, *key) {
                    assert_ne!(c.as_ref(), Some(chunk), "byte {i} bit {bit}");
                }
            }
        }
    }

    #[test]
    fn a_worst_case_chunk_fits_the_cap() {
        // Every finest cell its own leaf, materials and counts as irregular as can be.
        let k = 6u8;
        let leaves: Vec<Leaf> = (0..CHUNK_CELLS as u32)
            .map(|i| Leaf {
                key: i,
                level: 0,
                count: 1 + (i.wrapping_mul(2_654_435_761) >> 24) as u8 % 216,
                material: (i % 255) as u8,
            })
            .collect();
        let palette: Vec<u8> = (0..255).collect();
        let key = ChunkKey::new(-(1 << 40), 1 << 40, 7);
        let bytes = encode(key, k, &leaves, &palette).unwrap();
        assert!(bytes.len() <= MAX_PACKED_BYTES, "{} against {MAX_PACKED_BYTES}", bytes.len());
        let cells = decode_cells(&bytes, k, key).unwrap().unwrap();
        assert_eq!(cells.leaves, leaves);
        // Control: the cap is not slack past reason: more than the unpacked record's worst case
        // is never needed (the format is never longer than 1 byte a column and 2 a leaf).
        assert!(bytes.len() < 7 * CHUNK_CELLS);
    }

    #[test]
    fn a_broken_record_is_refused() {
        let (grid, chunks) = noise_world();
        let k = grid.supersample;
        let (key, chunk) =
            chunks.iter().find(|(_, c)| c.as_ref().is_some_and(|c| c.tree.leaves.len() > 50)).unwrap();
        let good = encode_chunk(*key, k, chunk.as_ref()).unwrap();
        assert!(decode_chunk(&good, &grid, *key).unwrap().is_some());
        // Controls: each is refused, and the good one above was not.
        let refuse = |bytes: &[u8], grid: &WorldGrid, key: ChunkKey, why: &str| {
            let e = decode_chunk(bytes, grid, key).unwrap_err().0;
            assert!(e.contains(why), "{e} does not say {why:?}");
        };
        refuse(&good, &grid, ChunkKey::new(key.x + 1, key.y, key.z), "the record is of chunk");
        refuse(&good, &WorldGrid { supersample: 2, ..grid }, *key, "sampled");
        let mut v = good.clone();
        v[0] = 4;
        refuse(&v, &grid, *key, "packed version");
        v[0] = CELL_DELTA_VERSION;
        refuse(&v, &grid, *key, "per-cell delta");
        v[0] = SEALED_VERSION;
        refuse(&v, &grid, *key, "unseal it first");
        // Every prefix is a cut-short record; one more byte is a record with bytes left over.
        for cut in 0..good.len() {
            assert!(decode_chunk(&good[..cut], &grid, *key).is_err(), "cut at {cut}");
        }
        let mut v = good.clone();
        v.push(0);
        refuse(&v, &grid, *key, "left after");
        // A planted leaf count past the cell count (the count is a varint after the palette).
        let head = {
            let mut h = vec![PACKED_VERSION];
            for c in key.to_array() {
                put_varint(&mut h, zigzag(c));
            }
            h.extend([k, 1, 0]);
            h
        };
        let mut v = head.clone();
        put_varint(&mut v, CHUNK_CELLS as u64 + 1);
        v.extend([0, 0]);
        refuse(&v, &grid, *key, "more than a chunk's");
        let mut v = head.clone();
        put_varint(&mut v, u64::from(u32::MAX));
        refuse(&v, &grid, *key, "more than a chunk's");
        // Control for the planted count: the count at the cap is not refused for being a count.
        let mut v = head.clone();
        put_varint(&mut v, CHUNK_CELLS as u64);
        let e = decode_chunk(&v, &grid, *key).unwrap_err().0;
        assert!(!e.contains("more than a chunk's"), "{e}");
        // A varint past 32 bits and a number longer than its type.
        let mut v = head.clone();
        v.extend([0xFF, 0xFF, 0xFF, 0xFF, 0x7F]);
        refuse(&v, &grid, *key, "passes 32 bits");
        let mut v = head;
        v.extend([0x80; 6]);
        refuse(&v, &grid, *key, "longer than its type");
        // Columns: a mode that does not exist, a run count past the values, a run of zero.
        let leaf_head = |n: u64| {
            let mut h = vec![PACKED_VERSION];
            for c in key.to_array() {
                put_varint(&mut h, zigzag(c));
            }
            h.extend([k, 1, 0]);
            put_varint(&mut h, n);
            h
        };
        let mut v = leaf_head(4);
        v.push(7);
        refuse(&v, &grid, *key, "mode 7");
        let mut v = leaf_head(4);
        v.extend([MODE_RUNS, 5, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]);
        refuse(&v, &grid, *key, "runs");
        let mut v = leaf_head(4);
        v.extend([MODE_RUNS, 2, 0, 0, 4, 0]);
        refuse(&v, &grid, *key, "run of 0");
        let mut v = leaf_head(4);
        v.extend([MODE_RUNS, 2, 3, 0, 3, 0]);
        refuse(&v, &grid, *key, "run of 3");
        // A bit-packed column cut short of its bytes, and a value past the maximum: a levels
        // column of 4 values at 3 bits is 2 bytes; the value 7 is past 5.
        let mut v = leaf_head(4);
        v.extend([MODE_CONSTANT, 0, MODE_PACKED, 0xFF]);
        refuse(&v, &grid, *key, "cut short");
        let mut v = leaf_head(4);
        v.extend([MODE_CONSTANT, 0, MODE_PACKED, 0x07, 0x00]);
        refuse(&v, &grid, *key, "passes its maximum");
        // Padding bits that are not zero (4 values at 3 bits leave 4 in the last byte); control:
        // the same column with them zero reads.
        let padded = |last: u8| Cursor { bytes: &[MODE_PACKED, 0x00, last] }.column(4, 5, "levels");
        assert!(padded(0x10).unwrap_err().contains("padding"));
        assert_eq!(padded(0x00).unwrap(), [0, 0, 0, 0]);
        // A leaf off its alignment: a level-1 leaf (8 cells) at gap 1.
        let mut v = leaf_head(1);
        v.extend([MODE_CONSTANT, 1, MODE_CONSTANT, 1, MODE_CONSTANT, 0, MODE_CONSTANT, 1]);
        refuse(&v, &grid, *key, "unaligned");
        // A leaf past the chunk's end: the last cell at level 5.
        let mut v = leaf_head(1);
        v.extend([MODE_CONSTANT, 1, MODE_CONSTANT, 5, MODE_CONSTANT, 0, MODE_CONSTANT, 1]);
        refuse(&v, &grid, *key, "unaligned or outside");
        // The same leaf at gap 0 is fine: the controls above were refused for their faults.
        let mut v = leaf_head(1);
        v.extend([MODE_CONSTANT, 0, MODE_CONSTANT, 5, MODE_CONSTANT, 0, MODE_CONSTANT, 1]);
        assert!(decode_chunk(&v, &grid, *key).is_ok());
        // An empty record, and one that is not.
        let empty = encode_chunk(*key, k, None).unwrap();
        assert_eq!(decode_chunk(&empty, &grid, *key).unwrap(), None);
        assert!(empty.len() < 16);
        let mut v = empty.clone();
        let palette_at = v.len() - 2;
        v[palette_at] = 1;
        v.insert(palette_at + 1, 0);
        refuse(&v, &grid, *key, "palette with no leaves");
        // A palette out of order.
        let mut v = leaf_head(1);
        v[0] = PACKED_VERSION;
        let n = v.len();
        v[n - 3] = 2;
        v.splice(n - 2..n - 2, [5, 3]);
        refuse(&v, &grid, *key, "ascending");
        // The encoder refuses what is not a chunk.
        let leaf = Leaf { key: 0, level: 0, count: 1, material: 0 };
        assert!(encode(*key, k, &[leaf], &[0]).is_ok());
        assert!(encode(*key, k, &[Leaf { count: 0, ..leaf }], &[0]).is_err());
        assert!(encode(*key, k, &[Leaf { count: 28, ..leaf }], &[0]).is_err());
        assert!(encode(*key, k, &[Leaf { material: 1, ..leaf }], &[0]).is_err());
        assert!(encode(*key, k, &[leaf, leaf], &[0]).is_err());
        assert!(encode(*key, k, &[Leaf { key: 1, level: 1, ..leaf }], &[0]).is_err());
        assert!(encode(*key, 7, &[], &[]).is_err());
    }

    #[test]
    fn the_columns_choose_the_shortest_mode() {
        let mut out = Vec::new();
        put_column(&mut out, &[3; 1000], 5);
        assert_eq!(out, [MODE_CONSTANT, 3]);
        out.clear();
        let runs: Vec<u32> = (0..1000).map(|i| u32::from(i >= 500)).collect();
        put_column(&mut out, &runs, 1);
        assert_eq!(out[0], MODE_RUNS);
        out.clear();
        let noisy: Vec<u32> = (0..1000).map(|i: u32| (i * 7) % 6).collect();
        put_column(&mut out, &noisy, 5);
        assert_eq!(out[0], MODE_PACKED);
        assert_eq!(out.len(), 1 + 375);
        let mut cur = Cursor { bytes: &out };
        assert_eq!(cur.column(1000, 5, "t").unwrap(), noisy);
        // Control: a column read with a smaller maximum than it was written under is refused.
        let mut cur = Cursor { bytes: &out };
        assert!(cur.column(1000, 4, "t").is_err());
        assert_eq!(width(0), 0);
        assert_eq!(width(1), 1);
        assert_eq!(width(5), 3);
        assert_eq!(width(32_767), 15);
    }
}
