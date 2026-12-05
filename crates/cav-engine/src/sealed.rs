//! Packed chunks sealed with deflate (S25, TASK-S24-06): the second layer of the compressed chunk
//! format, the one that needs a dependency.
//!
//! [`cav_core::voxel::packed`] writes a chunk as columns (version 1, no dependency). The columns'
//! bytes still compress (deflate took them to 0.26 to 0.57 of their length on the measured worlds,
//! `docs/slices/S25.md` §7.29), so a record may be **sealed**:
//!
//! ```text
//! sealed:  version u8 (2) · packed length varint · deflate stream of the packed record
//! ```
//!
//! [`seal`] seals only when that is shorter, so a record of either version goes where one goes
//! (a region slot, a world file's chunk table) and [`unseal`] gives the packed bytes of either.
//!
//! **Checked before it is reserved**: the packed length against
//! [`MAX_PACKED_BYTES`]; the inflater's output buffer is exactly that length, so a stream that
//! would expand past it (a bomb) stops there, having reserved no more; the stream must end, give
//! exactly that many bytes, end at the record's last byte (nothing after it), and begin with a
//! packed record's version byte (1). Whatever is then
//! wrong with the packed record is [`cav_core::voxel::packed::decode_chunk`]'s to say.
//!
//! Deflate is `miniz_oxide`, level 6: pure Rust, which compiles to the page. Why a dependency
//! and not more columns: the measurement is in §7.29 (C6).

use std::borrow::Cow;

use cav_core::voxel::VoxelError;
pub use cav_core::voxel::packed::SEALED_VERSION;
use cav_core::voxel::packed::{self, MAX_PACKED_BYTES, PACKED_VERSION};
use cav_core::voxel::world::{Chunk, ChunkCells, ChunkKey, WorldGrid};
use miniz_oxide::deflate::compress_to_vec;
use miniz_oxide::inflate::TINFLStatus;
use miniz_oxide::inflate::core::{
    DecompressorOxide, decompress, inflate_flags::TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF,
};

/// Deflate's level: 6, zlib's default (level 9 saved under 2 % more, at several times the time).
pub const LEVEL: u8 = 6;

/// `packed` (from [`packed::encode_chunk`]) sealed, if that is shorter; else as it is. A record
/// under 32 bytes is never sealed (deflate's own bytes would not shorten it).
///
/// The sealed bytes depend on `miniz_oxide`'s version (the decoder does not): `Cargo.toml` pins
/// it, and a world file's hash should be of the packed record, not of these bytes.
#[must_use]
pub fn seal(packed: &[u8]) -> Vec<u8> {
    if packed.len() < 32 || packed.len() > MAX_PACKED_BYTES {
        return packed.to_vec();
    }
    cav_prof::span!(L2, "store.compress", packed.len() as u32);
    let mut out = vec![SEALED_VERSION];
    let mut n = packed.len();
    while n >= 0x80 {
        out.push((n & 0x7F) as u8 | 0x80);
        n >>= 7;
    }
    out.push(n as u8);
    out.extend(compress_to_vec(packed, LEVEL));
    if out.len() < packed.len() { out } else { packed.to_vec() }
}

/// The packed record in `bytes`, sealed or not.
///
/// # Errors
/// When a sealed record's length passes [`MAX_PACKED_BYTES`] or is cut short, its stream is
/// damaged, gives more or fewer bytes than the length says, or does not hold a packed record.
pub fn unseal(bytes: &[u8]) -> Result<Cow<'_, [u8]>, VoxelError> {
    if bytes.first() != Some(&SEALED_VERSION) {
        return Ok(Cow::Borrowed(bytes));
    }
    let bad = |what: &str| VoxelError(format!("sealed chunk: {what}"));
    let (mut length, mut at) = (0usize, 1usize);
    loop {
        let b = *bytes.get(at).ok_or_else(|| bad("the length is cut short"))?;
        if at > 3 {
            return Err(bad("the length is longer than a chunk's"));
        }
        length |= usize::from(b & 0x7F) << (7 * (at - 1));
        at += 1;
        if b & 0x80 == 0 {
            break;
        }
    }
    if length == 0 || length > MAX_PACKED_BYTES {
        return Err(bad(&format!(
            "{length} bytes is not a packed chunk's length (at most {MAX_PACKED_BYTES})"
        )));
    }
    // The output buffer is exactly the stated length, and is all that is ever reserved: a stream
    // that would give more stops there. The stream must end, and end at the record's last byte.
    let mut out = vec![0u8; length];
    let stream = &bytes[at..];
    let (status, used, wrote) = decompress(
        &mut DecompressorOxide::new(),
        stream,
        &mut out,
        0,
        TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF,
    );
    if status != TINFLStatus::Done {
        return Err(bad(&format!(
            "the stream is damaged or does not end within its {length} bytes ({status:?})"
        )));
    }
    if wrote != length {
        return Err(bad(&format!("the stream gives {wrote} bytes, not {length}")));
    }
    if used != stream.len() {
        return Err(bad(&format!("{} bytes are left after the stream", stream.len() - used)));
    }
    if out[0] != PACKED_VERSION {
        return Err(bad("the stream is not a packed chunk"));
    }
    Ok(Cow::Owned(out))
}

/// Chunk `key`'s record, packed and sealed: [`packed::encode_chunk`] then [`seal`].
///
/// # Errors
/// As [`packed::encode_chunk`].
pub fn encode_chunk(key: ChunkKey, supersample: u8, chunk: Option<&Chunk>) -> Result<Vec<u8>, VoxelError> {
    Ok(seal(&packed::encode_chunk(key, supersample, chunk)?))
}

/// [`encode_chunk`] from what streaming keeps of a chunk ([`ChunkCells`]): the same bytes.
///
/// # Errors
/// As [`packed::encode_cells`].
pub fn encode_cells(
    key: ChunkKey,
    supersample: u8,
    cells: Option<&ChunkCells>,
) -> Result<Vec<u8>, VoxelError> {
    Ok(seal(&packed::encode_cells(key, supersample, cells)?))
}

/// Reads chunk `key`'s record of either version: [`unseal`] then [`packed::decode_chunk`].
///
/// # Errors
/// As [`unseal`] and [`packed::decode_chunk`].
pub fn decode_chunk(bytes: &[u8], grid: &WorldGrid, key: ChunkKey) -> Result<Option<Chunk>, VoxelError> {
    packed::decode_chunk(&unseal(bytes)?, grid, key)
}

/// [`decode_chunk`] without building the voxel tree's moments: what streaming and region caches
/// need of a chunk. Every structural check of [`packed::decode_cells`] and [`unseal`] runs.
///
/// # Errors
/// As [`unseal`] and [`packed::decode_cells`].
pub fn decode_cells(bytes: &[u8], supersample: u8, key: ChunkKey) -> Result<Option<ChunkCells>, VoxelError> {
    packed::decode_cells(&unseal(bytes)?, supersample, key)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cav_core::Vec3;
    use cav_core::voxel::shape::Cuboid;
    use cav_core::voxel::world::{Piece, Terrain, voxelise_chunk};

    fn chunks() -> (WorldGrid, Vec<(ChunkKey, Option<Chunk>)>) {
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
        let mut out = Vec::new();
        for z in -1..=1 {
            for y in 0..=3 {
                for x in 0..=3 {
                    let key = ChunkKey::new(x, y, z);
                    out.push((key, voxelise_chunk(&pieces, &grid, key).unwrap()));
                }
            }
        }
        (grid, out)
    }

    #[test]
    fn a_sealed_chunk_round_trips_and_is_shorter() {
        let (grid, chunks) = chunks();
        let (mut packed_bytes, mut sealed_bytes, mut sealed) = (0, 0, 0);
        for (key, chunk) in &chunks {
            let plain = packed::encode_chunk(*key, grid.supersample, chunk.as_ref()).unwrap();
            let bytes = encode_chunk(*key, grid.supersample, chunk.as_ref()).unwrap();
            let cells = chunk.as_ref().map(ChunkCells::of);
            assert_eq!(encode_cells(*key, grid.supersample, cells.as_ref()).unwrap(), bytes);
            assert!(bytes.len() <= plain.len());
            assert_eq!(&decode_chunk(&bytes, &grid, *key).unwrap(), chunk, "{key:?}");
            assert_eq!(decode_cells(&bytes, grid.supersample, *key).unwrap(), cells, "{key:?}");
            // Either version goes through the same reader.
            assert_eq!(&decode_chunk(&plain, &grid, *key).unwrap(), chunk);
            assert_eq!(decode_cells(&plain, grid.supersample, *key).unwrap(), cells);
            assert_eq!(unseal(&bytes).unwrap().as_ref(), plain.as_slice());
            packed_bytes += plain.len();
            sealed_bytes += bytes.len();
            sealed += usize::from(bytes[0] == SEALED_VERSION);
        }
        assert!(sealed >= 8, "{sealed} sealed");
        assert!(sealed_bytes < packed_bytes * 7 / 10, "{sealed_bytes} of {packed_bytes}");
        // The core's reader says what to do with a sealed record, and does not read it.
        let (key, chunk) = chunks.iter().find(|(_, c)| c.is_some()).unwrap();
        let bytes = encode_chunk(*key, grid.supersample, chunk.as_ref()).unwrap();
        assert_eq!(bytes[0], SEALED_VERSION);
        assert!(packed::decode_chunk(&bytes, &grid, *key).unwrap_err().0.contains("unseal"));
    }

    #[test]
    fn a_damaged_sealed_chunk_is_refused() {
        let (grid, chunks) = chunks();
        let (key, chunk) =
            chunks.iter().find(|(_, c)| c.as_ref().is_some_and(|c| c.tree.leaves.len() > 40)).unwrap();
        let good = encode_chunk(*key, grid.supersample, chunk.as_ref()).unwrap();
        assert_eq!(good[0], SEALED_VERSION);
        assert!(decode_chunk(&good, &grid, *key).is_ok());
        let plain = unseal(&good).unwrap().into_owned();
        let stream_at = 1 + good[1..].iter().position(|b| b & 0x80 == 0).unwrap() + 1;
        let with_length = |n: usize, stream: &[u8]| {
            let mut v = vec![SEALED_VERSION];
            let mut n = n;
            while n >= 0x80 {
                v.push((n & 0x7F) as u8 | 0x80);
                n >>= 7;
            }
            v.push(n as u8);
            v.extend(stream);
            v
        };
        let stream = &good[stream_at..];
        // Control: the length as it is.
        assert!(unseal(&with_length(plain.len(), stream)).is_ok());
        // Bytes after the stream: refused (control: the record without them is read).
        assert!(decode_chunk(&good, &grid, *key).is_ok());
        for extra in [&[0u8][..], &[0u8; 5], &[0xFF; 3]] {
            let mut v = good.clone();
            v.extend(extra);
            assert!(unseal(&v).unwrap_err().0.contains("left after the stream"), "{extra:?}");
        }
        // A length one short or one over, nought, past the cap, a number of ten bytes: refused.
        for n in [plain.len() - 1, plain.len() + 1, 0, MAX_PACKED_BYTES + 1, usize::MAX >> 8] {
            assert!(unseal(&with_length(n, stream)).is_err(), "length {n}");
        }
        assert!(unseal(&[SEALED_VERSION, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x01]).is_err());
        // A bomb: 8 MiB of zeros deflated, under a length that says 100 bytes, and under the
        // cap's own length: refused, having inflated no more than the length said.
        let bomb = compress_to_vec(&vec![0u8; 8 << 20], 9);
        assert!(bomb.len() < 20_000);
        assert!(unseal(&with_length(100, &bomb)).is_err());
        assert!(unseal(&with_length(MAX_PACKED_BYTES, &bomb)).is_err());
        // A stream that is a packed chunk's length but not a packed chunk.
        let zeros = compress_to_vec(&[0u8; 64], 6);
        assert!(unseal(&with_length(64, &zeros)).unwrap_err().0.contains("not a packed chunk"));
        let twos = compress_to_vec(&[SEALED_VERSION; 64], 6);
        assert!(unseal(&with_length(64, &twos)).is_err(), "no sealing inside sealing");
        // Every cut of the record is refused; a flipped byte is refused or another chunk.
        for cut in 0..good.len() {
            assert!(decode_chunk(&good[..cut], &grid, *key).is_err(), "cut at {cut}");
        }
        // (A deflate stream has bits that mean nothing, the padding of its last byte among them:
        // a flip there is the same chunk. Nearly every other flip is not.)
        let same = (0..good.len())
            .filter(|&i| {
                let mut v = good.clone();
                v[i] ^= 0x10;
                decode_chunk(&v, &grid, *key).is_ok_and(|c| c.as_ref() == chunk.as_ref())
            })
            .count();
        assert!(same <= 2, "{same} of {} flips left the chunk as it was", good.len());
        // A short record is kept as it is: sealing it would not shorten it.
        let empty = packed::encode_chunk(*key, grid.supersample, None).unwrap();
        assert_eq!(seal(&empty), empty);
    }
}
