//! Packed chunks are read with every count checked before it is reserved (`docs/slices/S25.md`
//! §7.25, criterion C4): a fuzz of 200,000 hostile records, none of which makes a decode hold more
//! than a megabyte, panic, or read back as anything but what it re-encodes to. Measured with the
//! counting allocator; one test at a time holds the allocator's counters (the lock below).

use std::sync::Mutex;

use cav_core::Vec3;
use cav_core::voxel::packed;
use cav_core::voxel::shape::Cuboid;
use cav_core::voxel::world::{
    CHUNK_CELLS, Chunk, ChunkCells, ChunkKey, Piece, Terrain, WorldGrid, voxelise_chunk,
};
use cav_engine::sealed;
use cav_memtest::{Counting, peak_during};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The counters of the allocator are the process's: one measuring test at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Bytes a decode of a hostile record may hold at once: the leaves (8 bytes each), the columns
/// (4 bytes a value, five of them) of a whole chunk of one-cell leaves, a little over 800 KB at
/// the very most, and room for the allocator's rounding and the record's own copy.
const BOUND: usize = 1 << 20;

fn world() -> (WorldGrid, Vec<(ChunkKey, Option<Chunk>)>) {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.1, supersample: 3 };
    let terrain = Terrain {
        lo: [0.0, 0.0],
        hi: [6.4, 6.4],
        bottom: -0.5,
        level: 0.8,
        relief: 0.7,
        wavelength: 1.5,
        seed: 9,
    };
    let house = Cuboid { centre: Vec3::new(3.0, 3.0, 1.5), half: Vec3::new(1.0, 1.0, 0.8) };
    let pieces = [Piece { solid: &house, material: 3 }, Piece { solid: &terrain, material: 1 }];
    let mut out = Vec::new();
    for z in -1..=0 {
        for y in 0..=1 {
            for x in 0..=1 {
                let key = ChunkKey::new(x, y, z);
                out.push((key, voxelise_chunk(&pieces, &grid, key).unwrap()));
            }
        }
    }
    (grid, out)
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// A hostile record from the records `bases`.
fn hostile(rng: &mut Rng, bases: &[Vec<u8>]) -> Vec<u8> {
    let mut v = bases[rng.below(bases.len())].clone();
    match rng.below(8) {
        0 => {
            for _ in 0..=rng.below(4) {
                let (i, bit) = (rng.below(v.len()), rng.below(8));
                v[i] ^= 1 << bit;
            }
        }
        1 => {
            let i = rng.below(v.len());
            v[i] = [0, 0x7F, 0x80, 0xFF, rng.next() as u8][rng.below(5)];
        }
        2 => v.truncate(rng.below(v.len() + 1)),
        3 => {
            let other = &bases[rng.below(bases.len())];
            let (a, b) = (rng.below(v.len()), rng.below(other.len()));
            v.truncate(a);
            v.extend(&other[b..]);
        }
        4 => {
            let at = rng.below(v.len() + 1);
            let n = 1 + rng.below(8);
            v.splice(at..at, (0..n).map(|_| rng.next() as u8));
        }
        5 => {
            // A planted number in the head (the key, the counts): a varint of a stated size.
            let at = rng.below(v.len().min(48));
            let value = [u64::from(u32::MAX), CHUNK_CELLS as u64 + 1, 1 << 40, u64::MAX, 0, 1][rng.below(6)];
            let mut n = value;
            let mut bytes = Vec::new();
            while n >= 0x80 {
                bytes.push((n & 0x7F) as u8 | 0x80);
                n >>= 7;
            }
            bytes.push(n as u8);
            let end = (at + bytes.len()).min(v.len());
            v.splice(at..end, bytes);
        }
        6 => {
            let n = rng.below(4000);
            v = (0..n).map(|_| rng.next() as u8).collect();
        }
        _ => {
            // The head of a good record, then noise: past every check of the head.
            let keep = rng.below(v.len().min(60) + 1);
            v.truncate(keep);
            v.extend((0..rng.below(300)).map(|_| rng.next() as u8));
        }
    }
    v
}

#[test]
fn a_hostile_packed_chunk_reserves_no_more_than_a_chunk() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (grid, chunks) = world();
    let k = grid.supersample;
    let mut bases: Vec<Vec<u8>> = Vec::new();
    for (key, chunk) in &chunks {
        bases.push(packed::encode_chunk(*key, k, chunk.as_ref()).unwrap());
        bases.push(sealed::encode_chunk(*key, k, chunk.as_ref()).unwrap());
    }
    assert!(bases.iter().any(|b| b.len() > 100) && bases.iter().any(|b| b[0] == sealed::SEALED_VERSION));
    let keys: Vec<ChunkKey> = chunks.iter().map(|(key, _)| *key).collect();
    let mut rng = Rng(0x5EED);
    let (mut worst, mut ok, mut refused) = (0usize, 0usize, 0usize);
    for i in 0..200_000 {
        let record = hostile(&mut rng, &bases);
        let key = keys[i % keys.len()];
        let (cells, peak) =
            peak_during(|| sealed::unseal(&record).and_then(|p| packed::decode_cells(&p, k, key)));
        worst = worst.max(peak);
        assert!(peak <= BOUND, "record {i}: {peak} bytes reserved by a record of {} bytes", record.len());
        match cells {
            Ok(cells) => {
                ok += 1;
                // Whatever reads is what it re-encodes to: read back, the same cells.
                let again = packed::encode_cells(key, k, cells.as_ref()).unwrap();
                assert_eq!(packed::decode_cells(&again, k, key).unwrap(), cells, "record {i}");
            }
            Err(_) => refused += 1,
        }
        if i % 8 == 0 {
            let (chunk, peak) = peak_during(|| sealed::decode_chunk(&record, &grid, key));
            // The tree's own memory (about 170 bytes a node, one node to eight leaves, at the
            // most a chunk's) is the tree's; the bound is the record's, which is refused.
            if chunk.is_err() {
                assert!(peak <= 2 * BOUND, "record {i}: {peak} bytes before refusing");
            }
        }
    }
    eprintln!("200,000 hostile records: {ok} read, {refused} refused, at most {worst} bytes held");
    // The fuzz is not idle: it reads some (the records it leaves whole) and refuses most.
    assert!(ok > 200 && refused > 100_000, "{ok} read, {refused} refused");
}

/// Control: a decoder that reserves its leaf count before checking it holds a hundred megabytes
/// for a record of a few bytes; ours refuses the same bytes holding under the bound.
#[test]
fn the_control_a_reserve_before_the_check_is_caught() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (grid, chunks) = world();
    let (key, chunk) = chunks.iter().find(|(_, c)| c.is_some()).unwrap();
    let good = packed::encode_chunk(*key, grid.supersample, chunk.as_ref()).unwrap();
    // The head up to the leaf count, which is then 2^24: 128 MiB of leaves, if it were reserved.
    let mut plant = Vec::new();
    plant.push(packed::PACKED_VERSION);
    for c in key.to_array() {
        let z = ((c << 1) ^ (c >> 63)) as u64;
        plant.push(z as u8);
    }
    plant.extend([grid.supersample, 1, 0]);
    let mut n = 1u64 << 24;
    while n >= 0x80 {
        plant.push((n & 0x7F) as u8 | 0x80);
        n >>= 7;
    }
    plant.push(n as u8);
    let naive = |bytes: &[u8]| {
        // What a decoder that trusts its count does: reserve the leaves, then read.
        let count = (1usize << 24).min(bytes.len() << 30);
        let leaves: Vec<cav_core::voxel::Leaf> = Vec::with_capacity(count);
        leaves.capacity()
    };
    let (_, naive_peak) = peak_during(|| naive(&plant));
    assert!(naive_peak >= 100 << 20, "{naive_peak}");
    let (refused, ours) = peak_during(|| packed::decode_cells(&plant, grid.supersample, *key));
    assert!(refused.unwrap_err().0.contains("more than a chunk's"));
    assert!(ours <= BOUND && ours * 100 < naive_peak, "{ours} against {naive_peak}");
    // The same record with a count that is real reads, and holds more than it refused with.
    let (read, held) = peak_during(|| packed::decode_cells(&good, grid.supersample, *key));
    let cells: ChunkCells = read.unwrap().unwrap();
    assert!(!cells.leaves.is_empty() && held > 0);
}
