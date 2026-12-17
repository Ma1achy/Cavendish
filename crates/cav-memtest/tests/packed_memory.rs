//! Packed chunks are read with every count checked before it is reserved (`docs/slices/S25.md`
//! §7.29, criterion C4): a fuzz of 200,000 hostile records, none of which makes a decode hold more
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
use miniz_oxide as _;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The counters of the allocator are the process's: one measuring test at a time.
static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());

/// Bytes a decode of a fuzzed record may hold at once: measured at 275 KB at the worst over the
/// 200,000 records, and bounded here at 512 KiB. (A record that claims a whole chunk of one-cell
/// leaves may legitimately hold up to 28 bytes a leaf, 917 KB: `a_decode_reserves_in_proportion_to_its_claim`
/// holds that, claim by claim; the fuzz holds that nothing it makes comes near it.)
const BOUND: usize = 512 << 10;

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
        frame: [0.0; 2],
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

/// Control of the measure (not of the decoder: the fuzz above is what guards that, and a reserve
/// of the leaf count before its check turns it red): a reserve of a planted count holds over a
/// hundred megabytes where the decoder refuses the same bytes holding under the bound.
#[test]
fn the_counter_sees_a_reserve_made_before_its_check() {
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

/// A stream that inflates to 8 MiB of zeros, 8 KB deflated.
fn bomb() -> Vec<u8> {
    miniz_oxide::deflate::compress_to_vec(&vec![0u8; 8 << 20], 9)
}

fn sealed_with(length: usize, stream: &[u8]) -> Vec<u8> {
    let mut v = vec![sealed::SEALED_VERSION];
    let mut n = length;
    while n >= 0x80 {
        v.push((n & 0x7F) as u8 | 0x80);
        n >>= 7;
    }
    v.push(n as u8);
    v.extend(stream);
    v
}

/// The inflater is held to the length the record states: a bomb under a length of 100 holds a few
/// kilobytes, not its 8 MiB (and not the cap's 328 KB), and a length past the cap is refused
/// before anything is reserved. Control: the same stream, inflated without a limit, holds 8 MiB.
#[test]
fn a_bomb_inflates_no_further_than_its_stated_length() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let bomb = bomb();
    assert!(bomb.len() < 20_000);
    let record = sealed_with(100, &bomb);
    let (r, peak) = peak_during(|| sealed::unseal(&record).map(|p| p.len()));
    assert!(r.is_err());
    assert!(peak <= 16 << 10, "{peak} bytes for a stated length of 100");
    for length in [packed::MAX_PACKED_BYTES + 1, 1 << 21, 1 << 40] {
        let record = sealed_with(length, &bomb);
        let (r, peak) = peak_during(|| sealed::unseal(&record).map(|p| p.len()));
        assert!(r.is_err(), "a stated length of {length}");
        assert!(peak <= 4 << 10, "{peak} bytes for a stated length of {length}");
    }
    let (full, free) = peak_during(|| miniz_oxide::inflate::decompress_to_vec(&bomb));
    assert_eq!(full.unwrap().len(), 8 << 20);
    assert!(free >= 8 << 20, "{free}");
}

/// What a decode reserves follows the count the record claims, not the cap: a record claiming
/// `n` leaves (every column a constant, the last cut short so it is refused) holds at most
/// 28 bytes a leaf (8 for the leaf, 4 for each of the five columns' values, less) and a little
/// over. Control: the bound at a claim of 32,768 is not met by a claim of 100, so it is the claim
/// that is measured, and a doubled reserve passes none of them.
#[test]
fn a_decode_reserves_in_proportion_to_its_claim() {
    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (grid, chunks) = world();
    let (key, _) = &chunks[0];
    let mut peaks = Vec::new();
    for n in [1usize, 100, 4096, CHUNK_CELLS] {
        let mut v = vec![packed::PACKED_VERSION];
        for c in key.to_array() {
            v.push(((c << 1) ^ (c >> 63)) as u8);
        }
        v.extend([grid.supersample, 1, 0]);
        let mut m = n as u64;
        while m >= 0x80 {
            v.push((m & 0x7F) as u8 | 0x80);
            m >>= 7;
        }
        v.push(m as u8);
        // gaps, levels, materials, flags: constants 0 (every leaf partly filled), so that the
        // partial counts are n values, and there are none: cut short after four columns.
        v.extend([0, 0, 0, 0, 0, 0, 0, 0]);
        let (r, peak) = peak_during(|| packed::decode_cells(&v, grid.supersample, *key));
        assert!(r.is_err());
        assert!(peak <= 28 * n + 4096, "n = {n}: {peak} bytes");
        peaks.push(peak);
    }
    assert!(peaks[3] > 4 * peaks[1], "the reserve follows the claim: {peaks:?}");
}

/// Row X6 / K6 (`TASK-S24-07`): hostile `"CAVW"` saved-world headers and `CELL_DELTA_VERSION`
/// records claiming maximum counts (`MAX_DELTA_CHUNKS = 65,536`, `u32::MAX`, `MAX_WORLD_SPEC_BYTES`,
/// or `CHUNK_CELLS = 32,768` per-cell edits) on tiny slices are refused before reserving memory.
/// Control: a naive `Vec::with_capacity(MAX_DELTA_CHUNKS)` allocates megabytes.
#[test]
fn a_hostile_saved_world_or_cell_delta_reserves_nothing_past_its_slice() {
    use cav_core::recipe::{Expr, Layer, Recipe};
    use cav_core::voxel::delta::decode_cell_delta;
    use cav_engine::world::{MAX_DELTA_CHUNKS, SavedWorld, decode_saved_world, encode_saved_world};
    use cav_sim::world::{BaseSpec, LodSpec, MaterialSpec, RecipeSpec, StreamSpec, WorldReadSpec, WorldSpec};

    let _one = ONE_AT_A_TIME.lock().unwrap_or_else(std::sync::PoisonError::into_inner);

    let recipe = Recipe {
        seed: 0x1234_5678,
        layers: vec![Layer::HeightField {
            material: 0,
            lo: [-32.0, -32.0],
            hi: [32.0, 32.0],
            bottom: -4.0,
            height: Expr::Const(1.0),
        }],
    };
    let spec = WorldSpec {
        pitch: 0.5,
        supersample: 2,
        origin: [0.0, 0.0, 0.0],
        materials: vec![MaterialSpec::plain("stone", 2600.0, "#8c8c8c")],
        pieces: Vec::new(),
        stream: StreamSpec::default(),
        read: WorldReadSpec::default(),
        lod: LodSpec::default(),
        base: BaseSpec::Patch,
        recipe: Some(RecipeSpec::from(&recipe)),
        hills_frame: [0.0; 2],
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let unedited = SavedWorld::new(spec).unwrap();
    let valid = encode_saved_world(&unedited).unwrap();
    let delta_count_at = valid.len() - 4;

    // Control: trusting `MAX_DELTA_CHUNKS` upfront reserves > 3 MiB.
    let (_, naive_peak) = peak_during(|| {
        let v: Vec<(ChunkKey, Vec<u8>)> = Vec::with_capacity(MAX_DELTA_CHUNKS);
        v.capacity()
    });
    assert!(naive_peak >= 2 << 20, "naive_peak = {naive_peak}");

    // 1. Hostile `delta_count` (`MAX_DELTA_CHUNKS` and `u32::MAX`) at the end of a ~140-byte file.
    for claimed in [MAX_DELTA_CHUNKS as u32, u32::MAX] {
        let mut hostile_world = valid.clone();
        hostile_world[delta_count_at..].copy_from_slice(&claimed.to_le_bytes());
        let (res, peak) = peak_during(|| decode_saved_world(&hostile_world));
        assert!(res.is_err(), "claimed delta_count = {claimed} must be refused");
        assert!(
            peak <= 16 << 10 && peak * 100 < naive_peak,
            "claimed delta_count = {claimed} reserved {peak} bytes"
        );
    }

    // 2. Hostile `recipe_len` (`256 KiB`, `u32::MAX`) right after the 1-material table.
    let mat_end = 60 + 2 + "stone".len() + 8 + 2 + "#8c8c8c".len() + 1;
    for claimed_len in [256u32 << 10, u32::MAX] {
        let mut hostile_recipe = valid[..mat_end].to_vec();
        hostile_recipe.extend_from_slice(&claimed_len.to_le_bytes());
        hostile_recipe.extend_from_slice(&[0u8; 16]);
        let (res, peak) = peak_during(|| decode_saved_world(&hostile_recipe));
        assert!(res.is_err());
        assert!(peak <= 8 << 10, "claimed recipe_len = {claimed_len} reserved {peak} bytes");
    }

    // 3. Hostile `CELL_DELTA_VERSION` records:
    //    (a) Valid `palette_len = 1, palette = [0]` followed by illegal `edit_count` (`0`,
    //        `CHUNK_CELLS + 1`, `u32::MAX`) so `decode_cell_delta` genuinely reaches the `edit_count`
    //        check and refuses before reserving.
    let key = ChunkKey::new(0, 0, 0);
    for claimed_edits in [0u64, CHUNK_CELLS as u64 + 1, u64::from(u32::MAX)] {
        let mut rec = vec![packed::CELL_DELTA_VERSION, 0, 0, 0, 2, 1, 0];
        let mut n = claimed_edits;
        while n >= 0x80 {
            rec.push((n & 0x7F) as u8 | 0x80);
            n >>= 7;
        }
        rec.push(n as u8);
        rec.extend_from_slice(&[0u8; 4]);
        let (res, peak) = peak_during(|| decode_cell_delta(&rec, 2, key, None));
        let err = res.expect_err("illegal edit_count must be refused");
        assert!(err.0.contains("edit count"), "unexpected error for {claimed_edits}: {err:?}");
        assert!(peak <= 4 << 10, "claimed cell edits = {claimed_edits} reserved {peak} bytes");
    }

    //    (b) Maximum legal `edit_count = CHUNK_CELLS` (`32,768`) with a truncated bit-packed `gaps`
    //        column (`MODE_PACKED = 1`, needing `61,440` slice bytes) is refused before reserving
    //        the `gaps` `Vec<u32>`.
    let mut rec_packed_trunc = vec![packed::CELL_DELTA_VERSION, 0, 0, 0, 2, 1, 0];
    let mut n = CHUNK_CELLS as u64;
    while n >= 0x80 {
        rec_packed_trunc.push((n & 0x7F) as u8 | 0x80);
        n >>= 7;
    }
    rec_packed_trunc.push(n as u8);
    rec_packed_trunc.extend_from_slice(&[1, 0, 0, 0]);
    let (res, peak) = peak_during(|| decode_cell_delta(&rec_packed_trunc, 2, key, None));
    let err = res.expect_err("truncated packed gaps column must be refused");
    assert!(err.0.contains("gaps"), "unexpected error: {err:?}");
    assert!(peak <= 4 << 10, "truncated packed gaps at CHUNK_CELLS reserved {peak} bytes");
}
