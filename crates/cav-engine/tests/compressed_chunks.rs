//! `town`'s chunks, packed and sealed (`docs/slices/S25.md` §7.29, criteria C1, C2 and C5): every
//! chunk of a window of the town (ground, a building, the road) reads back to the bit and is
//! shorter than S5's record; `town_measured` (release, ignored) does the same for every chunk of
//! the town and prints the ratio and the speed.

use std::time::Instant;

use cav_core::voxel::packed;
use cav_core::voxel::region;
use cav_core::voxel::world::{Chunk, ChunkCells, ChunkKey};
use cav_engine::sealed;
use cav_sim::world::World;

/// The chunks of the town that hold anything, within `window` (key bounds, inclusive) or all.
fn town_chunks(window: Option<([i64; 3], [i64; 3])>) -> (World, Vec<(ChunkKey, Option<Chunk>)>) {
    let scene = cav_sim::dev::town();
    let world = World::new(scene.world.as_ref().expect("town has a world"));
    let extent = world.extent().expect("town has pieces");
    let (mut lo, mut hi) = world.grid.bricks_of(0, &extent);
    if let Some((a, b)) = window {
        lo = ChunkKey::new(lo.x.max(a[0]), lo.y.max(a[1]), lo.z.max(a[2]));
        hi = ChunkKey::new(hi.x.min(b[0]), hi.y.min(b[1]), hi.z.min(b[2]));
    }
    let mut out = Vec::new();
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                let key = ChunkKey::new(x, y, z);
                if world.reaches(&world.grid.chunk_box(key)) {
                    out.push((key, world.chunk(key).unwrap()));
                }
            }
        }
    }
    (world, out)
}

/// Round-trips every chunk through both layers and returns (S5 bytes, packed bytes, sealed bytes).
fn check(world: &World, chunks: &[(ChunkKey, Option<Chunk>)]) -> (usize, usize, usize) {
    let (grid, k) = (&world.grid, world.grid.supersample);
    let (mut old, mut new, mut seal) = (0, 0, 0);
    for (key, chunk) in chunks {
        let a = region::encode_chunk(*key, k, chunk.as_ref());
        let b = packed::encode_chunk(*key, k, chunk.as_ref()).unwrap();
        let c = sealed::encode_chunk(*key, k, chunk.as_ref()).unwrap();
        // C1: to the bit, by the three readers, and the same bytes again.
        assert_eq!(&packed::decode_chunk(&b, grid, *key).unwrap(), chunk, "{key:?}");
        assert_eq!(&sealed::decode_chunk(&c, grid, *key).unwrap(), chunk, "{key:?}");
        let cells = chunk.as_ref().map(ChunkCells::of);
        assert_eq!(packed::decode_cells(&b, k, *key).unwrap(), cells, "{key:?}");
        assert_eq!(packed::encode_cells(*key, k, cells.as_ref()).unwrap(), b);
        // C2: no chunk longer than its S5 record; the sealed no longer than the packed.
        assert!(b.len() <= a.len() && c.len() <= b.len(), "{key:?}: {} {} {}", a.len(), b.len(), c.len());
        (old, new, seal) = (old + a.len(), new + b.len(), seal + c.len());
    }
    (old, new, seal)
}

#[test]
fn compressed_chunks_of_town_round_trip() {
    // Chunks round the third building and the road: ground, walls, roof and air.
    let (world, chunks) = town_chunks(Some(([8, -24, -2], [17, -14, 3])));
    let solid = chunks.iter().filter(|(_, c)| c.is_some()).count();
    assert!(
        solid >= 100 && chunks.iter().any(|(_, c)| c.as_ref().is_some_and(|c| c.palette.len() >= 2)),
        "{solid}"
    );
    let (old, new, sealed) = check(&world, &chunks);
    eprintln!(
        "{} chunks ({solid} with matter): S5 {old} B, packed {new} B ({:.3}), sealed {sealed} B ({:.3})",
        chunks.len(),
        new as f64 / old as f64,
        sealed as f64 / old as f64
    );
    assert!(new as f64 <= 0.35 * old as f64, "{new} of {old}");
    // Control: S5's own record is not within the criterion (the criterion is not slack).
    assert!(old as f64 > 0.35 * old as f64 && sealed <= new);
}

/// The whole town, release: `cargo test -p cav-engine --release --test compressed_chunks
/// town_measured -- --ignored --nocapture`. `CAV_PACKED_DUMP` writes every packed record (each
/// after its length, a little-endian u32) for an outside compressor.
#[test]
#[ignore = "a measurement, release"]
fn town_measured() {
    let (world, chunks) = town_chunks(None);
    let (grid, k) = (&world.grid, world.grid.supersample);
    let solid = chunks.iter().filter(|(_, c)| c.is_some()).count();
    let (old, new, sealed) = check(&world, &chunks);
    let rate = |bytes: usize, work: &mut dyn FnMut()| {
        let start = Instant::now();
        let mut rounds = 0u32;
        while start.elapsed().as_secs_f64() < 1.0 {
            work();
            rounds += 1;
        }
        bytes as f64 / 1e6 * f64::from(rounds) / start.elapsed().as_secs_f64()
    };
    let records: Vec<_> = chunks.iter().map(|(key, c)| region::encode_chunk(*key, k, c.as_ref())).collect();
    let plain: Vec<_> =
        chunks.iter().map(|(key, c)| packed::encode_chunk(*key, k, c.as_ref()).unwrap()).collect();
    let seals: Vec<_> = plain.iter().map(|p| sealed::seal(p)).collect();
    let pack = rate(old, &mut || {
        for (key, c) in &chunks {
            std::hint::black_box(packed::encode_chunk(*key, k, c.as_ref()).unwrap());
        }
    });
    let seal = rate(old, &mut || {
        for p in &plain {
            std::hint::black_box(sealed::seal(p));
        }
    });
    let unpack_cells = rate(old, &mut || {
        for ((key, _), p) in chunks.iter().zip(&plain) {
            std::hint::black_box(packed::decode_cells(p, k, *key).unwrap());
        }
    });
    let unpack = rate(old, &mut || {
        for ((key, _), p) in chunks.iter().zip(&plain) {
            std::hint::black_box(packed::decode_chunk(p, grid, *key).unwrap());
        }
    });
    let unseal = rate(old, &mut || {
        for s in &seals {
            std::hint::black_box(sealed::unseal(s).unwrap());
        }
    });
    let sealed_decode = rate(old, &mut || {
        for ((key, _), s) in chunks.iter().zip(&seals) {
            std::hint::black_box(sealed::decode_chunk(s, grid, *key).unwrap());
        }
    });
    let s5 = rate(old, &mut || {
        for ((key, _), r) in chunks.iter().zip(&records) {
            std::hint::black_box(region::decode_chunk(r, grid, *key).unwrap());
        }
    });
    eprintln!(
        "town: {} chunks, {solid} with matter; S5 {old} B, packed {new} B ({:.4}), sealed {sealed} B ({:.4})\n\
         MB/s of S5's bytes: pack {pack:.0}, seal {seal:.0}, decode_cells {unpack_cells:.0}, decode_chunk {unpack:.0}, unseal {unseal:.0}, sealed decode_chunk {sealed_decode:.0}; S5's decode_chunk {s5:.0}",
        chunks.len(),
        new as f64 / old as f64,
        sealed as f64 / old as f64
    );
    if let Ok(path) = std::env::var("CAV_PACKED_DUMP") {
        let mut dump = Vec::new();
        for p in &plain {
            dump.extend((p.len() as u32).to_le_bytes());
            dump.extend(p);
        }
        std::fs::write(path, dump).unwrap();
    }
}
