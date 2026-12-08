//! The world volume's memory is bounded by its caps (`docs/slices/S4.md` §3.1, rows W2 to W5):
//! a chunk by its cells, a region's record by its stated bytes, a record that claims more than
//! it holds is refused before anything is reserved for it, and streaming holds no more than its
//! resident cap and a working set. Measured with the counting
//! allocator; nextest runs each test in a process of its own.

use cav_core::Vec3;
use cav_core::voxel::region::{MAX_CHUNK_BYTES, decode_chunk, encode_chunk};
use cav_core::voxel::world::{CHUNK_CELLS, ChunkKey, Piece, Terrain, WorldGrid, voxelise_chunk};
use cav_memtest::{Counting, peak_during};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn reading_a_region_is_bounded() {
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.05, supersample: 3 };
    // The worst a chunk can be for leaves: a surface that cuts every cell (rough hills at the
    // pitch), so that little merges.
    let rough = Terrain {
        lo: [0.0, 0.0],
        hi: [2.0, 2.0],
        bottom: 0.0,
        level: 0.8,
        relief: 0.75,
        wavelength: 0.4,
        seed: 2,
        frame: [0.0; 2],
    };
    let pieces = [Piece { solid: &rough, material: 0 }];
    let key = ChunkKey::new(0, 0, 0);
    let (chunk, made) = peak_during(|| voxelise_chunk(&pieces, &grid, key).unwrap().unwrap());
    let leaves = chunk.tree.leaves.len();
    assert!(leaves > 4000 && leaves <= CHUNK_CELLS, "{leaves}");
    let record = encode_chunk(key, grid.supersample, Some(&chunk));
    assert!(record.len() <= MAX_CHUNK_BYTES);
    // Reading it back holds the leaves once and the tree: a few times the record, well under a
    // megabyte past it.
    let (back, peak) = peak_during(|| decode_chunk(&record, &grid, key).unwrap());
    eprintln!(
        "{leaves} leaves; making it peaked at {made} bytes, reading its {} bytes at {peak}",
        record.len()
    );
    assert_eq!(back.as_ref(), Some(&chunk));
    assert!(peak <= 8 * record.len() + (1 << 20), "{peak} bytes for a record of {}", record.len());
    // Making a chunk is bounded by its cells, not by the world around it.
    assert!(made <= 64 << 20, "{made}");
    // Control: a record that claims the most leaves a chunk can have but holds a few is refused
    // having reserved nothing for them.
    let mut lying = record[..18 + chunk.palette.len()].to_vec();
    lying[14 + chunk.palette.len()..18 + chunk.palette.len()]
        .copy_from_slice(&(CHUNK_CELLS as u32).to_le_bytes());
    lying.extend(&record[18 + chunk.palette.len()..18 + chunk.palette.len() + 70]);
    let (refused, peak) = peak_during(|| decode_chunk(&lying, &grid, key));
    assert!(refused.is_err());
    assert!(peak < 4096, "{peak} bytes reserved for a refused record");
    // A saved world's region manifest checks its region count and byte length before reserving.
    let mut bad_manifest = Vec::new();
    bad_manifest.extend(b"CAVM");
    bad_manifest.extend(1u32.to_le_bytes());
    bad_manifest.extend([grid.supersample, 0, 0, 0]);
    bad_manifest.extend((cav_core::voxel::region::MAX_MANIFEST_REGIONS as u32 + 1).to_le_bytes());
    let (refused, peak) = peak_during(|| cav_core::voxel::region::Manifest::decode(&bad_manifest));
    assert!(refused.is_err());
    assert!(peak < 4096, "{peak} bytes reserved for a refused manifest");
}

/// Streams `stress-1e10` for a camera 300 m east of the array, held to `caps`, until nothing is
/// queued; returns the bytes resident at the end and the most live during it.
fn stream(caps: cav_engine::world::Caps) -> (usize, usize) {
    use cav_engine::world::{MAX_BUILDS_PER_POLL, Streaming};
    use cav_sim::{DrawStyle, NamedView, PaneContent, Projection, SceneSpec, ViewSpec};
    let mut spec = cav_sim::dev::stress_1e10();
    spec.world.as_mut().unwrap().lod.error_px = 32.0;
    let mut view =
        ViewSpec::framing(&SceneSpec::room(), NamedView::Top, Projection::Perspective, DrawStyle::Shaded);
    view.target = [300.0, 0.0, 0.0];
    view.distance = 4.0;
    let (bytes, peak) = peak_during(|| {
        let mut streaming = Streaming::with_caps(caps);
        streaming.refresh(&spec, &[view], &[PaneContent::Scene]);
        while streaming.pending() > 0 {
            streaming.step(MAX_BUILDS_PER_POLL, f64::INFINITY);
        }
        streaming.bytes()
    });
    (bytes, peak)
}

#[test]
fn slow_streaming_memory_is_bounded() {
    // W5: what streaming holds live is its resident chunks and bricks, within the bytes cap, and
    // a working set (the wanted map and queue, one batch being made) of at most 2 MiB more.
    use cav_engine::world::{Caps, MAX_RESIDENT};
    let cap = 1 << 20;
    let (held, peak) = stream(Caps { resident: MAX_RESIDENT, bytes: cap });
    let (whole, whole_peak) = stream(Caps::default());
    eprintln!("capped at {cap}: {held} resident, {peak} peak; uncapped: {whole} resident, {whole_peak} peak");
    assert!(held <= cap && held > cap / 2, "{held}");
    assert!(peak <= cap + (2 << 20), "{peak} bytes live at most under a cap of {cap}");
    // Control: the scene wants several times the cap, and without it streaming holds that.
    assert!(whole > 4 * cap && whole_peak > cap + (2 << 20), "{whole} {whole_peak}");
}

#[test]
fn slow_the_world_store_is_bounded() {
    // E9 (`docs/slices/S25.md`): what the world store keeps is counted and held to its cap, and
    // the count is true: once a read's own working set has gone, what is left live is the store's
    // bytes and little more. `town`'s first tower read at 1e-2, 1e-4 and 1e-6 rad, then 64 edits
    // (each a building moved) read at 1e-2, through a store of the native cap; then the three
    // tolerances and 8 edits through a quarter of it. `town`'s trees alone are more than the cap
    // (about 5,400 of 100 kB), so the trees are dropped and the reads kept.
    use cav_sim::world::store::{MAX_WORLD_STORE_BYTES, WorldStore};
    use cav_sim::world::{PieceKind, read_world_in};
    let mut town = cav_sim::dev::town();
    town.array.towers.truncate(1);
    let read = |store: &WorldStore, spec: &cav_sim::SceneSpec| {
        let readers = cav_sim::read::Readers::new(spec);
        let ((), peak) =
            peak_during(|| drop(read_world_in(store, spec, &readers, &[0.0], &|| false).unwrap().unwrap()));
        peak
    };
    for (cap, edits) in [(MAX_WORLD_STORE_BYTES, 64), (MAX_WORLD_STORE_BYTES / 4, 8)] {
        let before = cav_memtest::live();
        let store = WorldStore::new(cap);
        let mut most = 0;
        let mut check = |what: &str, peak: usize| {
            let held = store.held();
            let live = cav_memtest::live().saturating_sub(before);
            most = most.max(peak);
            eprintln!(
                "cap {} MiB, {what}: {held:?}, {} MiB live, read's peak {} MiB",
                cap >> 20,
                live >> 20,
                peak >> 20
            );
            assert!(held.bytes <= cap, "{} bytes held under a cap of {cap}", held.bytes);
            // The count is true: what is live is the store's count and at most 16 MiB more
            // (the allocator's rounding of a few thousand entries, and the store's maps).
            assert!(live <= held.bytes + (16 << 20), "{live} bytes live for {} counted", held.bytes);
            assert!(held.octrees >= 1 && held.towers >= 1, "the reads are kept: {held:?}");
        };
        for tolerance in [1e-2, 1e-4, 1e-6] {
            let mut spec = town.clone();
            spec.world.as_mut().unwrap().read.tolerance = tolerance;
            let peak = read(&store, &spec);
            check(&format!("{tolerance:.0e}"), peak);
        }
        let mut spec = town.clone();
        for edit in 0..edits {
            let world = spec.world.as_mut().unwrap();
            let boxes: Vec<usize> = (0..world.pieces.len())
                .filter(|&n| {
                    matches!(world.pieces[n].kind, PieceKind::Box { .. }) && world.pieces[n].label != "road"
                })
                .collect();
            if let PieceKind::Box { centre, .. } = &mut world.pieces[boxes[edit % boxes.len()]].kind {
                centre[0] += 0.5;
            }
            let peak = read(&store, &spec);
            if edit % 8 == 7 {
                check(&format!("after {} edits", edit + 1), peak);
            }
        }
        check("at the end", 0);
        eprintln!("cap {} MiB: peak heap of a read {} MiB", cap >> 20, most >> 20);
        drop(store);
    }
    // Control: town's trees alone are more than the cap, so the cap is what holds the store.
    let all = WorldStore::new(usize::MAX);
    let _ = read(&all, &town);
    assert!(all.held().bytes > MAX_WORLD_STORE_BYTES, "{:?}", all.held());
}
