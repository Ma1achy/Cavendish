//! Zero-allocation and bounded-cache proofs for `TASK-S25-46` (`WL-M1`, `WL-M4`), measured under
//! [`cav_memtest::Counting`]; nextest runs each test in a process of its own.

use std::sync::Arc;

use cav_core::Vec3;
use cav_core::voxel::world::{CHUNK_CELLS, ChunkCells, ChunkKey};
use cav_memtest::{Counting, peak_during};
use cav_render::scene::{
    MAX_BODY_MESH_CACHE_BYTES, MAX_BODY_MESH_CACHE_ENTRIES, body_mesh_cache_stats, clear_body_mesh_cache,
    drawables_with,
};
use cav_render::world::{Mesh, greedy_mesh_chunk_into, greedy_mesh_into};
use cav_sim::voxel_view::{Colouring, LeafField, Overlay, voxel_frame};
use cav_sim::{DrawStyle, dev};

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Serialises tests in this binary when run under multi-threaded `cargo test` (`cav_memtest`'s
/// `peak_during` counts process-wide allocations across all threads).
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn pseudo_unit(seed: u64, n: u64) -> f64 {
    let mut z = seed.wrapping_add(n.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

#[test]
fn wl_m1_warm_bitwise_greedy_mesh_allocates_zero_heap_bytes() {
    let _guard = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let make_slice = |seed: u64, fill: f64| -> Vec<u8> {
        (0..CHUNK_CELLS as u64)
            .map(|i| if pseudo_unit(seed, i) < fill { 1 + (pseudo_unit(seed + 7, i) * 4.0) as u8 } else { 0 })
            .collect()
    };
    let dense = make_slice(11, 0.5);
    let east = make_slice(12, 0.4);
    let north = make_slice(13, 0.6);
    let top = make_slice(14, 0.3);

    let spec = dev::town();
    let world = cav_sim::world::World::new(spec.world.as_ref().unwrap());
    let mut chunks = Vec::new();
    for ky in -17..=-14 {
        for kx in 10..=13 {
            let key = ChunkKey::new(kx, ky, 0);
            if let Some(c) = world.chunk(key).unwrap() {
                chunks.push(ChunkCells { key, leaves: c.tree.leaves, palette: c.palette });
            }
        }
    }
    assert!(chunks.len() >= 8);

    // Warm thread-local `MesherScratch` and reserve generous `Mesh` capacity once.
    let mut out =
        Mesh { vertices: Vec::with_capacity(16_384), indices: Vec::with_capacity(24_576), ao: false };
    greedy_mesh_into(&dense, [None, Some(&east), None, Some(&north), None, Some(&top)], 3, &mut out);
    assert!(!out.vertices.is_empty());

    // Warm steady-state calls must allocate literally 0 bytes on the heap (`WL-M1`).
    let (total_quads, peak) = peak_during(|| {
        let mut quads = 0usize;
        for step in 0..64u16 {
            greedy_mesh_into(
                &dense,
                [None, Some(&east), None, Some(&north), None, Some(&top)],
                step,
                &mut out,
            );
            quads += out.vertices.len() / 4;
        }
        for (idx, chunk) in chunks.iter().enumerate() {
            let next = &chunks[(idx + 1) % chunks.len()];
            greedy_mesh_chunk_into(chunk, [None, Some(next), None, None, None, None], idx as u16, &mut out);
            quads += out.vertices.len() / 4;
        }
        quads
    });
    assert!(total_quads > 1_000, "{total_quads}");
    assert_eq!(peak, 0, "warm greedy_mesh_into allocated {peak} bytes on the heap");

    // Control arm: allocating the pre-TASK-S25-46 per-call scratch vectors (`padded` 34^3,
    // `occupied` 34^2 * 8, `exposed` 34^2 * 8, `mask` 1024) allocates > 50 KiB and fails `peak == 0`.
    let (sink, control_peak) = peak_during(|| {
        let padded = std::hint::black_box(vec![0u8; 34 * 34 * 34]);
        let occupied = std::hint::black_box(vec![0u64; 34 * 34]);
        let exposed = std::hint::black_box(vec![0u64; 34 * 34]);
        let mask = std::hint::black_box(vec![0u8; 32 * 32]);
        padded.len() + occupied.len() + exposed.len() + mask.len()
    });
    assert!(sink > 0 && control_peak >= 50_000, "control_peak={control_peak}");
}

#[test]
fn wl_m4_body_mesh_cache_stays_bounded_under_lru_churn() {
    let _guard = SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    clear_body_mesh_cache();
    let scene = dev::sphere();
    let trees: Vec<_> = scene
        .bodies
        .iter()
        .map(|b| b.shape.as_ref().map(|s| Arc::new(s.tree(b.mass, &scene.materials).unwrap())))
        .collect();
    let mut frame = voxel_frame(
        &scene,
        &trees,
        Colouring { field: LeafField::Height, tower: 0 },
        Overlay::default(),
        0.0,
    );

    // Feed more distinct colourings than `MAX_BODY_MESH_CACHE_ENTRIES` and verify strict LRU bounds.
    let churn = MAX_BODY_MESH_CACHE_ENTRIES + 20;
    for step in 0..churn {
        frame.bodies[0].cubes[0].colour = Some([(step & 255) as u8, 40, 90]);
        let d = drawables_with(&scene, DrawStyle::Shaded, None, Vec3::ZERO, 0.0, Some(&frame));
        assert!(!d.triangles.is_empty());
        let stats = body_mesh_cache_stats();
        assert!(stats.entries <= MAX_BODY_MESH_CACHE_ENTRIES, "{stats:?}");
        assert!(stats.bytes <= MAX_BODY_MESH_CACHE_BYTES, "{stats:?}");
    }
    let stats = body_mesh_cache_stats();
    assert_eq!(stats.entries, MAX_BODY_MESH_CACHE_ENTRIES);
    assert_eq!(stats.misses, churn as u64);
    // Control: without the entry cap, all `churn` meshes would stay resident (`churn > entries`).
    assert!(churn > stats.entries);
}
