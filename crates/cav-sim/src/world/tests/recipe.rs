//! Rows K4 and X7 of `docs/slices/S25.md` (TASK-S24-05): generated chunks are the same bytes on any
//! thread count and in any order, neighbours agree on every shared face (cells, materials, fills
//! and vertices, near the origin and at planet-scale `i64` / cube-sphere keys), and the recipe file
//! is strictly checked. Each test states its criterion before its number and has a control arm.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use cav_core::Vec3;
use cav_core::recipe::{Expr, Generator, Layer, Recipe, is_dyadic, sample_coordinate};
use cav_core::voxel::surface::{Side, Surface, TileKey};
use cav_core::voxel::world::{CHUNK_SIDE, Chunk, ChunkCells, ChunkKey, WorldGrid, cell_index};

use crate::world::recipe::RecipeSpec;

/// A noise terrain over 96 m with a hill, a stratum under it and a building: every kind of layer.
const TERRAIN: &str = r#"{
  "version": 1,
  "seed": 20261203,
  "layers": [
    { "Slab": { "material": 2, "lo": [3.0, 3.0, 0.0], "hi": [9.0, 7.0, 4.5] } },
    { "HeightField": { "material": 0, "lo": [-48.0, -48.0], "hi": [48.0, 48.0], "bottom": -12.0,
        "height": { "Add": [ { "Const": 2.0 },
          { "Add": [ { "Value": { "spacing_log2": 5, "amplitude": 6.0 } },
            { "Add": [ { "Value": { "spacing_log2": 2, "amplitude": 1.0, "salt": 1 } },
                       { "Mul": [ { "Const": 0.5 }, { "Sines": { "wavelength": 40.0, "salt": 2 } } ] } ] } ] } ] } } },
    { "HeightField": { "material": 1, "lo": [-48.0, -48.0], "hi": [48.0, 48.0], "bottom": -12.0,
        "height": { "Const": 0.0 } } }
  ]
}"#;

fn recipe() -> RecipeSpec {
    RecipeSpec::from_json(TERRAIN).expect("the recipe parses")
}

/// A region of chunks about the origin: 6 × 6 × 3 at a chunk of 8 m (dyadic grid) or 3.2 m.
fn keys() -> Vec<ChunkKey> {
    let mut keys = Vec::new();
    for z in -1..=1 {
        for y in -3..3 {
            for x in -3..3 {
                keys.push(ChunkKey::new(x, y, z));
            }
        }
    }
    keys.sort();
    keys
}

fn dyadic() -> WorldGrid {
    WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch: 0.25, supersample: 2 }
}

/// A 10 cm grid with supersample 2 (non-dyadic pitch).
fn tenth() -> WorldGrid {
    WorldGrid { origin: Vec3::new(0.0, 0.0, 0.0), pitch: 0.1, supersample: 2 }
}

/// `keys` in an order that depends on `salt`: a sort by a keyed hash.
fn shuffled<T: Copy>(items: &[T], salt: u64) -> Vec<T> {
    let mut tagged: Vec<(u64, T)> =
        items.iter().enumerate().map(|(i, t)| (cav_core::density::hash3(i as i64, 0, 0, salt), *t)).collect();
    tagged.sort_by_key(|(h, _)| *h);
    tagged.into_iter().map(|(_, t)| t).collect()
}

/// Every item made on `threads` threads that pull from a shuffled queue: `make` is given the item
/// and a running count of calls (which a pure generator never reads).
fn on_threads<K: Copy + Ord + Send + Sync, T: Send>(
    threads: usize,
    order: &[K],
    make: &(dyn Fn(K, u64) -> T + Sync),
) -> Vec<(K, T)> {
    let next = AtomicUsize::new(0);
    let calls = AtomicU64::new(0);
    let mut parts: Vec<Vec<(K, T)>> = Vec::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::SeqCst);
                        let Some(key) = order.get(i) else { break };
                        mine.push((*key, make(*key, calls.fetch_add(1, Ordering::SeqCst))));
                    }
                    mine
                })
            })
            .collect();
        parts = handles.into_iter().map(|h| h.join().expect("a worker")).collect();
    });
    let mut all: Vec<(K, T)> = parts.into_iter().flatten().collect();
    all.sort_by_key(|(k, _)| *k);
    all
}

/// A chunk as bytes the way a region file keeps it: its leaves and palette (`ChunkCells`).
fn cells(chunk: Option<Chunk>) -> Option<ChunkCells> {
    chunk.as_ref().map(ChunkCells::of)
}

/// Extracts the `32 × 32` `(count, world_material)` cells on `chunk`'s low face `local[axis] == 0`,
/// in the exact `(a, b)` order of [`Generator::shared_face`].
fn low_face_of_chunk(chunk: Option<&Chunk>, axis: usize) -> Vec<(u8, u8)> {
    let Some(c) = chunk else {
        return vec![(0, 0); (CHUNK_SIDE * CHUNK_SIDE) as usize];
    };
    let (counts, materials) = c.expand();
    let mut out = Vec::with_capacity((CHUNK_SIDE * CHUNK_SIDE) as usize);
    for b in 0..CHUNK_SIDE {
        for a in 0..CHUNK_SIDE {
            let cell = match axis {
                0 => [0, a, b],
                1 => [a, 0, b],
                _ => [a, b, 0],
            };
            let idx = cell_index(cell);
            let count = counts[idx];
            out.push(if count == 0 { (0, 0) } else { (count, materials[idx]) });
        }
    }
    out
}

/// K4. Criterion, written first: the chunks of a 108-chunk region of a noise terrain made on 1, 2
/// and 6 threads, each taking keys from a different shuffle of the region, are equal to a plain
/// sequential run as `ChunkCells` (leaf for leaf, palette for palette), on a dyadic grid and on
/// town's 10 cm grid; at least 40 of the chunks hold matter (the test is not about empty chunks).
/// Controls: a recipe with one seed changed makes different chunks; and a generator that mixes a
/// count of its calls into its seed (so its output depends on the order the threads reached it)
/// differs between two orders of one thread: the comparison can see an order-dependent generator.
#[test]
fn generated_chunks_are_deterministic() {
    let spec = recipe();
    let generator = spec.generator().expect("a valid recipe");
    let all = keys();
    for (name, grid) in [("dyadic", dyadic()), ("0.1 m", tenth())] {
        let reference: Vec<(ChunkKey, Option<ChunkCells>)> =
            all.iter().map(|k| (*k, cells(generator.chunk(&grid, *k).unwrap()))).collect();
        let held = reference.iter().filter(|(_, c)| c.is_some()).count();
        assert!(held >= 40, "{name}: only {held} chunks hold matter");
        for (n, threads) in [1usize, 2, 6].into_iter().enumerate() {
            let order = shuffled(&all, 100 + n as u64);
            let made = on_threads(threads, &order, &|k, _| cells(generator.chunk(&grid, k).unwrap()));
            assert_eq!(made, reference, "{name}: {threads} threads");
        }
        // Control 1: another seed is another world.
        let other = Generator::new(&Recipe { seed: spec.seed + 1, ..spec.recipe() }).unwrap();
        let changed = all
            .iter()
            .filter(|k| {
                cells(other.chunk(&grid, **k).unwrap()) != cells(generator.chunk(&grid, **k).unwrap())
            })
            .count();
        assert!(changed >= 20, "{name}: the other seed changes only {changed} chunks");
        // Control 2: a generator that depends on how many calls came before it.
        let counted = |salt: u64| {
            let order = shuffled(&all, salt);
            on_threads(1, &order, &|k, n| {
                let g = Generator::new(&Recipe { seed: spec.seed ^ n, ..spec.recipe() }).unwrap();
                cells(g.chunk(&grid, k).unwrap())
            })
        };
        assert_ne!(counted(7), counted(8), "{name}: an order-dependent generator went unseen");
    }
    eprintln!("{} chunks, the same on 1, 2 and 6 threads, in shuffled orders", all.len());
}

/// K4 (B1). Criterion, written first: on an off-lattice 10 cm grid (`!is_dyadic`), when chunks and
/// their shared boundary faces are generated apart on 4 threads in independent shuffled orders via
/// `Generator::chunk` and `Generator::shared_face`, every shared face's `32 × 32` `(count,
/// material)` cells and `33 × 33` vertex heights agree bit for bit across:
/// 1. all 252 `(x, y, z)` neighbour pairs of the `6 × 6 × 3` region around the origin (covering
///    negative keys, `Slab`, `HeightField`, three-layer precedence, multiple materials and partial
///    cell fills), and
/// 2. planet-scale `i64` keys around `6.4 × 10⁶` m (`key ≈ ±2,000,000`) plus adjacent chunks from
///    `Surface::CubeSphere` cross-face tile neighbours (`TASK-S24-04`), with no `i64` overflow.
///
/// Control: chunk-local float sample positions (`Generator::chunk_local` /
/// `shared_face_chunk_local`, and `vertex_heights_chunk_local`) mismatch actual `(count, material)`
/// chunk faces as well as vertex heights.
#[test]
fn neighbours_agree_on_shared_faces() {
    let grid = WorldGrid { origin: Vec3::new(3.7, -1.3, 0.05), pitch: 0.1, supersample: 2 };
    assert!(!is_dyadic(&grid));

    // A slab wall placed on a boundary sample coordinate (chunk 2's first x-sample) plus hills and
    // a stratum: global integer indices classify the boundary identically from chunk 1 (`local=32`)
    // and chunk 2 (`local=0`), whereas chunk-local float rounds differently on the wall.
    let wall_x = sample_coordinate(grid.origin.x, grid.pitch, 2 * i64::from(CHUNK_SIDE), 0, grid.supersample);
    let hills_layer = recipe().recipe().layers.remove(1);
    let near_recipe = Recipe {
        seed: recipe().seed,
        layers: vec![
            Layer::Slab { material: 2, lo: [-4.0, -4.0, -2.0], hi: [wall_x, 5.0, 3.3] },
            Layer::HeightField {
                material: 1,
                lo: [-48.0, -48.0],
                hi: [48.0, 48.0],
                bottom: -12.0,
                height: Expr::Const(0.4),
            },
            hills_layer,
        ],
    };
    let generator = Generator::new(&near_recipe).unwrap();

    let all = keys();
    let chunk_order = shuffled(&all, 31);
    let chunks_global = on_threads(4, &chunk_order, &|k, _| generator.chunk(&grid, k).unwrap());
    let chunks_local = on_threads(4, &shuffled(&all, 32), &|k, _| generator.chunk_local(&grid, k).unwrap());

    let mut pairs: Vec<(ChunkKey, ChunkKey, usize)> = Vec::new();
    for &key in &all {
        for axis in 0..3 {
            let mut next = key.to_array();
            next[axis] += 1;
            let next = ChunkKey::new(next[0], next[1], next[2]);
            if all.binary_search(&next).is_ok() {
                pairs.push((key, next, axis));
            }
        }
    }
    assert_eq!(pairs.len(), 90 + 90 + 72);

    let face_jobs: Vec<(ChunkKey, usize)> = pairs.iter().map(|&(k, _, a)| (k, a)).collect();
    let faces_global =
        on_threads(4, &shuffled(&face_jobs, 41), &|(k, a), _| generator.shared_face(&grid, k, a).unwrap());
    let faces_local = on_threads(4, &shuffled(&face_jobs, 42), &|(k, a), _| {
        generator.shared_face_chunk_local(&grid, k, a).unwrap()
    });

    fn lookup_chunk(set: &[(ChunkKey, Option<Chunk>)], key: ChunkKey) -> Option<&Chunk> {
        let idx = set.binary_search_by_key(&key, |(k, _)| *k).expect("key present");
        set[idx].1.as_ref()
    }
    type FaceEntry = ((ChunkKey, usize), Vec<(u8, u8)>);
    fn lookup_face(set: &[FaceEntry], key: ChunkKey, axis: usize) -> &[(u8, u8)] {
        let idx = set.binary_search_by_key(&(key, axis), |(ka, _)| *ka).expect("face present");
        &set[idx].1
    }

    let mut seen_materials = [false; 3];
    let mut partial_cells = 0usize;
    let mut full_cells = 0usize;
    let mut local_face_mismatches = 0usize;
    let mut local_mismatched_pairs = 0usize;

    for &(key, next, axis) in &pairs {
        let upper_from_key = lookup_face(&faces_global, key, axis);
        let lower_from_next = low_face_of_chunk(lookup_chunk(&chunks_global, next), axis);
        assert_eq!(upper_from_key, lower_from_next.as_slice(), "{key:?} vs {next:?} on axis {axis}");
        for &(count, mat) in upper_from_key {
            if count > 0 {
                if usize::from(mat) < seen_materials.len() {
                    seen_materials[usize::from(mat)] = true;
                }
                if count < 8 {
                    partial_cells += 1;
                } else {
                    full_cells += 1;
                }
            }
        }

        let local_upper = lookup_face(&faces_local, key, axis);
        let local_lower = low_face_of_chunk(lookup_chunk(&chunks_local, next), axis);
        let bad = local_upper.iter().zip(&local_lower).filter(|(p, q)| p != q).count();
        local_face_mismatches += bad;
        local_mismatched_pairs += usize::from(bad > 0);
    }
    assert_eq!(seen_materials, [true, true, true], "all three materials must appear on shared faces");
    assert!(
        partial_cells > 0 && full_cells > 0,
        "both partial ({partial_cells}) and full ({full_cells}) cells must appear"
    );
    assert!(
        local_face_mismatches > 0 && local_mismatched_pairs > 0,
        "chunk-local float control must mismatch at least one shared chunk face"
    );

    // Also hold the 33 × 33 vertex height lattice on layer 2 (the hills HeightField) across all 252 pairs.
    let v_global = on_threads(4, &shuffled(&all, 51), &|k, _| {
        generator.vertex_heights(2, &grid, k).expect("layer 2 is a height field")
    });
    let v_local = on_threads(4, &shuffled(&all, 52), &|k, _| {
        generator.vertex_heights_chunk_local(2, &grid, k).expect("layer 2 is a height field")
    });
    let n = cav_core::recipe::FACE_VERTICES;
    let v_face = |axis: usize, side: usize, v: &[f64]| -> Vec<u64> {
        match axis {
            0 => (0..n).map(|j| v[j * n + side * (n - 1)].to_bits()).collect(),
            1 => (0..n).map(|i| v[side * (n - 1) * n + i].to_bits()).collect(),
            _ => v.iter().map(|h| h.to_bits()).collect(),
        }
    };
    let mut local_vertex_mismatches = 0usize;
    for &(key, next, axis) in &pairs {
        let a = &v_global[v_global.binary_search_by_key(&key, |(k, _)| *k).unwrap()].1;
        let b = &v_global[v_global.binary_search_by_key(&next, |(k, _)| *k).unwrap()].1;
        assert_eq!(v_face(axis, 1, a), v_face(axis, 0, b), "vertex face {key:?} vs {next:?}");
        let la = &v_local[v_local.binary_search_by_key(&key, |(k, _)| *k).unwrap()].1;
        let lb = &v_local[v_local.binary_search_by_key(&next, |(k, _)| *k).unwrap()].1;
        local_vertex_mismatches +=
            v_face(axis, 1, la).iter().zip(&v_face(axis, 0, lb)).filter(|(p, q)| p != q).count();
    }
    assert!(local_vertex_mismatches > 0);

    // Planet-scale `i64` keys (~6.4 × 10⁶ m) and `Surface::CubeSphere` cross-face tile neighbours.
    let planet_base = ChunkKey::new(2_000_001, -2_000_003, 2_000_001);
    let p_lo = grid.chunk_box(planet_base).lo;
    let boundary_sample = |origin: f64, chunk_idx: i64| {
        sample_coordinate(origin, grid.pitch, chunk_idx * i64::from(CHUNK_SIDE), 0, grid.supersample)
    };
    let planet_recipe = Recipe {
        seed: 99,
        layers: vec![
            Layer::Slab {
                material: 2,
                lo: [p_lo.x - 10.0, p_lo.y - 10.0, p_lo.z - 10.0],
                hi: [
                    boundary_sample(grid.origin.x, planet_base.x + 1),
                    boundary_sample(grid.origin.y, planet_base.y + 1),
                    boundary_sample(grid.origin.z, planet_base.z + 1),
                ],
            },
            Layer::Slab {
                material: 1,
                lo: [p_lo.x - 10.0, p_lo.y - 10.0, p_lo.z - 10.0],
                hi: [boundary_sample(grid.origin.x, planet_base.x + 2), p_lo.y + 10.0, p_lo.z + 5.0],
            },
            Layer::HeightField {
                material: 0,
                lo: [p_lo.x - 20.0, p_lo.y - 20.0],
                hi: [p_lo.x + 20.0, p_lo.y + 20.0],
                bottom: p_lo.z - 20.0,
                height: Expr::Add(
                    Box::new(Expr::Const(p_lo.z + 2.5)),
                    Box::new(Expr::Value { spacing_log2: 1, amplitude: 2.0, salt: 3 }),
                ),
            },
        ],
    };
    let pg = Generator::new(&planet_recipe).unwrap();
    let mut planet_keys: Vec<ChunkKey> = (0..2)
        .flat_map(|dz| {
            (0..2).flat_map(move |dy| {
                (0..3)
                    .map(move |dx| ChunkKey::new(planet_base.x + dx, planet_base.y + dy, planet_base.z + dz))
            })
        })
        .collect();

    // Add chunks from a `Surface::CubeSphere` tile on face 0's `+u` edge and its neighbour across the seam.
    let level = 20u8;
    let last = (1u32 << level) - 1;
    let edge_tile = TileKey::new(0, level, last, 1u32 << (level - 1)).unwrap();
    let across_tile = Surface::CubeSphere.neighbour(edge_tile, Side::PlusU).unwrap();
    assert_ne!(edge_tile.face(), across_tile.face());
    let shell = 1_048_576i64;
    let mut seam_chunks = Surface::CubeSphere.chunks_under(edge_tile, shell..=shell, 1024).unwrap();
    seam_chunks.extend(Surface::CubeSphere.chunks_under(across_tile, shell..=shell, 1024).unwrap());
    planet_keys.extend(seam_chunks);
    planet_keys.sort();
    planet_keys.dedup();

    let p_chunks = on_threads(4, &shuffled(&planet_keys, 61), &|k, _| pg.chunk(&grid, k).unwrap());
    let mut planet_pairs = 0usize;
    let mut planet_local_bad = 0usize;
    for &k in &planet_keys {
        for axis in 0..3 {
            let mut next = k.to_array();
            next[axis] += 1;
            let next = ChunkKey::new(next[0], next[1], next[2]);
            if let Ok(idx) = p_chunks.binary_search_by_key(&next, |(ck, _)| *ck) {
                planet_pairs += 1;
                let upper = pg.shared_face(&grid, k, axis).unwrap();
                let lower = low_face_of_chunk(p_chunks[idx].1.as_ref(), axis);
                assert_eq!(upper, lower, "planet face mismatch at {k:?} vs {next:?} axis {axis}");
                let lu = pg.shared_face_chunk_local(&grid, k, axis).unwrap();
                let ll = low_face_of_chunk(pg.chunk_local(&grid, next).unwrap().as_ref(), axis);
                planet_local_bad += lu.iter().zip(&ll).filter(|(p, q)| p != q).count();
            }
        }
    }
    assert!(planet_pairs >= 12, "tested {planet_pairs} planet/cube-sphere neighbour pairs");
    assert!(planet_local_bad > 0, "planet chunk-local control must mismatch");

    eprintln!(
        "{} near pairs + {planet_pairs} planet/seam pairs: all shared faces & vertices bit-equal; \
         chunk-local control mismatched {local_face_mismatches} near cells ({local_mismatched_pairs} pairs), \
         {planet_local_bad} planet cells, {local_vertex_mismatches} vertices",
        pairs.len()
    );
}

/// K4. Criterion, written first: on a dyadic grid a chunk is a function of its place in the world
/// only: the chunk `key` of the grid with origin `O` is, as `ChunkCells` with the key set aside,
/// the chunk `key − m` of the grid with origin `O + m × 8 m`, for shifts `m` of chunks in x, y and
/// z. Control: the same recipe shifted by one cell (not a whole chunk) is different chunks.
#[test]
fn a_chunk_is_the_same_wherever_the_grid_starts() {
    let generator = recipe().generator().unwrap();
    let grid = dyadic();
    let side = grid.chunk_side();
    let bare = |c: Option<Chunk>| c.map(|c| (c.tree.leaves.clone(), c.palette.clone()));
    let mut held = 0;
    for key in keys().into_iter().step_by(5) {
        for m in [[1i64, 0, 0], [0, -2, 0], [0, 0, 1], [3, 3, -1]] {
            let shifted = WorldGrid {
                origin: grid.origin + Vec3::new(m[0] as f64, m[1] as f64, m[2] as f64) * side,
                ..grid
            };
            let there = ChunkKey::new(key.x - m[0], key.y - m[1], key.z - m[2]);
            let (a, b) =
                (bare(generator.chunk(&grid, key).unwrap()), bare(generator.chunk(&shifted, there).unwrap()));
            assert_eq!(a, b, "{key:?} shifted by {m:?}");
            held += usize::from(a.is_some());
        }
    }
    assert!(held >= 10);
    // Control: a shift of one cell (0.25 m) is another world.
    let off = WorldGrid { origin: grid.origin + Vec3::new(0.25, 0.0, 0.0), ..grid };
    let differs = keys()
        .iter()
        .any(|k| bare(generator.chunk(&grid, *k).unwrap()) != bare(generator.chunk(&off, *k).unwrap()));
    assert!(differs);
}

/// X7 & B4. Criterion, written first: a recipe file is read, checked and made into a generator when
/// it is within the bounds; a 65th layer, an expression nested 17 deep, a wrong version, unknown or
/// misspelt fields on `RecipeSpec`, `LayerSpec` (`Slab`, `HeightField`) and `ExprSpec` (`Value`,
/// `Sines` — including `"saltt"` beside `#[serde(default)]`), and a layer whose underside is above
/// its surface are each refused; and valid JSON round-trips to the same recipe and hash. Control:
/// the bounded recipe itself loads.
#[test]
fn a_recipe_file_is_checked() {
    let good = recipe();
    good.validate().unwrap();
    assert_eq!(RecipeSpec::from_json(&good.to_json()).unwrap(), good);
    assert_eq!(RecipeSpec::from_json(&good.to_json()).unwrap().recipe().hash(), good.recipe().hash());

    let mut many = good.clone();
    many.layers = vec![many.layers[0].clone(); cav_core::recipe::MAX_RECIPE_LAYERS + 1];
    assert!(many.validate().unwrap_err().0.contains("layers"));

    let mut deep = crate::world::recipe::ExprSpec::Const(1.0);
    for _ in 0..cav_core::recipe::MAX_EXPRESSION_DEPTH {
        deep = crate::world::recipe::ExprSpec::Abs(Box::new(deep));
    }
    let mut too_deep = good.clone();
    too_deep.layers[1] = crate::world::recipe::LayerSpec::HeightField {
        material: 0,
        lo: [0.0, 0.0],
        hi: [1.0, 1.0],
        bottom: -100.0,
        height: deep,
    };
    assert!(too_deep.validate().unwrap_err().0.contains("nests deeper"));

    let mut old = good.clone();
    old.version = 0;
    assert!(old.validate().unwrap_err().0.contains("version"));

    // B4: `deny_unknown_fields` on `RecipeSpec`, `LayerSpec` and `ExprSpec` variants.
    assert!(RecipeSpec::from_json(&TERRAIN.replace("\"seed\"", "\"sede\"")).is_err());
    assert!(
        RecipeSpec::from_json(&TERRAIN.replace("\"version\": 1,", "\"version\": 1, \"extra\": 1,")).is_err()
    );
    assert!(
        RecipeSpec::from_json(&TERRAIN.replace("\"material\": 2,", "\"material\": 2, \"bogus\": 1,"))
            .is_err(),
        "unknown field inside LayerSpec::Slab must be refused"
    );
    assert!(
        RecipeSpec::from_json(&TERRAIN.replace("\"bottom\": -12.0,", "\"bottom\": -12.0, \"bogus\": 1,"))
            .is_err(),
        "unknown field inside LayerSpec::HeightField must be refused"
    );
    assert!(
        RecipeSpec::from_json(&TERRAIN.replace("\"salt\": 1", "\"saltt\": 1")).is_err(),
        "misspelt salt inside ExprSpec::Value must be refused"
    );
    assert!(
        RecipeSpec::from_json(&TERRAIN.replace("\"salt\": 2", "\"saltt\": 2")).is_err(),
        "misspelt salt inside ExprSpec::Sines must be refused"
    );

    let mut buried = good;
    if let crate::world::recipe::LayerSpec::HeightField { bottom, .. } = &mut buried.layers[1] {
        *bottom = 50.0;
    }
    assert!(buried.validate().unwrap_err().0.contains("bottom"));
}

/// K4 (recorded, not gated): how fast chunks are made. Release only (`cargo test --release -p
/// cav-sim -- --ignored recipe_generation_speed --nocapture`). The noise terrain of [`TERRAIN`] on
/// the dyadic grid: nanoseconds per column of 32 cells (a chunk has 32 × 32 columns, and a chunk
/// through the same height field reads one surface a column), and chunks per second on one thread
/// and on 6. Criterion, written first: it runs, every chunk made is not empty (a surface chunk).
#[test]
#[ignore = "a measurement, in release"]
fn recipe_generation_speed() {
    let generator = recipe().generator().unwrap();
    let grid = dyadic();
    // The surface chunks only: z = 0 (heights -4 to 12 m, chunk 8 m: z in -1..=1 holds the surface).
    let surface: Vec<ChunkKey> = (-6..6).flat_map(|y| (-6..6).map(move |x| ChunkKey::new(x, y, 0))).collect();
    let time = |threads: usize| {
        let start = std::time::Instant::now();
        let order = shuffled(&surface, 3);
        let made = on_threads(threads, &order, &|k, _| generator.chunk(&grid, k).unwrap().is_some());
        assert!(made.iter().filter(|(_, held)| *held).count() >= 100);
        start.elapsed().as_secs_f64()
    };
    for threads in [1usize, 6] {
        let best = (0..3).map(|_| time(threads)).fold(f64::INFINITY, f64::min);
        let chunks = surface.len() as f64;
        eprintln!(
            "{threads} thread(s): {:.0} chunks/s, {:.0} ns per column ({} columns a chunk)",
            chunks / best,
            best * 1e9 * threads as f64 / (chunks * 1024.0),
            32 * 32
        );
    }
}

/// A terrain as it was made before TASK-S24-05: the hills through the platform's `sin`. Only the
/// height differs from [`cav_core::voxel::world::Terrain`]; its `cover` is the new one's, which is
/// conservative for both (they differ by rounding, far inside its slack).
struct OldTerrain(cav_core::voxel::world::Terrain);

impl OldTerrain {
    fn height(&self, x: f64, y: f64) -> f64 {
        let t = &self.0;
        let mut sum = 0.0;
        for (o, weight) in [1.0 / 1.75, 0.5 / 1.75, 0.25 / 1.75].iter().enumerate() {
            let k = std::f64::consts::TAU * f64::from(1u32 << o) / t.wavelength;
            let (px, py) = (
                cav_core::recipe::unit_from(t.seed, 2 * o as u64),
                cav_core::recipe::unit_from(t.seed, 2 * o as u64 + 1),
            );
            sum += weight
                * (k * x + std::f64::consts::TAU * px).sin()
                * (k * y + std::f64::consts::TAU * py).sin();
        }
        t.level + t.relief * sum
    }
}

impl cav_core::voxel::world::Solid for OldTerrain {
    fn bounds(&self) -> cav_core::voxel::Aabb {
        self.0.bounds()
    }
    fn contains(&self, p: Vec3) -> bool {
        let t = &self.0;
        p.x >= t.lo[0]
            && p.x <= t.hi[0]
            && p.y >= t.lo[1]
            && p.y <= t.hi[1]
            && p.z >= t.bottom
            && p.z <= self.height(p.x, p.y)
    }
    fn cover(&self, b: &cav_core::voxel::Aabb) -> cav_core::voxel::Cover {
        self.0.cover(b)
    }
}

/// K4 & M1, "`town`'s terrain as a recipe layer reads within its ledger of S5's". Criterion,
/// written first: over all 8,192 chunks of `town`'s full `[-100, 100]` m footprint (`x, y ∈
/// -32..32`, `z ∈ -1..=0`) at `town`'s actual `pitch: 0.1`, `supersample: 1`, chunks generated via
/// `Generator::new(&Recipe::of_terrain(&t, 0))` differ from S5's platform-sine `voxelise_chunk` in
/// at most 1 cell in 10⁵, each by at most 1 sample, keeping any phase shift at `1.6 δm / R³` rad
/// far below `town`'s `1e-2` rad tolerance. Control: raising the surface by 1 mm moves far more.
#[test]
fn town_s_terrain_moves_by_rounding_only() {
    use cav_core::voxel::world::{Piece, voxelise_chunk};
    let t = cav_core::voxel::world::Terrain {
        lo: [-100.0, -100.0],
        hi: [100.0, 100.0],
        bottom: -1.55,
        level: -0.3,
        relief: 0.25,
        wavelength: 60.0,
        seed: 1,
        frame: [0.0; 2],
    };
    let old = OldTerrain(t);
    let generator = Generator::new(&Recipe::of_terrain(&t, 0)).unwrap();
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.1, supersample: 1 };
    let (mut cells, mut differing, mut chunks_differing, mut nearest) = (0u64, 0u64, 0u64, f64::INFINITY);
    let mut moved_samples = 0u64;
    for z in -1..=0 {
        for y in -32..32 {
            for x in -32..32 {
                let key = ChunkKey::new(x, y, z);
                let new = generator.chunk(&grid, key).unwrap();
                let was = voxelise_chunk(&[Piece { solid: &old, material: 0 }], &grid, key).unwrap();
                let expand = |c: &Option<Chunk>| c.as_ref().map(|c| c.expand().0);
                let (a, b) = (expand(&new), expand(&was));
                cells += u64::from(a.is_some()) * 32768;
                if a != b {
                    chunks_differing += 1;
                    let (a, b) = (a.unwrap_or_else(|| vec![0; 32768]), b.unwrap_or_else(|| vec![0; 32768]));
                    for (i, (p, q)) in a.iter().zip(&b).enumerate() {
                        if p != q {
                            differing += 1;
                            moved_samples += u64::from(p.abs_diff(*q));
                            let cell = [(i % 32) as f64, (i / 32 % 32) as f64, (i / 1024) as f64];
                            let at = [
                                (x as f64 * 32.0 + cell[0]) * 0.1,
                                (y as f64 * 32.0 + cell[1]) * 0.1,
                                (z as f64 * 32.0 + cell[2]) * 0.1,
                            ];
                            nearest = nearest.min((at[0] * at[0] + at[1] * at[1] + at[2] * at[2]).sqrt());
                        }
                    }
                }
            }
        }
    }
    assert!(cells > 100_000_000, "full town footprint has {cells} occupied-chunk cells");
    let mass_moved = moved_samples as f64 * grid.sample_volume() * 1800.0;
    let phase = 1.6 * mass_moved / nearest.max(1.0).powi(3);
    eprintln!(
        "town ground, 8192 chunks (supersample 1): {differing} of {cells} cells differ ({chunks_differing} chunks), \
         {moved_samples} samples moved, ≤ {mass_moved:.3e} kg (at 1800 kg/m³), nearest differing cell {nearest:.1} m: \
         ≤ {phase:.2e} rad"
    );
    assert!(differing as f64 <= 1e-5 * cells as f64, "{differing} of {cells}");
    assert!(moved_samples <= differing, "a cell moved by more than one sample");
    assert!(phase < 1e-2, "{phase}");
    // Control: a surface 1 mm higher moves far more.
    let raised = cav_core::voxel::world::Terrain { level: t.level + 1e-3, ..t };
    let raised_gen = Generator::new(&Recipe::of_terrain(&raised, 0)).unwrap();
    let mut moved = 0usize;
    for y in -4..4 {
        for x in -4..4 {
            let key = ChunkKey::new(x, y, -1);
            let a = generator.chunk(&grid, key).unwrap().map(|c| c.expand().0).unwrap_or_default();
            let b = raised_gen.chunk(&grid, key).unwrap().map(|c| c.expand().0).unwrap_or_default();
            moved += a.iter().zip(&b).filter(|(p, q)| p != q).count();
        }
    }
    assert!(moved > 32, "the 1 mm control moved only {moved} cells");
}

#[test]
fn seamless_360_radial_and_coastal_heightfields_have_no_cliff_walls() {
    use crate::world::recipe::{ExprSpec, LayerSpec};

    // 1. Alpine valley: meadow in centre -> rolling foothills -> towering peaks -> smooth outer fade.
    let meadow = ExprSpec::Add(
        Box::new(ExprSpec::Const(2.0)),
        Box::new(ExprSpec::Value { spacing_log2: 4, amplitude: 0.6, salt: 1 }),
    );
    let foothills = ExprSpec::Add(
        Box::new(ExprSpec::Const(18.0)),
        Box::new(ExprSpec::Mul(
            Box::new(ExprSpec::Const(8.0)),
            Box::new(ExprSpec::Sines { wavelength: 80.0, salt: 2 }),
        )),
    );
    let ridged_peaks = ExprSpec::Add(
        Box::new(ExprSpec::Const(95.0)),
        Box::new(ExprSpec::Mul(
            Box::new(ExprSpec::Const(35.0)),
            Box::new(ExprSpec::Add(
                Box::new(ExprSpec::Const(1.0)),
                Box::new(ExprSpec::Mul(
                    Box::new(ExprSpec::Const(-1.0)),
                    Box::new(ExprSpec::Abs(Box::new(ExprSpec::Value {
                        spacing_log2: 5,
                        amplitude: 1.0,
                        salt: 3,
                    }))),
                )),
            )),
        )),
    );
    let r_domain = ExprSpec::Radial { cx: 0.0, cy: 0.0, rx: 500.0, ry: 500.0 };
    let foothill_blend = ExprSpec::Smoothstep { edge0: 0.20, edge1: 0.45, x: Box::new(r_domain.clone()) };
    let peak_blend = ExprSpec::Smoothstep { edge0: 0.48, edge1: 0.72, x: Box::new(r_domain.clone()) };
    let outer_fade = ExprSpec::Smoothstep { edge0: 0.96, edge1: 0.76, x: Box::new(r_domain) };

    let valley_to_foothills =
        ExprSpec::Mix { a: Box::new(meadow), b: Box::new(foothills), t: Box::new(foothill_blend) };
    let with_peaks = ExprSpec::Mix {
        a: Box::new(valley_to_foothills),
        b: Box::new(ridged_peaks),
        t: Box::new(peak_blend),
    };
    let alpine = ExprSpec::Mix {
        a: Box::new(ExprSpec::Const(0.0)),
        b: Box::new(ExprSpec::Clamp { lo: 0.0, hi: 160.0, x: Box::new(with_peaks) }),
        t: Box::new(outer_fade),
    };

    let alpine_spec = RecipeSpec {
        version: cav_core::recipe::RECIPE_VERSION,
        seed: 777,
        layers: vec![LayerSpec::HeightField {
            material: 0,
            lo: [-500.0, -500.0],
            hi: [500.0, 500.0],
            bottom: -10.0,
            height: alpine.clone(),
        }],
    };
    alpine_spec.validate().expect("valid alpine recipe");
    let core_expr: Expr = (&alpine).into();
    let slope_bound = core_expr.slope();

    // Sample 360 degrees at multiple radii: smooth azimuthal continuity, zero rectangular cliff walls.
    let mut saw_meadow = false;
    let mut saw_peak = false;
    for r in [40.0, 140.0, 260.0, 360.0, 440.0, 490.0] {
        let mut prev_h: Option<f64> = None;
        let arc_step = 2.0 * std::f64::consts::PI * r / 360.0;
        for deg in 0..=360 {
            let rad = (deg as f64).to_radians();
            let (x, y) = (r * rad.cos(), r * rad.sin());
            let h = core_expr.eval(x, y, alpine_spec.seed);
            if r < 60.0 && h < 4.0 {
                saw_meadow = true;
            }
            if r > 320.0 && r < 400.0 && h > 50.0 {
                saw_peak = true;
            }
            if r >= 488.0 {
                assert!(
                    h.abs() < 1e-9,
                    "outer perimeter at r={r}, deg={deg} must fade smoothly to 0, got {h}"
                );
            }
            if let Some(ph) = prev_h {
                assert!(
                    (h - ph).abs() <= slope_bound * arc_step + 1e-6,
                    "azimuthal cliff jump at r={r}, deg={deg}: {} vs bound {}",
                    (h - ph).abs(),
                    slope_bound * arc_step
                );
            }
            prev_h = Some(h);
        }
    }
    assert!(saw_meadow && saw_peak, "alpine valley must span meadow and peaks");

    // 2. Greek seaside coastal terrain: sea -> harbour -> terraced hillside -> rocky headland -> outer fade.
    let sea_to_hill = ExprSpec::Smoothstep {
        edge0: 0.15,
        edge1: 0.85,
        x: Box::new(ExprSpec::Ramp { x0: -250.0, y0: -250.0, x1: 250.0, y1: 250.0 }),
    };
    let headland = ExprSpec::Gaussian { cx: 140.0, cy: 110.0, sx: 65.0, sy: 55.0 };
    let island_fade = ExprSpec::Smoothstep {
        edge0: 0.98,
        edge1: 0.72,
        x: Box::new(ExprSpec::Radial { cx: 0.0, cy: 0.0, rx: 350.0, ry: 350.0 }),
    };
    let coastal = ExprSpec::Mix {
        a: Box::new(ExprSpec::Const(-4.0)),
        b: Box::new(ExprSpec::Add(
            Box::new(ExprSpec::Mul(Box::new(ExprSpec::Const(45.0)), Box::new(sea_to_hill))),
            Box::new(ExprSpec::Mul(Box::new(ExprSpec::Const(28.0)), Box::new(headland))),
        )),
        t: Box::new(island_fade),
    };
    let coastal_spec = RecipeSpec {
        version: cav_core::recipe::RECIPE_VERSION,
        seed: 888,
        layers: vec![LayerSpec::HeightField {
            material: 0,
            lo: [-350.0, -350.0],
            hi: [350.0, 350.0],
            bottom: -12.0,
            height: coastal.clone(),
        }],
    };
    coastal_spec.validate().expect("valid coastal recipe");
    let coastal_core: Expr = (&coastal).into();
    assert!(coastal_core.eval(-200.0, -200.0, 888) < 0.0, "harbour/sea stays below 0 m");
    assert!(coastal_core.eval(140.0, 110.0, 888) > 25.0, "headland rises above hillside");
    for deg in 0..360 {
        let rad = (deg as f64).to_radians();
        let h = coastal_core.eval(348.0 * rad.cos(), 348.0 * rad.sin(), 888);
        assert!(
            (h - (-4.0)).abs() < 1e-9,
            "coastal perimeter at deg={deg} must fade to seabed (-4 m), got {h}"
        );
    }
}

#[test]
fn forest_generates_deterministically_across_all_species_and_sizes_respecting_bounds() {
    use crate::world::recipe::{ExprSpec, ForestSpeciesSpec, LayerSpec, TreeSize, TreeSpecies};
    use cav_core::recipe::{ALL_TREE_SIZES, ALL_TREE_SPECIES};
    use cav_core::voxel::world::Solid;

    let grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.5, supersample: 1 };
    let all_species = [
        TreeSpecies::Oak,
        TreeSpecies::NorwaySpruce,
        TreeSpecies::MediterraneanCypress,
        TreeSpecies::Olive,
        TreeSpecies::WeepingWillow,
        TreeSpecies::Birch,
        TreeSpecies::ScotsPine,
    ];
    let all_sizes = [TreeSize::Sapling, TreeSize::Medium, TreeSize::OldGrowth];
    assert_eq!(all_species.len(), ALL_TREE_SPECIES.len());
    assert_eq!(all_sizes.len(), ALL_TREE_SIZES.len());

    // 1. Every species x size generates both bark and foliage materials cleanly.
    for sp in all_species {
        for sz in all_sizes {
            let spec = RecipeSpec {
                version: cav_core::recipe::RECIPE_VERSION,
                seed: 4242,
                layers: vec![
                    LayerSpec::Forest {
                        bark_material: 1,
                        foliage_material: 2,
                        foliage_shade_material: None,
                        foliage_tip_material: None,
                        lo: [-16.0, -16.0],
                        hi: [16.0, 16.0],
                        surface: ExprSpec::Const(0.0),
                        surface_layer: None,
                        density_per_ha: 900.0,
                        min_elevation: -5.0,
                        max_elevation: 10.0,
                        max_slope: 1.0,
                        size_weights: [1.0, 1.0, 1.0],
                        species: vec![ForestSpeciesSpec { species: sp, size: Some(sz), weight: 1.0 }],
                        salt: 3,
                    },
                    LayerSpec::Slab { material: 0, lo: [-20.0, -20.0, -2.0], hi: [20.0, 20.0, 0.0] },
                ],
            };
            let generator = spec.generator().unwrap_or_else(|e| panic!("{sp:?}/{sz:?}: {e}"));
            let (mut bark, mut foliage) = (0usize, 0usize);
            for z in 0..=1 {
                if let Some(chunk) = generator.chunk(&grid, ChunkKey::new(0, 0, z)).unwrap() {
                    let (c, m) = chunk.expand();
                    for (&cnt, &mat) in c.iter().zip(&m) {
                        if cnt > 0 {
                            if mat == 1 {
                                bark += 1;
                            } else if mat == 2 {
                                foliage += 1;
                            }
                        }
                    }
                }
            }
            assert!(bark > 0 && foliage > 0, "{sp:?}/{sz:?}: bark={bark}, foliage={foliage}");
        }
    }

    // 2. Multi-species mixed forest on rolling terrain (with salt != 0): thread/order determinism
    // AND surface seed parity with the underlying HeightField (no floating/sunken trunks).
    let surface = ExprSpec::Add(
        Box::new(ExprSpec::Const(2.0)),
        Box::new(ExprSpec::Add(
            Box::new(ExprSpec::Value { spacing_log2: 4, amplitude: 2.5, salt: 9 }),
            Box::new(ExprSpec::Mul(
                Box::new(ExprSpec::Const(1.2)),
                Box::new(ExprSpec::Sines { wavelength: 24.0, salt: 3 }),
            )),
        )),
    );
    let mixed = RecipeSpec {
        version: cav_core::recipe::RECIPE_VERSION,
        seed: 9001,
        layers: vec![
            LayerSpec::Forest {
                bark_material: 1,
                foliage_material: 2,
                foliage_shade_material: None,
                foliage_tip_material: None,
                lo: [-32.0, -32.0],
                hi: [32.0, 32.0],
                surface: surface.clone(),
                surface_layer: None,
                density_per_ha: 500.0,
                min_elevation: -2.0,
                max_elevation: 20.0,
                max_slope: 0.8,
                size_weights: [0.25, 0.55, 0.20],
                species: all_species
                    .into_iter()
                    .map(|species| ForestSpeciesSpec { species, size: None, weight: 1.0 })
                    .collect(),
                salt: 11,
            },
            LayerSpec::HeightField {
                material: 0,
                lo: [-32.0, -32.0],
                hi: [32.0, 32.0],
                bottom: -10.0,
                height: surface,
            },
        ],
    };
    let generator = mixed.generator().unwrap();
    // Forest and HeightField must evaluate the exact same terrain surface even when Forest has salt != 0.
    for sample in [-12.3, -1.5, 4.2, 15.7] {
        let h_forest = generator.solids()[0].height(sample, -sample * 0.5).unwrap();
        let h_ground = generator.solids()[1].height(sample, -sample * 0.5).unwrap();
        assert_eq!(h_forest.to_bits(), h_ground.to_bits(), "forest surface diverged from HeightField");
    }
    let trunk_boxes =
        mixed.recipe().layers[0].forest_trunk_boxes([-16.0, -16.0, -10.0], [16.0, 16.0, 40.0], mixed.seed);
    assert!(!trunk_boxes.is_empty(), "expected placed trunks inside [-16, 16]^2");
    for (lo, hi) in &trunk_boxes {
        let (tx, ty) = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]));
        let z_hf = generator.solids()[1].height(tx, ty).unwrap();
        assert!(
            ((lo[2] + 0.35) - z_hf).abs() < 1e-12,
            "trunk base {} diverged from HeightField surface {z_hf}",
            lo[2] + 0.35
        );
        assert!(generator.solids()[0].contains(Vec3::new(tx, ty, z_hf + 0.2)));
        assert!(!generator.solids()[0].contains(Vec3::new(tx, ty, z_hf - 0.5)));
    }
    let mut region: Vec<ChunkKey> = (-1..=0)
        .flat_map(|y| (-1..=0).flat_map(move |x| (0..=1).map(move |z| ChunkKey::new(x, y, z))))
        .collect();
    region.sort();
    let reference: Vec<(ChunkKey, Option<ChunkCells>)> =
        region.iter().map(|k| (*k, cells(generator.chunk(&grid, *k).unwrap()))).collect();
    for (n, threads) in [1usize, 2, 6].into_iter().enumerate() {
        let order = shuffled(&region, 500 + n as u64);
        let made = on_threads(threads, &order, &|k, _| cells(generator.chunk(&grid, k).unwrap()));
        assert_eq!(made, reference, "forest must be bit-identical on {threads} threads");
    }

    // 3. Respects elevation and slope bounds:
    //    - x in [-48, -30]: flat at z = -5.0 m (below min_elevation = -1.0 m) -> 0 voxels
    //    - x in [-26, -12]: flat at z = 0.0 m (valid) -> trees present
    //    - x in [-10, 10]:  steep ramp z = 0 -> 30 m (slope = 1.5 > max_slope = 0.5) -> 0 voxels
    //    - x in [10, 48]:   flat at z = 30.0 m (above max_elevation = 12.0 m) -> 0 voxels
    let low_to_mid = ExprSpec::Mix {
        a: Box::new(ExprSpec::Const(-5.0)),
        b: Box::new(ExprSpec::Const(0.0)),
        t: Box::new(ExprSpec::Ramp { x0: -30.0, y0: 0.0, x1: -28.0, y1: 0.0 }),
    };
    let cliff_surface = ExprSpec::Add(
        Box::new(low_to_mid),
        Box::new(ExprSpec::Mul(
            Box::new(ExprSpec::Const(30.0)),
            Box::new(ExprSpec::Ramp { x0: -10.0, y0: 0.0, x1: 10.0, y1: 0.0 }),
        )),
    );
    let core_cliff: Expr = (&cliff_surface).into();
    let bounded_forest = RecipeSpec {
        version: cav_core::recipe::RECIPE_VERSION,
        seed: 31415,
        layers: vec![LayerSpec::Forest {
            bark_material: 1,
            foliage_material: 2,
            foliage_shade_material: None,
            foliage_tip_material: None,
            lo: [-48.0, -24.0],
            hi: [48.0, 24.0],
            surface: cliff_surface,
            surface_layer: None,
            density_per_ha: 2000.0,
            min_elevation: -1.0,
            max_elevation: 12.0,
            max_slope: 0.5,
            size_weights: [1.0, 0.0, 0.0],
            species: vec![ForestSpeciesSpec {
                species: TreeSpecies::Oak,
                size: Some(TreeSize::Sapling),
                weight: 1.0,
            }],
            salt: 0,
        }],
    };
    let bgen = bounded_forest.generator().unwrap();
    // Valid flat zone x in [-26, -14] (chunk x = -2, [-32, -16]) must have trees.
    let mut flat_voxels = 0usize;
    for y in -1..=0 {
        for z in 0..=1 {
            if let Some(chunk) = bgen.chunk(&grid, ChunkKey::new(-2, y, z)).unwrap() {
                flat_voxels += chunk.expand().0.iter().filter(|&&c| c > 0).count();
            }
        }
    }
    assert!(flat_voxels > 50, "valid flat elevation zone must contain trees");
    // Below min_elevation (chunk x = -3, x in [-48, -32], z = -5 < -1) must have ZERO tree voxels.
    for y in -1..=0 {
        for z in -1..=1 {
            assert!(
                bgen.chunk(&grid, ChunkKey::new(-3, y, z)).unwrap().is_none(),
                "basin below min_elevation at chunk (-3,{y},{z}) must have no trees"
            );
        }
    }
    // Steep ramp (x in [0, 10], slope = 1.5 > 0.5) and high plateau (x >= 10, z = 30 > 12) in chunk x = 0..=2 must have ZERO tree voxels.
    for x in 0..=2 {
        for y in -1..=0 {
            for z in 0..=3 {
                assert!(
                    bgen.chunk(&grid, ChunkKey::new(x, y, z)).unwrap().is_none(),
                    "steep cliff / high plateau at chunk ({x},{y},{z}) must have no trees"
                );
            }
        }
    }
    // Also confirm every placed trunk across [-48, 48] respects elevation and slope bounds.
    let all_trunks = bounded_forest.recipe().layers[0].forest_trunk_boxes(
        [-48.0, -24.0, -20.0],
        [48.0, 24.0, 50.0],
        31415,
    );
    assert!(!all_trunks.is_empty());
    for (lo, hi) in &all_trunks {
        let (tx, ty) = (0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]));
        let z = core_cliff.eval(tx, ty, 31415);
        let dz = core_cliff.eval(tx + 0.5, ty, 31415) - core_cliff.eval(tx - 0.5, ty, 31415);
        assert!(
            (-1.0..=12.0).contains(&z) && dz.abs() <= 0.5,
            "illegal trunk at ({tx}, {ty}, {z}), slope {dz}"
        );
    }

    // 4. Chunk-boundary straddling tree parity: trees crossing x = 0.0 voxelise identically on both sides.
    let seam_grid = WorldGrid { origin: Vec3::ZERO, pitch: 0.25, supersample: 2 };
    let seam_forest = RecipeSpec {
        version: cav_core::recipe::RECIPE_VERSION,
        seed: 777,
        layers: vec![LayerSpec::Forest {
            bark_material: 1,
            foliage_material: 2,
            foliage_shade_material: None,
            foliage_tip_material: None,
            lo: [-12.0, -12.0],
            hi: [12.0, 12.0],
            surface: ExprSpec::Const(0.0),
            surface_layer: None,
            density_per_ha: 1500.0,
            min_elevation: -5.0,
            max_elevation: 10.0,
            max_slope: 1.0,
            size_weights: [0.0, 1.0, 0.0],
            species: vec![ForestSpeciesSpec {
                species: TreeSpecies::Oak,
                size: Some(TreeSize::Medium),
                weight: 1.0,
            }],
            salt: 2,
        }],
    };
    let sgen = seam_forest.generator().unwrap();
    let mut seam_matter_cells = 0usize;
    for y in -1..=0 {
        for z in 0..=2 {
            let left_key = ChunkKey::new(-1, y, z);
            let right_key = ChunkKey::new(0, y, z);
            let upper = sgen.shared_face(&seam_grid, left_key, 0).unwrap();
            let right_chunk = sgen.chunk(&seam_grid, right_key).unwrap();
            let lower = low_face_of_chunk(right_chunk.as_ref(), 0);
            assert_eq!(upper, lower, "straddling tree face mismatch at ({y}, {z})");
            seam_matter_cells += upper.iter().filter(|&&(c, _)| c > 0).count();
        }
    }
    assert!(
        seam_matter_cells > 20,
        "expected straddling tree cells on x=0 chunk seam, got {seam_matter_cells}"
    );
}

#[test]
fn recipe_spec_with_blending_and_forest_round_trips_ron_json_and_schema() {
    use crate::world::recipe::{ExprSpec, ForestSpeciesSpec, LayerSpec, TreeSize, TreeSpecies};
    use crate::{MaterialSpec, SceneSpec};

    let mut scene = crate::dev::world_box();
    let mut world = scene.world.clone().unwrap();
    world.materials.push(MaterialSpec::plain("oak bark", 620.0, "#2a2018"));
    world.materials.push(MaterialSpec::plain("oak foliage", 180.0, "#26943b"));

    let blended_surface = ExprSpec::Mix {
        a: Box::new(ExprSpec::Const(0.5)),
        b: Box::new(ExprSpec::Clamp {
            lo: 0.0,
            hi: 30.0,
            x: Box::new(ExprSpec::Add(
                Box::new(ExprSpec::Mul(
                    Box::new(ExprSpec::Const(12.0)),
                    Box::new(ExprSpec::Gaussian { cx: 0.0, cy: 0.0, sx: 40.0, sy: 40.0 }),
                )),
                Box::new(ExprSpec::Mul(
                    Box::new(ExprSpec::Const(8.0)),
                    Box::new(ExprSpec::Smoothstep {
                        edge0: 0.1,
                        edge1: 0.9,
                        x: Box::new(ExprSpec::Ramp { x0: -40.0, y0: 0.0, x1: 40.0, y1: 0.0 }),
                    }),
                )),
            )),
        }),
        t: Box::new(ExprSpec::Smoothstep {
            edge0: 0.95,
            edge1: 0.65,
            x: Box::new(ExprSpec::Radial { cx: 0.0, cy: 0.0, rx: 60.0, ry: 60.0 }),
        }),
    };

    world.recipe = Some(RecipeSpec {
        version: cav_core::recipe::RECIPE_VERSION,
        seed: 20261215,
        layers: vec![
            LayerSpec::Forest {
                bark_material: 1,
                foliage_material: 2,
                foliage_shade_material: None,
                foliage_tip_material: None,
                lo: [-40.0, -40.0],
                hi: [40.0, 40.0],
                surface: blended_surface.clone(),
                surface_layer: None,
                density_per_ha: 300.0,
                min_elevation: 0.0,
                max_elevation: 25.0,
                max_slope: 0.75,
                size_weights: [0.25, 0.55, 0.20],
                species: vec![
                    ForestSpeciesSpec {
                        species: TreeSpecies::Oak,
                        size: Some(TreeSize::Medium),
                        weight: 0.6,
                    },
                    ForestSpeciesSpec { species: TreeSpecies::Birch, size: None, weight: 0.4 },
                ],
                salt: 4,
            },
            LayerSpec::HeightField {
                material: 0,
                lo: [-60.0, -60.0],
                hi: [60.0, 60.0],
                bottom: -8.0,
                height: blended_surface,
            },
        ],
    });
    scene.world = Some(world);
    scene.validate().expect("scene with blending + forest validates");

    // RON round-trip
    let ron_text = scene.to_ron();
    let ron_back = SceneSpec::from_ron(&ron_text).expect("RON round-trip");
    assert_eq!(ron_back, scene);

    // JSON round-trip
    let rec = scene.world.as_ref().unwrap().recipe.as_ref().unwrap();
    let json_text = rec.to_json();
    let json_back = RecipeSpec::from_json(&json_text).expect("JSON round-trip");
    assert_eq!(&json_back, rec);
    assert_eq!(json_back.recipe().hash(), rec.recipe().hash());

    // Schema units & paths
    assert_eq!(crate::paths::fields_without_a_unit(&SceneSpec::schema()), Vec::<String>::new());
    let forest_ls = crate::paths::ls(&scene, "world.recipe.layers[0].Forest").expect("ls Forest");
    assert!(forest_ls.iter().any(|e| e.name == "density_per_ha"));
    assert!(forest_ls.iter().any(|e| e.name == "species"));
    assert!(crate::paths::schema_at("world.recipe.layers[0].Forest.species[0].species").is_ok());
    assert!(crate::paths::schema_at("world.recipe.layers[1].HeightField.height.Mix.t").is_ok());

    // Material bounds checks on bark_material & foliage_material
    let mut bad_bark = scene.clone();
    if let LayerSpec::Forest { bark_material, .. } =
        &mut bad_bark.world.as_mut().unwrap().recipe.as_mut().unwrap().layers[0]
    {
        *bark_material = 99;
    }
    assert!(bad_bark.validate().unwrap_err().0.contains("bark_material"));

    let mut bad_fol = scene.clone();
    if let LayerSpec::Forest { foliage_material, .. } =
        &mut bad_fol.world.as_mut().unwrap().recipe.as_mut().unwrap().layers[0]
    {
        *foliage_material = 99;
    }
    assert!(bad_fol.validate().unwrap_err().0.contains("foliage_material"));

    // deny_unknown_fields check on Forest
    assert!(RecipeSpec::from_json(&json_text.replace("\"density_per_ha\"", "\"density_bogus\"")).is_err());
}

#[test]
fn expr_spec_multi_noise_and_forest_surface_layer_round_trip() {
    use crate::world::recipe::{ExprSpec, ForestSpeciesSpec, LayerSpec, SplineKnot, TreeSize, TreeSpecies};
    use crate::{MaterialSpec, SceneSpec};

    let terrain_expr = ExprSpec::Add(
        Box::new(ExprSpec::Spline {
            x: Box::new(ExprSpec::Fbm { spacing_log2: 5, octaves: 4, gain: 0.5, amplitude: 1.0, salt: 1 }),
            points: vec![SplineKnot(-2.0, -2.0), SplineKnot(0.0, 4.0), SplineKnot(2.0, 28.0)],
        }),
        Box::new(ExprSpec::Warp {
            spacing_log2: 4,
            octaves: 3,
            displacement_m: 8.0,
            salt: 2,
            inner: Box::new(ExprSpec::Ridged {
                spacing_log2: 4,
                octaves: 3,
                gain: 0.55,
                amplitude: 5.0,
                salt: 3,
            }),
        }),
    );

    let mut scene = crate::dev::world_box();
    let mut world = scene.world.clone().unwrap();
    world.materials.push(MaterialSpec::plain("bark", 620.0, "#3a2818"));
    world.materials.push(MaterialSpec::plain("foliage", 180.0, "#2b7a3d"));
    world.recipe = Some(RecipeSpec {
        version: cav_core::recipe::RECIPE_VERSION,
        seed: 202612,
        layers: vec![
            LayerSpec::HeightField {
                material: 0,
                lo: [-40.0, -40.0],
                hi: [40.0, 40.0],
                bottom: -10.0,
                height: terrain_expr.clone(),
            },
            LayerSpec::Forest {
                bark_material: 1,
                foliage_material: 2,
                foliage_shade_material: None,
                foliage_tip_material: None,
                lo: [-24.0, -24.0],
                hi: [24.0, 24.0],
                surface: ExprSpec::Const(0.0),
                surface_layer: Some(0),
                density_per_ha: 400.0,
                min_elevation: -5.0,
                max_elevation: 60.0,
                max_slope: 3.0,
                size_weights: [0.2, 0.6, 0.2],
                species: vec![ForestSpeciesSpec {
                    species: TreeSpecies::NorwaySpruce,
                    size: Some(TreeSize::Medium),
                    weight: 1.0,
                }],
                salt: 9,
            },
        ],
    });
    scene.world = Some(world);
    scene.validate().expect("multi-noise + surface_layer validates");

    // Verify RON round-trip, JSON round-trip, and omitted `surface` RON parsing when `surface_layer` is set.
    let ron_text = scene.to_ron();
    let ron_back = SceneSpec::from_ron(&ron_text).expect("RON round-trip");
    assert_eq!(ron_back, scene);

    let rec = scene.world.as_ref().unwrap().recipe.as_ref().unwrap();
    let json_back = RecipeSpec::from_json(&rec.to_json()).expect("JSON round-trip");
    assert_eq!(&json_back, rec);

    // Schema units check across all new ExprSpec & SplineKnot fields.
    assert_eq!(crate::paths::fields_without_a_unit(&SceneSpec::schema()), Vec::<String>::new());

    // `surface_layer: Some(0)` resolves to identical recipe bytes and chunks as explicit surface.
    let mut explicit_rec = rec.clone();
    if let LayerSpec::Forest { surface, surface_layer, .. } = &mut explicit_rec.layers[1] {
        *surface = terrain_expr;
        *surface_layer = None;
    }
    assert_eq!(rec.recipe().to_bytes(), explicit_rec.recipe().to_bytes());

    // Invalid `surface_layer` references are refused.
    let mut bad_self = rec.clone();
    if let LayerSpec::Forest { surface_layer, .. } = &mut bad_self.layers[1] {
        *surface_layer = Some(1);
    }
    assert!(bad_self.validate().is_err());

    let mut bad_oob = rec.clone();
    if let LayerSpec::Forest { surface_layer, .. } = &mut bad_oob.layers[1] {
        *surface_layer = Some(99);
    }
    assert!(bad_oob.validate().is_err());
}

#[test]
fn prefabs_smoke_cottage_boathull_cutout_palette_ground_offset_and_chunk_seams() {
    use crate::world::prefab::{
        PrefabPart, PrefabSpec, PrefabSwaySpec, WorldInstanceSpec, builtin_prefab_names, load_prefab,
    };
    use crate::world::recipe::{ExprSpec, LayerSpec};
    use crate::{MaterialSpec, SceneSpec};
    use std::collections::BTreeMap;

    assert!(builtin_prefab_names().contains(&"test_cottage"));
    let loaded_cottage = load_prefab("test_cottage", &BTreeMap::new()).expect("load test_cottage.ron");
    let cottage_ron = loaded_cottage.to_ron();
    assert_eq!(PrefabSpec::from_ron(&cottage_ron).unwrap(), loaded_cottage);

    let boat_prefab = PrefabSpec {
        description: "Test sloop hull with sail".into(),
        palette: BTreeMap::new(),
        parts: vec![
            PrefabPart::BoatHull {
                length_m: 8.0,
                beam_m: 2.6,
                depth_m: 1.1,
                sheer_m: 0.35,
                keel_m: 0.25,
                hull_material: "hull".into(),
                trim_material: "trim".into(),
                deck_material: "deck".into(),
                cutout: false,
                sway: None,
            },
            PrefabPart::Cylinder {
                p0: [0.0, 0.2, 0.6],
                p1: [0.0, 0.2, 4.6],
                r0: 0.12,
                r1: 0.09,
                material: "timber".into(),
                cutout: false,
                sway: None,
            },
            PrefabPart::RotatedBox {
                centre: [0.0, -0.8, 2.8],
                size: [0.16, 2.0, 2.4],
                rot_deg: [0.0, 0.0, 0.0],
                material: "sail".into(),
                cutout: false,
                sway: Some(PrefabSwaySpec::ClothSail { pin: [0.0, 0.2, 4.0], span_m: 2.6 }),
            },
        ],
    };

    let mut scene = crate::dev::world_box();
    let mut world = scene.world.clone().unwrap();
    // Materials: 0=concrete (terrain), 1=stone, 2=wall_white, 3=roof_slate, 4=timber, 5=hull_red, 6=trim, 7=deck, 8=sail
    world.materials = vec![
        MaterialSpec::plain("concrete", 2400.0, "#888888"),
        MaterialSpec::plain("stone", 2500.0, "#7a7a78"),
        MaterialSpec::plain("wall_white", 1900.0, "#e8e4dc"),
        MaterialSpec::plain("roof_slate", 2200.0, "#4a525e"),
        MaterialSpec::plain("timber", 650.0, "#6d4c33"),
        MaterialSpec::plain("hull_red", 720.0, "#8c2d2d"),
        MaterialSpec::plain("trim", 680.0, "#a87e4b"),
        MaterialSpec::plain("deck", 640.0, "#b89b6a"),
        MaterialSpec::plain("sail", 240.0, "#f2efe9"),
    ];
    world.pieces.clear();
    world.pitch = 0.25;
    world.supersample = 1;
    // Terrain slope: z = 5.0 at (0, 0) (via Const(5.0)) so `ground_offset_m` snaps deterministically.
    world.recipe = Some(RecipeSpec {
        version: cav_core::recipe::RECIPE_VERSION,
        seed: 101,
        layers: vec![LayerSpec::HeightField {
            material: 0,
            lo: [-32.0, -32.0],
            hi: [32.0, 32.0],
            bottom: -4.0,
            height: ExprSpec::Const(5.0),
        }],
    });
    world.prefabs.insert("sloop".into(), boat_prefab);
    world.instances = vec![
        WorldInstanceSpec {
            label: "cottage_on_seam".into(),
            prefab: "test_cottage".into(),
            position: [0.0, 0.0, 0.0], // Straddles x = 0 chunk boundary!
            ground_offset_m: Some(0.0),
            yaw_deg: 90.0,
            scale: 1.0,
            palette: BTreeMap::from([
                ("wall".into(), "wall_white".into()),
                ("roof".into(), "roof_slate".into()),
            ]),
        },
        WorldInstanceSpec {
            label: "moored_sloop".into(),
            prefab: "sloop".into(),
            position: [12.0, 4.0, 4.8],
            ground_offset_m: None,
            yaw_deg: 45.0,
            scale: 1.0,
            palette: BTreeMap::from([("hull".into(), "hull_red".into())]),
        },
    ];
    scene.world = Some(world.clone());
    scene.validate().expect("scene with prefabs validates");

    // Round-trip SceneSpec RON + schema unit audit.
    let ron_text = scene.to_ron();
    let ron_back = SceneSpec::from_ron(&ron_text).expect("scene RON round-trip");
    assert_eq!(ron_back, scene);
    assert_eq!(crate::paths::fields_without_a_unit(&SceneSpec::schema()), Vec::<String>::new());
    assert_eq!(
        crate::paths::fields_without_a_unit(
            &serde_json::to_value(schemars::schema_for!(PrefabSpec)).unwrap()
        ),
        Vec::<String>::new()
    );

    let compiled_world = crate::world::World::new(&world);
    let idx = compiled_world.prefab_index().expect("prefab index built");
    assert_eq!(idx.instances().len(), 2);

    // Cottage snapped to terrain height z = 5.0 m + 0.0 m; yaw = 90 deg CCW moves +Y doorway to -X!
    assert_eq!(idx.eval_at(Vec3::new(0.0, 0.0, 6.0)), None, "cutout interior must be hollow");
    assert_eq!(idx.eval_at(Vec3::new(-2.2, 0.0, 6.0)), None, "yaw-rotated doorway cutout on -X must be open");
    assert_eq!(
        idx.eval_at(Vec3::new(2.25, 0.0, 6.0)).map(|(m, _)| m),
        Some(2),
        "back wall uses palette override wall_white (material 2)"
    );
    // Hanging porch rope sway weight at yaw = 90 deg: local (0, 2.75, z) -> world (-2.75, 0.0, 5.0 + z).
    let rope_sway =
        compiled_world.sway_weight_at(-2.75, 0.0, 7.3).expect("hanging porch rope exposes sway weight");
    assert!(rope_sway > 0.5 && rope_sway <= 1.0, "unexpected rope sway {rope_sway}");

    // Boat sail sway weight at (12, 4, 4.8 + 2.8) rotated 45 deg.
    let sail_sway = compiled_world
        .sway_weight_at(
            12.0 + 0.8 * std::f64::consts::FRAC_1_SQRT_2,
            4.0 - 0.8 * std::f64::consts::FRAC_1_SQRT_2,
            7.6,
        )
        .expect("sail exposes sway weight");
    assert!(sail_sway > 0.1 && sail_sway <= 1.0, "unexpected sail sway {sail_sway}");

    // Chunk-boundary determinism on straddling cottage (`x = 0` seam between chunk `(-1, 0, 0)` and `(0, 0, 0)`).
    let left = compiled_world.chunk(ChunkKey::new(-1, 0, 0)).unwrap().expect("left seam chunk");
    let right = compiled_world.chunk(ChunkKey::new(0, 0, 0)).unwrap().expect("right seam chunk");
    let (lc, lm) = left.expand();
    let (rc, rm) = right.expand();
    let mut wall_voxels = 0usize;
    let mut roof_voxels = 0usize;
    for (&cnt, &mat) in lc.iter().zip(&lm).chain(rc.iter().zip(&rm)) {
        if cnt > 0 {
            if mat == 2 {
                wall_voxels += 1;
            } else if mat == 3 {
                roof_voxels += 1;
            }
        }
    }
    assert!(wall_voxels > 20 && roof_voxels > 20, "wall={wall_voxels}, roof={roof_voxels}");
    // Verify high face of chunk (-1,0,0) and low face of chunk (0,0,0) both contain wall/roof matter seamlessly.
    let high_x = (0..32)
        .flat_map(|z| (0..32).map(move |y| (31u32, y, z)))
        .filter(|&(x, y, z)| {
            let i = cav_core::voxel::world::cell_index([x, y, z]);
            lc[i] > 0 && (lm[i] == 2 || lm[i] == 3)
        })
        .count();
    let low_x = (0..32)
        .flat_map(|z| (0..32).map(move |y| (0u32, y, z)))
        .filter(|&(x, y, z)| {
            let i = cav_core::voxel::world::cell_index([x, y, z]);
            rc[i] > 0 && (rm[i] == 2 || rm[i] == 3)
        })
        .count();
    assert!(
        high_x > 10 && low_x > 10,
        "expected straddling cottage across x=0 seam: high_x={high_x}, low_x={low_x}"
    );
}

#[test]
fn prefabs_v22_castle_foundations_and_lived_in_sway() {
    use crate::world::prefab::{compile_prefab, load_prefab};
    use std::collections::BTreeMap;

    let eval_sway = |cp: &cav_core::prefab::CompiledPrefab, p: Vec3| -> Option<f32> {
        let (_, idx) = cp.eval_local(p)?;
        cp.parts[idx].sway.as_ref().map(|s| s.weight(p))
    };

    let alpine = crate::load("alpine-valley").expect("alpine-valley loads");
    alpine.validate().expect("alpine-valley validates");
    let alpine_ron = crate::LIBRARY.iter().find(|s| s.name == "alpine-valley").unwrap().ron;
    assert!(alpine_ron.len() < 350_000, "alpine-valley.ron too large: {} bytes", alpine_ron.len());
    let alpine_world_spec = alpine.world.as_ref().unwrap();

    let aegean = crate::load("aegean-village").expect("aegean-village loads");
    aegean.validate().expect("aegean-village validates");
    let aegean_ron = crate::LIBRARY.iter().find(|s| s.name == "aegean-village").unwrap().ron;
    assert!(aegean_ron.len() < 350_000, "aegean-village.ron too large: {} bytes", aegean_ron.len());
    let aegean_world_spec = aegean.world.as_ref().unwrap();

    let no_prefabs = BTreeMap::new();
    let no_palette = BTreeMap::new();
    let keep = compile_prefab(
        &load_prefab("alpine_castle_keep", &no_prefabs).unwrap(),
        &no_palette,
        &alpine_world_spec.materials,
        "keep",
    )
    .unwrap();
    let kb = keep.local_bounds();
    assert!(kb.lo.z <= -8.0 && kb.hi.z >= 50.0, "keep bounds {kb:?} must span -8..>=50 m");
    assert!(keep.eval_local(Vec3::new(0.0, 0.0, -7.5)).is_some(), "keep foundation at -7.5 m");
    let summit_flag_sway = eval_sway(&keep, Vec3::new(3.0, 0.0, 52.5));
    assert!(summit_flag_sway.is_some_and(|w| w > 0.2), "summit flag sway: {summit_flag_sway:?}");

    for name in [
        "alpine_castle_turret",
        "alpine_castle_gatehouse",
        "alpine_castle_wall",
        "alpine_chalet_gable",
        "alpine_farmhouse",
        "alpine_tavern_inn",
        "alpine_windmill",
        "arched_stone_bridge",
    ] {
        let cp = compile_prefab(
            &load_prefab(name, &no_prefabs).unwrap(),
            &no_palette,
            &alpine_world_spec.materials,
            name,
        )
        .unwrap();
        assert!(cp.local_bounds().lo.z <= -8.0, "{name} lo.z = {}", cp.local_bounds().lo.z);
    }

    let aegean_pal = BTreeMap::from([("stone".into(), "limestone".into())]);
    for name in [
        "aegean_blue_dome_chapel",
        "aegean_house_stepped",
        "aegean_taverna_pergola",
        "aegean_villa_terrace",
        "aegean_lighthouse",
    ] {
        let cp = compile_prefab(
            &load_prefab(name, &no_prefabs).unwrap(),
            &aegean_pal,
            &aegean_world_spec.materials,
            name,
        )
        .unwrap();
        assert!(cp.local_bounds().lo.z <= -8.0, "{name} lo.z = {}", cp.local_bounds().lo.z);
    }

    // Verify all 4 new lived-in swaying detail prefabs expose sway weights.
    let laundry = compile_prefab(
        &load_prefab("clothesline_laundry", &no_prefabs).unwrap(),
        &no_palette,
        &alpine_world_spec.materials,
        "clothesline_laundry",
    )
    .unwrap();
    assert!(eval_sway(&laundry, Vec3::new(-1.10, 0.0, 2.35)).is_some_and(|w| w > 0.5));
    assert!(eval_sway(&laundry, Vec3::new(-0.48, 0.0, 1.3)).is_some_and(|w| w > 0.5));

    let banner_pole = compile_prefab(
        &load_prefab("castle_banner_pole", &no_prefabs).unwrap(),
        &no_palette,
        &alpine_world_spec.materials,
        "castle_banner_pole",
    )
    .unwrap();
    assert!(eval_sway(&banner_pole, Vec3::new(2.8, 0.0, 11.2)).is_some_and(|w| w > 0.3));

    let lantern_str = compile_prefab(
        &load_prefab("overhead_lantern_string", &no_prefabs).unwrap(),
        &no_palette,
        &alpine_world_spec.materials,
        "overhead_lantern_string",
    )
    .unwrap();
    assert!(eval_sway(&lantern_str, Vec3::new(-1.2, 0.0, 4.625)).is_some_and(|w| w > 0.5));
    assert!(eval_sway(&lantern_str, Vec3::new(0.0, 0.0, 3.50)).is_some_and(|w| w > 0.4));

    let wildflower = compile_prefab(
        &load_prefab("wildflower_meadow_patch", &no_prefabs).unwrap(),
        &no_palette,
        &alpine_world_spec.materials,
        "wildflower_meadow_patch",
    )
    .unwrap();
    assert!(eval_sway(&wildflower, Vec3::new(0.55, 0.22, 1.18)).is_some_and(|w| w > 0.5));

    // Verify both showcase worlds build their prefab index cleanly.
    let alpine_world = crate::world::World::new(alpine_world_spec);
    assert_eq!(alpine_world.prefab_index().unwrap().instances().len(), alpine_world_spec.instances.len());
    let aegean_world = crate::world::World::new(aegean_world_spec);
    assert_eq!(aegean_world.prefab_index().unwrap().instances().len(), aegean_world_spec.instances.len());
}

#[test]
fn prefabs_v23_medieval_castle_and_church_coarse_spires() {
    use crate::world::prefab::{compile_prefab, load_prefab};
    use cav_core::voxel::world::Solid;
    use std::collections::BTreeMap;

    let alpine = crate::load("alpine-valley").expect("alpine-valley loads");
    let world_spec = alpine.world.as_ref().unwrap();
    let no_prefabs = BTreeMap::new();
    let no_palette = BTreeMap::new();

    for name in [
        "medieval_citadel_donjon",
        "medieval_drawbridge_barbican",
        "medieval_bastion_tower",
        "medieval_stone_church",
    ] {
        let cp = compile_prefab(
            &load_prefab(name, &no_prefabs).unwrap(),
            &no_palette,
            &world_spec.materials,
            name,
        )
        .unwrap();
        assert!(cp.local_bounds().lo.z <= -8.0, "{name} lo.z = {}", cp.local_bounds().lo.z);
        assert!(cp.eval_local(Vec3::new(0.0, 0.0, -7.5)).is_some(), "{name} foundation at -7.5 m");
    }

    // Verify coarse level-1 brick over `medieval_bastion_tower` (`castle_bastion_south` at
    // (-28.5, 32.5)) preserves the conical spire taper instead of expanding into a full-width
    // rectangular block.
    let alpine_world = crate::world::World::new(world_spec);
    let idx = alpine_world.prefab_index().expect("prefab index built");
    let bastion_inst = idx
        .instances()
        .iter()
        .zip(&world_spec.instances)
        .find(|(_, spec)| spec.label == "castle_bastion_south")
        .map(|(inst, _)| inst)
        .expect("castle_bastion_south placed");
    let bb = bastion_inst.bounds();
    // Near the upper spire (90% of height, ~24 m above base), an outer corner cell of the
    // tower's base footprint must be outside the conical roof in coarse LOD too.
    let upper_z = bb.lo.z + (bb.hi.z - bb.lo.z) * 0.85;
    let corner_box = cav_core::voxel::Aabb::new(
        Vec3::new(bb.hi.x - 1.2, bb.hi.y - 1.2, upper_z),
        Vec3::new(bb.hi.x - 0.1, bb.hi.y - 0.1, upper_z + 1.0),
    );
    let roof_slate_mat =
        world_spec.materials.iter().position(|m| m.label == "roof-slate").expect("roof-slate material") as u8;
    assert!(
        !bastion_inst.overlaps_material(&corner_box, roof_slate_mat),
        "upper spire corner must not expand into full AABB slab in coarse LOD"
    );
}

#[test]
fn library_heightfields_do_not_reference_swaying_materials() {
    use crate::world::recipe::LayerSpec;

    let mut heightfield_count = 0usize;
    for entry in crate::LIBRARY {
        let spec = crate::load(entry.name).unwrap_or_else(|e| panic!("failed to load `{}`: {e}", entry.name));
        spec.validate().unwrap_or_else(|e| panic!("`{}` failed validation: {e}", entry.name));
        let Some(world) = &spec.world else { continue };
        let Some(recipe) = &world.recipe else { continue };
        for (layer_idx, layer) in recipe.layers.iter().enumerate() {
            if let LayerSpec::HeightField { material, .. } = layer {
                heightfield_count += 1;
                let mat = world.materials.get(usize::from(*material)).unwrap_or_else(|| {
                    panic!(
                        "`{}` HeightField layer {layer_idx} has out-of-range material {material}",
                        entry.name
                    )
                });
                assert!(
                    mat.sway.is_none(),
                    "`{}` HeightField layer {layer_idx} uses material `{}` which has sway: {:?}",
                    entry.name,
                    mat.label,
                    mat.sway
                );
            }
        }
    }
    assert!(heightfield_count > 0, "expected at least one HeightField across library scenes");

    // Verify dedicated swaying tuft materials still exist and compile in alpine-valley & aegean-village.
    let alpine = crate::load("alpine-valley").unwrap();
    let alpine_world = alpine.world.as_ref().unwrap();
    assert!(
        alpine_world.materials.iter().any(|m| m.label == "grass-tuft" && m.sway.is_some()),
        "alpine-valley must keep swaying grass-tuft material for tufts"
    );
    let aegean = crate::load("aegean-village").unwrap();
    let aegean_world = aegean.world.as_ref().unwrap();
    assert!(
        aegean_world.materials.iter().any(|m| m.label == "coastal-tuft" && m.sway.is_some()),
        "aegean-village must keep swaying coastal-tuft material for tufts"
    );
}
