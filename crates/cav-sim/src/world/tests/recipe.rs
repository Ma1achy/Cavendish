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
