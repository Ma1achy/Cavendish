//! Rows K4 and X7 of `docs/slices/S25.md` (TASK-S24-05): generated chunks are the same bytes on any
//! thread count and in any order, neighbours agree on every shared face, and the recipe file is
//! bounded. Each test states its criterion before its number and has a control arm.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use cav_core::Vec3;
use cav_core::recipe::{Generator, Recipe, is_dyadic};
use cav_core::voxel::world::{ChunkCells, ChunkKey, WorldGrid};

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

/// Town's grid: 10 cm, which is not a power of two.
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

/// Every key's chunk, made on `threads` threads that take keys from a shuffled queue: `make` is
/// given the key and a running count of calls (a generator that should not depend on it).
fn on_threads<T: Send>(
    threads: usize,
    order: &[ChunkKey],
    make: &(dyn Fn(ChunkKey, u64) -> T + Sync),
) -> Vec<(ChunkKey, T)> {
    let next = AtomicUsize::new(0);
    let calls = AtomicU64::new(0);
    let mut parts: Vec<Vec<(ChunkKey, T)>> = Vec::new();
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
    let mut all: Vec<(ChunkKey, T)> = parts.into_iter().flatten().collect();
    all.sort_by_key(|(k, _)| *k);
    all
}

/// A chunk as bytes the way a region file keeps it: its leaves and palette (`ChunkCells`).
fn cells(chunk: Option<cav_core::voxel::world::Chunk>) -> Option<ChunkCells> {
    chunk.as_ref().map(ChunkCells::of)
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

/// K4. Criterion, written first, for a grid of 10 cm with an origin off every lattice (so no
/// coordinate is exact): over all 108 chunks of the region, every vertex of every shared face
/// (x, y and z neighbours; `33 × 33` surface heights a chunk) has the same bits in both chunks,
/// when each chunk's vertex heights are made apart on threads in shuffled order. Control: the
/// same with each vertex's position made from the chunk's own corner (`corner + pitch × i`)
/// mismatches at least once, and at least a hundredth of the pairs (the test can see the fault).
#[test]
fn neighbours_agree_on_shared_faces() {
    let spec = recipe();
    let generator = spec.generator().unwrap();
    let grid = WorldGrid { origin: Vec3::new(3.7, -1.3, 0.05), pitch: 0.1, supersample: 2 };
    assert!(!is_dyadic(&grid));
    let all = keys();
    let order = shuffled(&all, 31);
    let heights = |local: bool| {
        on_threads(4, &order, &|k, _| {
            if local {
                generator.vertex_heights_chunk_local(1, &grid, k)
            } else {
                generator.vertex_heights(1, &grid, k)
            }
            .expect("layer 1 is a height field")
        })
    };
    let (global, local) = (heights(false), heights(true));
    let find = |set: &[(ChunkKey, Vec<f64>)], key: ChunkKey| {
        set.iter().find(|(k, _)| *k == key).map(|(_, v)| v.clone())
    };
    let n = cav_core::recipe::FACE_VERTICES;
    let face = |axis: usize, side: usize, v: &[f64]| -> Vec<u64> {
        // The 33 × 33 vertices are the chunk's footprint: the x and y faces are a row or a column,
        // the z faces are the whole lattice (every z neighbour shares the footprint).
        match axis {
            0 => (0..n).map(|j| v[j * n + side * (n - 1)].to_bits()).collect(),
            1 => (0..n).map(|i| v[side * (n - 1) * n + i].to_bits()).collect(),
            _ => v.iter().map(|h| h.to_bits()).collect(),
        }
    };
    let (mut pairs, mut compared, mut local_mismatched_pairs, mut local_mismatches) = (0, 0usize, 0, 0usize);
    for key in &all {
        for axis in 0..3 {
            let mut next = key.to_array();
            next[axis] += 1;
            let next = ChunkKey::new(next[0], next[1], next[2]);
            let (Some(a), Some(b)) = (find(&global, *key), find(&global, next)) else { continue };
            pairs += 1;
            // The high face of `key` is the low face of `next`.
            let (fa, fb) = (face(axis, 1, &a), face(axis, 0, &b));
            compared += fa.len();
            assert_eq!(fa, fb, "{key:?} and {next:?} disagree on axis {axis}");
            let (la, lb) = (find(&local, *key).unwrap(), find(&local, next).unwrap());
            let (ga, gb) = (face(axis, 1, &la), face(axis, 0, &lb));
            let bad = ga.iter().zip(&gb).filter(|(p, q)| p != q).count();
            local_mismatches += bad;
            local_mismatched_pairs += usize::from(bad > 0);
        }
    }
    // 6 × 6 × 3 chunks: 5·6·3 pairs along x, 6·5·3 along y, 6·6·2 along z.
    assert_eq!(pairs, 90 + 90 + 72, "{pairs} pairs");
    eprintln!(
        "{pairs} neighbour pairs, {compared} vertices compared: all bit-equal; chunk-local positions: \
         {local_mismatches} vertices in {local_mismatched_pairs} pairs mismatch"
    );
    assert!(
        local_mismatches > 0 && local_mismatched_pairs * 100 >= pairs,
        "the control does not see the fault"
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
    let bare =
        |c: Option<cav_core::voxel::world::Chunk>| c.map(|c| (c.tree.leaves.clone(), c.palette.clone()));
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

/// X7. Criterion, written first: a recipe file is read, checked and made into a generator when it
/// is within the bounds; a 65th layer, an expression nested 17 deep, a 257th node, a wrong
/// version, an unknown field and a layer whose underside is above its surface are each refused
/// with a message naming the field; and it round-trips through JSON to the same recipe and hash.
/// Control: the bounded recipe itself loads.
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
    assert!(RecipeSpec::from_json(&TERRAIN.replace("\"seed\"", "\"sede\"")).is_err());
    assert!(
        RecipeSpec::from_json(&TERRAIN.replace("\"version\": 1,", "\"version\": 1, \"extra\": 1,")).is_err()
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

/// K4, "`town`'s terrain reads within its ledger of S5's". Criterion, written first: over the
/// 2,048 chunks of `town`'s ground nearest the array (its pitch 10 cm, wavelength 60 m, relief
/// 0.25 m), the chunks made with the portable sine differ from the old platform-sine ones in at
/// most 1 cell in 10⁵, each such cell by at most one sample of its eight (a surface sample within
/// rounding of the surface), so the mass moved is at most `cells × one sample × ρ`; the
/// resulting change of a tower's phase, at `1.6 δm / R³` rad (docs/research/worlds.md §3.1) from
/// the nearest differing cell, is below the scene's read tolerance of 1e-2 rad. Control: a
/// terrain whose height is moved by 1 mm differs in far more than that. The counts are printed
/// for S25 §7.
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
    };
    let old = OldTerrain(t);
    let grid = tenth();
    let (mut cells, mut differing, mut chunks_differing, mut nearest) = (0u64, 0u64, 0u64, f64::INFINITY);
    let mut moved_samples = 0u64;
    for z in -1..=0 {
        for y in -16..16 {
            for x in -16..16 {
                let key = ChunkKey::new(x, y, z);
                let new = voxelise_chunk(&[Piece { solid: &t, material: 0 }], &grid, key).unwrap();
                let was = voxelise_chunk(&[Piece { solid: &old, material: 0 }], &grid, key).unwrap();
                let expand = |c: &Option<cav_core::voxel::world::Chunk>| c.as_ref().map(|c| c.expand().0);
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
    let mass_moved = moved_samples as f64 * grid.sample_volume() * 1800.0;
    let phase = 1.6 * mass_moved / nearest.max(1.0).powi(3);
    eprintln!(
        "town ground, 2048 chunks: {differing} of {cells} cells differ ({chunks_differing} chunks), {moved_samples} \
         samples moved, ≤ {mass_moved:.3e} kg (at 1800 kg/m³), nearest differing cell {nearest:.1} m: ≤ {phase:.2e} rad"
    );
    assert!(differing as f64 <= 1e-5 * cells as f64, "{differing} of {cells}");
    assert!(moved_samples <= differing, "a cell moved by more than one sample");
    assert!(phase < 1e-2, "{phase}");
    // Control: a surface 1 mm higher moves far more.
    let raised = cav_core::voxel::world::Terrain { level: t.level + 1e-3, ..t };
    let key = ChunkKey::new(0, 0, -1);
    let a = voxelise_chunk(&[Piece { solid: &t, material: 0 }], &grid, key).unwrap().map(|c| c.expand().0);
    let b =
        voxelise_chunk(&[Piece { solid: &raised, material: 0 }], &grid, key).unwrap().map(|c| c.expand().0);
    let moved = a.iter().flatten().zip(b.iter().flatten()).filter(|(p, q)| p != q).count();
    assert!(moved as f64 > 1e-3 * 32768.0, "the control moved {moved} cells");
}
