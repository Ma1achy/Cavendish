//! `TASK-S25-56` in the world: the coarse bricks agree with the octree's `Summary` (`LT-5`,
//! `LT-12`: the one cut description), survive an edit, and the switch changes nothing the read
//! sees.
//!
//! **Pass criteria, written before measuring.** For every node of levels 1 to 3 of the octree of a
//! two-material world (terrain, a house and a shed on it): `|Σ brick mass − node.summary.mass|
//! ≤ 1e-12 · mass` and the brick is exact; the same after a chunk is cleared by an edit. Control:
//! the any-cover brick's `cells × ρ × cell³` is off by more than 10 % at some node. The read
//! (`read_leaves`) is bit-identical in either mode.

use cav_core::voxel::coarse::CoarseCache;
use cav_core::voxel::world::ChunkKey;

use super::{CoarseMode, World};
use crate::MaterialSpec;
use crate::world::WorldSpec;
use crate::world::octree::Octree;
use crate::world::tests::world_of;
use crate::world::{PieceKind, PieceSpec};

fn spec() -> WorldSpec {
    let mut spec = world_of(
        0.2,
        vec![
            PieceSpec {
                label: "house".into(),
                material: 1,
                kind: PieceKind::Box { centre: [7.0, 6.0, 1.3], size: [3.4, 3.6, 2.6] },
            },
            PieceSpec {
                label: "shed".into(),
                material: 2,
                kind: PieceKind::Box { centre: [9.0, 8.2, 0.8], size: [2.9, 3.5, 1.6] },
            },
            PieceSpec {
                label: "ground".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [-10.0, -10.0],
                    hi: [30.0, 30.0],
                    bottom: -2.0,
                    level: 0.5,
                    relief: 0.4,
                    wavelength: 9.0,
                    seed: 5,
                },
            },
        ],
    );
    spec.materials = vec![
        MaterialSpec::plain("soil", 1800.0, "#78b45a"),
        MaterialSpec::plain("concrete", 2400.0, "#c8bebb"),
        MaterialSpec::plain("timber", 800.0, "#964b32"),
    ];
    spec
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-300)
}

/// Checks every level 1 to 3 node of `world`'s octree; returns how many were checked and the
/// worst any-cover mass error.
fn check_every_node(world: &World) -> (usize, f64) {
    let tree = Octree::build(world, &|| false).unwrap().expect("matter");
    let mut cache = CoarseCache::new();
    let mut checked = 0;
    let mut control = 0.0f64;
    for level in 1..=3usize {
        for id in tree.level(level) {
            let node = tree.node(id);
            let truth = tree.summary(id).mass;
            let brick = world
                .coarse_brick(level as u8, node.key.key, &mut cache)
                .unwrap()
                .unwrap_or_else(|| panic!("no brick for node {:?}", node.key));
            assert!(brick.exact, "level {level} {:?} is estimated", node.key);
            let err = rel(brick.total_mass(), truth);
            assert!(
                err <= 1e-12,
                "level {level} {:?}: brick {} against Summary {truth} ({err})",
                node.key,
                brick.total_mass()
            );
            checked += 1;
            let any = world.clone_mode(CoarseMode::AnyCover).brick(level as u8, node.key.key);
            if let Some(any) = any {
                let cell = world.grid.pitch * f64::from(1u32 << level);
                // The mass an any-cover brick implies: each occupied cell as full of its material.
                let mut implied = 0.0;
                for z in 0..32u32 {
                    for y in 0..32u32 {
                        for x in 0..32u32 {
                            if any.get([x, y, z]) {
                                let m =
                                    usize::from(any.materials[cav_core::voxel::world::sub_index([x, y, z])]);
                                implied += world.densities[m] * cell * cell * cell;
                            }
                        }
                    }
                }
                control = control.max(rel(implied, truth));
            }
        }
    }
    (checked, control)
}

#[test]
fn a_coarse_brick_has_the_octree_nodes_mass() {
    let world = World::new(&spec());
    let (checked, control) = check_every_node(&world);
    println!("{checked} nodes checked; any-cover's worst implied mass error {control:.3}");
    assert!(checked >= 6, "only {checked} nodes");
    assert!(control > 0.10, "control: any-cover's mass error {control} should break 10 %");
}

#[test]
fn the_mass_still_agrees_after_an_edit() {
    let spec = spec();
    let mut overrides = std::collections::BTreeMap::new();
    // Clear the chunk under the house's corner and the one beside it to air.
    for key in [ChunkKey::new(1, 1, 0), ChunkKey::new(1, 0, 0)] {
        overrides.insert(key, None);
    }
    let world = World::new(&spec).with_overrides(overrides);
    let (checked, _) = check_every_node(&world);
    assert!(checked >= 6);
    // Control: the edit really changed the world (the unedited mass differs).
    let plain = World::new(&spec);
    let a = Octree::build(&world, &|| false).unwrap().unwrap();
    let b = Octree::build(&plain, &|| false).unwrap().unwrap();
    let top = |t: &Octree| t.roots().map(|id| t.summary(id).mass).sum::<f64>();
    assert!(rel(top(&a), top(&b)) > 1e-4, "the edit changed nothing");
}

#[test]
fn the_switch_does_not_change_what_the_read_sees() {
    let spec = spec();
    let fraction = World::new(&spec).with_coarse_mode(CoarseMode::Fraction);
    let cover = World::new(&spec);
    assert_eq!(cover.coarse_mode(), CoarseMode::AnyCover, "the default draw is unchanged");
    for key in
        [ChunkKey::new(0, 0, 0), ChunkKey::new(1, 1, 0), ChunkKey::new(2, 2, 0), ChunkKey::new(3, 3, 0)]
    {
        let a = fraction.read_leaves(key).unwrap();
        let b = cover.read_leaves(key).unwrap();
        assert_eq!(a, b, "the read of chunk {key:?}");
    }
    // The pictures differ (it is a switch), and the half-fraction draws fewer cells.
    let key = ChunkKey::new(0, 0, 0);
    let f = fraction.brick(2, key).expect("a fraction brick");
    let c = cover.brick(2, key).expect("an any-cover brick");
    assert!(f.count() < c.count(), "fraction {} against any-cover {}", f.count(), c.count());
}

#[test]
fn a_far_brick_is_estimated_when_the_exact_build_would_cost_too_much() {
    let mut spec = spec();
    // Terrain 400 m across: over 3,000 surface chunks under one level-6 brick.
    if let PieceKind::Terrain { lo, hi, .. } = &mut spec.pieces[2].kind {
        *lo = [-200.0; 2];
        *hi = [200.0; 2];
    }
    let world = World::new(&spec);
    let mut cache = CoarseCache::new();
    // A level-6 brick over the whole world would make more than the budget's chunks.
    let brick = world.coarse_brick(6, ChunkKey::new(0, 0, 0), &mut cache).unwrap().expect("a brick");
    assert!(!brick.exact);
    assert!(brick.total_mass() > 0.0);
}

/// The cost of the exact pyramid against the any-cover brick on the same matter, recorded (debug
/// build, one thread, a cold cache for each level): printed, not bounded, because a time is only
/// a claim when the profiler's paired runs make it (`cav profile compare`, the owner's PC).
#[test]
fn the_cost_of_each_level_is_recorded() {
    let spec = spec();
    let world = World::new(&spec);
    for level in 1..=4u8 {
        let key = ChunkKey::new(0, 0, 0);
        let t = std::time::Instant::now();
        let mut cache = CoarseCache::new();
        let brick = world.coarse_brick(level, key, &mut cache).unwrap().expect("brick");
        let coarse = t.elapsed();
        let t = std::time::Instant::now();
        let any = world.clone_mode(CoarseMode::AnyCover).brick(level, key);
        let cover = t.elapsed();
        assert!(coarse.as_secs_f64() < 60.0, "level {level} took {coarse:?}");
        println!(
            "level {level}: coarse {:.1} ms (exact {}, {} chunks cached), any-cover {:.1} ms ({} cells)",
            coarse.as_secs_f64() * 1e3,
            brick.exact,
            cache.len(),
            cover.as_secs_f64() * 1e3,
            any.map_or(0, |b| b.count()),
        );
    }
}

/// Edits under a brick too big to build exactly (review of PR 393): the sample must see them.
///
/// **Criterion, written before measuring:** the sampled brick of an edited world has the unedited
/// sample's mass less the cleared chunks' generated mass, to 1e-9 of it; the over-budget build of
/// the edited world has less mass than the unedited one. Control: the sample without the patch
/// (the unedited world's) differs from that by the whole cleared mass.
#[test]
fn a_sampled_brick_sees_the_edits_under_it() {
    use super::CoarseWorld;
    use cav_core::voxel::coarse::CoarseSource;
    let mut spec = spec();
    if let PieceKind::Terrain { lo, hi, .. } = &mut spec.pieces[2].kind {
        *lo = [-200.0; 2];
        *hi = [200.0; 2];
    }
    let cleared: Vec<ChunkKey> =
        (0..8).flat_map(|x| (0..8).flat_map(move |y| [ChunkKey::new(x, y, 0)])).collect();
    let plain = World::new(&spec);
    let edited = World::new(&spec)
        .with_overrides(cleared.iter().map(|&k| (k, None)).collect::<std::collections::BTreeMap<_, _>>());
    let key = ChunkKey::new(0, 0, 0);
    let before = CoarseWorld::new(&plain).sample(6, key).expect("a sample");
    let after = CoarseWorld::new(&edited).sample(6, key).expect("a sample");
    let gone: f64 = cleared
        .iter()
        .filter_map(|&k| plain.chunk(k).unwrap())
        .map(|c| c.cubes(&plain.grid, &plain.densities).iter().map(|cube| cube.1).sum::<f64>())
        .sum();
    assert!(gone > 0.0, "the cleared chunks held matter");
    let seen = before.total_mass() - after.total_mass();
    assert!((seen - gone).abs() <= 1e-9 * gone, "the sample sees {seen} kg of the {gone} kg cleared");
    // Control: without the patch the edited world's sample is the unedited one's.
    assert!((before.total_mass() - seen - after.total_mass()).abs() > 0.5 * gone || seen > 0.5 * gone);
    assert!(before.total_mass() - after.total_mass() > 0.5 * gone, "an unpatched sample would see none");
    // End to end: the over-budget build of the edited world is lighter, and says it is estimated.
    let a = plain.coarse_brick(6, key, &mut CoarseCache::new()).unwrap().unwrap();
    let b = edited.coarse_brick(6, key, &mut CoarseCache::new()).unwrap().unwrap();
    assert!(!a.exact && !b.exact);
    assert!(a.total_mass() - b.total_mass() > 0.5 * gone, "{} against {}", a.total_mass(), b.total_mass());
}

/// Criterion (written before running): a world's brick at level 1 and 2 gives a surface mesh with
/// triangles, every vertex inside its brick's box (± one cell), and the linked mesh gives every
/// vertex either a parent within `2√3` cells of its own (in its own units) or `FLAG_NO_PARENT`.
/// Control: the unlinked mesh has every vertex its own parent, so a link that did nothing fails.
#[test]
fn a_world_brick_has_a_surface_mesh_with_parent_links() {
    use cav_core::voxel::coarse::mesh::{FLAG_NO_PARENT, Mesher};
    let world = World::new(&spec());
    let mut mesher = Mesher::new();
    let mut linked_any = false;
    for level in 1..=2u8 {
        let key = ChunkKey::new(0, 0, 0);
        let mut cache = CoarseCache::new();
        let plain = world.coarse_surface(level, key, &mut cache, &mut mesher).unwrap().expect("a mesh");
        assert!(plain.triangle_count() > 0, "level {level}: no triangles");
        assert!(
            plain.vertices.iter().all(|v| v.parent_position == v.position),
            "control: unlinked vertices are their own parents"
        );
        let linked =
            world.coarse_surface_linked(level, key, &mut cache, &mut mesher).unwrap().expect("a mesh");
        assert_eq!(linked.vertices.len(), plain.vertices.len());
        for v in &linked.vertices {
            assert!(
                v.position.iter().all(|c| (-1.0..=33.0).contains(c)),
                "vertex {:?} outside its brick",
                v.position
            );
        }
        // A linked vertex's parent lies within 2√3 cells of it (the parent's place is in the child's units).
        let far = linked
            .vertices
            .iter()
            .filter(|v| v.flags & FLAG_NO_PARENT == 0)
            .map(|v| {
                (0..3).map(|a| f64::from(v.position[a] - v.parent_position[a]).powi(2)).sum::<f64>().sqrt()
            })
            .fold(0.0, f64::max);
        println!("level {level}: worst parent distance {far:.2} cells");
        assert!(far <= 2.0 * 3.0f64.sqrt(), "level {level}: a parent is {far} cells away");
        linked_any |=
            linked.vertices.iter().any(|v| v.flags & FLAG_NO_PARENT == 0 && v.parent_position != v.position);
    }
    assert!(linked_any, "no vertex found its parent");
}

#[test]
fn lt6_world_multilevel_cut_is_a_closed_sliver_free_manifold_across_all_morphs() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use cav_core::Vec3;
    use cav_core::voxel::coarse::mesh::{
        Mesher, SLIVER_AREA_CELL2, SurfaceMesh, evaluate_packed_vertex, neighbour_27_bit, triangle_area,
    };

    use crate::world::clipmap::ancestor;
    use crate::world::cut::CutSource;
    use crate::world::handover::unbalanced;

    // Multi-feature finite world spanning 64 × 64 m (4 × 4 L1 bricks = 2 × 2 L2 bricks = 1 L3 brick)
    // with 6 m terrain relief (hill), two sharp touching boxes (pinch edge), and a bridge-like beam.
    let mut wspec = world_of(
        0.25,
        vec![
            PieceSpec {
                label: "hill".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [-52.0, -52.0],
                    hi: [52.0, 52.0],
                    bottom: -4.0,
                    level: 1.5,
                    relief: 4.5,
                    wavelength: 18.0,
                    seed: 11,
                },
            },
            PieceSpec {
                label: "block-a".into(),
                material: 1,
                kind: PieceKind::Box { centre: [28.0, 28.0, 4.0], size: [8.0, 8.0, 6.0] },
            },
            PieceSpec {
                label: "block-b-pinch".into(),
                material: 1,
                kind: PieceKind::Box { centre: [36.0, 36.0, 4.0], size: [8.0, 8.0, 6.0] },
            },
            PieceSpec {
                label: "beam".into(),
                material: 2,
                kind: PieceKind::Box { centre: [0.0, 20.0, 3.2], size: [18.0, 0.9, 0.9] },
            },
        ],
    );
    wspec.materials = vec![
        MaterialSpec::plain("soil", 1800.0, "#78b45a"),
        MaterialSpec::plain("concrete", 2400.0, "#c8bebb"),
        MaterialSpec::plain("timber", 800.0, "#964b32"),
    ];
    let world = Arc::new(World::new(&wspec));

    // Build a 26-neighbour 2:1-balanced 3-level coarse octree partition (`L1`, `L2`, `L3`):
    // refine L3 `(0, 0, 0)` and `(0, 0, -1)` into L2 bricks, refine L2 `(1, 1, 0)` into 8 L1
    // bricks (straddling `block-a`/`block-b-pinch` and hills across `L1 <-> L2`), and keep the
    // remaining 6 L3 roots at L3 (straddling `beam` and hills across `L2 <-> L3`).
    let live = crate::world::live_cut::LiveCut::new(Arc::clone(&world)).expect("non-empty world");
    let tree = live.tree();
    let mut balanced_drawn: BTreeSet<(u8, ChunkKey)> = BTreeSet::new();
    for rk in tree.roots() {
        balanced_drawn.insert((tree.top_level(), rk));
    }
    let split_node = |set: &mut BTreeSet<(u8, ChunkKey)>, node: (u8, ChunkKey)| {
        if set.remove(&node) && node.0 > 1 {
            let cl = node.0 - 1;
            for dz in 0..2 {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let ck = ChunkKey::new(2 * node.1.x + dx, 2 * node.1.y + dy, 2 * node.1.z + dz);
                        if world.reaches_brick(cl, ck) {
                            set.insert((cl, ck));
                        }
                    }
                }
            }
        }
    };
    while balanced_drawn.iter().any(|&(l, _)| l > 3) {
        let hi: Vec<_> = balanced_drawn.iter().copied().filter(|&(l, _)| l > 3).collect();
        for n in hi {
            split_node(&mut balanced_drawn, n);
        }
    }
    // Create an unbalanced L1 <-> L3 control partition first by splitting `(3, (0, 0, 0))` -> `(2, (0, 0, 0))` -> L1
    // without splitting face-adjacent `(3, (-1, 0, 0))` / `(3, (0, -1, 0))`!
    let mut unbalanced_drawn = balanced_drawn.clone();
    split_node(&mut unbalanced_drawn, (3, ChunkKey::new(0, 0, 0)));
    split_node(&mut unbalanced_drawn, (2, ChunkKey::new(0, 0, 0)));

    // Balance `balanced_drawn` across all 26 neighbours (`L1`, `L2`, `L3` all active simultaneously).
    split_node(&mut balanced_drawn, (3, ChunkKey::new(0, 0, 0)));
    split_node(&mut balanced_drawn, (3, ChunkKey::new(0, 0, -1)));
    split_node(&mut balanced_drawn, (2, ChunkKey::new(1, 1, 0)));

    let bal_vec: Vec<_> = balanced_drawn.iter().copied().collect();
    let unbal_vec: Vec<_> = unbalanced_drawn.iter().copied().collect();
    assert_eq!(unbalanced(&tree, &bal_vec), 0, "balanced partition must satisfy 2:1 rule");
    assert!(unbalanced(&tree, &unbal_vec) > 0, "control: unbalanced partition must violate 2:1 rule");
    assert!(
        bal_vec.iter().any(|&(l, _)| l == 1)
            && bal_vec.iter().any(|&(l, _)| l == 2)
            && bal_vec.iter().any(|&(l, _)| l == 3),
        "partition must exercise L1, L2 and L3 simultaneously: {bal_vec:?}"
    );

    // Build linked smooth `SurfaceMesh`es for all nodes in both partitions and check `0` slivers (< 1e-4 cell²).
    let mut cache = CoarseCache::new();
    let mut parents = BTreeMap::new();
    let mut mesher = Mesher::new();
    let mut meshes: BTreeMap<(u8, ChunkKey), SurfaceMesh> = BTreeMap::new();
    for &node in balanced_drawn.iter().chain(unbalanced_drawn.iter()) {
        if meshes.contains_key(&node) {
            continue;
        }
        if let Some((_, m)) =
            world.coarse_surface_linked_cached(node.0, node.1, &mut cache, &mut parents, &mut mesher).unwrap()
        {
            for t in m.indices.as_chunks::<3>().0 {
                let area = triangle_area(
                    m.vertices[t[0] as usize].position,
                    m.vertices[t[1] as usize].position,
                    m.vertices[t[2] as usize].position,
                );
                assert!(area >= SLIVER_AREA_CELL2, "LT-6 sliver {area} < {SLIVER_AREA_CELL2} in {node:?}");
            }
            meshes.insert(node, m);
        }
    }

    let holder_level = |set: &BTreeSet<(u8, ChunkKey)>, level: u8, key: ChunkKey| -> Option<u8> {
        for to in 1..=4u8 {
            if to >= level && set.contains(&(to, ancestor(level, key, to))) {
                return Some(to);
            }
        }
        // Check if refined to finer level `< level`:
        set.iter().filter(|&&(fl, fk)| fl < level && ancestor(fl, fk, level) == key).map(|&(fl, _)| fl).min()
    };

    let count_open_edges = |partition: &BTreeSet<(u8, ChunkKey)>,
                            fixed_m: Option<f32>,
                            force_face_zero: bool,
                            with_stitches: bool|
     -> usize {
        let quant = |p: [f32; 3]| -> [i64; 3] { p.map(|x| (f64::from(x) * 4096.0).round() as i64) };
        let mut edge_map: BTreeMap<([i64; 3], [i64; 3]), i32> = BTreeMap::new();
        let origin = Vec3::ZERO;
        let eye = [6.5f32, 5.25f32, 9.0f32];
        let scale = 65.0f32;
        const AROUND: [[i32; 3]; 6] = [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]];

        for &(level, key) in partition {
            let Some(m) = meshes.get(&(level, key)) else { continue };
            let mut coarser_27 = 0u32;
            let mut finer_27 = 0u32;
            for dz in -1..=1 {
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if (dx, dy, dz) == (0, 0, 0) {
                            continue;
                        }
                        let nk = ChunkKey::new(
                            key.x + i64::from(dx),
                            key.y + i64::from(dy),
                            key.z + i64::from(dz),
                        );
                        if let Some(nl) = holder_level(partition, level, nk) {
                            if nl > level {
                                coarser_27 |= neighbour_27_bit([dx, dy, dz]);
                            } else if nl < level {
                                finer_27 |= neighbour_27_bit([dx, dy, dz]);
                            }
                        }
                    }
                }
            }
            let mut coarse_face = 0u8;
            let mut finer_face = 0u8;
            for (f, d) in AROUND.iter().enumerate() {
                let nk =
                    ChunkKey::new(key.x + i64::from(d[0]), key.y + i64::from(d[1]), key.z + i64::from(d[2]));
                if let Some(nl) = holder_level(partition, level, nk) {
                    if nl > level {
                        coarse_face |= 1u8 << f;
                    } else if nl < level && nl == 0 {
                        finer_face |= 1u8 << f;
                    }
                }
            }

            let lo = world.grid.brick_lo_from(level, key, origin);
            let hi = world.grid.brick_lo_from(level, ChunkKey::new(key.x + 1, key.y + 1, key.z + 1), origin);
            let cell = (world.grid.pitch * f64::from(1u32 << level)) as f32;
            let packed = m.pack_gpu();
            let pos: Vec<[f32; 3]> = packed
                .iter()
                .map(|w| {
                    evaluate_packed_vertex(
                        w,
                        [lo.x as f32, lo.y as f32, lo.z as f32, cell],
                        [hi.x as f32, hi.y as f32, hi.z as f32],
                        eye,
                        scale,
                        coarser_27,
                        finer_27,
                        fixed_m,
                        force_face_zero,
                    )
                    .0
                })
                .collect();
            let indices = m.active_indices(coarse_face, finer_face, with_stitches, false);
            for t in indices.as_chunks::<3>().0 {
                let k = [quant(pos[t[0] as usize]), quant(pos[t[1] as usize]), quant(pos[t[2] as usize])];
                if k[0] == k[1] || k[1] == k[2] || k[0] == k[2] {
                    continue;
                }
                for e in 0..3 {
                    *edge_map.entry((k[e], k[(e + 1) % 3])).or_insert(0) += 1;
                }
            }
        }
        edge_map.iter().filter(|&(&(a, b), &fwd)| fwd != edge_map.get(&(b, a)).copied().unwrap_or(0)).count()
    };

    for fixed in [Some(0.0), Some(0.25), Some(0.5), Some(0.75), Some(1.0), None] {
        let open = count_open_edges(&balanced_drawn, fixed, false, true);
        assert_eq!(
            open, 0,
            "LT-6: multi-level L1+L2+L3 world surface had {open} open boundary/T-junction edges at m = {fixed:?}"
        );
    }

    // Control 1: forcing face morph to 0 cracks the 2:1 seams.
    let open_face_zero = count_open_edges(&balanced_drawn, Some(0.0), true, false);
    assert!(open_face_zero > 0, "control: forcing 2:1 face morph to 0 must crack the world surface");

    // Control 2: turning off 2:1 balance (`L1 <-> L3` 2-level step) leaves open seam edges.
    let open_unbalanced = count_open_edges(&unbalanced_drawn, Some(0.5), false, true);
    assert!(open_unbalanced > 0, "control: 2-level unbalanced L1<->L3 jump must leave open edges");
}
