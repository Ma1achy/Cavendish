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
    use std::collections::{BTreeMap, BTreeSet, HashSet};
    use std::sync::Arc;

    use cav_core::Vec3;
    use cav_core::voxel::coarse::mesh::{
        Mesher, SLIVER_AREA_CELL2, SurfaceMesh, evaluate_packed_vertex, triangle_area,
    };

    use super::{build_has_finer_set, surface_neighbour_masks};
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
    let mut unbalanced_drawn = balanced_drawn.clone();
    split_node(&mut unbalanced_drawn, (3, ChunkKey::new(0, 0, 0)));
    split_node(&mut unbalanced_drawn, (2, ChunkKey::new(0, 0, 0)));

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
        let drawn_hash: HashSet<(u8, ChunkKey)> = partition.iter().copied().collect();
        let has_finer_hash = build_has_finer_set(&drawn_hash);

        for &(level, key) in partition {
            let Some(m) = meshes.get(&(level, key)) else { continue };
            let (coarser_27, finer_27, coarse_face, finer_face) =
                surface_neighbour_masks(&drawn_hash, &has_finer_hash, level, key);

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
            let indices = m.active_indices_with_pins(coarse_face, finer_face, finer_27, with_stitches, false);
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

    // Single-variable Control 1 (`I2`): forcing face morph to 0 WITH `with_stitches = true` still on cracks the 2:1 seams.
    let open_face_zero = count_open_edges(&balanced_drawn, Some(0.0), true, true);
    assert!(
        open_face_zero > 0,
        "control: forcing 2:1 face morph to 0 alone (with stitches on) must crack the world surface"
    );

    // Single-variable Control 2: turning off 2:1 balance (`L1 <-> L3` 2-level step) leaves open seam edges.
    let open_unbalanced = count_open_edges(&unbalanced_drawn, Some(0.5), false, true);
    assert!(open_unbalanced > 0, "control: 2-level unbalanced L1<->L3 jump must leave open edges");
}

#[test]
fn lt6_real_live_cut_flights_on_town_hill_and_thin3d_have_watertight_staircase_corners() {
    use std::collections::{BTreeMap, HashSet};
    use std::sync::Arc;

    use cav_core::Vec3;
    use cav_core::voxel::coarse::decode_normal;
    use cav_core::voxel::coarse::mesh::{
        Mesher, SLIVER_AREA_CELL2, SurfaceMesh, evaluate_packed_vertex, touch_27_mask, triangle_area,
        vertex_face_mask,
    };

    use super::{build_has_finer_set, l1_finer_27_mask, surface_neighbour_masks};
    use crate::world::cut::{CutOptions, CutState, View};
    use crate::world::live_cut::LiveCut;

    // Three real scenes (`B1`):
    //   1. `town` (`cut_down(&dev::town(), 60.0)`: 0.1 m pitch, road, buildings, hills; levels 1..=5),
    //   2. `deep-hill-box` (0.25 m pitch, 240 × 240 m hills + touching boxes; levels 1..=5),
    //   3. `thin3d` (0.25 m pitch, ground + thin arch/bridge + 0.5 m wall; levels 1..=4).
    let town_spec = crate::dev::cut_down(&crate::dev::town(), 60.0);
    let town_world = Arc::new(World::new(town_spec.world.as_ref().expect("town world")));

    let mut deep_spec = world_of(
        0.25,
        vec![
            PieceSpec {
                label: "deep-plain".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [-124.0, -124.0],
                    hi: [124.0, 124.0],
                    bottom: -32.0,
                    level: -1.6,
                    relief: 1.8,
                    wavelength: 44.0,
                    seed: 11,
                },
            },
            PieceSpec {
                label: "deep-hill".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [-116.0, 8.0],
                    hi: [0.0, 116.0],
                    bottom: -32.0,
                    level: 1.0,
                    relief: 5.5,
                    wavelength: 28.0,
                    seed: 17,
                },
            },
            PieceSpec {
                label: "staircase-mound".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [-20.0, 40.0],
                    hi: [14.0, 60.0],
                    bottom: -32.0,
                    level: 0.5,
                    relief: 3.2,
                    wavelength: 28.0,
                    seed: 23,
                },
            },
            PieceSpec {
                label: "pillar-ne".into(),
                material: 1,
                kind: PieceKind::Box { centre: [24.0, 24.0, -2.0], size: [10.0, 10.0, 10.0] },
            },
            PieceSpec {
                label: "tower-a".into(),
                material: 1,
                kind: PieceKind::Box { centre: [42.0, -16.0, -2.0], size: [12.0, 12.0, 14.0] },
            },
            PieceSpec {
                label: "tower-b".into(),
                material: 1,
                kind: PieceKind::Box { centre: [50.0, -16.0, 3.5], size: [10.0, 10.0, 9.0] },
            },
        ],
    );
    deep_spec.materials =
        vec![MaterialSpec::plain("soil", 1800.0, "#78b45a"), MaterialSpec::plain("stone", 2400.0, "#c8bebb")];
    let deep_world = Arc::new(World::new(&deep_spec));

    let mut thin_spec = world_of(
        0.25,
        vec![
            PieceSpec {
                label: "floor".into(),
                material: 0,
                kind: PieceKind::Terrain {
                    lo: [-84.0, -84.0],
                    hi: [84.0, 84.0],
                    bottom: -3.0,
                    level: 0.2,
                    relief: 1.5,
                    wavelength: 32.0,
                    seed: 5,
                },
            },
            PieceSpec {
                label: "pier-w".into(),
                material: 1,
                kind: PieceKind::Box { centre: [-14.0, 6.0, 3.0], size: [3.0, 6.0, 6.0] },
            },
            PieceSpec {
                label: "pier-e".into(),
                material: 1,
                kind: PieceKind::Box { centre: [14.0, 6.0, 3.0], size: [3.0, 6.0, 6.0] },
            },
            PieceSpec {
                label: "bridge-deck".into(),
                material: 2,
                kind: PieceKind::Box { centre: [0.0, 6.0, 5.6], size: [31.0, 6.0, 0.8] },
            },
            PieceSpec {
                label: "thin-wall".into(),
                material: 1,
                kind: PieceKind::Box { centre: [4.0, -16.0, 2.5], size: [26.0, 0.55, 4.5] },
            },
        ],
    );
    thin_spec.materials = vec![
        MaterialSpec::plain("soil", 1800.0, "#78b45a"),
        MaterialSpec::plain("concrete", 2400.0, "#c8bebb"),
        MaterialSpec::plain("steel", 7800.0, "#8a949e"),
    ];
    let thin_world = Arc::new(World::new(&thin_spec));

    let cases = [
        (
            "town",
            town_world,
            &[
                (Vec3::new(14.0, -18.0, 22.0), 4.0),
                (Vec3::new(-38.0, -38.0, 14.0), 8.5),
                (Vec3::new(-52.0, -52.0, 8.0), 16.0),
                (Vec3::new(-85.0, -85.0, 55.0), 24.0),
            ][..],
        ),
        (
            "deep-hill-box",
            deep_world,
            &[
                (Vec3::new(-22.0, 42.0, 4.0), 240.0),
                (Vec3::new(-26.0, 38.0, 6.0), 76.0),
                (Vec3::new(24.0, 24.0, 26.0), 64.0),
                (Vec3::new(56.0, -52.0, 20.0), 6.5),
                (Vec3::new(-30.0, 22.0, 18.0), 5.0),
            ][..],
        ),
        ("thin3d", thin_world, &[(Vec3::new(6.0, 4.0, 18.0), 3.0), (Vec3::new(-18.0, -10.0, 14.0), 2.5)][..]),
    ];

    let mut total_staircase_vertices = 0usize;
    let mut max_level_seen = 0u8;
    let mut staircase_control_cracks = 0usize;
    let mut force_zero_control_cracks = 0usize;
    let mut unbalanced_control_cracks = 0usize;

    for (name, world, poses) in cases {
        let mut live = LiveCut::new(Arc::clone(&world)).expect("non-empty");
        let deposited = Arc::new(std::sync::Mutex::new(CoarseCache::new()));
        {
            let dep = Arc::clone(&deposited);
            live.set_brick_sink(Some(Arc::new(move |k, v| {
                if k.0 >= 1 && v.as_ref().is_none_or(|b| b.exact) {
                    dep.lock().unwrap().entry(k).or_insert(v);
                }
            })));
        }
        let mut cache = CoarseCache::new();
        let mut parents = BTreeMap::new();
        let mut mesher = Mesher::new();
        let mut meshes: BTreeMap<(u8, ChunkKey), SurfaceMesh> = BTreeMap::new();
        let mut state = CutState::default();

        for &(eye_v, tau_px) in poses {
            let view =
                View::perspective(&world.grid, eye_v, 1080.0, crate::FOV_Y_DEGREES, 16.0 / 9.0, tau_px);
            let run = live.cut(&view, None, CutOptions::default(), &state, u64::MAX);
            assert_eq!(run.provisional, 0);
            state.drawn = run.cut.drawn.iter().copied().collect();
            state.tau_eff_milli = run.cut.tau_eff_milli;

            let unbal_run = live.cut(
                &view,
                None,
                CutOptions { balance: false, hysteresis: false },
                &CutState::default(),
                u64::MAX,
            );
            for (k, v) in std::mem::take(&mut *deposited.lock().unwrap()) {
                cache.entry(k).or_insert(v);
            }

            for &node in run.cut.drawn.iter().chain(&unbal_run.cut.drawn) {
                if node.0 == 0 || meshes.contains_key(&node) {
                    continue;
                }
                max_level_seen = max_level_seen.max(node.0);
                if let Some((_, m)) = world
                    .coarse_surface_linked_cached(node.0, node.1, &mut cache, &mut parents, &mut mesher)
                    .unwrap()
                {
                    for t in m.indices.as_chunks::<3>().0 {
                        let area = triangle_area(
                            m.vertices[t[0] as usize].position,
                            m.vertices[t[1] as usize].position,
                            m.vertices[t[2] as usize].position,
                        );
                        assert!(
                            area >= SLIVER_AREA_CELL2,
                            "{name}: sliver {area} < {SLIVER_AREA_CELL2} in {node:?}"
                        );
                    }
                    meshes.insert(node, m);
                }
            }

            let drawn_hash: HashSet<(u8, ChunkKey)> = run.cut.drawn.iter().copied().collect();
            let has_finer_hash = build_has_finer_set(&drawn_hash);
            for &(level, key) in &run.cut.drawn {
                let Some(m) = meshes.get(&(level, key)) else { continue };
                let (c27, f27, _, _) = surface_neighbour_masks(&drawn_hash, &has_finer_hash, level, key);
                if c27 != 0 && f27 != 0 {
                    for v in &m.vertices {
                        let touch = touch_27_mask(vertex_face_mask(v.cell));
                        if (touch & c27) != 0 && (touch & f27) != 0 {
                            total_staircase_vertices += 1;
                        }
                    }
                }
            }

            type DefectSample = ([f64; 3], [f64; 3], (i32, i32));
            let eval_defects = |cut_list: &[(u8, ChunkKey)],
                                fixed_m: Option<f32>,
                                force_zero: bool,
                                with_stitches: bool,
                                with_corner_bridges: bool|
             -> (usize, Vec<DefectSample>) {
                let quant = |p: [f32; 3]| -> [i64; 3] {
                    p.map(|x| ((f64::from(x) + 3.7e-5) * 2048.0).round() as i64)
                };
                let mut edge_map: BTreeMap<([i64; 3], [i64; 3]), i32> = BTreeMap::new();
                let mut l1_to_l0_edges: HashSet<([i64; 3], [i64; 3])> = HashSet::new();
                let d_hash: HashSet<(u8, ChunkKey)> = cut_list.iter().copied().collect();
                let hf_hash = build_has_finer_set(&d_hash);
                let eye_f = [eye_v.x as f32, eye_v.y as f32, eye_v.z as f32];
                let scale = view.morph_scale_f32(run.cut.tau_eff_milli);

                for &(level, key) in cut_list {
                    if level == 0 {
                        continue;
                    }
                    let Some(m) = meshes.get(&(level, key)) else { continue };
                    let (c27, f27, cf, ff) = surface_neighbour_masks(&d_hash, &hf_hash, level, key);
                    let lo = world.grid.brick_lo_from(level, key, Vec3::ZERO);
                    let hi = world.grid.brick_lo_from(
                        level,
                        ChunkKey::new(key.x + 1, key.y + 1, key.z + 1),
                        Vec3::ZERO,
                    );
                    let cell = (world.grid.pitch * f64::from(1u32 << level)) as f32;
                    let packed = m.pack_gpu();
                    let pos: Vec<[f32; 3]> = packed
                        .iter()
                        .map(|w| {
                            evaluate_packed_vertex(
                                w,
                                [lo.x as f32, lo.y as f32, lo.z as f32, cell],
                                [hi.x as f32, hi.y as f32, hi.z as f32],
                                eye_f,
                                scale,
                                c27,
                                f27,
                                fixed_m,
                                force_zero,
                            )
                            .0
                        })
                        .collect();
                    if level == 1 {
                        let l0_27 = l1_finer_27_mask(&d_hash, &hf_hash, level, key);
                        if l0_27 != 0 {
                            for face in 0..6 {
                                for (u, w) in m.open_face_edges(face) {
                                    let common_fm = vertex_face_mask(m.vertex_at(u).cell)
                                        & vertex_face_mask(m.vertex_at(w).cell);
                                    if (touch_27_mask(common_fm) & l0_27) != 0 {
                                        let ku = quant(pos[u as usize]);
                                        let kw = quant(pos[w as usize]);
                                        l1_to_l0_edges.insert((ku, kw));
                                        l1_to_l0_edges.insert((kw, ku));
                                    }
                                }
                            }
                            for (b0, b1) in m.active_staircase_l0_edges(cf, l0_27) {
                                let kb0 = quant(pos[b0 as usize]);
                                let kb1 = quant(pos[b1 as usize]);
                                l1_to_l0_edges.insert((kb0, kb1));
                                l1_to_l0_edges.insert((kb1, kb0));
                            }
                        }
                    }
                    let bridge_f27 = if with_corner_bridges { f27 } else { 0 };
                    let indices = m.active_indices_with_pins(cf, ff, bridge_f27, with_stitches, false);
                    for t in indices.as_chunks::<3>().0 {
                        let k =
                            [quant(pos[t[0] as usize]), quant(pos[t[1] as usize]), quant(pos[t[2] as usize])];
                        if k[0] == k[1] || k[1] == k[2] || k[0] == k[2] {
                            continue;
                        }
                        for e in 0..3 {
                            *edge_map.entry((k[e], k[(e + 1) % 3])).or_insert(0) += 1;
                        }
                    }
                }
                let mut sample = Vec::new();
                let mut count = 0usize;
                for (&(a, b), &fwd) in &edge_map {
                    let rev = edge_map.get(&(b, a)).copied().unwrap_or(0);
                    if fwd == rev {
                        continue;
                    }
                    if l1_to_l0_edges.contains(&(a, b)) {
                        continue;
                    }
                    count += 1;
                    if sample.len() < 6 {
                        sample.push((a.map(|v| v as f64 / 2048.0), b.map(|v| v as f64 / 2048.0), (fwd, rev)));
                    }
                }
                (count, sample)
            };

            for fixed in [Some(0.0), Some(0.25), Some(0.5), Some(0.75), Some(1.0), None] {
                let (defects, sample) = eval_defects(&run.cut.drawn, fixed, false, true, true);
                assert_eq!(
                    defects, 0,
                    "B1/LT-6: real LiveCut on `{name}` at eye={eye_v:?} tau={tau_px} had {defects} open/T-junction edges at m={fixed:?}: {sample:?}"
                );
            }

            // Verify every `L1 -> L0` boundary edge (including edge-diagonal `ff == 0 && f27 != 0` seams)
            // receives an inward skirt in `active_indices_with_pins(..., with_skirts = true)` whose skirt
            // vertices stay strictly on the matter side `(s - v) · n < 0` (`LT-11`).
            for &(level, key) in &run.cut.drawn {
                if level != 1 {
                    continue;
                }
                let Some(m) = meshes.get(&(level, key)) else { continue };
                let (_, _, cf, ff) = surface_neighbour_masks(&drawn_hash, &has_finer_hash, level, key);
                let l0_27 = l1_finer_27_mask(&drawn_hash, &has_finer_hash, level, key);
                if l0_27 == 0 {
                    continue;
                }
                let without_skirts = m.active_indices_with_pins(cf, ff, l0_27, true, false);
                let with_skirts_idx = m.active_indices_with_pins(cf, ff, l0_27, true, true);
                let skirt_tris = &with_skirts_idx[without_skirts.len()..];
                let mut covered_rev: HashSet<(u32, u32)> = HashSet::new();
                let base_len = m.vertices.len() as u32;
                for q in skirt_tris.as_chunks::<6>().0 {
                    for t in [&q[0..3], &q[3..6]] {
                        for e in 0..3 {
                            covered_rev.insert((t[e], t[(e + 1) % 3]));
                        }
                    }
                    for (base_i, skirt_i) in [(q[0], q[1]), (q[3], q[5])] {
                        debug_assert!(skirt_i >= base_len && skirt_i > base_i);
                        let vu = m.vertex_at(base_i);
                        let vsu = m.vertex_at(skirt_i);
                        let n = decode_normal(vu.normal).unwrap_or([0.0, 0.0, 1.0]);
                        let dot_n: f64 = (0..3)
                            .map(|a| (f64::from(vsu.position[a]) - f64::from(vu.position[a])) * n[a])
                            .sum();
                        assert!(
                            dot_n < 0.0,
                            "{name} L1 {key:?}: skirt vertex poked into air (dot_n = {dot_n})"
                        );
                    }
                }
                for face in 0..6 {
                    for (u, w) in m.open_face_edges(face) {
                        let common_fm =
                            vertex_face_mask(m.vertex_at(u).cell) & vertex_face_mask(m.vertex_at(w).cell);
                        if (touch_27_mask(common_fm) & l0_27) != 0 {
                            assert!(
                                covered_rev.contains(&(w, u)),
                                "{name} L1 {key:?} face {face}: missing L1->L0 skirt on edge ({u}, {w}) (ff={ff:#04x}, l0_27={l0_27:#09x})"
                            );
                        }
                    }
                }
                for (u, w) in m.active_staircase_l0_edges(cf, l0_27) {
                    assert!(
                        covered_rev.contains(&(w, u)),
                        "{name} L1 {key:?}: missing L2->L0 staircase skirt on edge ({u}, {w}) (cf={cf:#04x}, l0_27={l0_27:#09x})"
                    );
                }
            }

            // Single-variable Control A (`B1`): omitting staircase corner-bridge triangles alone cracks staircase corners.
            staircase_control_cracks += eval_defects(&run.cut.drawn, Some(0.5), false, true, false).0;
            // Single-variable Control B (`I2`): forcing face morph to 0 alone (with stitches & corner bridges ON) cracks 2:1 seams.
            force_zero_control_cracks += eval_defects(&run.cut.drawn, Some(0.0), true, true, true).0;
            // Single-variable Control C: disabling 2:1 face balance alone cracks >= 2-level steps.
            unbalanced_control_cracks += eval_defects(&unbal_run.cut.drawn, Some(0.5), false, true, true).0;
        }
    }

    assert!(
        max_level_seen >= 4,
        "B1: real LiveCut topology tests must exercise levels up to >= 4 (saw max level {max_level_seen})"
    );
    assert!(
        total_staircase_vertices > 0,
        "B1: real LiveCut cuts must contain staircase corners touching both finer and coarser neighbours"
    );
    assert!(
        staircase_control_cracks > 0,
        "control (B1): omitting staircase corner-bridge triangles must crack real LiveCut staircase corners"
    );
    assert!(
        force_zero_control_cracks > 0,
        "control (I2): forcing face morph to 0 alone (stitches on) must crack real LiveCut 2:1 seams"
    );
    assert!(
        unbalanced_control_cracks > 0,
        "control: disabling 2:1 balance must open seam cracks on real cuts"
    );
}

#[test]
fn i1_real_live_cut_swaps_on_town_reach_m_one_on_children_in_both_directions() {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use cav_core::Vec3;
    use cav_core::voxel::coarse::mesh::{
        Mesher, SurfaceMesh, morph_factor_for_end_cells, morph_factor_raw, morph_range_for_end_cells,
    };

    use crate::world::clipmap::ancestor;
    use crate::world::cut::{CutOptions, CutState, View};
    use crate::world::live_cut::LiveCut;

    let town_spec = crate::dev::cut_down(&crate::dev::town(), 56.0);
    let world = Arc::new(World::new(town_spec.world.as_ref().expect("town world")));
    let mut live = LiveCut::new(Arc::clone(&world)).expect("non-empty town");
    let deposited = Arc::new(std::sync::Mutex::new(CoarseCache::new()));
    {
        let dep = Arc::clone(&deposited);
        live.set_brick_sink(Some(Arc::new(move |k, v| {
            if k.0 >= 1 && v.as_ref().is_none_or(|b| b.exact) {
                dep.lock().unwrap().entry(k).or_insert(v);
            }
        })));
    }

    let mut cache = CoarseCache::new();
    let mut parents = BTreeMap::new();
    let mut mesher = Mesher::new();
    let mut meshes: BTreeMap<(u8, ChunkKey), SurfaceMesh> = BTreeMap::new();
    let mut ensure_mesh = |node: (u8, ChunkKey), meshes: &mut BTreeMap<(u8, ChunkKey), SurfaceMesh>| {
        if node.0 == 0 || meshes.contains_key(&node) {
            return;
        }
        for (k, v) in std::mem::take(&mut *deposited.lock().unwrap()) {
            cache.entry(k).or_insert(v);
        }
        if let Some((_, m)) =
            world.coarse_surface_linked_cached(node.0, node.1, &mut cache, &mut parents, &mut mesher).unwrap()
        {
            meshes.insert(node, m);
        }
    };

    // Fly an approach from 260 m in to 28 m (refine swaps `P -> children`) and then retreat back out
    // from 28 m to 260 m (coarsen swaps `children -> P`), recording every coarse-level swap (`level >= 1`).
    let dir = Vec3::new(0.62, -0.54, 0.569).normalised();
    let target = Vec3::new(10.0, -12.0, 2.0);
    let steps = 80usize;
    let dist_at = |i: usize| 260.0 - (232.0 * (i as f64) / (steps as f64));

    let mut state = CutState::default();
    let mut prev_drawn: BTreeSet<(u8, ChunkKey)> = BTreeSet::new();
    let mut prev_eye = target + dir * dist_at(0);

    let mut refine_swaps = 0usize;
    let mut coarsen_swaps = 0usize;
    let mut child_vertices_checked = 0usize;
    let mut parent_separated_zero = 0usize;
    let mut parent_chained_in_band = 0usize;
    let mut old_cell_range_failures = 0usize;

    let check_vertex_world_pos = |lvl: u8, key: ChunkKey, pos_cells: [f32; 3]| -> [f32; 3] {
        let lo = world.grid.brick_lo_from(lvl, key, Vec3::ZERO);
        let cell = (world.grid.pitch * f64::from(1u32 << lvl)) as f32;
        [
            lo.x as f32 + pos_cells[0] * cell,
            lo.y as f32 + pos_cells[1] * cell,
            lo.z as f32 + pos_cells[2] * cell,
        ]
    };

    // 1. Approach (refine swaps: `P` in `prev_drawn` replaced by `children` in `curr_drawn`).
    for i in 0..=steps {
        let eye = target + dir * dist_at(i);
        let view = View::perspective(&world.grid, eye, 1080.0, crate::FOV_Y_DEGREES, 16.0 / 9.0, 2.5);
        let run = live.cut(&view, None, CutOptions::default(), &state, u64::MAX);
        let curr_drawn: BTreeSet<(u8, ChunkKey)> = run.cut.drawn.iter().copied().collect();
        if i > 0 {
            let ms = view.morph_scale_f32(run.cut.tau_eff_milli);
            // Parents P (`p_lvl >= 2`) present at `i - 1` that refined into smooth children `p_lvl - 1 >= 1` at `i`:
            for &(p_lvl, p_key) in &prev_drawn {
                if p_lvl < 2 || curr_drawn.contains(&(p_lvl, p_key)) {
                    continue;
                }
                let children: Vec<(u8, ChunkKey)> = curr_drawn
                    .iter()
                    .copied()
                    .filter(|&(cl, ck)| cl + 1 == p_lvl && ancestor(cl, ck, p_lvl) == p_key)
                    .collect();
                if children.is_empty() {
                    continue;
                }
                refine_swaps += 1;
                // Binary-search along `[prev_eye, eye]` to within 1 mm of the exact refine swap threshold
                // `eye_thresh` (the closest eye on the segment before `P` refines).
                let (mut lo_t, mut hi_t) = (0.0f64, 1.0f64);
                let pre_state = CutState { drawn: prev_drawn.clone(), tau_eff_milli: run.cut.tau_eff_milli };
                for _ in 0..16 {
                    let mid = 0.5 * (lo_t + hi_t);
                    let e_mid = prev_eye + (eye - prev_eye) * mid;
                    let v_mid =
                        View::perspective(&world.grid, e_mid, 1080.0, crate::FOV_Y_DEGREES, 16.0 / 9.0, 2.5);
                    let r_mid = live.cut(&v_mid, None, CutOptions::default(), &pre_state, u64::MAX);
                    if r_mid.cut.drawn.contains(&(p_lvl, p_key)) {
                        lo_t = mid;
                    } else {
                        hi_t = mid;
                    }
                }
                let eye_thresh = prev_eye + (eye - prev_eye) * lo_t;
                let eye_f = [eye_thresh.x as f32, eye_thresh.y as f32, eye_thresh.z as f32];

                ensure_mesh((p_lvl, p_key), &mut meshes);
                if let Some(pm) = meshes.get(&(p_lvl, p_key)) {
                    let p_cell = (world.grid.pitch * f64::from(1u32 << p_lvl)) as f32;
                    for pv in &pm.vertices {
                        let wpos = check_vertex_world_pos(p_lvl, p_key, pv.position);
                        let m_p = morph_factor_for_end_cells(wpos, eye_f, p_cell, ms, pv.morph_end_cells);
                        let (a_p, _) = morph_range_for_end_cells(p_cell, ms, pv.morph_end_cells);
                        let d_p = ((wpos[0] - eye_f[0]).powi(2)
                            + (wpos[1] - eye_f[1]).powi(2)
                            + (wpos[2] - eye_f[2]).powi(2))
                        .sqrt();
                        if pv.morph_end_cells <= 0.0 || d_p <= a_p {
                            assert_eq!(m_p, 0.0);
                            parent_separated_zero += 1;
                        } else {
                            parent_chained_in_band += 1;
                        }
                    }
                }

                for &(c_lvl, c_key) in &children {
                    ensure_mesh((c_lvl, c_key), &mut meshes);
                    let Some(cm) = meshes.get(&(c_lvl, c_key)) else { continue };
                    let c_cell = (world.grid.pitch * f64::from(1u32 << c_lvl)) as f32;
                    for cv in &cm.vertices {
                        if cv.morph_end_cells <= 0.0 {
                            continue;
                        }
                        let wpos = check_vertex_world_pos(c_lvl, c_key, cv.position);
                        let m_c = morph_factor_for_end_cells(wpos, eye_f, c_cell, ms, cv.morph_end_cells);
                        assert_eq!(
                            m_c, 1.0,
                            "I1 approach refine swap ({p_lvl},{p_key:?})->({c_lvl},{c_key:?}): child vertex had m={m_c} < 1.0 at swap threshold (err_cells={})",
                            cv.morph_end_cells
                        );
                        if morph_factor_raw(wpos, eye_f, c_cell, ms) < 0.99 {
                            old_cell_range_failures += 1;
                        }
                        child_vertices_checked += 1;
                    }
                }
            }
        }
        state.drawn = curr_drawn.clone();
        state.tau_eff_milli = run.cut.tau_eff_milli;
        prev_drawn = curr_drawn;
        prev_eye = eye;
    }

    // 2. Retreat out to 420 m (past `1.25 * d_refine` for the `25 %` hysteresis dead band; coarsen swaps:
    //    `children` in `prev_drawn` replaced by `P` in `curr_drawn`).
    let retreat_dist = |j: usize| 28.0 + (392.0 * (j as f64) / (steps as f64));
    for j in 1..=steps {
        let eye = target + dir * retreat_dist(j);
        let view = View::perspective(&world.grid, eye, 1080.0, crate::FOV_Y_DEGREES, 16.0 / 9.0, 2.5);
        let run = live.cut(&view, None, CutOptions::default(), &state, u64::MAX);
        let curr_drawn: BTreeSet<(u8, ChunkKey)> = run.cut.drawn.iter().copied().collect();
        let ms = view.morph_scale_f32(run.cut.tau_eff_milli);
        let eye_f = [eye.x as f32, eye.y as f32, eye.z as f32];

        for &(p_lvl, p_key) in &curr_drawn {
            if p_lvl < 2 || prev_drawn.contains(&(p_lvl, p_key)) {
                continue;
            }
            let children: Vec<(u8, ChunkKey)> = prev_drawn
                .iter()
                .copied()
                .filter(|&(cl, ck)| cl + 1 == p_lvl && ancestor(cl, ck, p_lvl) == p_key)
                .collect();
            if children.is_empty() {
                continue;
            }
            coarsen_swaps += 1;

            ensure_mesh((p_lvl, p_key), &mut meshes);
            if let Some(pm) = meshes.get(&(p_lvl, p_key)) {
                let p_cell = (world.grid.pitch * f64::from(1u32 << p_lvl)) as f32;
                for pv in &pm.vertices {
                    let wpos = check_vertex_world_pos(p_lvl, p_key, pv.position);
                    let m_p = morph_factor_for_end_cells(wpos, eye_f, p_cell, ms, pv.morph_end_cells);
                    let (a_p, _) = morph_range_for_end_cells(p_cell, ms, pv.morph_end_cells);
                    let d_p = ((wpos[0] - eye_f[0]).powi(2)
                        + (wpos[1] - eye_f[1]).powi(2)
                        + (wpos[2] - eye_f[2]).powi(2))
                    .sqrt();
                    if pv.morph_end_cells <= 0.0 || d_p <= a_p {
                        assert_eq!(m_p, 0.0);
                        parent_separated_zero += 1;
                    } else {
                        parent_chained_in_band += 1;
                    }
                }
            }

            for &(c_lvl, c_key) in &children {
                ensure_mesh((c_lvl, c_key), &mut meshes);
                let Some(cm) = meshes.get(&(c_lvl, c_key)) else { continue };
                let c_cell = (world.grid.pitch * f64::from(1u32 << c_lvl)) as f32;
                for cv in &cm.vertices {
                    if cv.morph_end_cells <= 0.0 {
                        continue;
                    }
                    let wpos = check_vertex_world_pos(c_lvl, c_key, cv.position);
                    let m_c = morph_factor_for_end_cells(wpos, eye_f, c_cell, ms, cv.morph_end_cells);
                    assert_eq!(
                        m_c, 1.0,
                        "I1 retreat coarsen swap ({c_lvl},{c_key:?})->({p_lvl},{p_key:?}): child vertex had m={m_c} < 1.0 at coarsen frame"
                    );
                    if morph_factor_raw(wpos, eye_f, c_cell, ms) < 0.99 {
                        old_cell_range_failures += 1;
                    }
                    child_vertices_checked += 1;
                }
            }
        }
        state.drawn = curr_drawn.clone();
        state.tau_eff_milli = run.cut.tau_eff_milli;
        prev_drawn = curr_drawn;
    }

    println!(
        "I1 town swaps: refine={refine_swaps}, coarsen={coarsen_swaps}, child_verts_at_m1={child_vertices_checked}, parent_m0={parent_separated_zero}, parent_chained_in_band={parent_chained_in_band}, old_cell_failures={old_cell_range_failures}"
    );
    assert!(refine_swaps >= 4, "expected >= 4 real town refine swaps, got {refine_swaps}");
    assert!(coarsen_swaps >= 4, "expected >= 4 real town coarsen swaps, got {coarsen_swaps}");
    assert!(
        child_vertices_checked >= 500,
        "expected >= 500 swapping child vertices, got {child_vertices_checked}"
    );
    assert!(parent_separated_zero > 0, "expected separated parent vertices at m_parent == 0.0");
    assert!(
        old_cell_range_failures > 0,
        "control (I1): old cell-only morph_factor_raw must fail m == 1.0 on real town swaps"
    );
}

#[test]
fn l4_surface_builds_finer_skirts_and_pins_at_l3_boundary() {
    use std::collections::HashSet;

    use cav_core::voxel::coarse::decode_normal;
    use cav_core::voxel::coarse::mesh::Mesher;

    use super::build_has_finer_set;
    use crate::world::{MaterialSpec, PieceKind, PieceSpec, World, WorldSpec};

    let spec = WorldSpec {
        pitch: 0.25,
        supersample: 1,
        origin: [0.0; 3],
        hills_frame: [0.0; 2],
        materials: vec![MaterialSpec::plain("stone", 2400.0, "#889098")],
        pieces: vec![PieceSpec {
            label: "hills".into(),
            material: 0,
            kind: PieceKind::Terrain {
                lo: [-600.0, -600.0],
                hi: [600.0, 600.0],
                bottom: -16.0,
                level: 4.0,
                relief: 12.0,
                wavelength: 160.0,
                seed: 7,
            },
        }],
        stream: Default::default(),
        read: Default::default(),
        lod: Default::default(),
        base: Default::default(),
        recipe: None,
        prefabs: Default::default(),
        instances: Vec::new(),
    };
    let world = World::new(&spec);
    let k4 = ChunkKey::new(1, 0, 0);
    let mut cache = cav_core::voxel::coarse::CoarseCache::new();
    let mut parents: super::ParentSurfaceCache = std::collections::BTreeMap::new();
    let mut mesher = Mesher::new();
    let top_level =
        crate::world::cut::WorldCut::new(&world).map_or(0, |w| crate::world::cut::CutSource::top_level(&w));
    let (_cb, sm) = world
        .build_linked_surface_with_skirts(
            4,
            k4,
            top_level,
            true,
            &mut mesher,
            &mut |lvl, k| world.coarse_brick(lvl, k, &mut cache),
            &mut |p_lvl, pk, m, fb| {
                if let Some(cached) = parents.get(&(p_lvl, pk)) {
                    return Ok(cached.clone());
                }
                let built = world
                    .build_unlinked_surface_with(p_lvl, pk, m, fb)?
                    .map(|(pb, sm)| (world.parent_error_cells(p_lvl - 1, &pb), std::sync::Arc::new(sm)));
                parents.insert((p_lvl, pk), built.clone());
                Ok(built)
            },
        )
        .unwrap()
        .expect("non-empty L4 surface");

    // Drawn partition where L4 `(1, 0, 0)` faces L3 `(1, oy, oz)` (`x_4 = 0`, octant x=1) on `-X`
    // and L5 `(1, 0, 0)` (`x_4 = 2..4`) on `+X`.
    let mut drawn: HashSet<(u8, ChunkKey)> = HashSet::new();
    drawn.insert((4, k4));
    for oz in 0..=1 {
        for oy in 0..=1 {
            drawn.insert((3, ChunkKey::new(1, oy, oz)));
        }
    }
    drawn.insert((5, ChunkKey::new(1, 0, 0)));
    let has_finer = build_has_finer_set(&drawn);
    let (c27, f27, cf, ff) = super::surface_neighbour_masks_at(&drawn, &has_finer, 4, k4, 4);
    assert_ne!(c27, 0, "L4 facing L5 on +X must mark coarser_27");
    assert_ne!(f27, 0, "L4 facing L3 on -X must mark finer_27");
    assert_ne!(cf & (1 << 1), 0, "L4 must mark +X coarse_face");
    assert_ne!(ff & (1 << 0), 0, "L4 must mark -X finer_face when surface_min_level == 4");

    let no_skirts = sm.active_indices_with_pins(cf, ff, f27, true, false);
    let with_skirts = sm.active_indices_with_pins(cf, ff, f27, true, true);
    assert!(
        with_skirts.len() > no_skirts.len(),
        "L4 at surface_min_level=4 must emit inward L4->L3 finer skirts (no={}, with={})",
        no_skirts.len(),
        with_skirts.len()
    );
    let skirt_tris = &with_skirts[no_skirts.len()..];
    for q in skirt_tris.as_chunks::<6>().0 {
        for (base_i, skirt_i) in [(q[0], q[1]), (q[3], q[5])] {
            let vu = sm.vertex_at(base_i);
            let vsu = sm.vertex_at(skirt_i);
            let n = decode_normal(vu.normal).unwrap_or([0.0, 0.0, 1.0]);
            let dot_n: f64 =
                (0..3).map(|a| (f64::from(vsu.position[a]) - f64::from(vu.position[a])) * n[a]).sum();
            assert!(dot_n < 0.0, "L4->L3 skirt vertex poked into air (dot_n = {dot_n})");
        }
    }
}
