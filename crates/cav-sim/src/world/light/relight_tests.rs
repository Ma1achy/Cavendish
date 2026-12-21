//! CPU quick tests for TASK-S21-13 (`T10`): incremental relight bit-identity across 100
//! random edits, `E_min = 2^-10 * pi` cut-off bounding, 6-neighbour cover/uncover rule, chunk
//! streaming arrival, and both paired failing controls (`SkipDirtyControl` and
//! `IgnoreSixNeighboursControl`).

use std::collections::{BTreeMap, BTreeSet};

use cav_core::Vec3;
use cav_core::voxel::emitter::Lobe;
use cav_core::voxel::light::{E_MIN, cut_off_radius};
use cav_core::voxel::ray::Occupancy;
use cav_core::voxel::world::{Brick, ChunkKey, WorldGrid};

use super::super::emitters::{EmitterTree, chunk_of};
use super::super::octree::NodeKey;
use super::relight::{
    DEFAULT_MAX_BLOCK_SHIFT, DEFAULT_SHADOW_PAD_VOXELS, RelightControl, RelightEdit,
    dirty_boxes_from_tree_and_occ_boxes, emitter_cut_off_region, shadow_dirty_region,
};
use super::shadow::BlockGrid;
use super::tests::{PITCH, Rng, TestField, params};
use super::{LightParams, LightScene};

fn build_occupancy(field: &TestField) -> Occupancy {
    let mut bricks: BTreeMap<ChunkKey, Brick> = BTreeMap::new();
    for &c in field.block.iter().chain(field.emit.keys()) {
        let key = chunk_of(c);
        let b = bricks.entry(key).or_insert_with(|| Brick::empty(0, key));
        b.set([0, 1, 2].map(|a| c[a].rem_euclid(32) as u32));
    }
    let grid = WorldGrid { origin: Vec3::ZERO, pitch: PITCH, supersample: 1 };
    Occupancy::new(grid, bricks.into_values())
}

fn build_tree(field: &TestField, top: u8) -> EmitterTree {
    let chunks: Vec<ChunkKey> =
        field.emit.keys().map(|&c| chunk_of(c)).collect::<BTreeSet<_>>().into_iter().collect();
    if chunks.is_empty() {
        EmitterTree::from_chunks(Vec::new(), top).unwrap()
    } else {
        EmitterTree::build(field, &chunks, top, 1).unwrap()
    }
}

fn build_block_grid(field: &TestField, level: u32) -> BlockGrid {
    let mut grid = BlockGrid::new(level);
    for &c in field.block.iter().chain(field.emit.keys()) {
        grid.mark_voxel(c);
    }
    grid
}

fn box_overlaps(a: ([i64; 3], [i64; 3]), b: ([i64; 3], [i64; 3])) -> bool {
    (0..3).all(|d| a.0[d] < b.1[d] && b.0[d] < a.1[d])
}

#[test]
fn t10_relight_100_random_edits_match_fresh_build_bit_for_bit() {
    let top = 3u8;
    let mut field = TestField::default();
    // Seed lamps spanning chunk boundaries (0,0,0) / (1,0,0) / (0,1,0) and occluders.
    field.lamp([31, 10, 10], [20.0, 12.0, 4.0], false);
    field.lamp([15, 15, 15], [16.0, 16.0, 16.0], false);
    field.lamp([40, 20, 12], [8.0, 24.0, 12.0], true);
    field.block.insert([20, 15, 15]);
    field.block.insert([35, 10, 10]);

    let mut inc_tree = build_tree(&field, top);
    let mut inc_occ = build_occupancy(&field);
    let mut inc_scene = LightScene::new(&field, &inc_tree, Some(&inc_occ), params()).unwrap();

    // Probe points across the lit region for bit-identical irradiance checks.
    let probes: Vec<[f64; 3]> = (0..24)
        .map(|i| {
            let x = 2.0 + f64::from(i % 4) * 3.0;
            let y = 2.0 + f64::from((i / 4) % 3) * 3.5;
            let z = 2.0 + f64::from(i / 12) * 3.0;
            [x, y, z]
        })
        .collect();
    let probe_ph: Vec<[i32; 3]> =
        probes.iter().map(|p| p.map(|v| (v / (0.5 * PITCH)).round() as i32)).collect();

    // Track a cached ambient-cube grid for the SkipDirtyControl test.
    let mut cached_cubes: Vec<[[f64; 3]; 6]> =
        probes.iter().map(|&p| inc_scene.ambient_cube(p).faces).collect();
    let mut skip_dirty_cubes = cached_cubes.clone();

    let mut rng = Rng(0x2026_5211_3000_0001);
    let mut touched_count = 0usize;
    let mut covered_count = 0usize;
    let mut uncovered_count = 0usize;

    for step in 0..100u32 {
        let edit = match step {
            // Explicit cross-chunk cover & uncover edits at steps 0 and 1.
            0 => {
                field.block.insert([32, 10, 10]);
                covered_count += 1;
                RelightEdit::occluder([32, 10, 10])
            }
            1 => {
                field.block.remove(&[32, 10, 10]);
                uncovered_count += 1;
                RelightEdit::occluder([32, 10, 10])
            }
            _ => match rng.below(5) {
                // 0: add emitter
                0 => {
                    let cell = [0, 1, 2].map(|_| rng.between(4, 52));
                    let rgb = [0, 1, 2].map(|_| 10.0 + (rng.below(400) as f64) / 10.0);
                    field.block.remove(&cell);
                    field.lamp(cell, rgb, rng.below(6) == 0);
                    RelightEdit::emitter(cell)
                }
                // 1: remove emitter
                1 => {
                    if let Some(&cell) =
                        field.emit.keys().nth(rng.below(field.emit.len().max(1) as u64) as usize)
                    {
                        field.emit.remove(&cell);
                        RelightEdit::emitter(cell)
                    } else {
                        let cell = [0, 1, 2].map(|_| rng.between(4, 52));
                        field.lamp(cell, [15.0, 10.0, 5.0], false);
                        RelightEdit::emitter(cell)
                    }
                }
                // 2: recolour emitter
                2 => {
                    if let Some(&cell) =
                        field.emit.keys().nth(rng.below(field.emit.len().max(1) as u64) as usize)
                    {
                        let rgb = [0, 1, 2].map(|_| 8.0 + (rng.below(350) as f64) / 10.0);
                        let vol = field.emit.get(&cell).is_some_and(|e| e.volume);
                        field.lamp(cell, rgb, vol);
                        RelightEdit::emitter(cell)
                    } else {
                        let cell = [0, 1, 2].map(|_| rng.between(4, 52));
                        field.lamp(cell, [12.0, 8.0, 4.0], false);
                        RelightEdit::emitter(cell)
                    }
                }
                // 3: place occluder (bias half of them adjacent to an existing emitter to exercise
                // 6-neighbour face covering)
                3 => {
                    let cell = if rng.below(2) == 0 && !field.emit.is_empty() {
                        let &lamp =
                            field.emit.keys().nth(rng.below(field.emit.len() as u64) as usize).unwrap();
                        let dir = Lobe::FACES[rng.below(6) as usize].normal();
                        [0, 1, 2].map(|a| lamp[a] + dir[a])
                    } else {
                        [0, 1, 2].map(|_| rng.between(4, 52))
                    };
                    if !field.emit.contains_key(&cell) {
                        field.block.insert(cell);
                        covered_count += 1;
                    }
                    RelightEdit::occluder(cell)
                }
                // 4: remove occluder (uncovering lamp faces or opening shadow paths)
                _ => {
                    if let Some(&cell) =
                        field.block.iter().nth(rng.below(field.block.len().max(1) as u64) as usize)
                    {
                        field.block.remove(&cell);
                        uncovered_count += 1;
                        RelightEdit::occluder(cell)
                    } else {
                        let cell = [0, 1, 2].map(|_| rng.between(4, 52));
                        field.block.insert(cell);
                        RelightEdit::occluder(cell)
                    }
                }
            },
        };

        let (staged, report) = inc_scene
            .prepare_relight(
                &field,
                &[edit],
                RelightControl::None,
                DEFAULT_SHADOW_PAD_VOXELS,
                DEFAULT_MAX_BLOCK_SHIFT,
            )
            .unwrap();
        touched_count += report.dirty_chunks.len();
        inc_tree = staged.update_tree(&inc_tree, &field, RelightControl::None, 1).unwrap();
        inc_occ = build_occupancy(&field);
        inc_scene = staged.finish(&inc_tree, Some(&inc_occ)).unwrap();

        let fresh_tree = build_tree(&field, top);
        let fresh_scene = LightScene::new(&field, &fresh_tree, Some(&inc_occ), params()).unwrap();

        assert!(
            inc_scene.matches_state(&fresh_scene),
            "step {step}: incremental LightScene must match fresh build bit-for-bit"
        );
        let inc_flat = inc_scene.flatten();
        let fresh_flat = fresh_scene.flatten();
        assert_eq!(inc_flat, fresh_flat, "step {step}: FlatLight must match fresh build bit-for-bit");

        // Update cached probe cubes only for probes inside dirty boxes.
        for (i, &p) in probes.iter().enumerate() {
            let pv = p.map(|v| (v / PITCH).floor() as i64);
            let is_dirty = report
                .dirty_regions
                .iter()
                .any(|r| (0..3).all(|a| r.voxel_lo[a] <= pv[a] && pv[a] < r.voxel_hi[a]));
            if is_dirty {
                cached_cubes[i] = inc_scene.ambient_cube(p).faces;
            }
        }
        // Under SkipDirtyControl, probes are never invalidated so `skip_dirty_cubes` stays stale.
        if step < 99 {
            let (_staged_skip, skip_report) = fresh_scene
                .prepare_relight(
                    &field,
                    &[edit],
                    RelightControl::SkipDirtyControl,
                    DEFAULT_SHADOW_PAD_VOXELS,
                    DEFAULT_MAX_BLOCK_SHIFT,
                )
                .unwrap();
            assert!(skip_report.dirty_regions.is_empty(), "SkipDirtyControl must return 0 dirty regions");
        } else {
            let grid = build_block_grid(&field, 0);
            let sh = super::flat::Shadows::new(&grid);
            for (i, (&p, &ph)) in probes.iter().zip(&probe_ph).enumerate() {
                let inc_c = inc_scene.ambient_cube(p).faces;
                let fresh_c = fresh_scene.ambient_cube(p).faces;
                for f in 0..6 {
                    for c in 0..3 {
                        assert_eq!(inc_c[f][c].to_bits(), fresh_c[f][c].to_bits());
                        // Every probe inside the 16 m room is within r_cut of the edited lamps, so
                        // `cached_cubes` equals `fresh_c` bit-for-bit as well.
                        assert_eq!(cached_cubes[i][f][c].to_bits(), fresh_c[f][c].to_bits());
                    }
                }
                assert_eq!(
                    inc_flat.ambient_cube_with(ph, Some(&sh)).0,
                    fresh_flat.ambient_cube_with(ph, Some(&sh)).0
                );
            }
            // SkipDirtyControl diverges from the fresh build on the probes.
            let stale_diffs = probes
                .iter()
                .enumerate()
                .filter(|&(i, &p)| skip_dirty_cubes[i] != fresh_scene.ambient_cube(p).faces)
                .count();
            assert!(stale_diffs > 0, "SkipDirtyControl must leave stale irradiance/shadows");
            let (_staged_skip, skip_report) = fresh_scene
                .prepare_relight(
                    &field,
                    &[edit],
                    RelightControl::SkipDirtyControl,
                    DEFAULT_SHADOW_PAD_VOXELS,
                    DEFAULT_MAX_BLOCK_SHIFT,
                )
                .unwrap();
            assert!(skip_report.dirty_regions.is_empty(), "SkipDirtyControl must return 0 dirty regions");
            eprintln!(
                "T10_CPU: edits=100 dirty_chunks_total={touched_count} covered={covered_count} uncovered={uncovered_count} skip_dirty_stale_probes={stale_diffs}"
            );
        }
    }
    assert!(touched_count >= 100 && covered_count > 0 && uncovered_count > 0);
    let _ = &mut skip_dirty_cubes;

    // Paired failing control 2: IgnoreSixNeighboursControl (both cross-chunk & same-chunk).
    for (lamp, occluder) in [([31, 12, 12], [32, 12, 12]), ([10, 12, 12], [11, 12, 12])] {
        let mut ctrl_field = TestField::default();
        ctrl_field.lamp(lamp, [25.0, 12.0, 4.0], false);
        let ctrl_tree0 = build_tree(&ctrl_field, top);
        let ctrl_occ0 = build_occupancy(&ctrl_field);
        let ctrl_scene0 = LightScene::new(&ctrl_field, &ctrl_tree0, Some(&ctrl_occ0), params()).unwrap();
        let unsh_params = LightParams { shadows: false, ..params() };
        let ctrl_unsh0 = LightScene::new(&ctrl_field, &ctrl_tree0, None, unsh_params).unwrap();

        ctrl_field.block.insert(occluder);
        let ctrl_occ1 = build_occupancy(&ctrl_field);
        let fresh_tree1 = build_tree(&ctrl_field, top);
        let fresh_scene1 = LightScene::new(&ctrl_field, &fresh_tree1, Some(&ctrl_occ1), params()).unwrap();
        assert_eq!(
            fresh_tree1.get(NodeKey::chunk(chunk_of(lamp))).unwrap().flux[Lobe::PosX.index()][0],
            0,
            "fresh build must cover +x face"
        );

        let (staged_bad, _) = ctrl_scene0
            .prepare_relight(
                &ctrl_field,
                &[RelightEdit::occluder(occluder)],
                RelightControl::IgnoreSixNeighboursControl,
                DEFAULT_SHADOW_PAD_VOXELS,
                DEFAULT_MAX_BLOCK_SHIFT,
            )
            .unwrap();
        let bad_tree = staged_bad
            .update_tree(&ctrl_tree0, &ctrl_field, RelightControl::IgnoreSixNeighboursControl, 1)
            .unwrap();
        let bad_scene = staged_bad.finish(&bad_tree, Some(&ctrl_occ1)).unwrap();

        // In IgnoreSixNeighboursControl, the covered +x lamp face stays lit in the tree, in the
        // unshadowed LightScene, and in the shadowed FlatLight GPU twin!
        assert!(
            bad_tree.get(NodeKey::chunk(chunk_of(lamp))).unwrap().flux[Lobe::PosX.index()][0] > 0,
            "IgnoreSixNeighboursControl must leave covered +x face flux > 0"
        );
        let test_pt = [
            (occluder[0] as f64 + 3.5) * PITCH,
            (lamp[1] as f64 + 0.5) * PITCH,
            (lamp[2] as f64 + 0.5) * PITCH,
        ];
        let fresh_unsh = LightScene::new(&ctrl_field, &fresh_tree1, None, unsh_params).unwrap();
        let (staged_unsh, _) = ctrl_unsh0
            .prepare_relight(
                &ctrl_field,
                &[RelightEdit::occluder(occluder)],
                RelightControl::IgnoreSixNeighboursControl,
                DEFAULT_SHADOW_PAD_VOXELS,
                DEFAULT_MAX_BLOCK_SHIFT,
            )
            .unwrap();
        let bad_unsh = staged_unsh.finish(&bad_tree, None).unwrap();
        assert_eq!(fresh_unsh.ambient_cube(test_pt).faces[Lobe::NegX.index()][0], 0.0);
        assert!(bad_unsh.ambient_cube(test_pt).faces[Lobe::NegX.index()][0] > 0.05);

        let ctrl_grid = build_block_grid(&ctrl_field, 0);
        let ctrl_sh = super::flat::Shadows::new(&ctrl_grid);
        let ph = test_pt.map(|v| (v / (0.5 * PITCH)).round() as i32);
        let fresh_irr =
            fresh_scene1.flatten().ambient_cube_with(ph, Some(&ctrl_sh)).0.faces[Lobe::NegX.index()][0];
        let bad_irr =
            bad_scene.flatten().ambient_cube_with(ph, Some(&ctrl_sh)).0.faces[Lobe::NegX.index()][0];
        assert_eq!(fresh_irr, 0.0, "fresh covered +x face gives 0 irradiance on -x receiver");
        assert!(bad_irr > 0.05, "IgnoreSixNeighboursControl leaves covered face lit ({bad_irr})");
    }
}

#[test]
fn t10_dirty_boxes_bounded_by_e_min_cut_off_and_occluder_reach() {
    assert!((E_MIN - std::f64::consts::PI / 1024.0).abs() < 1e-15);
    let r_4 = cut_off_radius(4.0 * PITCH * PITCH);
    let r_100 = cut_off_radius(100.0 * PITCH * PITCH);
    assert!((r_4 - 9.027_033_33).abs() < 1e-4);
    assert!((r_100 - 45.135_166_68).abs() < 1e-4);

    let top = 4u8;
    let mut field = TestField::default();
    let near_lamp = [16, 16, 16];
    let far_lamp = [600, 16, 16]; // 146 m away, well past r_cut = 9.03 m
    field.lamp(near_lamp, [4.0, 2.0, 1.0], false);
    field.lamp(far_lamp, [4.0, 2.0, 1.0], false);

    let mut tree = build_tree(&field, top);
    let mut occ = build_occupancy(&field);
    let mut scene = LightScene::new(&field, &tree, Some(&occ), params()).unwrap();
    let far_region = ([580, 0, 0], [620, 32, 32]);

    // 1. Recolouring near_lamp dirties only within r_4 (~37 voxels), leaving far_region 0 dirty.
    field.lamp(near_lamp, [4.0, 4.0, 2.0], false);
    let (staged, rep_recolour) = scene
        .prepare_relight(
            &field,
            &[RelightEdit::emitter(near_lamp)],
            RelightControl::None,
            DEFAULT_SHADOW_PAD_VOXELS,
            DEFAULT_MAX_BLOCK_SHIFT,
        )
        .unwrap();
    assert!(!rep_recolour.dirty_regions.is_empty());
    for r in &rep_recolour.dirty_regions {
        assert!(!box_overlaps((r.voxel_lo, r.voxel_hi), far_region), "far region must stay 0 dirty");
        let max_span_m = (0..3).map(|a| r.world_hi[a] - r.world_lo[a]).fold(0.0, f64::max);
        assert!(max_span_m <= 2.0 * r_4 + 1.5, "dirty span {max_span_m} exceeds 2*r_cut + emitter width");
    }
    tree = staged.update_tree(&tree, &field, RelightControl::None, 1).unwrap();
    occ = build_occupancy(&field);
    scene = staged.finish(&tree, Some(&occ)).unwrap();

    // 2. Occluder placed inside near_lamp's r_cut (at [28, 16, 16], 3 m east) dirties only
    //    the shadow-affected sub-box behind [28, 16, 16] (clipped away from x < 18 and far_region).
    let occ_near = [28, 16, 16];
    field.block.insert(occ_near);
    let (staged, rep_occ) = scene
        .prepare_relight(
            &field,
            &[RelightEdit::occluder(occ_near)],
            RelightControl::None,
            DEFAULT_SHADOW_PAD_VOXELS,
            DEFAULT_MAX_BLOCK_SHIFT,
        )
        .unwrap();
    assert_eq!(rep_occ.dirty_regions.len(), 1);
    let shadow_box = rep_occ.dirty_regions[0];
    assert!(
        shadow_box.voxel_lo[0] >= occ_near[0] - DEFAULT_SHADOW_PAD_VOXELS,
        "shadow dirty box {:?} must clip away lit space behind lamp",
        shadow_box.voxel_lo
    );
    assert!(!box_overlaps((shadow_box.voxel_lo, shadow_box.voxel_hi), far_region));
    tree = staged.update_tree(&tree, &field, RelightControl::None, 1).unwrap();
    occ = build_occupancy(&field);
    scene = staged.finish(&tree, Some(&occ)).unwrap();

    // 3. Occluder placed strictly outside ALL emitters' r_cut (at [300, 16, 16], > 70 m from both)
    //    must produce 0 dirty boxes!
    let occ_far = [300, 16, 16];
    field.block.insert(occ_far);
    let (_staged, rep_none) = scene
        .prepare_relight(
            &field,
            &[RelightEdit::occluder(occ_far)],
            RelightControl::None,
            DEFAULT_SHADOW_PAD_VOXELS,
            DEFAULT_MAX_BLOCK_SHIFT,
        )
        .unwrap();
    assert!(
        rep_none.dirty_regions.is_empty(),
        "occluder outside every emitter's r_cut must dirty 0 regions, got {:?}",
        rep_none.dirty_regions
    );
}

#[test]
fn t10_streaming_chunk_arrival_updates_only_affected_region() {
    let top = 4u8;
    let mut field = TestField::default();
    let near_lamp = [8, 8, 8];
    let far_chunk = ChunkKey::new(20, 0, 0);
    let far_lamp = [20 * 32 + 8, 8, 8];
    field.lamp(near_lamp, [4.0, 4.0, 4.0], false);
    field.lamp(far_lamp, [8.0, 4.0, 2.0], false);
    field.block.insert([20 * 32 + 12, 8, 8]);

    let tree = build_tree(&field, top);
    let occ = build_occupancy(&field);
    let scene_partial =
        LightScene::new_with_loaded(&field, &tree, Some(&occ), params(), &|k| k != far_chunk).unwrap();
    assert!(!scene_partial.is_chunk_loaded(far_chunk));

    let vlo = far_chunk.to_array().map(|k| k * 32);
    let vhi = vlo.map(|v| v + 32);
    let tree_boxes = dirty_boxes_from_tree_and_occ_boxes(
        &tree,
        params(),
        &[(vlo, vhi)],
        DEFAULT_SHADOW_PAD_VOXELS,
        DEFAULT_MAX_BLOCK_SHIFT,
    );
    assert!(!tree_boxes.is_empty());
    let near_region = ([-10, -10, -10], [26, 26, 26]);
    for &b in &tree_boxes {
        assert!(!box_overlaps(b, near_region), "streaming far chunk must not dirty near region");
    }

    let (streamed, report) = scene_partial
        .apply_loaded_chunks(
            &field,
            &tree,
            Some(&occ),
            &[far_chunk],
            &[(vlo, vhi)],
            DEFAULT_SHADOW_PAD_VOXELS,
            DEFAULT_MAX_BLOCK_SHIFT,
        )
        .unwrap();
    assert!(streamed.is_chunk_loaded(far_chunk));
    assert_eq!(report.dirty_chunks, vec![far_chunk]);
    for r in &report.dirty_regions {
        assert!(!box_overlaps((r.voxel_lo, r.voxel_hi), near_region));
    }

    let fresh = LightScene::new(&field, &tree, Some(&occ), params()).unwrap();
    assert!(streamed.matches_state(&fresh), "streamed LightScene must match fresh build bit-for-bit");
    assert_eq!(streamed.flatten(), fresh.flatten());
}

#[test]
fn t10_shadow_block_alignment_surface_offset_volume_and_emitter_count() {
    // 1. Sub-block alignment edge case at outer_shift = 2 (b = 4): emitter [0,0,0] with low L = 0.01
    //    and occluder [3,0,0] inside the same [0..4) shadow block must still dirty the shadow block.
    let area = PITCH * PITCH;
    let r_sub = shadow_dirty_region(
        [0, 0, 0],
        0.01 * area,
        PITCH,
        [0.0; 3],
        [3, 0, 0],
        [4, 1, 1],
        DEFAULT_SHADOW_PAD_VOXELS,
        2,
    );
    assert!(r_sub.is_some(), "sub-block occluder [3,0,0] inside [0..4) block must dirty [0,0,0]");

    // 2. Large outer_shift = 5 (b = 32): aligns [33, 16, 16]..[34, 17, 17] to [32..64) and enforces
    //    pad >= 34 even when caller passes DEFAULT_SHADOW_PAD_VOXELS (10).
    let r_shift5 = shadow_dirty_region(
        [-50, 16, 16],
        1000.0 * area,
        PITCH,
        [0.0; 3],
        [33, 16, 16],
        [34, 17, 17],
        DEFAULT_SHADOW_PAD_VOXELS,
        5,
    )
    .expect("large emitter must hit outer_shift = 5 block");
    assert!(
        r_shift5.voxel_lo[0] >= -2,
        "outer_shift=5 shadow box {:?} must respect aligned b_lo(32) - pad(34)",
        r_shift5.voxel_lo
    );

    // 3. Exact 0.5-voxel surface boundary in emitter_cut_off_region: [c, c + 1] spans [-r_vox, 1 + r_vox].
    let cut = emitter_cut_off_region([0, 0, 0], 4.0 * area, PITCH, [0.0; 3]).unwrap();
    let r_vox = cut_off_radius(4.0 * area) / PITCH;
    assert_eq!(cut.voxel_lo[0], (0.0 - r_vox).floor() as i64);
    assert_eq!(cut.voxel_hi[0], (1.0 + r_vox).ceil() as i64);

    // 4. Volume emitter's isotropic flux is invariant when its 6 adjacent neighbours are covered (`IR-2`).
    let mut vol_field = TestField::default();
    let vol_cell = [12, 12, 12];
    vol_field.lamp(vol_cell, [10.0, 5.0, 2.5], true);
    let mut vol_tree = build_tree(&vol_field, 4);
    let mut vol_occ = build_occupancy(&vol_field);
    let mut vol_scene = LightScene::new(&vol_field, &vol_tree, Some(&vol_occ), params()).unwrap();
    let iso_before = vol_tree.get(NodeKey::chunk(chunk_of(vol_cell))).unwrap().flux[Lobe::Isotropic.index()];
    let mut cover_edits = Vec::new();
    for lobe in Lobe::FACES {
        let nb = [0, 1, 2].map(|a| vol_cell[a] + lobe.normal()[a]);
        vol_field.block.insert(nb);
        cover_edits.push(RelightEdit::occluder(nb));
    }
    let (staged, _) = vol_scene
        .prepare_relight(
            &vol_field,
            &cover_edits,
            RelightControl::None,
            DEFAULT_SHADOW_PAD_VOXELS,
            DEFAULT_MAX_BLOCK_SHIFT,
        )
        .unwrap();
    vol_tree = staged.update_tree(&vol_tree, &vol_field, RelightControl::None, 1).unwrap();
    vol_occ = build_occupancy(&vol_field);
    vol_scene = staged.finish(&vol_tree, Some(&vol_occ)).unwrap();
    let iso_after = vol_tree.get(NodeKey::chunk(chunk_of(vol_cell))).unwrap().flux[Lobe::Isotropic.index()];
    assert_eq!(iso_after, iso_before, "covering 6 neighbours must leave Volume isotropic flux unchanged");
    assert_eq!(
        vol_scene.flatten(),
        LightScene::new(&vol_field, &vol_tree, Some(&vol_occ), params()).unwrap().flatten()
    );

    // 5. Occluder shadowing 3 distinct emitters reports exact `affected_emitters == 3`.
    let mut multi = TestField::default();
    multi.lamp([8, 8, 8], [20.0, 20.0, 20.0], false);
    multi.lamp([8, 12, 8], [20.0, 20.0, 20.0], false);
    multi.lamp([8, 16, 8], [20.0, 20.0, 20.0], false);
    let m_tree = build_tree(&multi, 4);
    let m_occ = build_occupancy(&multi);
    let m_scene = LightScene::new(&multi, &m_tree, Some(&m_occ), params()).unwrap();
    multi.block.insert([14, 12, 8]);
    let (_staged, multi_report) = m_scene
        .prepare_relight(
            &multi,
            &[RelightEdit::occluder([14, 12, 8])],
            RelightControl::None,
            DEFAULT_SHADOW_PAD_VOXELS,
            DEFAULT_MAX_BLOCK_SHIFT,
        )
        .unwrap();
    assert_eq!(multi_report.affected_emitters, 3);
}
