//! `TASK-S6-31`: Procedural tree-rig generator and per-part materials (`docs/research/sway.md`
//! §§2.1, 2.3, 9), checking the pre-registered criteria `TRG-1 .. TRG-5` and their paired failing
//! controls in `docs/slices/S6/TASK-S6-31-report.md`.

use std::f64::consts::{PI, TAU};
use std::sync::Arc;

use cav_core::forward::{Instrument, Source, gauss_legendre};
use cav_core::polyhedral::Faceted;
use cav_core::recipe::{Layer, Recipe, Structure, banned_calls};
use cav_core::time::Time;
use cav_core::trig::sin_cos_turns;
use cav_core::voxel::graded::GradedCube;
use cav_core::voxel::kernel::{
    TreeBody, cube_difference_along, octupole_difference_along, quadrupole_difference_along,
};
use cav_core::voxel::shape::{Cuboid, Polyhedron};
use cav_core::wind::AnalyticWind;
use cav_core::{Pose, Vec3};
use cav_sim::materials::{self, MaterialSpec};
use cav_sim::read;
use cav_sim::world::{RecipeSpec, SavedWorld, WorldSpec};
use cav_sim::{
    BodySpec, Gait, GeneratedTreeRig, MAX_BONES, Motion, Rigged, SceneSpec, SwayJointSpec, SwayWindProfile,
    SwayWindSpec, TowerSpec, TreeRigSpec, chain_modes, dev, single_material_library_tree_masses,
};

/// 64-bit FNV-1a digest over `u64` words (little-endian bytes).
fn fnv1a(words: impl IntoIterator<Item = u64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn pose_words(poses: &[Pose]) -> Vec<u64> {
    let mut out = Vec::with_capacity(poses.len() * 7);
    for p in poses {
        let [x, y, z] = p.position.to_array();
        let [qx, qy, qz, qw] = [p.rotation.x, p.rotation.y, p.rotation.z, p.rotation.w];
        for v in [x, y, z, qx, qy, qz, qw] {
            let norm = if v == 0.0 { 0.0 } else { v };
            out.push(norm.to_bits());
        }
    }
    out
}

fn scene_for_generated_oak(
    generated: &GeneratedTreeRig,
    tree_pos: [f64; 3],
    tower_pos: [f64; 3],
    duration: f64,
) -> SceneSpec {
    let mut scene = dev::void();
    scene.duration = duration;
    scene.array.towers = vec![TowerSpec::at("tower-1", tower_pos)];
    scene.array.instrument.cycle = 2.0;
    scene.materials = generated.materials.clone();
    let mut body = BodySpec::moving("oak", 0.0, Motion::Static { position: tree_pos });
    body.rig = Some(Box::new(generated.rig.clone()));
    scene.bodies = vec![body];
    scene
}

// =================================================================================================
// TRG-1: Allometric 1 470 / 400 / 55 kg split across explicit graded foliage and near-radius folding,
//        paired with the single-material `Structure::Tree` failing control.

#[test]
fn trg1_allometric_mass_split_across_explicit_graded_and_folded_foliage_and_library_control() {
    // (a) Near tower: all 10 clusters lie within `near_radius_m = 25 m` (`48` bones) under the
    // exact polyhedral `Pieces` + curved `GradedCube` foliage model (`branch_attachment_z_m: Some(6.0)`).
    let mut near_spec = TreeRigSpec::sway_oak();
    near_spec.branch_attachment_z_m = Some(6.0);
    near_spec.tree_position = [8.0, 0.0, 0.0];
    near_spec.near_radius_m = 25.0;
    let near_gen = near_spec.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap();
    assert_eq!(near_gen.rig.bones.len(), 48, "8 stem + 30 branch + 10 near-field foliage bones");
    assert_eq!(near_gen.breakdown.explicit_foliage_clusters, 10);
    assert_eq!(near_gen.breakdown.folded_foliage_clusters, 0);

    let near_scene = scene_for_generated_oak(&near_gen, near_spec.tree_position, [0.0, 0.0, 0.0], 10.0);
    near_scene.validate().unwrap();
    let near_trees = near_gen.rig.trees(&near_scene.materials).unwrap();

    let (mut vox_stem, mut vox_branch, mut vox_foliage) = (0.0, 0.0, 0.0);
    let mut graded_foliage_seen = 0usize;
    for (bone, tree) in near_gen.rig.bones.iter().zip(&near_trees) {
        let m = tree.body().mass;
        if bone.name.starts_with("stem-") {
            vox_stem += m;
            assert!(tree.graded.is_empty(), "woody stem uses uniform green oak");
        } else if bone.name.starts_with("branch-") {
            vox_branch += m;
            assert!(tree.graded.is_empty(), "woody branch uses uniform oak branch");
        } else if bone.name.starts_with("foliage-") {
            vox_foliage += m;
            graded_foliage_seen += 1;
            assert!(!tree.graded.is_empty(), "near-field foliage bone must carry graded density leaves");
            assert!(tree.graded_curved, "radial crown density profile must be curved (degree 2)");
            assert!(
                tree.body().centre.z > 0.01,
                "sunlit vertical foliage gradient must lift cluster centre of mass: {:?}",
                tree.body().centre
            );
        } else {
            panic!("unexpected bone `{}`", bone.name);
        }
    }
    assert_eq!(graded_foliage_seen, 10);

    // Check core-to-corner density contrast (`>= 3x`) on the generated graded foliage material.
    let graded_mat =
        near_gen.materials.iter().find(|m| m.field.is_some()).expect("derived graded foliage material");
    let field_core = graded_mat.field.as_ref().unwrap().core();
    let fol_bone = near_gen.rig.bones.iter().find(|b| b.name == "foliage-0").unwrap();
    let cav_sim::ShapeKind::Cuboid { size: [wf, _, hf] } = fol_bone.part.kind else {
        panic!("expected Cuboid foliage cluster");
    };
    let (ax, bz) = (0.5 * wf, 0.5 * hf);
    let eval_rho = |x: f64, y: f64, z: f64| -> f64 {
        let cav_core::density::DensityField::Polynomial(terms) = &field_core else {
            panic!("expected polynomial density field");
        };
        let mut add = 0.0;
        for &([px, py, pz], coef) in terms {
            add += coef * x.powi(i32::from(px)) * y.powi(i32::from(py)) * z.powi(i32::from(pz));
        }
        graded_mat.density + add
    };
    let rho_core = eval_rho(0.0, 0.0, 0.25 * bz);
    let rho_corner = eval_rho(ax, ax, -bz);
    let contrast = rho_core / rho_corner;
    assert!(rho_corner > 0.0, "corner density must be strictly positive: {rho_corner}");
    assert!(contrast >= 3.0, "core-to-corner contrast {contrast:.2}x must be >= 3x");

    let near_poses = Arc::new(near_scene.poses());
    let near_rigged =
        Rigged::new(&near_gen.rig, &near_scene.materials, &near_poses, 0, (Time::MIN, Time::MAX), &[])
            .unwrap();
    let near_rig_mass = near_gen.rig.mass(&near_scene.materials).unwrap();

    assert!((vox_stem - 1_470.0).abs() <= 1.0e-9, "near stem mass: {vox_stem}");
    assert!((vox_branch - 400.0).abs() <= 1.0e-9, "near branch mass: {vox_branch}");
    assert!((vox_foliage - 55.0).abs() <= 1.0e-9, "near foliage mass: {vox_foliage}");
    assert!((near_rig_mass - 1_925.0).abs() <= 1.0e-9, "near rig mass: {near_rig_mass}");
    assert!((near_rigged.mass() - 1_925.0).abs() <= 1.0e-9, "near Rigged::mass: {}", near_rigged.mass());
    assert!(
        (near_rigged.leaf_mass() - 1_925.0).abs() <= 1.0e-9,
        "near Rigged::leaf_mass: {}",
        near_rigged.leaf_mass()
    );

    // (b) Straddling `near_radius_m`: tower off to one side (`[7.5, 0.0, 8.5]`, `near_radius_m = 6.0 m`)
    // so near-side clusters are explicit graded bones and far-side clusters fold into branch tips.
    let mut split_spec = TreeRigSpec::sway_oak();
    split_spec.branch_attachment_z_m = Some(6.0);
    split_spec.tree_position = [0.0, 0.0, 0.0];
    split_spec.near_radius_m = 6.0;
    let split_gen = split_spec.generate(&[], &[[7.5, 0.0, 8.5]]).unwrap();
    assert!(
        (1..10).contains(&split_gen.breakdown.explicit_foliage_clusters),
        "expected partial cluster folding, got {} explicit / {} folded",
        split_gen.breakdown.explicit_foliage_clusters,
        split_gen.breakdown.folded_foliage_clusters
    );
    assert_eq!(
        split_gen.breakdown.explicit_foliage_clusters + split_gen.breakdown.folded_foliage_clusters,
        10
    );
    let split_scene = scene_for_generated_oak(&split_gen, [0.0; 3], [7.5, 0.0, 8.5], 10.0);
    split_scene.validate().unwrap();
    let split_trees = split_gen.rig.trees(&split_scene.materials).unwrap();
    let split_stem: f64 = split_gen
        .rig
        .bones
        .iter()
        .zip(&split_trees)
        .filter(|(b, _)| b.name.starts_with("stem-"))
        .map(|(_, t)| t.body().mass)
        .sum();
    let split_poses = Arc::new(split_scene.poses());
    let split_rigged =
        Rigged::new(&split_gen.rig, &split_scene.materials, &split_poses, 0, (Time::MIN, Time::MAX), &[])
            .unwrap();
    assert!((split_stem - 1_470.0).abs() <= 1.0e-9, "split stem mass: {split_stem}");
    assert!((split_gen.breakdown.total_foliage_mass_kg() - 55.0).abs() <= 1.0e-9);
    assert!(
        (split_gen.rig.mass(&split_scene.materials).unwrap() - 1_925.0).abs() <= 1.0e-9,
        "split rig mass"
    );
    assert!((split_rigged.mass() - 1_925.0).abs() <= 1.0e-9);
    assert!((split_rigged.leaf_mass() - 1_925.0).abs() <= 1.0e-9);

    // (c) Beyond `near_radius_m`: all 10 clusters fold into their parent branch-tip bones (`38` bones).
    // `from_library_tree()` reads `Structure::Tree::boxes()` directly (uniform `1 : 1` trunk/branch
    // cylinders and a single primary-branch whorl at `z = 6.0 m`, distinct from `sway_oak()`).
    let mut far_spec = TreeRigSpec::from_library_tree();
    assert_ne!(far_spec, TreeRigSpec::sway_oak(), "from_library_tree must reflect Structure::Tree geometry");
    assert_eq!(far_spec.branch_attachment_z_m, Some(6.0));
    assert!((far_spec.stem_base_radius_m - far_spec.stem_top_radius_m).abs() <= 1.0e-15);
    assert!((far_spec.branch_base_radius_m - far_spec.branch_tip_radius_m).abs() <= 1.0e-15);
    far_spec.tree_position = [60.0, 0.0, 0.0];
    far_spec.near_radius_m = 25.0;
    let far_gen = far_spec.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap();
    assert_eq!(far_gen.rig.bones.len(), 38, "8 stem + 30 branch + 0 explicit foliage bones");
    assert_eq!(far_gen.breakdown.explicit_foliage_clusters, 0);
    assert_eq!(far_gen.breakdown.folded_foliage_clusters, 10);
    assert!(
        (far_gen.effective_stem_radii_m[0] - far_gen.effective_stem_radii_m[1]).abs() <= 1.0e-15
            && (far_gen.effective_branch_radii_m[0] - far_gen.effective_branch_radii_m[1]).abs() <= 1.0e-15,
        "from_library_tree must produce uniform cylindrical stem and branch tapers"
    );
    for b in 0..far_spec.branch_count {
        let base_bone = far_gen.rig.bones.iter().find(|bn| bn.name == format!("branch-{b}-0")).unwrap();
        assert_eq!(
            base_bone.parent.as_deref(),
            Some("stem-6"),
            "all Structure::Tree branches attach at the single z ≈ 6 m whorl"
        );
    }

    let far_scene = scene_for_generated_oak(&far_gen, far_spec.tree_position, [0.0; 3], 10.0);
    far_scene.validate().unwrap();
    let far_trees = far_gen.rig.trees(&far_scene.materials).unwrap();
    let (mut far_stem, mut far_loaded_branch) = (0.0, 0.0);
    for (bone, tree) in far_gen.rig.bones.iter().zip(&far_trees) {
        if bone.name.starts_with("stem-") {
            far_stem += tree.body().mass;
        } else {
            assert!(bone.name.starts_with("branch-"));
            far_loaded_branch += tree.body().mass;
        }
    }
    let far_poses = Arc::new(far_scene.poses());
    let far_rigged =
        Rigged::new(&far_gen.rig, &far_scene.materials, &far_poses, 0, (Time::MIN, Time::MAX), &[]).unwrap();
    assert!((far_stem - 1_470.0).abs() <= 1.0e-9, "far stem mass: {far_stem}");
    assert!(
        (far_loaded_branch - 455.0).abs() <= 1.0e-9,
        "far crown-loaded branch mass (400 + 55): {far_loaded_branch}"
    );
    assert!((far_gen.rig.mass(&far_scene.materials).unwrap() - 1_925.0).abs() <= 1.0e-9);
    assert!((far_rigged.mass() - 1_925.0).abs() <= 1.0e-9);
    assert!((far_rigged.leaf_mass() - 1_925.0).abs() <= 1.0e-9);

    // Paired failing control: single-material `Structure::Tree` at uniform `"oak"` (`750 kg/m³`),
    // cross-checked cell-for-cell against `Structure::Tree.contains(x, y, z, 2026)` across its full
    // `Structure::Tree.size()` (`10 × 10 × 13 m`) bounding box.
    let pitch_ctrl = 0.10;
    let seed_ctrl = 2026;
    let (ctrl_stem, ctrl_branch, ctrl_canopy) =
        single_material_library_tree_masses(pitch_ctrl, seed_ctrl, "oak", &[]).unwrap();
    let ctrl_total = ctrl_stem + ctrl_branch + ctrl_canopy;
    let [sx, sy, sz] = Structure::Tree.size();
    let (nx, ny, nz) = (
        (sx / pitch_ctrl).floor() as usize,
        (sy / pitch_ctrl).floor() as usize,
        (sz / pitch_ctrl).floor() as usize,
    );
    let mut contains_cells = 0usize;
    for iz in 0..nz {
        let z = ((iz as f64) + 0.5) * pitch_ctrl;
        for iy in 0..ny {
            let y = ((iy as f64) + 0.5) * pitch_ctrl;
            for ix in 0..nx {
                let x = ((ix as f64) + 0.5) * pitch_ctrl;
                if Structure::Tree.contains(x, y, z, seed_ctrl) {
                    contains_cells += 1;
                }
            }
        }
    }
    let contains_total_kg = (contains_cells as f64) * 750.0 * pitch_ctrl.powi(3);
    assert!(
        (ctrl_total - contains_total_kg).abs() <= 1.0e-9,
        "single_material_library_tree_masses ({ctrl_total} kg) must agree cell-for-cell with Structure::Tree::contains ({contains_total_kg} kg across {contains_cells} cells)"
    );
    let scale = 1_925.0 / ctrl_total;
    let (scaled_stem, scaled_branch, scaled_canopy) =
        (ctrl_stem * scale, ctrl_branch * scale, ctrl_canopy * scale);

    println!(
        "TRG-1: near (48 bones) = ({vox_stem:.12} / {vox_branch:.12} / {vox_foliage:.12} kg, contrast={contrast:.2}x, leaf_mass={:.12} kg) | \
         split ({} explicit/{} folded) = {:.12} kg | far (38 bones) = ({far_stem:.12} / {far_loaded_branch:.12} kg) | \
         control single-material `Structure::Tree` (\"oak\" 750 kg/m³) = ({ctrl_stem:.1} / {ctrl_branch:.1} / {ctrl_canopy:.1} kg, \
         rescaled to 1925 kg = {scaled_stem:.1} / {scaled_branch:.1} / {scaled_canopy:.1} kg)",
        near_rigged.leaf_mass(),
        split_gen.breakdown.explicit_foliage_clusters,
        split_gen.breakdown.folded_foliage_clusters,
        split_rigged.mass()
    );

    assert!(
        ctrl_canopy > 10_000.0 && (ctrl_canopy - 55.0).abs() > 1.0e4,
        "control: single-material oak canopy must weigh > 10 t instead of 55 kg, got {ctrl_canopy} kg"
    );
    assert!(
        scaled_canopy > 1_500.0 && scaled_stem < 300.0 && (scaled_stem - 1_470.0).abs() > 1_000.0,
        "control: even total-mass-normalised single-material Structure::Tree puts > 1500 kg in canopy ({scaled_canopy} kg) and < 300 kg in stem ({scaled_stem} kg)"
    );

    // (d) Organic multi-tiered OakBroad dome (`branch_attachment_z_m: None`): 48 near bones / 38 folded bones.
    let mut art_oak = TreeRigSpec::sway_oak();
    art_oak.tree_position = [8.0, 0.0, 0.0];
    art_oak.near_radius_m = 25.0;
    let art_near = art_oak.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap();
    assert_eq!(art_near.rig.bones.len(), 48);
    assert_eq!(art_near.breakdown.explicit_foliage_clusters, 10);
    assert!((art_near.breakdown.total_mass_kg() - 1_925.0).abs() <= 1.0e-9);
    art_oak.near_radius_m = 0.0;
    let art_far = art_oak.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap();
    assert_eq!(art_far.rig.bones.len(), 38);
    assert_eq!(art_far.breakdown.folded_foliage_clusters, 10);
    assert!((art_far.breakdown.total_mass_kg() - 1_925.0).abs() <= 1.0e-9);
}

// =================================================================================================
// TRG-2: Per-part `E / rho / damping` from `materials.ron` and `f_1` against published broadleaf
//        range and 1-D cantilever beam reference.

#[test]
fn trg2_materials_ron_per_part_properties_and_oak_f1_against_published_and_beam_values() {
    // (a) Credited tree-part entries in `scenes/materials.ron`.
    let lib = materials::library();
    assert_eq!(materials::validate(lib), Ok(()));
    for label in ["oak", "green oak", "oak bark", "oak branch", "oak foliage"] {
        let m = materials::find(&[], label).unwrap_or_else(|| panic!("missing `{label}` in materials.ron"));
        assert!(m.density > 0.0);
        assert!(m.young.is_some_and(|e| e > 0.0), "`{label}` lacks `young`");
        assert!(m.damping.is_some_and(|z| (1.0e-6..=1.0).contains(&z)), "`{label}` lacks `damping`");
        assert!(m.absorption.is_some() && m.scattering.is_some() && m.loss_factor.is_some());
        assert!(m.source.as_deref().is_some_and(|s| !s.trim().is_empty()));
    }

    // (b) Fundamental sway frequency `f_1` of the mass-to-section-consistent `1 470 / 400 / 55 kg` oak
    // (`review I1`: beam `(E I, ρ A)` derived from the exact same cross-section geometry carrying the
    // `1 470 kg` green-oak trunk and `400 kg` branch wood).
    let mut near_spec = TreeRigSpec::sway_oak();
    near_spec.near_radius_m = 50.0;
    let near_gen = near_spec.generate(&[], &[[5.0, 0.0, 0.0]]).unwrap();
    let [rs0, rs1] = near_gen.effective_stem_radii_m;
    let stem_beam_mass = near_gen.stem_density_kg_m3
        * (PI * near_spec.stem_height_m / 3.0)
        * (rs0 * rs0 + rs0 * rs1 + rs1 * rs1);
    assert!(
        (stem_beam_mass - 1_470.0).abs() <= 1.0e-9,
        "beam stem frustum must hold 1 470 kg at green-oak density, got {stem_beam_mass}"
    );
    let [rb0, rb1] = near_gen.effective_branch_radii_m;
    let len_b = (near_spec.branch_out_m.powi(2) + near_spec.branch_rise_m.powi(2)).sqrt();
    let rho_branch = materials::find(&[], &near_spec.branch_material).unwrap().density;
    let branch_beam_mass = (near_spec.branch_count as f64)
        * rho_branch
        * (PI * len_b / 3.0)
        * (rb0 * rb0 + rb0 * rb1 + rb1 * rb1);
    assert!(
        (branch_beam_mass - 400.0).abs() <= 1.0e-9,
        "beam branch frusta must hold 400 kg at oak-branch density, got {branch_beam_mass}"
    );

    let near_comp = near_gen.rig.compiled().unwrap();
    let near_modes = near_comp.sway_modes().unwrap();
    let f1_near = near_modes[0].frequency_hz;

    let mut far_spec = near_spec.clone();
    far_spec.near_radius_m = 0.0;
    let far_gen = far_spec.generate(&[], &[[5.0, 0.0, 0.0]]).unwrap();
    let far_comp = far_gen.rig.compiled().unwrap();
    let far_modes = far_comp.sway_modes().unwrap();
    let f1_far = far_modes[0].frequency_hz;

    let near_vs_far_rel = ((f1_near - f1_far) / f1_near).abs();
    let f1_stem_beam = near_gen.stem_cantilever_beam_f1_hz;
    let beam_drop_frac = (f1_stem_beam - f1_near) / f1_stem_beam;

    // `articulated.py` B2 reference (`L = 7 m`, uniform `r = 0.20 m`, dry oak `E = 11 GPa`,
    // `ρ = 750 kg/m³`, `500 kg` crown at tip).
    let ei_b2 = 11.0e9 * PI * 0.20_f64.powi(4) / 4.0;
    let ra_b2 = 750.0 * PI * 0.20_f64.powi(2);
    let f1_b2_ref = (3.0 * ei_b2 / (7.0_f64.powi(3) * (500.0 + 0.2357 * ra_b2 * 7.0))).sqrt() / TAU;

    let stem_pe_share_of = |generated: &GeneratedTreeRig, phi1: &[f64]| -> f64 {
        let Gait::Sway(sway) = &generated.rig.gait else { panic!("expected Gait::Sway") };
        let (mut stem_pe, mut total_pe) = (0.0, 0.0);
        for (j, bone) in generated.rig.bones.iter().enumerate() {
            let ov = sway.joints.iter().find(|s| s.bone == bone.name).unwrap();
            let r = ov.radius.unwrap();
            let e = ov.youngs_modulus.unwrap();
            let len = ov.length.unwrap();
            let factor = if j == 0 { sway.base_stiffness_factor } else { 1.0 };
            let kj = factor * e * (0.25 * PI * r.powi(4)) / len;
            let pe = kj * phi1[j] * phi1[j];
            total_pe += pe;
            if bone.name.starts_with("stem-") {
                stem_pe += pe;
            }
        }
        stem_pe / total_pe
    };
    let stem_pe_share_7m = stem_pe_share_of(&near_gen, &near_modes[0].joint_angles);

    // Note (`review I1` & re-review `I1`/`I2`, recorded in `TASK-S6-31-report.md` §§3, 4, 6):
    // Compressing Jenkins et al.'s `1 470 kg` whole-bole fresh mass into `signal_sizes.py`'s `7.0 m`
    // clear trunk yields a squat `DBH ≈ 63.7 cm` (`L/D ≈ 9.9`) bole whose mass-consistent
    // `f_1 = 3.1596 Hz` and `stem_pe_share = 55.9 %` FAIL pre-registered `TRG-2(b)`'s `0.35..=1.80 Hz`
    // frequency range and `> 85 %` stem strain-energy clauses (and `sway.md` §2.1's `0.1..=1.0 Hz`).
    // We pin those two misses explicitly so they cannot silently pass before the owner rules, and
    // assert the unmoved `TRG-2(b)` clauses (`near_vs_far_rel <= 0.01` and `beam_drop_frac <= 0.30`).
    assert!(
        f1_near > 1.80 && stem_pe_share_7m < 0.85,
        "pre-registered TRG-2(b) 0.35..=1.80 Hz and > 85% stem PE clauses are MISSED on 7 m sway_oak() (f1={f1_near:.4} Hz, stem PE={:.1}%), pinned until the owner rules",
        100.0 * stem_pe_share_7m
    );
    assert!(
        near_vs_far_rel <= 0.01,
        "explicit vs folded foliage f_1 difference ({:.4}%) must be <= 1%",
        100.0 * near_vs_far_rel
    );
    assert!(
        f1_near < f1_stem_beam && beam_drop_frac <= 0.30,
        "3-D branched 7 m oak f_1 ({f1_near:.4} Hz) must sit within 30% below 1-D 7 m tip-lumped tapered stem beam ({f1_stem_beam:.4} Hz)"
    );

    // Post-hoc addendum (NOT pre-registered in §1): 15.0 m full-leader bole carrying the exact same
    // 1 470 / 400 / 55 kg allometric split (`DBH ≈ 46.1 cm`), recorded for the owner's ruling.
    let mut slender_spec = near_spec.clone();
    slender_spec.stem_height_m = 15.0;
    let slender_gen = slender_spec.generate(&[], &[[5.0, 0.0, 0.0]]).unwrap();
    let [srs0, srs1] = slender_gen.effective_stem_radii_m;
    let slender_stem_beam_mass = slender_gen.stem_density_kg_m3
        * (PI * slender_spec.stem_height_m / 3.0)
        * (srs0 * srs0 + srs0 * srs1 + srs1 * srs1);
    assert!((slender_stem_beam_mass - 1_470.0).abs() <= 1.0e-9);
    let slender_modes = slender_gen.rig.compiled().unwrap().sway_modes().unwrap().to_vec();
    let f1_slender = slender_modes[0].frequency_hz;
    let f1_slender_beam = slender_gen.stem_cantilever_beam_f1_hz;
    let slender_beam_drop = (f1_slender_beam - f1_slender) / f1_slender_beam;
    let stem_pe_share_15m = stem_pe_share_of(&slender_gen, &slender_modes[0].joint_angles);
    assert!(
        (0.1..=1.0).contains(&f1_slender) && (0.35..=1.80).contains(&f1_slender),
        "post-hoc 15 m mass-consistent oak f_1 ({f1_slender:.4} Hz) lies in sway.md §2.1's 0.1..=1.0 Hz and 0.35..=1.80 Hz"
    );
    assert!(
        stem_pe_share_15m > 0.85,
        "post-hoc 15 m full-leader bole mode 1 has > 85% stem strain energy, got {:.1}%",
        100.0 * stem_pe_share_15m
    );
    assert!(
        f1_slender < f1_slender_beam && slender_beam_drop <= 0.30,
        "post-hoc 15 m branched oak f_1 ({f1_slender:.4} Hz) sits within 30% below 1-D 15 m beam ({f1_slender_beam:.4} Hz)"
    );

    // (c) Scaling per-part `young` by `2x` in `scene_materials` scales `f_1` by `sqrt(2)` to <= 1e-12;
    //     scaling per-part `damping` changes near-resonance harmonic response by > 10%.
    let doubled_mats: Vec<MaterialSpec> = ["green oak", "oak branch", "oak foliage"]
        .into_iter()
        .map(|label| {
            let mut m = materials::find(&[], label).unwrap().clone();
            m.young = m.young.map(|e| 2.0 * e);
            m
        })
        .collect();
    let doubled_gen = near_spec.generate(&doubled_mats, &[[5.0, 0.0, 0.0]]).unwrap();
    let f1_doubled = doubled_gen.rig.compiled().unwrap().sway_modes().unwrap()[0].frequency_hz;
    let e_scale_err = ((f1_doubled / f1_near) - 2.0_f64.sqrt()).abs() / 2.0_f64.sqrt();
    assert!(e_scale_err <= 1.0e-12, "doubling E must scale f_1 by sqrt(2), rel err = {e_scale_err:e}");

    // Resonance-band harmonic test for per-part `damping` propagation from `materials.ron`.
    let mut res_spec = far_spec.clone();
    res_spec.wind = Some(SwayWindSpec {
        seed: 99,
        direction: [1.0, 0.0],
        ground_z: 0.0,
        reference_height: 10.0,
        u_star: 0.50,
        profile: SwayWindProfile::PowerLaw { reference_speed: 8.0, exponent: 0.15, displacement: 0.0 },
        gust_harmonics: 1,
        min_frequency: 0.96 * f1_far,
        max_frequency: 1.04 * f1_far,
        lateral_scale: 0.0,
        lateral_spread: 0.0,
    });
    let low_damp_gen = res_spec.generate(&[], &[]).unwrap();
    let high_damp_mats: Vec<MaterialSpec> = ["green oak", "oak branch", "oak foliage"]
        .into_iter()
        .map(|label| {
            let mut m = materials::find(&[], label).unwrap().clone();
            m.damping = m.damping.map(|z| (3.0 * z).min(0.95));
            m
        })
        .collect();
    let high_damp_gen = res_spec.generate(&high_damp_mats, &[]).unwrap();
    let low_comp = low_damp_gen.rig.compiled().unwrap();
    let high_comp = high_damp_gen.rig.compiled().unwrap();
    let core_w = AnalyticWind::new(res_spec.wind.unwrap().to_core_spec()).unwrap();
    let f_harm = core_w.u_harmonics()[0].frequency_hz;
    let peak_root_osc = |comp: &cav_sim::CompiledRig| -> f64 {
        let vals: Vec<f64> = (0..16)
            .map(|k| {
                let t = Time::from_seconds((k as f64) / (16.0 * f_harm));
                let q = comp.local_turn(0, t);
                let sin_half = (q.x * q.x + q.y * q.y + q.z * q.z).sqrt();
                2.0 * sin_half * q.y.signum()
            })
            .collect();
        let mean = vals.iter().sum::<f64>() / (vals.len() as f64);
        vals.iter().map(|v| (v - mean).abs()).fold(0.0, f64::max)
    };
    let amp_low_z = peak_root_osc(&low_comp);
    let amp_high_z = peak_root_osc(&high_comp);
    let damp_change = ((amp_low_z - amp_high_z) / amp_low_z).abs();
    assert!(
        amp_high_z < amp_low_z && damp_change > 0.10,
        "tripling per-part damping must reduce near-resonance sway amplitude by > 10% (low={amp_low_z:e}, high={amp_high_z:e})"
    );

    // Paired failing controls:
    // (a) Un-loaded bare 7 m dry-oak cylinder (`4.342 Hz`) lies outside `0.35 .. 1.80 Hz`, and halving
    //     stem `young` shifts `f_1` by > 25%.
    let f1_bare = chain_modes(8, 7.0, ei_b2, ra_b2).unwrap()[0].frequency_hz;
    assert!(f1_bare > 1.80, "control: bare unloaded 7 m oak stem f_1 ({f1_bare} Hz) exceeds 1.80 Hz");
    let mut half_stem_mat = materials::find(&[], "green oak").unwrap().clone();
    half_stem_mat.young = half_stem_mat.young.map(|e| 0.5 * e);
    let f1_half_stem_7m = near_spec
        .generate(std::slice::from_ref(&half_stem_mat), &[[5.0, 0.0, 0.0]])
        .unwrap()
        .rig
        .compiled()
        .unwrap()
        .sway_modes()
        .unwrap()[0]
        .frequency_hz;
    let half_stem_shift_7m = ((f1_near - f1_half_stem_7m) / f1_near).abs();
    // Pre-registered control (a) (`> 25 %` f_1 shift on halving stem E) FAILS on the squat 7 m
    // `sway_oak()` (`21.4 %`, because the 7 m trunk holds only 55.9 % of mode-1 strain energy);
    // assert the miss explicitly (`< 0.25`) rather than weakening the threshold.
    assert!(
        half_stem_shift_7m < 0.25,
        "pre-registered > 25% half-stem-E control is MISSED on 7 m sway_oak() ({:.1}% < 25%), pinned until the owner rules",
        100.0 * half_stem_shift_7m
    );
    // Post-hoc addendum (NOT pre-registered in §1): on the 15.0 m full-leader bole (`99.4 %` stem PE),
    // halving stem E shifts `f_1` by `29.2 % > 25 %`.
    let f1_half_stem = slender_spec
        .generate(&[half_stem_mat], &[[5.0, 0.0, 0.0]])
        .unwrap()
        .rig
        .compiled()
        .unwrap()
        .sway_modes()
        .unwrap()[0]
        .frequency_hz;
    let half_stem_shift = ((f1_slender - f1_half_stem) / f1_slender).abs();
    assert!(
        half_stem_shift > 0.25,
        "post-hoc 15 m addendum: halving stem E shifts f_1 by > 25%, got {half_stem_shift}"
    );

    // (b) Material without `young` (`"water"`) or missing material is refused in words.
    let mut water_stem = near_spec.clone();
    water_stem.stem_material = "water".into();
    let water_err = water_stem.generate(&[], &[]).unwrap_err();
    assert!(water_err.contains("water") && water_err.contains("young"), "{water_err}");

    let mut unknown_mat = near_spec;
    unknown_mat.branch_material = "unobtainium".into();
    let unknown_err = unknown_mat.generate(&[], &[]).unwrap_err();
    assert!(unknown_err.contains("unobtainium"), "{unknown_err}");

    println!(
        "TRG-2: 7m sway_oak (r={rs0:.4}->{rs1:.4} m): f1_near={f1_near:.4} Hz (stem PE={:.1}% [FAILED >85%], FAILED 0.35..1.80 Hz), f1_far={f1_far:.4} Hz (diff={:.3}%), \
         1-D 7m beam={f1_stem_beam:.4} Hz ({:+.1}%), 7m half-E shift={:.1}% [FAILED >25%] | post-hoc 15m bole (r={srs0:.4}->{srs1:.4} m): f1={f1_slender:.4} Hz (stem PE={:.1}%), \
         1-D 15m beam={f1_slender_beam:.4} Hz ({:+.1}%), 15m half-E shift={:.1}% | B2 ref={f1_b2_ref:.4} Hz | \
         2x E rel err={e_scale_err:.2e}, 3x damping drop={:.1}% | bare={f1_bare:.3} Hz",
        100.0 * stem_pe_share_7m,
        100.0 * near_vs_far_rel,
        -100.0 * beam_drop_frac,
        100.0 * half_stem_shift_7m,
        100.0 * stem_pe_share_15m,
        -100.0 * slender_beam_drop,
        100.0 * half_stem_shift,
        100.0 * damp_change
    );
}

// =================================================================================================
// TRG-3: Turned graded-foliage gravity read, near-vs-folded far-field agreement, and thread/scrub
//        bit-identity (split into `trg3a`, `trg3b` and `trg3c` so Nextest runs all three well below
//        the quick-tier per-test timeout).

fn trg3_storm_wind() -> SwayWindSpec {
    SwayWindSpec {
        seed: 20261210,
        direction: [0.85, 0.526_782_687_642_637_1],
        ground_z: 0.0,
        reference_height: 10.0,
        u_star: 1.15,
        profile: SwayWindProfile::LogLaw { roughness_length: 0.12, displacement: 0.0 },
        gust_harmonics: 32,
        min_frequency: 0.05,
        max_frequency: 3.0,
        lateral_scale: 1.0,
        lateral_spread: 2.8,
    }
}

#[test]
fn trg3a_turned_graded_foliage_read_and_wind_controls() {
    let storm_wind = trg3_storm_wind();

    // (a) Swaying 48-bone oak with explicit curved graded-density foliage at `8 m` from an AION-10 tower.
    let mut near_spec = TreeRigSpec::sway_oak();
    near_spec.branch_attachment_z_m = Some(6.0);
    near_spec.tree_position = [8.0, 0.5, 0.0];
    near_spec.near_radius_m = 25.0;
    near_spec.wind = Some(storm_wind);
    let near_gen = near_spec.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap();
    let near_scene = scene_for_generated_oak(&near_gen, near_spec.tree_position, [0.0, 0.0, 0.0], 6.0);
    near_scene.validate().unwrap();

    let near_poses = Arc::new(near_scene.poses());
    let near_rigged =
        Rigged::new(&near_gen.rig, &near_scene.materials, &near_poses, 0, (Time::MIN, Time::MAX), &[])
            .unwrap();
    let graded_ledger = near_rigged.graded_ledger().expect("graded foliage bones must attach GradedLedger");
    let gl_bound_t0 = graded_ledger.difference(
        Vec3::ZERO,
        [0.0, Instrument::aion10().ifo_separation],
        0.30,
        1.90,
        Time::ZERO,
    );
    assert!(
        gl_bound_t0[0] > 0.0 && gl_bound_t0[1] > 0.0,
        "GradedLedger must report strictly positive residual on both interferometers: {gl_bound_t0:?}"
    );

    let near_sig = read::signal(&near_scene).unwrap();
    assert!(near_sig.settled, "swaying graded-foliage oak must settle cleanly: {:?}", near_sig.warnings);
    assert!(near_sig.estimate > 0.0 && near_sig.estimate.is_finite());

    // Explicitly verify that `GradedLedger` adds a positive line into `near_sig.estimate` compared to
    // the identical 48-bone swaying scene without the foliage density field (`field = None`).
    let mut ungraded_scene = near_scene.clone();
    for m in &mut ungraded_scene.materials {
        m.field = None;
    }
    let ungraded_sig = read::signal(&ungraded_scene).unwrap();
    assert!(
        near_sig.estimate > ungraded_sig.estimate,
        "graded foliage ledger must strictly increase Signal::estimate ({:e} vs ungraded {:e} rad)",
        near_sig.estimate,
        ungraded_sig.estimate
    );

    // Two independent references across `6` gust instants:
    // 1. Pre-registered `TRG-3 (a)` per-bone rotated-arm (`Rᵀ(p − x)`, `Rᵀẑ`) leaf-by-leaf reference
    //    (`<= 1e-12 rad`), where every full `GradedCube` foliage leaf is integrated independently over
    //    its cell by `4 × 4 × 4` Gauss–Legendre quadrature of `ρ̄ + g · u` plus its curvature moments
    //    (zero calls to `TreeBody::difference_turned` or `GradedCube::difference_along`);
    // 2. Continuous world-space reference (`Faceted` closed form on the 38 posed woody polyhedra +
    //    `2³ × 5³` world-space Gauss–Legendre integral of the continuous degree-2 polynomial density on
    //    the 10 posed foliage cuboids), checking that the octree cut-cell + graded-cell discretisation
    //    error is strictly bounded by `near_sig.estimate` and `<= 1e-7 rad`.
    let trees = near_gen.rig.trees(&near_scene.materials).unwrap();
    let body_pos = Vec3::from_array(near_spec.tree_position);
    let compiled = near_gen.rig.compiled().unwrap();
    let instrument = Instrument::aion10();
    let ins_scale = (instrument.phase_scale() * 2.0 * instrument.half_sequence).abs();
    let heights = [0.0, instrument.ifo_separation];
    let (lower_arm, upper_arm) = (0.30, 1.90);
    let gap = lower_arm - upper_arm;
    let gl4 = gauss_legendre(4);
    let gl5 = gauss_legendre(5);
    let graded_fol_mat = near_gen.materials.iter().find(|m| m.field.is_some()).unwrap();
    let cav_core::density::DensityField::Polynomial(fol_terms) =
        graded_fol_mat.field.as_ref().unwrap().core()
    else {
        panic!("expected polynomial foliage density field");
    };
    let eval_fol_rho = |p_loc: Vec3| -> f64 {
        let mut s = graded_fol_mat.density;
        for &([px, py, pz], c) in &fol_terms {
            s += c * p_loc.x.powi(i32::from(px)) * p_loc.y.powi(i32::from(py)) * p_loc.z.powi(i32::from(pz));
        }
        s
    };

    let gust_times = [0.35, 1.80, 3.45, 5.10, 7.25, 9.60].map(Time::from_seconds);
    let mut worst_turned_vs_ref_rad = 0.0_f64;
    let mut worst_world_continuous_rad = 0.0_f64;
    for &t in &gust_times {
        let got = near_rigged.difference(Vec3::ZERO, heights, lower_arm, upper_arm, t);
        let poses = compiled.transforms(t);
        let mut leaf_rot_sum = [0.0; 2];
        let mut world_cont_sum = [0.0; 2];
        for (i, bone) in near_gen.rig.bones.iter().enumerate() {
            let rot = poses[i].rotation;
            assert!(!rot.is_identity(), "storm sway must turn bone `{}`", bone.name);
            let rest_c = Vec3::from_array(bone.centre);
            let bone_world = body_pos + poses[i].apply(rest_c);
            let dir_b = rot.rotate_inverse(Vec3::Z);
            let tree = &trees[i];

            // Reference 1: per-bone rotated-arm (`Rᵀ(p − x)`, `Rᵀẑ`) leaf-by-leaf evaluation.
            for (ifo, &h0) in heights.iter().enumerate() {
                let top_b = rot.rotate_inverse(Vec3::new(0.0, 0.0, h0 + upper_arm) - bone_world);
                let bot_b = top_b + dir_b * gap;
                for leaf in &tree.leaves {
                    if let Some(cut) = tree.cut_of(leaf) {
                        if !tree.graded.is_empty() {
                            let m = tree.leaf_moments(leaf);
                            let d = top_b - m.centre;
                            leaf_rot_sum[ifo] +=
                                quadrupole_difference_along(m.mass, &m.second, d, dir_b, gap)
                                    + octupole_difference_along(&m.third, d, dir_b, gap);
                        } else {
                            let mass = tree.leaf_mass(leaf);
                            let second = cut.piece.second.map(|s| tree.density * s);
                            let third = cut.piece.third.map(|s| tree.density * s);
                            let d = top_b - cut.piece.centroid;
                            leaf_rot_sum[ifo] += quadrupole_difference_along(mass, &second, d, dir_b, gap)
                                + octupole_difference_along(&third, d, dir_b, gap);
                        }
                    } else if let Some(m) = tree.graded_of(leaf) {
                        let s = tree.side(leaf.level);
                        let cell_c = tree.block_centre(leaf.key, leaf.level);
                        let g = GradedCube::of(m, cell_c, s, tree.graded_curved, f64::INFINITY);
                        let rho_bar = g.mass / (s * s * s);
                        let jac = 0.125 * s * s * s;
                        let mut lin_gl = 0.0;
                        for &(gx, wx) in &gl4 {
                            let ux = 0.5 * s * gx;
                            for &(gy, wy) in &gl4 {
                                let uy = 0.5 * s * gy;
                                for &(gz, wz) in &gl4 {
                                    let u = Vec3::new(ux, uy, 0.5 * s * gz);
                                    let dm = (rho_bar + g.gradient.dot(u)) * (jac * wx * wy * wz);
                                    let x_node = cell_c + u;
                                    let du = top_b - x_node;
                                    let dl = bot_b - x_node;
                                    let (a, b) = (du.length(), dl.length());
                                    lin_gl += -dm * gap * dir_b.dot(du + dl) / (a * b * (a + b));
                                }
                            }
                        }
                        let d = top_b - cell_c;
                        let curv = quadrupole_difference_along(0.0, &g.second, d, dir_b, gap)
                            + octupole_difference_along(&g.third, d, dir_b, gap);
                        leaf_rot_sum[ifo] += lin_gl + curv;
                    } else {
                        let s = tree.side(leaf.level);
                        let cell_c = tree.block_centre(leaf.key, leaf.level);
                        leaf_rot_sum[ifo] +=
                            cube_difference_along(tree.leaf_mass(leaf), s, top_b - cell_c, dir_b, gap);
                    }
                }
            }

            // Reference 2: continuous world-space `Faceted` + degree-2 polynomial 3-D quadrature.
            let mat_label = bone.part.material.as_deref().unwrap();
            let mat = materials::find(&near_scene.materials, mat_label).unwrap();
            if mat.field.is_none() {
                let world_faceted = match &bone.part.kind {
                    cav_sim::ShapeKind::Cuboid { size } => {
                        let (hx, hy, hz) = (0.5 * size[0], 0.5 * size[1], 0.5 * size[2]);
                        let mut pts = Vec::with_capacity(8);
                        for sx in [-hx, hx] {
                            for sy in [-hy, hy] {
                                for sz in [-hz, hz] {
                                    pts.push(body_pos + poses[i].apply(rest_c + Vec3::new(sx, sy, sz)));
                                }
                            }
                        }
                        let hull = Polyhedron::hull(&pts).unwrap();
                        Faceted::from_polyhedron(&hull).unwrap()
                    }
                    cav_sim::ShapeKind::Polyhedron { vertices } => {
                        let pts: Vec<Vec3> = vertices
                            .iter()
                            .map(|v| body_pos + poses[i].apply(rest_c + Vec3::from_array(v.0)))
                            .collect();
                        let hull = Polyhedron::hull(&pts).unwrap();
                        Faceted::from_polyhedron(&hull).unwrap()
                    }
                    other => panic!("unexpected woody shape {other:?}"),
                };
                for (ifo, &h0) in heights.iter().enumerate() {
                    let p_lo = Vec3::new(0.0, 0.0, h0 + lower_arm);
                    let p_hi = Vec3::new(0.0, 0.0, h0 + upper_arm);
                    world_cont_sum[ifo] += world_faceted.potential(mat.density, p_hi)
                        - world_faceted.potential(mat.density, p_lo);
                }
            } else {
                let cav_sim::ShapeKind::Cuboid { size: [sx, sy, sz] } = bone.part.kind else {
                    panic!("expected Cuboid foliage cluster");
                };
                let sub = 2usize;
                let (dx, dy, dz) = (sx / (sub as f64), sy / (sub as f64), sz / (sub as f64));
                let jac = 0.125 * dx * dy * dz;
                for ix in 0..sub {
                    let cx0 = -0.5 * sx + (ix as f64 + 0.5) * dx;
                    for iy in 0..sub {
                        let cy0 = -0.5 * sy + (iy as f64 + 0.5) * dy;
                        for iz in 0..sub {
                            let cz0 = -0.5 * sz + (iz as f64 + 0.5) * dz;
                            for &(gx, wx) in &gl5 {
                                let lx = cx0 + 0.5 * dx * gx;
                                for &(gy, wy) in &gl5 {
                                    let ly = cy0 + 0.5 * dy * gy;
                                    for &(gz, wz) in &gl5 {
                                        let lz = cz0 + 0.5 * dz * gz;
                                        let loc = Vec3::new(lx, ly, lz);
                                        let dm = eval_fol_rho(loc) * (jac * wx * wy * wz);
                                        let xw = body_pos + poses[i].apply(rest_c + loc);
                                        for (ifo, &h0) in heights.iter().enumerate() {
                                            let p_lo = Vec3::new(0.0, 0.0, h0 + lower_arm);
                                            let p_hi = Vec3::new(0.0, 0.0, h0 + upper_arm);
                                            let (a, b) = ((p_hi - xw).length(), (p_lo - xw).length());
                                            world_cont_sum[ifo] +=
                                                -dm * gap * ((p_hi.z - xw.z) + (p_lo.z - xw.z))
                                                    / (a * b * (a + b));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let _ = Cuboid { centre: Vec3::ZERO, half: Vec3::new(0.5, 0.5, 0.5) };
        let leaf_err = ((got[0] - leaf_rot_sum[0]).abs().max((got[1] - leaf_rot_sum[1]).abs())) * ins_scale;
        let cont_err =
            ((got[0] - world_cont_sum[0]).abs().max((got[1] - world_cont_sum[1]).abs())) * ins_scale;
        worst_turned_vs_ref_rad = worst_turned_vs_ref_rad.max(leaf_err);
        worst_world_continuous_rad = worst_world_continuous_rad.max(cont_err);
    }
    assert!(
        worst_turned_vs_ref_rad <= 1.0e-12,
        "Rigged vs independent per-bone rotated-arm leaf-by-leaf reference: {worst_turned_vs_ref_rad:e} rad"
    );
    assert!(
        worst_world_continuous_rad <= near_sig.estimate && worst_world_continuous_rad <= 1.0e-7,
        "Rigged vs continuous world-space Faceted + degree-2 polynomial integral ({worst_world_continuous_rad:e} rad) must sit within audited estimate ({:e} rad) and <= 1e-7 rad",
        near_sig.estimate
    );

    // Direct 3-D oblique verification of `GradedCube::difference_along` across all three regimes:
    // near (`Faceted::field_linear`, `< 5 * side`), medium (`LINEAR_POINTS` + curvature moments), and
    // far (dipole + octupole series), along the exact rational unit direction `(0.48, -0.64, 0.60)`.
    let fol_idx = near_gen.rig.bones.iter().position(|b| b.name == "foliage-0").unwrap();
    let fol_tree = &trees[fol_idx];
    let sample_leaf = fol_tree.leaves.iter().find(|l| fol_tree.cut_of(l).is_none()).unwrap();
    let sample_s = fol_tree.side(sample_leaf.level);
    let sample_c = fol_tree.block_centre(sample_leaf.key, sample_leaf.level);
    let sample_g = GradedCube::of(
        fol_tree.graded_of(sample_leaf).unwrap(),
        sample_c,
        sample_s,
        fol_tree.graded_curved,
        f64::INFINITY,
    );
    let dir_obl = Vec3::new(0.48, -0.64, 0.60);
    let gap_obl = 0.15;
    let gl6 = gauss_legendre(6);
    for dist_scale in [3.2_f64, 8.5, 45.0] {
        let d_obl = Vec3::new(0.60, -0.45, 0.80).normalised() * (dist_scale * sample_s);
        let got_obl = sample_g.difference_along(d_obl, dir_obl, gap_obl);
        let bot_obl = d_obl + dir_obl * gap_obl;
        let rho_bar = sample_g.mass / (sample_s * sample_s * sample_s);
        // `2³ × 6³` Gauss–Legendre integration of `ρ̄ + g · u` over `[-s/2, s/2]³`.
        let sub = 2usize;
        let ds = sample_s / (sub as f64);
        let jac = 0.125 * ds * ds * ds;
        let mut ref_obl = 0.0;
        for ix in 0..sub {
            let cx0 = -0.5 * sample_s + (ix as f64 + 0.5) * ds;
            for iy in 0..sub {
                let cy0 = -0.5 * sample_s + (iy as f64 + 0.5) * ds;
                for iz in 0..sub {
                    let cz0 = -0.5 * sample_s + (iz as f64 + 0.5) * ds;
                    for &(gx, wx) in &gl6 {
                        let ux = cx0 + 0.5 * ds * gx;
                        for &(gy, wy) in &gl6 {
                            let uy = cy0 + 0.5 * ds * gy;
                            for &(gz, wz) in &gl6 {
                                let uz = cz0 + 0.5 * ds * gz;
                                let u = Vec3::new(ux, uy, uz);
                                let dm = (rho_bar + sample_g.gradient.dot(u)) * (jac * wx * wy * wz);
                                let du = d_obl - u;
                                let dl = bot_obl - u;
                                let (a, b) = (du.length(), dl.length());
                                ref_obl += -dm * gap_obl * dir_obl.dot(du + dl) / (a * b * (a + b));
                            }
                        }
                    }
                }
            }
        }
        let reach = 0.5 * sample_s * 3.0_f64.sqrt();
        if d_obl.length().min(bot_obl.length()) >= 2.0 * reach {
            ref_obl += quadrupole_difference_along(0.0, &sample_g.second, d_obl, dir_obl, gap_obl)
                + octupole_difference_along(&sample_g.third, d_obl, dir_obl, gap_obl);
        }
        let obl_err_rad = (got_obl - ref_obl).abs() * ins_scale;
        assert!(
            obl_err_rad <= 1.0e-12,
            "GradedCube::difference_along regime {dist_scale}x side error: {obl_err_rad:e} rad"
        );
    }

    // Continuity seam between unturned `GradedCube::difference` and turned `difference_along`, plus
    // 90° vertical-dipole rotation response.
    let q_90y = cav_core::Quat::from_axis_turns(Vec3::Y, 0.25); // 90° about +y
    let solid_fol = near_gen.rig.bones[fol_idx].part.kind.solid().unwrap();
    let solids_fol = cav_core::voxel::cut::piece_solids(solid_fol.as_ref(), fol_tree).unwrap();
    let turned_fol =
        TreeBody::with_pieces(fol_tree, solids_fol, |_| Vec3::new(6.0, 1.5, 2.0)).turned(move |_| q_90y);
    let tiny_q = cav_core::Quat::from_axis_turns(Vec3::Y, 1.0e-13);
    let solids_fol2 = cav_core::voxel::cut::piece_solids(solid_fol.as_ref(), fol_tree).unwrap();
    let tiny_turned =
        TreeBody::with_pieces(fol_tree, solids_fol2, |_| Vec3::new(6.0, 1.5, 2.0)).turned(move |_| tiny_q);
    let solids_fol3 = cav_core::voxel::cut::piece_solids(solid_fol.as_ref(), fol_tree).unwrap();
    let unturned_fol = TreeBody::with_pieces(fol_tree, solids_fol3, |_| Vec3::new(6.0, 1.5, 2.0));
    let d_tiny = tiny_turned.difference(Vec3::ZERO, [0.0, 5.0], 0.30, 1.90, Time::ZERO);
    let d_zero = unturned_fol.difference(Vec3::ZERO, [0.0, 5.0], 0.30, 1.90, Time::ZERO);
    let d_90 = turned_fol.difference(Vec3::ZERO, [0.0, 5.0], 0.30, 1.90, Time::ZERO);
    let seam_rad = ((d_tiny[0] - d_zero[0]).abs().max((d_tiny[1] - d_zero[1]).abs())) * ins_scale;
    assert!(seam_rad <= 1.0e-12, "unturned vs tiny-turned graded seam: {seam_rad:e} rad");
    assert!((d_90[0] - d_zero[0]).abs() * ins_scale > 1.0e-9, "90° turn moves vertical dipole");

    // Control (b): `seed ^ 1` and `scale = 0.0` at 8 m move gradiometer readings by > 1e-3 rad.
    let mut seed_spec = near_spec.clone();
    seed_spec.wind.as_mut().unwrap().seed ^= 1;
    let seed_gen = seed_spec.generate(&[], &[[0.0; 3]]).unwrap();
    let seed_sig =
        read::signal(&scene_for_generated_oak(&seed_gen, near_spec.tree_position, [0.0; 3], 6.0)).unwrap();
    let seed_diff = near_sig
        .gradiometer
        .iter()
        .zip(&seed_sig.gradiometer)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);

    let mut still_scene = near_scene.clone();
    if let Gait::Sway(sw) = &mut still_scene.bodies[0].rig.as_mut().unwrap().gait {
        sw.scale = 0.0;
    }
    let still_sig = read::signal(&still_scene).unwrap();
    let still_diff = near_sig
        .gradiometer
        .iter()
        .zip(&still_sig.gradiometer)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);

    println!(
        "TRG-3a: turned graded leaf-rot ref err={worst_turned_vs_ref_rad:.3e} rad, world continuous err={worst_world_continuous_rad:.3e} rad (seam={seam_rad:.3e} rad, estimate={:.3e} rad) | controls: seed^1={seed_diff:.3e} rad, scale=0={still_diff:.3e} rad",
        near_sig.estimate
    );

    assert!(seed_diff > 1.0e-3, "control: seed^1 at 8 m must move signal by > 1 mrad, got {seed_diff:e}");
    assert!(still_diff > 1.0e-3, "control: scale=0 at 8 m must move signal by > 1 mrad, got {still_diff:e}");
}

fn compare_folded_vs_explicit_at(distance_m: f64, with_drop_ctrl: bool) -> (f64, f64) {
    let storm_wind = trg3_storm_wind();
    let shot_times: Vec<Time> = (0..8).map(|k| Time::from_seconds(2.0 + 1.25 * f64::from(k))).collect();
    let pos = [distance_m, 0.0, 0.0];
    let mut exp_spec = TreeRigSpec::sway_oak();
    exp_spec.branch_attachment_z_m = Some(6.0);
    exp_spec.tree_position = pos;
    exp_spec.near_radius_m = 200.0; // force all 10 foliage clusters explicit
    exp_spec.wind = Some(storm_wind);
    let exp_gen = exp_spec.generate(&[], &[[0.0; 3]]).unwrap();
    assert_eq!(exp_gen.rig.bones.len(), 48);

    let mut fold_spec = exp_spec.clone();
    fold_spec.near_radius_m = 25.0; // fold all 10 clusters beyond 25 m
    let fold_gen = fold_spec.generate(&[], &[[0.0; 3]]).unwrap();
    assert_eq!(fold_gen.rig.bones.len(), 38);

    let exp_sc = scene_for_generated_oak(&exp_gen, pos, [0.0; 3], 20.0);
    let fold_sc = scene_for_generated_oak(&fold_gen, pos, [0.0; 3], 20.0);

    let exp_sig = read::signal_at(&exp_sc, shot_times.clone()).unwrap();
    let fold_sig = read::signal_at(&fold_sc, shot_times.clone()).unwrap();

    let fold_err =
        exp_sig.gradiometer.iter().zip(&fold_sig.gradiometer).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let drop_err = if with_drop_ctrl {
        let mut dropped_spec = fold_spec;
        dropped_spec.foliage_mass_kg = 0.0; // control: drop 55 kg foliage instead of folding
        let dropped_gen = dropped_spec.generate(&[], &[[0.0; 3]]).unwrap();
        let drop_sc = scene_for_generated_oak(&dropped_gen, pos, [0.0; 3], 20.0);
        let drop_sig = read::signal_at(&drop_sc, shot_times).unwrap();
        exp_sig.gradiometer.iter().zip(&drop_sig.gradiometer).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
    } else {
        0.0
    };
    (fold_err, drop_err)
}

#[test]
fn trg3b_near_vs_folded_far_field_at_35m_and_drop_control() {
    let (fold_err_35m, drop_ctrl_35m) = compare_folded_vs_explicit_at(35.0, true);
    println!(
        "TRG-3b(35m): folded vs explicit 35 m={fold_err_35m:.3e} rad (<= 1e-6) | dropped-foliage control 35 m={drop_ctrl_35m:.3e} rad"
    );
    assert!(
        fold_err_35m <= 1.0e-6,
        "folded vs explicit foliage at 35 m ({fold_err_35m:e} rad) must be <= 1e-6 rad"
    );
    assert!(
        drop_ctrl_35m > 5.0e-5,
        "control: dropping 55 kg foliage instead of folding at 35 m must miss by > 5e-5 rad, got {drop_ctrl_35m:e}"
    );
}

#[test]
fn trg3b_near_vs_folded_far_field_at_60m() {
    let (fold_err_60m, _) = compare_folded_vs_explicit_at(60.0, false);
    println!("TRG-3b(60m): folded vs explicit 60 m={fold_err_60m:.3e} rad (<= 1e-7)");
    assert!(
        fold_err_60m <= 1.0e-7,
        "folded vs explicit foliage at 60 m ({fold_err_60m:e} rad) must be <= 1e-7 rad"
    );
}

#[test]
fn trg3c_pose_scrub_and_thread_bit_identity() {
    let mut near_spec = TreeRigSpec::sway_oak();
    near_spec.tree_position = [8.0, 0.5, 0.0];
    near_spec.near_radius_m = 25.0;
    near_spec.wind = Some(trg3_storm_wind());
    let near_gen = near_spec.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap();
    let near_scene = scene_for_generated_oak(&near_gen, near_spec.tree_position, [0.0, 0.0, 0.0], 6.0);
    let compiled = near_gen.rig.compiled().unwrap();

    // (c) 128-instant pose digest across `[-25 s, year 33]` in forward, reverse and shuffled orders,
    //     plus bit-identical `contribution_on` across 1, 2 and 4 threads.
    let times: Vec<Time> = (0..128)
        .map(|k| {
            if k < 64 {
                Time::from_seconds(-25.0 + 0.75 * f64::from(k))
            } else {
                Time::new(1_000, 0.375 * f64::from(k - 64))
            }
        })
        .collect();
    let fwd_digest = fnv1a(times.iter().flat_map(|&t| pose_words(&compiled.transforms(t))));
    let mut rev_words: Vec<Vec<u64>> =
        times.iter().rev().map(|&t| pose_words(&compiled.transforms(t))).collect();
    rev_words.reverse();
    let rev_digest = fnv1a(rev_words.into_iter().flatten());

    let mut shuf_idx: Vec<usize> = (0..times.len()).collect();
    for i in 0..shuf_idx.len() {
        let j = (i * 73 + 19) % shuf_idx.len();
        shuf_idx.swap(i, j);
    }
    let mut shuf_slots = vec![Vec::new(); times.len()];
    for idx in shuf_idx {
        shuf_slots[idx] = pose_words(&compiled.transforms(times[idx]));
    }
    let shuf_digest = fnv1a(shuf_slots.into_iter().flatten());
    assert_eq!(fwd_digest, rev_digest);
    assert_eq!(fwd_digest, shuf_digest);

    let shots_near = read::shots(&near_scene).unwrap();
    let bits_on = |threads: usize| -> Vec<u64> {
        let c = read::contribution_on(threads, &near_scene, read::SourceId::Body(0), &shots_near, &|| false)
            .unwrap();
        c.gradiometer.iter().map(|v| v.to_bits()).collect()
    };
    let b1 = bits_on(1);
    assert_eq!(b1, bits_on(2), "1 vs 2 threads must be bit-identical");
    assert_eq!(b1, bits_on(4), "1 vs 4 threads must be bit-identical");

    println!("TRG-3c: 128-pose digest=0x{fwd_digest:016x} (fwd/rev/shuf & 1/2/4 threads bit-identical)");
}

// =================================================================================================
// TRG-4: `MAX_BONES` enforcement and invalid-parameter refusals in words, paired with valid controls.

#[test]
fn trg4_max_bones_refusal_in_words_and_parameter_validation() {
    // 1. Overflow via explicit near-field foliage (`16 + 10 * 4 + 10 = 66 > 64`).
    let mut over_near = TreeRigSpec::sway_oak();
    over_near.stem_pieces = 16;
    over_near.branch_count = 10;
    over_near.branch_pieces = 4;
    over_near.near_radius_m = 30.0;
    let err_66 = over_near.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap_err();
    assert!(
        err_66.contains("66") && err_66.contains("MAX_BONES") && err_66.contains(&MAX_BONES.to_string()),
        "expected 66 and MAX_BONES in refusal, got: {err_66}"
    );

    // 2. Overflow via stem + branches alone (`16 + 13 * 4 = 68 > 64`).
    let mut over_wood = TreeRigSpec::sway_oak();
    over_wood.stem_pieces = 16;
    over_wood.branch_count = 13;
    over_wood.branch_pieces = 4;
    over_wood.foliage_mass_kg = 0.0;
    let err_68 = over_wood.generate(&[], &[]).unwrap_err();
    assert!(
        err_68.contains("68") && err_68.contains("MAX_BONES") && err_68.contains(&MAX_BONES.to_string()),
        "expected 68 and MAX_BONES in refusal, got: {err_68}"
    );

    // Paired controls within `MAX_BONES` (`56 <= 64`):
    // (a) `branch_pieces = 3` near the tower (`16 + 10 * 3 + 10 = 56`).
    let mut ok_near_56 = over_near.clone();
    ok_near_56.branch_pieces = 3;
    let gen_56a = ok_near_56.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap();
    assert_eq!(gen_56a.rig.bones.len(), 56);
    scene_for_generated_oak(&gen_56a, [0.0; 3], [0.0; 3], 6.0).validate().unwrap();

    // (b) `branch_pieces = 4` beyond `near_radius_m` (`16 + 10 * 4 + 0 = 56`).
    let gen_56b = over_near.generate(&[], &[[100.0, 0.0, 0.0]]).unwrap();
    assert_eq!(gen_56b.rig.bones.len(), 56);
    scene_for_generated_oak(&gen_56b, [0.0; 3], [100.0, 0.0, 0.0], 6.0).validate().unwrap();

    // 3. Invalid parameter refusals naming the exact field.
    let check_bad = |mutate: &dyn Fn(&mut TreeRigSpec), needle: &str| {
        let mut s = TreeRigSpec::sway_oak();
        mutate(&mut s);
        let why = s.generate(&[], &[]).unwrap_err();
        assert!(why.contains(needle), "expected `{needle}` in `{why}`");
    };
    check_bad(&|s| s.stem_pieces = 0, "stem_pieces");
    check_bad(&|s| s.stem_pieces = MAX_BONES + 1, "stem_pieces");
    check_bad(&|s| s.branch_pieces = 1, "branch_pieces");
    check_bad(&|s| s.branch_pieces = 5, "branch_pieces");
    check_bad(&|s| s.stem_height_m = -2.0, "stem_height_m");
    check_bad(&|s| s.stem_base_radius_m = 0.0, "stem_base_radius_m");
    check_bad(&|s| s.branch_out_m = 0.0, "branch_out_m");
    check_bad(&|s| s.stem_mass_kg = 0.0, "stem_mass_kg");
    check_bad(&|s| s.branch_mass_kg = 0.0, "branch_mass_kg");
    check_bad(&|s| s.foliage_mass_kg = -1.0, "foliage_mass_kg");
    check_bad(
        &|s| {
            s.foliage_radial_drop = 0.45;
            s.foliage_vertical_grade = 0.25;
        },
        "foliage_radial_drop",
    );
    check_bad(&|s| s.near_radius_m = f64::NAN, "near_radius_m");
    check_bad(&|s| s.pitch_m = 0.0, "pitch_m");
    check_bad(&|s| s.foliage_pitch_m = 0.01, "foliage_pitch_m");
    check_bad(&|s| s.stem_material = "   ".into(), "stem_material");
    check_bad(&|s| s.branch_attachment_z_m = Some(9.0), "branch_attachment_z_m");
    check_bad(
        &|s| {
            s.stem_height_m = 80.0;
            s.branch_out_m = 40.0;
            s.branch_rise_m = 40.0;
        },
        "MAX_REACH",
    );

    println!(
        "TRG-4: MAX_BONES ({MAX_BONES}) refusals verified (`66` near-foliage & `68` woody-only refused in words; \
         `56`-bone controls succeed) + 17 parameter/crown-reach domain refusals verified"
    );
}

// =================================================================================================
// TRG-5: Portable source scan, schema units, `deny_unknown_fields`, and JSON/RON round-trips.

#[test]
fn trg5_portable_source_scan_schema_units_deny_unknown_fields_and_serde_round_trips() {
    // 1. Source scan: zero platform transcendentals and zero `mul_add` in `rig/tree.rs` & `rig/sway.rs`.
    for (name, src) in [
        ("rig/tree.rs", include_str!("../src/rig/tree.rs")),
        ("rig/sway.rs", include_str!("../src/rig/sway.rs")),
    ] {
        let hits = banned_calls(src);
        assert!(hits.is_empty(), "{name} must have 0 banned calls, found: {hits:?}");
    }
    let ctrl_hits =
        banned_calls("fn bad(x: f64, y: f64, z: f64) -> f64 { x.cbrt() + y.sin() + x.mul_add(y, z) }");
    assert_eq!(ctrl_hits.len(), 3, "control scanner must flag cbrt, sin and mul_add: {ctrl_hits:?}");

    // Also keep sin_cos_turns in use in this test module for consistent portable turn checks.
    let (s0, c0) = sin_cos_turns(0.0);
    assert_eq!((s0, c0), (0.0, 1.0));

    // 2. Schema `x-unit` check on both `TreeRigSpec` and `SceneSpec`.
    let tree_schema = serde_json::to_value(schemars::schema_for!(TreeRigSpec)).unwrap();
    let tree_unitless = cav_sim::paths::fields_without_a_unit(&tree_schema);
    assert!(tree_unitless.is_empty(), "TreeRigSpec fields without x-unit: {tree_unitless:?}");
    let scene_unitless = cav_sim::paths::fields_without_a_unit(&SceneSpec::schema());
    assert!(scene_unitless.is_empty(), "SceneSpec fields without x-unit: {scene_unitless:?}");

    // 3. JSON and RON round-trips of `TreeRigSpec` and a full `SceneSpec` with the generated 48-bone oak.
    let spec = TreeRigSpec::sway_oak();
    let spec_json = serde_json::to_string(&spec).unwrap();
    assert_eq!(serde_json::from_str::<TreeRigSpec>(&spec_json).unwrap(), spec);
    let spec_ron = ron::to_string(&spec).unwrap();
    assert_eq!(ron::from_str::<TreeRigSpec>(&spec_ron).unwrap(), spec);

    let generated = spec.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap();
    let scene = scene_for_generated_oak(&generated, [8.0, 0.0, 0.0], [0.0, 0.0, 0.0], 10.0);
    scene.validate().unwrap();
    let scene_json = scene.to_json();
    assert_eq!(SceneSpec::from_json(&scene_json).unwrap(), scene);
    let scene_ron = scene.to_ron();
    assert_eq!(SceneSpec::from_ron(&scene_ron).unwrap(), scene);

    // 4. `deny_unknown_fields` & validation controls on `TreeRigSpec`, `SwayJointSpec` and `MaterialSpec`.
    assert!(
        serde_json::from_str::<TreeRigSpec>(r#"{"stem_pieces":8,"near_raduis_m":25.0}"#).is_err(),
        "control: misspelled field in TreeRigSpec JSON must be refused"
    );
    assert!(
        ron::from_str::<TreeRigSpec>("(stem_pieces: 8, near_raduis_m: 25.0)").is_err(),
        "control: misspelled field in TreeRigSpec RON must be refused"
    );
    assert!(
        serde_json::from_str::<SwayJointSpec>(r#"{"bone":"stem-0","damping_rato":0.05}"#).is_err(),
        "control: misspelled field in SwayJointSpec JSON must be refused"
    );
    assert!(
        serde_json::from_str::<MaterialSpec>(
            r##"{"label":"x","density":700.0,"colour":"#808080","dampng":0.05}"##
        )
        .is_err(),
        "control: misspelled field in MaterialSpec JSON must be refused"
    );
    for bad_damping in [0.0, 1.0e-12, -0.05, 1.05, f64::NAN, f64::INFINITY] {
        let mut m = MaterialSpec::plain("bad", 700.0, "#808080");
        m.damping = Some(bad_damping);
        let err = m.validate("materials[0]").unwrap_err().0;
        assert!(err.starts_with("materials[0].damping"), "{bad_damping}: {err}");
    }

    // 5. `SavedWorld` (`saved.rs`) preserves `MaterialSpec::damping` bit-for-bit when set, keeps
    //    `extras_len == 0` when all materials have `damping: None`, and refuses tampered extras bytes.
    let base_recipe = RecipeSpec::from(&Recipe {
        seed: 7,
        layers: vec![Layer::Slab { material: 0, lo: [-4.0, -4.0, -1.0], hi: [4.0, 4.0, 0.0] }],
    });
    let plain_world = WorldSpec {
        pitch: 0.5,
        supersample: 2,
        origin: [0.0; 3],
        materials: vec![
            MaterialSpec::plain("rock", 2_600.0, "#808080"),
            MaterialSpec::plain("wood", 750.0, "#a07a4a"),
        ],
        pieces: Vec::new(),
        stream: Default::default(),
        read: Default::default(),
        lod: Default::default(),
        base: Default::default(),
        recipe: Some(base_recipe),
        hills_frame: [0.0; 2],
        prefabs: std::collections::BTreeMap::new(),
        instances: Vec::new(),
    };
    let plain_bytes = SavedWorld::new(plain_world.clone()).unwrap().to_bytes().unwrap();
    let plain_decoded = SavedWorld::from_bytes(&plain_bytes).unwrap();
    assert_eq!(plain_decoded.spec().materials[0].damping, None);
    assert_eq!(plain_decoded.spec().materials[1].damping, None);

    let mut damped_world = plain_world;
    damped_world.materials[0].damping = Some(0.045);
    damped_world.materials[1].damping = Some(0.12);
    let damped_saved = SavedWorld::new(damped_world).unwrap();
    let damped_bytes = damped_saved.to_bytes().unwrap();
    let damped_decoded = SavedWorld::from_bytes(&damped_bytes).unwrap();
    assert_eq!(
        damped_decoded.spec().materials[0].damping.map(f64::to_bits),
        Some(0.045_f64.to_bits()),
        "SavedWorld must round-trip material[0].damping bit-for-bit"
    );
    assert_eq!(
        damped_decoded.spec().materials[1].damping.map(f64::to_bits),
        Some(0.12_f64.to_bits()),
        "SavedWorld must round-trip material[1].damping bit-for-bit"
    );
    assert!(
        damped_bytes.len() > plain_bytes.len(),
        "plain world with damping: None must keep empty extras section"
    );
    // Tampering with the extras damping tag byte must be refused in words.
    let mut tampered = damped_bytes;
    let delta_tail = 4usize; // delta_count == 0 u32 at end of unedited file
    let tag_pos = tampered.len() - delta_tail - (1 + 1 + 2 * 9);
    tampered[tag_pos] = 99;
    assert!(
        SavedWorld::from_bytes(&tampered).is_err(),
        "control: unknown extras tag byte in SavedWorld must be refused"
    );

    println!(
        "TRG-5: banned_calls=0 in rig/tree.rs & rig/sway.rs (control=3), 0 unitless schema fields, \
         JSON/RON/SavedWorld round-trips & deny_unknown_fields refusals exact"
    );
}

#[test]
fn trg6_all_art_species_sway_modal_mass_and_determinism() {
    for (label, mut spec) in [
        ("oak_broad", TreeRigSpec::sway_oak()),
        ("alpine_pine", TreeRigSpec::alpine_pine()),
        ("norway_spruce", TreeRigSpec::norway_spruce()),
        ("cypress_flame", TreeRigSpec::cypress_flame()),
        ("olive_gnarled", TreeRigSpec::olive_gnarled()),
        ("weeping_willow", TreeRigSpec::weeping_willow()),
        ("silver_birch", TreeRigSpec::silver_birch()),
        ("autumn_maple", TreeRigSpec::autumn_maple()),
        ("cherry_blossom", TreeRigSpec::cherry_blossom()),
    ] {
        spec.tree_position = [8.0, 0.0, 0.0];
        spec.near_radius_m = 25.0;
        let built = spec.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap_or_else(|e| panic!("{label}: {e}"));
        let expected_total = spec.stem_mass_kg + spec.branch_mass_kg + spec.foliage_mass_kg;
        assert!(
            (built.breakdown.total_mass_kg() - expected_total).abs() <= 1.0e-9,
            "{label}: breakdown mass {} != {expected_total}",
            built.breakdown.total_mass_kg()
        );
        let compiled = built.rig.compiled().unwrap();
        let modes = compiled.sway_modes().unwrap();
        assert!(
            modes[0].frequency_hz.is_finite() && modes[0].frequency_hz > 0.05,
            "{label}: unexpected f1 = {} Hz",
            modes[0].frequency_hz
        );
        let roundtrip: TreeRigSpec = ron::from_str(&ron::to_string(&spec).unwrap()).expect("RON roundtrip");
        assert_eq!(roundtrip, spec, "{label}: RON roundtrip mismatch");

        // 16-instant pose determinism across forward & reverse evaluation.
        let times: Vec<Time> = (0..16).map(|k| Time::from_seconds(0.4 * f64::from(k))).collect();
        let fwd = fnv1a(times.iter().flat_map(|&t| pose_words(&compiled.transforms(t))));
        let mut rev_words: Vec<Vec<u64>> =
            times.iter().rev().map(|&t| pose_words(&compiled.transforms(t))).collect();
        rev_words.reverse();
        let rev = fnv1a(rev_words.into_iter().flatten());
        assert_eq!(fwd, rev, "{label}: pose determinism mismatch");
    }
}
