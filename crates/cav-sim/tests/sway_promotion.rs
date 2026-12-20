//! `TASK-S6-35`: The sway promotion rule and the unread visual-sway ledger line
//! (`docs/research/sway.md` §1; pre-registered criteria `SPR-1`..`SPR-5` in
//! `docs/slices/S6/TASK-S6-35-report.md`).

use cav_core::Pose;
use cav_core::Vec3;
use cav_core::forward::{Instrument, Reader};
use cav_core::sway::{DEFAULT_POPULATION_TOLERANCE_RAD, SwayRung, SwaySample, bound_samples};
use cav_core::voxel::{Grid, Leaf, VoxTree, morton};
use cav_sim::bundle::{Build, write as write_bundle};
use cav_sim::read::{self, Contribution, Signal, SwayLedger, TowerSwayLedger};
use cav_sim::rig::{Gait, GeneratedTreeRig, SwayWindProfile, SwayWindSpec, TreeRigSpec};
use cav_sim::{
    BodySpec, Motion, SceneSpec, SwayKind, SwayRuleSpec, TowerSpec, dev, promote_rig,
    visual_material_sway_bound,
};

fn gentle_oak_rig(pos: [f64; 3], u_star: f64, dir: [f64; 2], lateral_scale: f64) -> GeneratedTreeRig {
    let mut tree = TreeRigSpec::sway_oak();
    tree.branch_attachment_z_m = Some(6.0);
    tree.tree_position = pos;
    tree.near_radius_m = 5.0; // Fold foliage into branch tips for concise 38-bone visual/far tests.
    tree.wind = Some(SwayWindSpec {
        seed: 2026,
        direction: dir,
        ground_z: 0.0,
        reference_height: 10.0,
        u_star,
        profile: SwayWindProfile::LogLaw { roughness_length: 0.12, displacement: 0.0 },
        gust_harmonics: 8,
        min_frequency: 0.15,
        max_frequency: 1.5,
        lateral_scale,
        lateral_spread: 2.8,
    });
    tree.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap()
}

fn scene_with_rigs(rigs: Vec<(&str, [f64; 3], GeneratedTreeRig)>, towers: Vec<TowerSpec>) -> SceneSpec {
    let mut scene = dev::void();
    scene.duration = 8.0;
    scene.array.towers = towers;
    for (label, pos, built) in rigs {
        for mat in built.materials {
            if !scene.materials.iter().any(|m| m.label == mat.label) {
                scene.materials.push(mat);
            }
        }
        let mut body = BodySpec::moving(label, 0.0, Motion::Static { position: pos });
        body.rig = Some(Box::new(built.rig));
        scene.bodies.push(body);
    }
    scene.validate().unwrap();
    scene
}

fn with_tolerance(mut built: GeneratedTreeRig, tol: Option<f64>) -> GeneratedTreeRig {
    if let Gait::Sway(sw) = &mut built.rig.gait {
        sw.tolerance = tol;
    }
    built
}

fn still_version(mut built: GeneratedTreeRig) -> GeneratedTreeRig {
    built.rig.gait = Gait::Still;
    built
}

fn bits_of(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn spr4a_visual_sway_rig_reads_rest_pose_and_records_unread_ledger_line() {
    let pos = [85.0, 0.0, 0.0];
    let built = gentle_oak_rig(pos, 0.50, [1.0, 0.0], 0.0);
    let towers = vec![TowerSpec::at("tower-1", [0.0, 0.0, 0.0])];
    let scene = scene_with_rigs(vec![("oak-far", pos, built.clone())], towers.clone());

    // Pure promotion function returns Visual and identical bits across repeated calls.
    let reader = Reader::new(scene.array.instrument_of(0).instrument());
    let promo1 = promote_rig(
        &built.rig,
        &scene.materials,
        Pose::at(Vec3::from_array(pos)),
        std::slice::from_ref(&reader),
        &[Vec3::ZERO],
    )
    .unwrap();
    let promo2 = promote_rig(
        &built.rig,
        &scene.materials,
        Pose::at(Vec3::from_array(pos)),
        std::slice::from_ref(&reader),
        &[Vec3::ZERO],
    )
    .unwrap();
    assert_eq!(promo1.rung, SwayRung::Visual);
    assert_eq!(promo1.per_tower_bounds[0].to_bits(), promo2.per_tower_bounds[0].to_bits());
    let b = promo1.per_tower_bounds[0];
    assert!(b > 1.0e-8 && b <= DEFAULT_POPULATION_TOLERANCE_RAD, "visual bound B={b:e} rad");

    // Signal read: visual rung matches Gait::Still bit-identically and records SwayLedger + estimates.
    let vis_sig = read::signal(&scene).unwrap();
    let still_scene = scene_with_rigs(vec![("oak-far", pos, still_version(built.clone()))], towers.clone());
    let still_sig = read::signal(&still_scene).unwrap();

    assert_eq!(bits_of(&vis_sig.gradiometer), bits_of(&still_sig.gradiometer));
    assert_eq!(bits_of(&vis_sig.lower), bits_of(&still_sig.lower));
    assert_eq!(bits_of(&vis_sig.upper), bits_of(&still_sig.upper));
    assert_eq!(
        vis_sig.sway,
        Some(SwayLedger {
            tolerance: DEFAULT_POPULATION_TOLERANCE_RAD,
            towers: vec![TowerSwayLedger { ledger: b, visual_objects: 1, physical_objects: 0 }],
        })
    );
    assert!(vis_sig.estimates[0] >= b, "estimate {:e} must cover sway ledger {b:e}", vis_sig.estimates[0]);
    assert_eq!(still_sig.sway, None);

    // Forced-physical reference (tolerance = 0.0) measures actual physical sway shift |ΔΦ_phys - ΔΦ_rest|.
    let phys_scene = scene_with_rigs(vec![("oak-far", pos, with_tolerance(built, Some(0.0)))], towers);
    let phys_sig = read::signal(&phys_scene).unwrap();
    assert_eq!(phys_sig.sway.as_ref().unwrap().worst(), 0.0);
    assert_eq!(phys_sig.sway.as_ref().unwrap().physical_objects(), 1);

    let true_shift = phys_sig
        .gradiometer
        .iter()
        .zip(&still_sig.gradiometer)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "SPR-4a (85 m oak): true_shift={true_shift:.3e} rad, B={b:.3e} rad, still_est={:.3e} rad",
        still_sig.estimates[0]
    );
    assert!(true_shift > 1.0e-8, "sway signal must be non-trivial ({true_shift:e})");
    assert!(true_shift <= b, "true shift {true_shift:e} exceeds unread ledger {b:e}");
    // Paired silent-drop control: reading rest pose without sway ledger leaves estimate < true shift.
    assert!(
        still_sig.estimates[0] < true_shift,
        "silent-drop still estimate {:e} >= {true_shift:e}",
        still_sig.estimates[0]
    );
}

#[test]
fn spr4b_multi_tower_promotion_multi_object_summing_crosswind_and_bundle() {
    let pos = [140.0, 0.0, 0.0];
    let built = gentle_oak_rig(pos, 0.80, [1.0, 0.0], 0.0);
    let far_tower = TowerSpec::at("far-tower", [0.0, 0.0, 0.0]);
    let near_tower = TowerSpec::at("near-tower", [125.0, 0.0, 0.0]); // 15 m from tree -> Physical!

    // Single far tower (140 m): Visual.
    let single_far = scene_with_rigs(vec![("oak", pos, built.clone())], vec![far_tower.clone()]);
    let sig_far = read::signal(&single_far).unwrap();
    let sway_far = sig_far.sway.as_ref().unwrap();
    assert_eq!(sway_far.visual_objects(), 1);
    assert_eq!(sway_far.physical_objects(), 0);
    assert!(sway_far.towers[0].ledger > 0.0 && sway_far.towers[0].ledger <= 1.0e-6);

    // Adding a second tower 15 m away promotes the SAME tree to Physical globally (no per-tower flicker).
    let two_towers = scene_with_rigs(vec![("oak", pos, built.clone())], vec![far_tower.clone(), near_tower]);
    let sig_two = read::signal(&two_towers).unwrap();
    let sway_two = sig_two.sway.as_ref().unwrap();
    assert_eq!(sway_two.visual_objects(), 0);
    assert_eq!(sway_two.physical_objects(), 1);
    assert_eq!(sway_two.towers[0].ledger, 0.0);
    assert_eq!(sway_two.towers[1].ledger, 0.0);

    // Multi-object unread ledger summing: two visual-only trees sum in the tower's ledger & estimate.
    let built_a = gentle_oak_rig([85.0, 0.0, 0.0], 0.50, [1.0, 0.0], 0.0);
    let built_b = gentle_oak_rig([-85.0, 0.0, 0.0], 0.50, [1.0, 0.0], 0.0);
    let single_a = read::signal(&scene_with_rigs(
        vec![("oak-a", [85.0, 0.0, 0.0], built_a.clone())],
        vec![far_tower.clone()],
    ))
    .unwrap();
    let single_b = read::signal(&scene_with_rigs(
        vec![("oak-b", [-85.0, 0.0, 0.0], built_b.clone())],
        vec![far_tower.clone()],
    ))
    .unwrap();
    let both = read::signal(&scene_with_rigs(
        vec![("oak-a", [85.0, 0.0, 0.0], built_a), ("oak-b", [-85.0, 0.0, 0.0], built_b)],
        vec![far_tower.clone()],
    ))
    .unwrap();
    let sum_expected =
        single_a.sway.as_ref().unwrap().towers[0].ledger + single_b.sway.as_ref().unwrap().towers[0].ledger;
    assert_eq!(both.sway.as_ref().unwrap().visual_objects(), 2);
    assert!((both.sway.as_ref().unwrap().towers[0].ledger - sum_expected).abs() <= 1.0e-18);
    assert!(both.estimates[0] >= sum_expected);

    // Crosswind vertical stem (0 branches, no mean lean, wind strictly along +y) at [15, 0, 0] scores 0.0.
    let mut stem_only = TreeRigSpec::sway_oak();
    stem_only.branch_count = 0;
    stem_only.branch_mass_kg = 0.0;
    stem_only.foliage_mass_kg = 0.0;
    stem_only.tree_position = [15.0, 0.0, 0.0];
    stem_only.wind = Some(SwayWindSpec {
        direction: [0.0, 1.0],
        u_star: 0.80,
        lateral_scale: 0.0,
        ..SwayWindSpec::default()
    });
    let mut cross_built = stem_only.generate(&[], &[[0.0; 3]]).unwrap();
    if let Gait::Sway(sw) = &mut cross_built.rig.gait {
        sw.include_mean_lean = false;
    }
    let cross_scene = scene_with_rigs(vec![("stem", [15.0, 0.0, 0.0], cross_built)], vec![far_tower]);
    let cross_sig = read::signal(&cross_scene).unwrap();
    let cross_sway = cross_sig.sway.as_ref().unwrap();
    assert_eq!(cross_sway.towers[0].ledger.to_bits(), 0.0_f64.to_bits());
    assert_eq!(cross_sway.visual_objects(), 1);

    // Bundle manifest includes `"sway"` matching `Signal::sway`, and null for no-sway scenes.
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("sway-ledger-bundle");
    let _ = std::fs::remove_dir_all(&dir);
    let build = Build { version: "0.0.0".into(), revision: "0123abc".into(), dirty: Some(false) };
    write_bundle(&dir, &single_far, &sig_far, &build, None).unwrap();
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let back: SwayLedger = serde_json::from_value(manifest["sway"].clone()).unwrap();
    assert_eq!(&back, sig_far.sway.as_ref().unwrap());
    assert!(manifest["sway_means"].as_str().unwrap().contains("visual_objects"));
    let _ = std::fs::remove_dir_all(&dir);

    let dir_none = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("sway-ledger-bundle-none");
    let _ = std::fs::remove_dir_all(&dir_none);
    let point = dev::point();
    let point_sig = read::signal(&point).unwrap();
    assert_eq!(point_sig.sway, None);
    write_bundle(&dir_none, &point, &point_sig, &build, None).unwrap();
    let manifest_none: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir_none.join("manifest.json")).unwrap()).unwrap();
    assert!(manifest_none["sway"].is_null());
    let _ = std::fs::remove_dir_all(&dir_none);
}

cav_validate::case! {
    test: validation_sway_unread_ledger_bounds_physical_shift,
    name: "sway.unread_ledger_bounds_shift",
    subsystem: "sway",
    slice: "S6",
    reference: Exact,
    against: "a visual-only swaying 38-bone oak at 85 m (gentle wind): |delta_phi_physical - delta_phi_rest| divided by the unread sway ledger line B (must be <= 1.0; silent-drop rest control fails)",
    unit: Relative,
    tolerance: 1.0,
    measure: {
        let pos = [85.0, 0.0, 0.0];
        let built = gentle_oak_rig(pos, 0.50, [1.0, 0.0], 0.0);
        let towers = vec![TowerSpec::at("tower-1", [0.0, 0.0, 0.0])];
        let vis_sig = read::signal(&scene_with_rigs(vec![("oak", pos, built.clone())], towers.clone())).unwrap();
        let phys_sig = read::signal(&scene_with_rigs(vec![("oak", pos, with_tolerance(built.clone(), Some(0.0)))], towers.clone())).unwrap();
        let still_sig = read::signal(&scene_with_rigs(vec![("oak", pos, still_version(built))], towers)).unwrap();
        let ledger = vis_sig.sway.as_ref().unwrap().towers[0].ledger;
        let shift = phys_sig
            .gradiometer
            .iter()
            .zip(&still_sig.gradiometer)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(ledger > 0.0 && ledger <= DEFAULT_POPULATION_TOLERANCE_RAD);
        assert!(vis_sig.estimates[0] >= ledger);
        assert!(still_sig.estimates[0] < shift, "control: rest without sway ledger fails bound");
        cav_validate::Measured::Error(shift / ledger)
    },
}

fn unit_voxel_tree(mass_density: f64) -> VoxTree {
    let pitch = 0.5;
    let grid =
        Grid { origin: Vec3::new(-0.25, -0.25, -0.25), pitch, depth: 1, cells: [2, 2, 2], supersample: 1 };
    let leaves = vec![Leaf { key: morton::encode([0, 0, 0]), level: 0, count: 1, material: 0 }];
    VoxTree::build(grid, leaves, mass_density).unwrap()
}

fn shader_displacement_sample(
    rule: &SwayRuleSpec,
    pos_world: Vec3,
    wind_dir: [f64; 2],
    speed: f64,
    gust: f64,
    t: f64,
) -> Vec3 {
    let d_len = (wind_dir[0] * wind_dir[0] + wind_dir[1] * wind_dir[1]).sqrt();
    let d_hat = [wind_dir[0] / d_len, wind_dir[1] / d_len];
    let e_v = [-d_hat[1], d_hat[0]];
    let along = pos_world.x * d_hat[0] + pos_world.y * d_hat[1];
    let cross_p = pos_world.x * e_v[0] + pos_world.y * e_v[1];
    let u_norm = (speed / 12.0).clamp(0.0, 2.0);
    let smooth_wave = |turns: f64| {
        let f = (turns + 0.5).rem_euclid(1.0);
        let tri = (f * 2.0 - 1.0).abs();
        (tri * tri * (3.0 - 2.0 * tri)) * 2.0 - 1.0
    };
    match rule.kind {
        SwayKind::None => Vec3::ZERO,
        SwayKind::Foliage => {
            let xi = (pos_world.z / rule.height_scale_m.max(1.0)).clamp(0.0, 1.0);
            let modal = 1.5 * xi * xi - 0.5 * xi * xi * xi;
            let gust_env = 0.65
                + 0.35
                    * (along * rule.wavenumber_rad_per_m - t * rule.frequency_hz * std::f64::consts::TAU)
                        .sin();
            let scale = (0.25 + 0.75 * u_norm) * gust;
            let bend = rule.amplitude_m * modal * gust_env * scale;
            let px = pos_world.x * 1.73 + pos_world.y * 0.91 + pos_world.z * 1.37;
            let py = pos_world.x * 0.83 + pos_world.y * 1.97 + pos_world.z * 1.13;
            let pz = pos_world.x * 1.41 + pos_world.y * 1.29 + pos_world.z * 2.11;
            let f_scale = rule.flutter_amplitude_m * scale;
            Vec3::new(
                d_hat[0] * bend + smooth_wave(t * rule.flutter_frequency_hz + px * 0.25) * f_scale,
                d_hat[1] * bend + smooth_wave(t * (rule.flutter_frequency_hz * 1.13) + py * 0.25) * f_scale,
                smooth_wave(t * (rule.flutter_frequency_hz * 0.89) + pz * 0.31) * f_scale,
            )
        }
        SwayKind::Grass => {
            let ripple = smooth_wave(
                ((along * rule.wavenumber_rad_per_m - t * rule.frequency_hz * speed.max(0.5)) * 0.159_154_94)
                    + cross_p * 0.11
                    + pos_world.z * 0.05,
            );
            let lean = (0.45 + 0.55 * ripple) * rule.amplitude_m * u_norm * gust;
            let cross =
                0.15 * lean * smooth_wave(t * rule.flutter_frequency_hz + cross_p * 0.7 + along * 0.23);
            let hx = d_hat[0] * lean + e_v[0] * cross;
            let hy = d_hat[1] * lean + e_v[1] * cross;
            let drop_z = -0.5 * (hx * hx + hy * hy) / rule.height_scale_m.max(0.5);
            Vec3::new(hx, hy, drop_z)
        }
        SwayKind::ClothSail => {
            let phase = along * rule.wavenumber_rad_per_m + cross_p * 0.35 + pos_world.z * 0.25;
            let travel = (phase - t * rule.frequency_hz * speed.max(1.0)).sin();
            let billow = rule.stiffness
                * 0.45
                * u_norm
                * u_norm
                * (0.75 + 0.25 * (phase * 0.5 - t * rule.frequency_hz * 0.7).cos());
            let edge = (phase * 3.5 - t * rule.flutter_frequency_hz * speed.max(1.0)).sin()
                * rule.flutter_amplitude_m;
            let lat = (travel * rule.amplitude_m + edge) * (0.2 + 0.8 * u_norm) * gust;
            Vec3::new(d_hat[0] * billow + e_v[0] * lat, d_hat[1] * billow + e_v[1] * lat, 0.25 * lat)
        }
        SwayKind::RopeCable | SwayKind::RopeHanging => {
            let sway = smooth_wave(t * rule.frequency_hz + along * 0.05 + cross_p * 0.07);
            let flutter = (t * rule.flutter_frequency_hz + along * 0.2 + cross_p * 0.13 + pos_world.z * 0.35)
                .sin()
                * rule.flutter_amplitude_m;
            let lat = (sway * rule.amplitude_m + flutter) * u_norm * gust;
            Vec3::new(
                e_v[0] * lat + d_hat[0] * (rule.stiffness * 0.25 * u_norm * u_norm),
                e_v[1] * lat + d_hat[1] * (rule.stiffness * 0.25 * u_norm * u_norm),
                -0.15 * sway.abs() * rule.amplitude_m * u_norm,
            )
        }
    }
}

#[test]
fn visual_material_sway_bound_covers_crosswind_cloth_foliage_grass_and_ropes() {
    let reader = Reader::new(Instrument::aion10());
    let tower = Vec3::ZERO;
    let body_pose = Pose::at(Vec3::new(12.0, 0.0, 6.0));
    let tree = unit_voxel_tree(800.0);
    let leaf_pos = body_pose.apply(tree.leaf_moments(&tree.leaves[0]).centre);
    let leaf_mass = tree.leaf_moments(&tree.leaves[0]).mass;

    let rules = [
        SwayRuleSpec::oak_foliage(),
        SwayRuleSpec {
            kind: SwayKind::Grass,
            amplitude_m: 0.20,
            frequency_hz: 1.2,
            flutter_frequency_hz: 2.5,
            height_scale_m: 1.0,
            ..SwayRuleSpec::default()
        },
        SwayRuleSpec {
            kind: SwayKind::ClothSail,
            amplitude_m: 0.35,
            frequency_hz: 0.8,
            stiffness: 1.5,
            wavenumber_rad_per_m: 0.5,
            flutter_amplitude_m: 0.05,
            flutter_frequency_hz: 4.0,
            ..SwayRuleSpec::default()
        },
        SwayRuleSpec {
            kind: SwayKind::RopeCable,
            amplitude_m: 0.25,
            frequency_hz: 0.6,
            stiffness: 0.8,
            flutter_amplitude_m: 0.02,
            flutter_frequency_hz: 3.0,
            ..SwayRuleSpec::default()
        },
        SwayRuleSpec {
            kind: SwayKind::RopeHanging,
            amplitude_m: 0.30,
            frequency_hz: 0.5,
            stiffness: 0.9,
            flutter_amplitude_m: 0.03,
            flutter_frequency_hz: 2.2,
            ..SwayRuleSpec::default()
        },
    ];

    // Both strictly crosswind [0, 1] and along-wind [1, 0] must score > 0 and bracket shader displacement.
    let speed = 18.0;
    for rule in &rules {
        for &wind_dir in &[[0.0, 1.0], [1.0, 0.0]] {
            let bound = visual_material_sway_bound(&reader, tower, rule, &tree, body_pose, wind_dir, speed);
            assert!(
                bound > 0.0 && bound.is_finite(),
                "{:?} at wind {wind_dir:?} must score strictly positive finite bound, got {bound}",
                rule.kind
            );
            for &t in &[0.0, 0.37, 1.13, 2.71] {
                for &gust in &[1.0, 2.0] {
                    let disp = shader_displacement_sample(rule, leaf_pos, wind_dir, speed, gust, t);
                    let exact_b = bound_samples(
                        &reader,
                        tower,
                        &[SwaySample { position: leaf_pos, mass_kg: leaf_mass, amplitude: disp }],
                    );
                    assert!(
                        bound + 1.0e-18 >= exact_b,
                        "{:?} wind {wind_dir:?} t={t} gust={gust}: conservative {bound:e} < shader {exact_b:e}",
                        rule.kind
                    );
                }
            }
        }
    }
    assert!(
        visual_material_sway_bound(&reader, tower, &rules[0], &tree, body_pose, [0.0, 1.0], f64::NAN)
            .is_nan()
    );
}

#[test]
fn merged_ledger_preserves_visual_tolerance_adds_without_subtraction_and_flags_overflow() {
    // 1. Mixed Visual (tol = 1e-6) + Physical (tol = 0.0) keeps tol = 1e-6 in BOTH orders.
    let far_pos = [85.0, 0.0, 0.0];
    let near_pos = [12.0, 0.0, 0.0];
    let vis_built = gentle_oak_rig(far_pos, 0.50, [1.0, 0.0], 0.0);
    let phys_built = with_tolerance(gentle_oak_rig(near_pos, 0.50, [1.0, 0.0], 0.0), Some(0.0));
    let towers = vec![TowerSpec::at("tower-1", [0.0, 0.0, 0.0])];

    let sig_vp = read::signal(&scene_with_rigs(
        vec![("vis-oak", far_pos, vis_built.clone()), ("phys-oak", near_pos, phys_built.clone())],
        towers.clone(),
    ))
    .unwrap();
    let sig_pv = read::signal(&scene_with_rigs(
        vec![("phys-oak", near_pos, phys_built), ("vis-oak", far_pos, vis_built)],
        towers.clone(),
    ))
    .unwrap();

    for sig in [&sig_vp, &sig_pv] {
        let sway = sig.sway.as_ref().unwrap();
        assert_eq!(sway.tolerance, DEFAULT_POPULATION_TOLERANCE_RAD);
        assert!(sway.within_tolerance(), "merged ledger must stay within 1e-6 tol, got {sway:?}");
        assert_eq!(sway.visual_objects(), 1);
        assert_eq!(sway.physical_objects(), 1);
    }

    // 2. Signal::add_in preserves tiny non_sway_estimates and infinite non_sway_estimates without inf - inf!
    let mut dummy_scene = dev::void();
    dummy_scene.duration = 2.0;
    dummy_scene.array.towers = towers.clone();
    let shots = read::shots(&dummy_scene).unwrap();
    let mut total = Signal::silent(&shots);
    let n_shots = shots.total();
    let contrib_sway = Contribution {
        lower: vec![0.0; n_shots],
        upper: vec![0.0; n_shots],
        gradiometer: vec![0.0; n_shots],
        estimate: f64::INFINITY,
        estimates: vec![f64::INFINITY],
        non_sway_estimates: vec![1.0e-18],
        merge_estimates: vec![0.0],
        settled: false,
        truncated: None,
        world: None,
        sway: Some(SwayLedger {
            tolerance: 1.0e-6,
            towers: vec![TowerSwayLedger { ledger: f64::INFINITY, visual_objects: 1, physical_objects: 0 }],
        }),
        warnings: Vec::new(),
        view: None,
    };
    let contrib_inf_other = Contribution {
        lower: vec![0.0; n_shots],
        upper: vec![0.0; n_shots],
        gradiometer: vec![0.0; n_shots],
        estimate: f64::INFINITY,
        estimates: vec![f64::INFINITY],
        non_sway_estimates: vec![f64::INFINITY],
        merge_estimates: vec![0.0],
        settled: false,
        truncated: None,
        world: None,
        sway: None,
        warnings: Vec::new(),
        view: None,
    };
    total.add(&contrib_sway);
    total.add(&contrib_inf_other);
    assert_eq!(total.estimates[0], f64::INFINITY);

    // 3. Summed visual objects exceeding merged tolerance emit a warning cleanly.
    let vis_a = with_tolerance(gentle_oak_rig([85.0, 0.0, 0.0], 0.50, [1.0, 0.0], 0.0), Some(2.0e-7));
    let vis_b = with_tolerance(gentle_oak_rig([-85.0, 0.0, 0.0], 0.50, [1.0, 0.0], 0.0), Some(2.0e-7));
    let overflow_sig = read::signal(&scene_with_rigs(
        vec![("vis-a", [85.0, 0.0, 0.0], vis_a), ("vis-b", [-85.0, 0.0, 0.0], vis_b)],
        towers,
    ))
    .unwrap();
    let sway_over = overflow_sig.sway.as_ref().unwrap();
    assert_eq!(sway_over.visual_objects(), 2);
    assert!(!sway_over.within_tolerance(), "summed visual sway must exceed 2e-7");
    assert!(
        overflow_sig.warnings.iter().any(|w| w.text.contains("visual sway at")),
        "expected sway overflow warning in {:?}",
        overflow_sig.warnings
    );
}
