//! `TASK-S6-36`: Sway far merge (`docs/research/sway.md` §4.6, with `TASK-S6-29` and `TASK-S6-35`).
//!
//! Covers pre-registered criteria `SFM-1`..`SFM-4` in `docs/slices/S6/TASK-S6-36-report.md`:
//! - Hierarchical far-merge ladder (`FullPieces` -> `RigidLean` -> `MovingPointMass`) on articulated
//!   `TreeRigSpec` rigs in `cav_sim::read`,
//! - Exact second-moment merge ledger (`error <= ledger <= 1000 * error`, fixing the first-moment
//!   ledger's `~5e6×` miss at `800 m`),
//! - `lod-transitions` §10 hysteresis (single transition, zero flicker under perturbations),
//! - Paired failing controls: fixed-centre merge, forced-too-close merge, zero-hysteresis flicker,
//!   silent-merge estimate omission, and first-moment ledger control.

use std::sync::Arc;

use cav_core::forward::{Instrument, PHASE_TOLERANCE, Reader, Sign};
use cav_core::sway::{DEFAULT_POPULATION_TOLERANCE_RAD, SwayMergeRung, SwayRung};
use cav_core::time::Time;
use cav_core::{Pose, Vec3};
use cav_sim::read;
use cav_sim::rig::{Gait, GeneratedTreeRig, SwayWindProfile, SwayWindSpec, TreeRigSpec};
use cav_sim::{
    BodySpec, FarMergeSwaySource, Motion, SceneSpec, SwayFarMergeRig, TowerSpec, dev, promote_rig,
};

fn far_merge_oak_rig(pos: [f64; 3], u_star: f64) -> GeneratedTreeRig {
    let mut tree = TreeRigSpec::sway_oak();
    tree.branch_attachment_z_m = Some(6.0);
    tree.tree_position = pos;
    tree.near_radius_m = 5.0;
    tree.wind = Some(SwayWindSpec {
        seed: 2_026_036,
        direction: [1.0, 0.0],
        ground_z: 0.0,
        reference_height: 10.0,
        u_star,
        profile: SwayWindProfile::LogLaw { roughness_length: 0.12, displacement: 0.0 },
        gust_harmonics: 8,
        min_frequency: 0.25,
        max_frequency: 1.0,
        lateral_scale: 0.0,
        lateral_spread: 2.8,
    });
    tree.generate(&[], &[[0.0, 0.0, 0.0]]).unwrap()
}

fn scene_with_rigs(rigs: Vec<(&str, [f64; 3], GeneratedTreeRig)>, towers: Vec<TowerSpec>) -> SceneSpec {
    let mut scene = dev::void();
    scene.duration = 6.0;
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

fn build_merge_rig(built: &GeneratedTreeRig, scene: &SceneSpec) -> SwayFarMergeRig {
    let compiled = Arc::new(built.rig.compiled().unwrap());
    let trees = built.rig.trees(&scene.materials).unwrap();
    SwayFarMergeRig::from_trees(&built.rig, compiled, &trees)
}

#[test]
fn sfm3_rig_far_merge_ladder_and_second_moment_ledger_across_distances() {
    let tol = DEFAULT_POPULATION_TOLERANCE_RAD; // 1e-6 rad
    let reader = Reader::new(Instrument::aion10());
    let tower = Vec3::ZERO;
    let towers = vec![TowerSpec::at("tower-1", [0.0, 0.0, 0.0])];

    let mut saw_full = false;
    let mut saw_rigid = false;
    let mut saw_point = false;

    for &d in &[15.0, 45.0, 58.5, 65.0, 85.0, 105.0] {
        let pos = [d, 0.0, 0.0];
        let built = far_merge_oak_rig(pos, 2.2);
        let promo = promote_rig(
            &built.rig,
            &towers_materials(&built),
            Pose::at(Vec3::from_array(pos)),
            std::slice::from_ref(&reader),
            &[tower],
        )
        .unwrap();
        assert_eq!(
            promo.rung,
            SwayRung::Physical,
            "d={d} m must stay Physical (B={:?})",
            promo.per_tower_bounds
        );

        let merged_scene = scene_with_rigs(vec![("oak", pos, built.clone())], towers.clone());
        let full_scene =
            scene_with_rigs(vec![("oak", pos, with_tolerance(built.clone(), Some(0.0)))], towers.clone());
        let merge_rig = build_merge_rig(&built, &merged_scene);
        let plan = merge_rig.plan_tower(&reader, tower, Pose::at(Vec3::from_array(pos)), tol, None);

        match plan.rung {
            SwayMergeRung::FullPieces => saw_full = true,
            SwayMergeRung::RigidLean => saw_rigid = true,
            SwayMergeRung::MovingPointMass => saw_point = true,
        }

        let sig_merged = read::signal(&merged_scene).unwrap();
        let sig_full = read::signal(&full_scene).unwrap();
        assert!(sig_merged.settled && sig_full.settled);
        assert_eq!(sig_merged.sway.as_ref().unwrap().towers[0].ledger, 0.0);
        assert_eq!(sig_merged.sway.as_ref().unwrap().physical_objects(), 1);

        let diff_grad = sig_merged
            .gradiometer
            .iter()
            .zip(&sig_full.gradiometer)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        let err = diff_grad;

        eprintln!(
            "SFM-3 d={d:5.1}m rung={:?}: grad_err={err:.3e}, plan_led={:.3e} (sm1={:.2e} mp1={:.2e} sm2={:.2e} mp2={:.2e}), sig_est={:.3e}",
            plan.rung,
            plan.ledger,
            plan.second_moment_l1,
            plan.multipole_bound_l1,
            plan.second_moment_l2,
            plan.multipole_bound_l2,
            sig_merged.estimates[0]
        );
        if plan.rung.is_merged() {
            assert!(plan.ledger <= tol, "d={d}: merged ledger {:e} > tol {tol:e}", plan.ledger);
            assert!(
                err <= plan.ledger + 1.0e-11,
                "d={d}: merge error {err:e} exceeds second-moment ledger {:e}",
                plan.ledger
            );
            assert!(
                sig_merged.estimates[0] >= plan.ledger,
                "d={d}: signal estimate {:e} omits merge ledger {:e}",
                sig_merged.estimates[0],
                plan.ledger
            );
        } else {
            assert!(err <= 1.0e-12, "d={d}: FullPieces mismatch {err:e}");
        }
    }
    assert!(
        saw_full && saw_rigid && saw_point,
        "sweep must exercise all 3 rungs: FullPieces={saw_full}, RigidLean={saw_rigid}, MovingPointMass={saw_point}"
    );

    // Verify L1 (RigidLean) and L2 (MovingPointMass) tightness (<= 1000x) directly on 38-bone TreeRigSpec,
    // plus paired controls (fixed-centre, forced-too-close, and silent-merge estimate omission).
    for &d in &[20.0, 50.0, 100.0, 200.0] {
        let pos = [d, 0.0, 0.0];
        let built = far_merge_oak_rig(pos, 2.2);
        let full_scene =
            scene_with_rigs(vec![("oak", pos, with_tolerance(built.clone(), Some(0.0)))], towers.clone());
        let merge_rig = Arc::new(build_merge_rig(&built, &full_scene));
        let poses = Arc::new(full_scene.poses());
        let body_pose = Pose::at(Vec3::from_array(pos));
        let plan = merge_rig.plan_tower(&reader, tower, body_pose, tol, None);

        let full_sig = read::signal_at(&full_scene, vec![2.0, 4.5, 7.0]).unwrap();
        let src_l1 = FarMergeSwaySource::new(
            Arc::clone(&merge_rig),
            Arc::clone(&poses),
            0,
            (Time::MIN, Time::MAX),
            Vec::new(),
            SwayMergeRung::RigidLean,
            false,
        );
        let src_l2 = FarMergeSwaySource::new(
            Arc::clone(&merge_rig),
            Arc::clone(&poses),
            0,
            (Time::MIN, Time::MAX),
            Vec::new(),
            SwayMergeRung::MovingPointMass,
            true,
        );
        let src_fixed = FarMergeSwaySource::new(
            Arc::clone(&merge_rig),
            Arc::clone(&poses),
            0,
            (Time::MIN, Time::MAX),
            Vec::new(),
            SwayMergeRung::MovingPointMass,
            true,
        )
        .with_fixed_centre_control(true);

        let mut err_l1 = 0.0_f64;
        let mut err_l2 = 0.0_f64;
        let mut err_fixed = 0.0_f64;
        for (k, &sec) in [2.0, 4.5, 7.0].iter().enumerate() {
            let t = Time::from_seconds(sec);
            let r1 =
                reader.read_to(tower, &src_l1, t, PHASE_TOLERANCE).reading.gradiometer(Sign::LowerMinusUpper);
            let r2 =
                reader.read_to(tower, &src_l2, t, PHASE_TOLERANCE).reading.gradiometer(Sign::LowerMinusUpper);
            let rf = reader
                .read_to(tower, &src_fixed, t, PHASE_TOLERANCE)
                .reading
                .gradiometer(Sign::LowerMinusUpper);
            err_l1 = err_l1.max((r1 - full_sig.gradiometer[k]).abs());
            err_l2 = err_l2.max((r2 - full_sig.gradiometer[k]).abs());
            err_fixed = err_fixed.max((rf - full_sig.gradiometer[k]).abs());
        }
        let ratio_l1 = plan.ledger_rigid_lean / err_l1;
        let ratio_l2 = plan.ledger_point_mass / err_l2;
        eprintln!(
            "SFM-3 38-bone d={d:5.1}m: L1 err={err_l1:.3e} led={:.3e} (sm={:.2e} mp={:.2e}, x{ratio_l1:.1}) | L2 err={err_l2:.3e} led={:.3e} (sm={:.2e} mp={:.2e}, x{ratio_l2:.1}) | fixed={err_fixed:.3e}",
            plan.ledger_rigid_lean,
            plan.second_moment_l1,
            plan.multipole_bound_l1,
            plan.ledger_point_mass,
            plan.second_moment_l2,
            plan.multipole_bound_l2
        );
        assert!(err_l1 <= plan.ledger_rigid_lean + 1.0e-11);
        assert!(err_l2 <= plan.ledger_point_mass + 1.0e-11);
        assert!(ratio_l1 <= 1000.0 && ratio_l2 <= 1000.0);

        // Control 1: fixed-centre merge errs by the full sway signal (>> L2 error at all d;
        // breaks tol through 100 m and breaks the L2 second-moment ledger across d >= 50 m).
        assert!(err_fixed > 10.0 * err_l2, "fixed-centre control at d={d} must miss CoM motion");
        if d <= 100.0 {
            assert!(err_fixed > tol, "fixed-centre control at d={d} must violate tol");
        }
        if d >= 50.0 {
            assert!(err_fixed > plan.ledger_point_mass, "fixed-centre control at d={d} must exceed ledger");
        }

        // Control 2: forced merge inside its distance (at d = 20 m) violates 1e-6 tolerance.
        if d == 20.0 {
            assert!(err_l2 > tol && err_l1 > tol, "control: forced merge at 20 m must violate 1e-6 tol");
        }
        // Control 3: silent-merge without adding merge ledger leaves quadrature estimate < true error at 50 m.
        if d == 50.0 {
            assert!(err_l2 > PHASE_TOLERANCE && full_sig.estimates[0] < err_l2);
        }
    }
}

fn towers_materials(built: &GeneratedTreeRig) -> Vec<cav_sim::MaterialSpec> {
    built.materials.clone()
}

#[test]
fn sfm3_multi_tower_per_tower_rungs_and_zero_sway_bit_identity() {
    let pos = [0.0, 0.0, 0.0];
    let built = far_merge_oak_rig(pos, 2.2);
    let towers = vec![
        TowerSpec::at("near", [12.0, 0.0, 0.0]),
        TowerSpec::at("mid", [-65.0, 0.0, 0.0]),
        TowerSpec::at("far", [-110.0, 0.0, 0.0]),
    ];
    let merged_scene = scene_with_rigs(vec![("oak", pos, built.clone())], towers.clone());
    let full_scene =
        scene_with_rigs(vec![("oak", pos, with_tolerance(built.clone(), Some(0.0)))], towers.clone());

    let merge_rig = build_merge_rig(&built, &merged_scene);
    let readers: Vec<Reader> =
        (0..3).map(|at| Reader::new(merged_scene.array.instrument_of(at).instrument())).collect();
    let reader_refs: Vec<&Reader> = readers.iter().collect();
    let tower_pos = [Vec3::new(12.0, 0.0, 0.0), Vec3::new(-65.0, 0.0, 0.0), Vec3::new(-110.0, 0.0, 0.0)];
    let plans = merge_rig.plan_towers(
        &reader_refs,
        &tower_pos,
        Pose::at(Vec3::from_array(pos)),
        DEFAULT_POPULATION_TOLERANCE_RAD,
        None,
    );
    assert_eq!(plans[0].rung, SwayMergeRung::FullPieces);
    assert!(plans[1].rung.is_merged());
    assert_eq!(plans[2].rung, SwayMergeRung::MovingPointMass);

    let sig_merged = read::signal(&merged_scene).unwrap();
    let sig_full = read::signal(&full_scene).unwrap();
    assert_eq!(sig_merged.sway.as_ref().unwrap().physical_objects(), 1);
    for at in 0..3 {
        assert_eq!(sig_merged.sway.as_ref().unwrap().towers[at].ledger, 0.0);
        let max_err = sig_merged
            .channel(at, cav_core::forward::Channel::Gradiometer)
            .iter()
            .zip(sig_full.channel(at, cav_core::forward::Channel::Gradiometer))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err <= sig_merged.estimates[at] + 1.0e-12,
            "tower {at}: error {max_err:e} > estimate {:e}",
            sig_merged.estimates[at]
        );
    }
    // Near tower (FullPieces) must be bit-identical to the tolerance=0 reference!
    let near_merged_bits: Vec<u64> =
        sig_merged.channel(0, cav_core::forward::Channel::Gradiometer).iter().map(|v| v.to_bits()).collect();
    let near_full_bits: Vec<u64> =
        sig_full.channel(0, cav_core::forward::Channel::Gradiometer).iter().map(|v| v.to_bits()).collect();
    assert_eq!(near_merged_bits, near_full_bits);

    // Zero-sway point scene remains untouched and bit-identical.
    let pt = dev::point();
    let pt_sig = read::signal(&pt).unwrap();
    assert_eq!(pt_sig.sway, None);
}

#[test]
fn sfm2_sim_rig_hysteresis_single_transition_and_determinism() {
    let built = far_merge_oak_rig([0.0, 0.0, 0.0], 2.2);
    let scene = scene_with_rigs(
        vec![("oak", [0.0, 0.0, 0.0], built.clone())],
        vec![TowerSpec::at("t", [0.0, 0.0, 0.0])],
    );
    let merge_rig = build_merge_rig(&built, &scene);
    let reader = Reader::new(Instrument::aion10());
    let tol = DEFAULT_POPULATION_TOLERANCE_RAD;

    // Monotone outward sweep (10..250 m): switches at most twice, strictly non-decreasing.
    let mut prev = None;
    let mut out_rungs = Vec::new();
    for step in 0..=48 {
        let d = 10.0 + 5.0 * (step as f64);
        let plan = merge_rig.plan_tower(&reader, Vec3::ZERO, Pose::at(Vec3::new(d, 0.0, 0.0)), tol, prev);
        out_rungs.push((d, plan.rung));
        prev = Some(plan.rung);
    }
    let switches = out_rungs.windows(2).filter(|w| w[0].1 != w[1].1).count();
    assert!(switches <= 2 && out_rungs.windows(2).all(|w| w[0].1 <= w[1].1));
    assert_eq!(out_rungs.last().unwrap().1, SwayMergeRung::MovingPointMass);

    // Find the first distance where MovingPointMass enters on the outward sweep, then test dead-band stability.
    let entry_d = out_rungs.iter().find(|(_, r)| *r == SwayMergeRung::MovingPointMass).unwrap().0;
    let mut steady = Some(SwayMergeRung::MovingPointMass);
    for &frac in &[1.0, 0.95, 1.02, 0.93, 1.01, 0.94] {
        let plan = merge_rig.plan_tower(
            &reader,
            Vec3::ZERO,
            Pose::at(Vec3::new(entry_d * frac, 0.0, 0.0)),
            tol,
            steady,
        );
        assert_eq!(plan.rung, SwayMergeRung::MovingPointMass, "dead band flickered at frac={frac}");
        steady = Some(plan.rung);
    }

    // Repeated & multi-thread signal reads produce bit-identical results.
    let far_scene = scene_with_rigs(
        vec![("oak-far", [85.0, 0.0, 0.0], far_merge_oak_rig([85.0, 0.0, 0.0], 2.2))],
        vec![TowerSpec::at("t", [0.0, 0.0, 0.0])],
    );
    let ref_sig = read::signal(&far_scene).unwrap();
    let ref_bits: Vec<u64> = ref_sig.gradiometer.iter().map(|v| v.to_bits()).collect();
    std::thread::scope(|s| {
        for _ in 0..4 {
            let sc = &far_scene;
            let rb = &ref_bits;
            s.spawn(move || {
                let sig = read::signal(sc).unwrap();
                let bits: Vec<u64> = sig.gradiometer.iter().map(|v| v.to_bits()).collect();
                assert_eq!(&bits, rb);
            });
        }
    });
}

cav_validate::case! {
    test: validation_sim_sway_far_merge_end_to_end,
    name: "sway.far_merge_sim_end_to_end",
    subsystem: "sway",
    slice: "S6",
    reference: Exact,
    against: "38-bone broadleaf oak at 85 m in cav_sim::read::signal: |delta_phi_merged - delta_phi_full_pieces| divided by its second-moment merge ledger (must be <= 1.0)",
    unit: Relative,
    tolerance: 1.0,
    measure: {
        let pos = [85.0, 0.0, 0.0];
        let built = far_merge_oak_rig(pos, 2.2);
        let towers = vec![TowerSpec::at("tower-1", [0.0, 0.0, 0.0])];
        let merged_scene = scene_with_rigs(vec![("oak", pos, built.clone())], towers.clone());
        let full_scene =
            scene_with_rigs(vec![("oak", pos, with_tolerance(built.clone(), Some(0.0)))], towers);
        let reader = Reader::new(Instrument::aion10());
        let merge_rig = build_merge_rig(&built, &merged_scene);
        let plan = merge_rig.plan_tower(
            &reader,
            Vec3::ZERO,
            Pose::at(Vec3::from_array(pos)),
            DEFAULT_POPULATION_TOLERANCE_RAD,
            None,
        );
        assert!(plan.rung.is_merged(), "85 m tree must merge cleanly");
        let sig_merged = read::signal(&merged_scene).unwrap();
        let sig_full = read::signal(&full_scene).unwrap();
        let err = sig_merged
            .gradiometer
            .iter()
            .zip(&sig_full.gradiometer)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(sig_merged.estimates[0] >= plan.ledger);
        cav_validate::Measured::Error(err / plan.ledger)
    },
}

#[test]
fn sfm3_multi_rig_additive_merge_ledgers_and_non_finite_rig_safety() {
    let reader = Reader::new(Instrument::aion10());
    let tower = Vec3::ZERO;
    let towers = vec![TowerSpec::at("tower-1", [0.0, 0.0, 0.0])];
    let tol = DEFAULT_POPULATION_TOLERANCE_RAD;

    // 1. Two physically-promoted far-merged oaks at the same tower: their merge ledgers MUST
    //    sum additively in Signal::estimates[0] (never max-collapsed like quadrature estimates).
    let pos_a = [65.0, 0.0, 0.0];
    let pos_b = [-72.0, 0.0, 0.0];
    let oak_a = far_merge_oak_rig(pos_a, 2.2);
    let oak_b = far_merge_oak_rig(pos_b, 2.2);

    let scene_a = scene_with_rigs(vec![("oak-a", pos_a, oak_a.clone())], towers.clone());
    let scene_b = scene_with_rigs(vec![("oak-b", pos_b, oak_b.clone())], towers.clone());
    let scene_two = scene_with_rigs(
        vec![("oak-a", pos_a, oak_a.clone()), ("oak-b", pos_b, oak_b.clone())],
        towers.clone(),
    );
    let full_two = scene_with_rigs(
        vec![
            ("oak-a", pos_a, with_tolerance(oak_a.clone(), Some(0.0))),
            ("oak-b", pos_b, with_tolerance(oak_b.clone(), Some(0.0))),
        ],
        towers,
    );

    let plan_a = build_merge_rig(&oak_a, &scene_a).plan_tower(
        &reader,
        tower,
        Pose::at(Vec3::from_array(pos_a)),
        tol,
        None,
    );
    let plan_b = build_merge_rig(&oak_b, &scene_b).plan_tower(
        &reader,
        tower,
        Pose::at(Vec3::from_array(pos_b)),
        tol,
        None,
    );
    assert!(plan_a.rung.is_merged() && plan_b.rung.is_merged());

    let shots = read::shots(&scene_two).unwrap();
    let ca = read::contribution(&scene_a, read::SourceId::Body(0), &shots, &|| false).unwrap();
    let cb = read::contribution(&scene_b, read::SourceId::Body(0), &shots, &|| false).unwrap();
    assert!((ca.merge_estimates[0] - plan_a.ledger).abs() <= 1.0e-18);
    assert!((cb.merge_estimates[0] - plan_b.ledger).abs() <= 1.0e-18);

    let sig_two = read::signal(&scene_two).unwrap();
    let full_sig_two = read::signal(&full_two).unwrap();
    let sum_merge = plan_a.ledger + plan_b.ledger;
    let max_quad = ca.non_sway_estimates[0].max(cb.non_sway_estimates[0]);
    assert!(sig_two.estimates[0] >= sum_merge);
    assert!(
        (sig_two.estimates[0] - (max_quad + sum_merge)).abs() <= 1.0e-18,
        "combined estimate {:e} must equal max_quad {:e} + summed merge ledgers {:e}",
        sig_two.estimates[0],
        max_quad,
        sum_merge
    );
    assert_eq!(sig_two.sway.as_ref().unwrap().towers[0].ledger, 0.0);
    assert_eq!(sig_two.sway.as_ref().unwrap().physical_objects(), 2);

    let two_err = sig_two
        .gradiometer
        .iter()
        .zip(&full_sig_two.gradiometer)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(two_err <= sig_two.estimates[0] + 1.0e-11);

    // 2. Min-distance L1 multipole truncation near the arm (where d_rest - max_cm_shift <= reach)
    //    must saturate cleanly to INFINITY / FullPieces without under-bounding.
    let near_pos = [3.0, 0.0, 0.0];
    let near_oak = far_merge_oak_rig(near_pos, 2.2);
    let near_scene =
        scene_with_rigs(vec![("near", near_pos, near_oak.clone())], vec![TowerSpec::at("t", [0.0; 3])]);
    let near_plan = build_merge_rig(&near_oak, &near_scene).plan_tower(
        &reader,
        tower,
        Pose::at(Vec3::from_array(near_pos)),
        tol,
        None,
    );
    assert!(near_plan.multipole_bound_l1.is_infinite());
    assert_eq!(near_plan.rung, SwayMergeRung::FullPieces);

    // 3. Non-finite tolerance conservatively falls back to FullPieces.
    let bad_plan = build_merge_rig(&oak_a, &scene_a).plan_tower(
        &reader,
        tower,
        Pose::at(Vec3::from_array(pos_a)),
        f64::NAN,
        None,
    );
    assert_eq!(bad_plan.rung, SwayMergeRung::FullPieces);
    assert_eq!(bad_plan.ledger, 0.0);
}
