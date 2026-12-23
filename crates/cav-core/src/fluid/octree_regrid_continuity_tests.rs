//! Verification suite for `TASK-S9-05`: regrid gravity-signal continuity (`RS1`–`RS5`),
//! dipole-augmented piecewise-linear readout, nonlinear hydrostatic perturbation transfer,
//! air/water material readiness, and `RegridEvent` ledger integrity.

use std::collections::BTreeSet;

use super::octree::{BalanceRule, OctreeControl, OctreeDims, OctreeGrid, RefinementRegion};
use super::octree_projection::{
    HydrostaticReference, OctreeFluidParams, OctreeFluidState, OctreeSolidMask, OctreeSolverKind,
};
use super::octree_refine::{
    GoalRefinementConfig, GoalRefinementControl, MultiTowerResponseMap, OctreeResponseMap, RegridEvent,
    ResponseCombineMode, compute_goal_indicators, regrid_fluid_state_to_target,
    regrid_fluid_state_with_ledger,
};
use super::response::FluidResponseSpec;
use super::{AdvectionScheme, TimeIntegrator};
use crate::Vec3;
use crate::forward::{Channel, Instrument};

fn rel_err(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs().max(1.0)
}

fn rel_err_strict(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs().max(1e-30)
}

fn test_spec(tower: Vec3) -> FluidResponseSpec {
    FluidResponseSpec::new(0, tower, Instrument::aion10(), Channel::Gradiometer).unwrap()
}

fn nonlinear_profile(z: f64) -> f64 {
    2.0 + 1.5 * ((z - 4.0) / 1.2).tanh() + 0.12 * z * z
}

fn verify_ledger_matches(
    event: &RegridEvent,
    step: usize,
    pre: &OctreeFluidState,
    post: &OctreeFluidState,
    phi_before: f64,
    phi_after: f64,
) {
    assert_eq!(event.step, step);
    assert_eq!(event.leaves_before, pre.op.grid.leaf_count());
    assert_eq!(event.leaves_after, post.op.grid.leaf_count());
    assert!(
        rel_err(event.mass_before, pre.scalar_mass()) <= 1e-14,
        "ledger mass_before mismatch: {} vs {}",
        event.mass_before,
        pre.scalar_mass()
    );
    assert!(
        rel_err(event.mass_after, post.scalar_mass()) <= 1e-14,
        "ledger mass_after mismatch: {} vs {}",
        event.mass_after,
        post.scalar_mass()
    );
    assert!(
        rel_err_strict(event.phi_before, phi_before) <= 1e-14,
        "ledger phi_before mismatch: {} vs {phi_before}",
        event.phi_before
    );
    assert!(
        rel_err_strict(event.phi_after, phi_after) <= 1e-14,
        "ledger phi_after mismatch: {} vs {phi_after}",
        event.phi_after
    );
    assert!(
        (event.delta_phi_regrid - (event.phi_after - event.phi_before)).abs() <= 1e-14,
        "ledger delta_phi_regrid mismatch"
    );
}

struct Rs1Result {
    const_rel: f64,
    affine_rel: f64,
    solid_affine_rel: f64,
    dipole_split_rel: f64,
    mass_rel: f64,
    monopole_ctrl_rel: f64,
    pwc_ctrl_rel: f64,
}

fn run_rs1_for_material(rho0: f64, beta: f64) -> Rs1Result {
    let dims = OctreeDims::new(Vec3::ZERO, 8.0, 4).unwrap();
    let tower = Vec3::new(4.0, 4.0, 1.0);
    let spec = test_spec(tower);

    // 1. Direct octant-split identity check: m^(1)_p == sum_{m=0}^7 (w_m d_m + m^(1)_m)
    // on a coarse root-level leaf containing/touching the tower singularity.
    let root_grid = OctreeGrid::new_root(dims, BalanceRule::Face, OctreeControl::None);
    let mut split_grid = root_grid.clone();
    split_grid.refine_where(|_, _| true).unwrap();
    let root_map = OctreeResponseMap::build_readout_with_dipole(&root_grid, spec).unwrap();
    let split_map = OctreeResponseMap::build_readout_with_dipole(&split_grid, spec).unwrap();
    let p_centre = root_grid.leaves()[0].centre(&dims);
    let m_sum = split_grid.leaves().iter().enumerate().fold(Vec3::ZERO, |acc, (m, leaf)| {
        let d = leaf.centre(&dims) - p_centre;
        acc + d * split_map.density_weights_rad_per_kg_m3[m] + split_map.dipole_weights_rad_m_per_kg_m3[m]
    });
    let m_root = root_map.dipole_weights_rad_m_per_kg_m3[0];
    let dipole_split_rel = (m_sum - m_root).length() / m_root.length().max(1e-30);
    assert!(dipole_split_rel <= 1e-13, "octant dipole identity mismatch: {dipole_split_rel:.3e} > 1e-13");

    // 2. Forced multi-level refine -> shift -> coarsen grids with near-tower leaves and all 3 T-junction axes.
    // Starting from level = 2 (4x4x4 = 64 leaves, h = 2.0 m) ensures >= 3 planes along every axis.
    let coarse_grid = OctreeGrid::new_uniform(dims, 2, BalanceRule::Face, OctreeControl::None).unwrap();
    let refine_box = |base: &OctreeGrid, centre: Vec3, radius: f64| -> OctreeGrid {
        let mut g = base.clone();
        for target_lvl in [1u8, 0u8] {
            g.refine_where(|leaf, d| {
                let c = leaf.centre(d);
                let half = 0.5 * leaf.pitch(d);
                leaf.level > target_lvl
                    && (c.x - centre.x).abs() <= radius + half
                    && (c.y - centre.y).abs() <= radius + half
                    && (c.z - centre.z).abs() <= radius + half
            })
            .unwrap();
        }
        g
    };
    let graded_a = refine_box(&coarse_grid, Vec3::new(3.0, 3.5, 2.0), 1.2);
    let faces_a = graded_a.build_faces();
    let tj_axes_a: BTreeSet<usize> = faces_a.t_junctions.iter().map(|tj| tj.axis.index()).collect();
    assert_eq!(tj_axes_a.len(), 3, "graded_a must have T-junctions on all 3 axes");
    let levels_a: BTreeSet<u8> = graded_a.leaves().iter().map(|l| l.level).collect();
    assert!(levels_a.len() >= 3, "graded_a must span >= 3 levels");

    let graded_b = refine_box(&coarse_grid, Vec3::new(3.4, 3.0, 2.8), 1.1);

    let params = OctreeFluidParams {
        nu: 1.5e-5,
        kappa: 0.0,
        gravity: 9.81,
        beta,
        rho0,
        hydrostatic_ref: HydrostaticReference::None,
        ..OctreeFluidParams::default()
    };

    // Constant field: monopole readout invariant to <= 1e-12 across cycles.
    let mut const_state = OctreeFluidState::new(coarse_grid.clone(), None, params).unwrap();
    const_state.theta.fill(3.25);
    let const_phi0 = OctreeResponseMap::build_readout(&const_state.op.grid, spec)
        .unwrap()
        .contribute_fluid_state(&const_state)
        .unwrap()
        .total_phase_rad;
    let mut const_rel = 0.0_f64;
    let mut mass_rel = 0.0_f64;
    let mut cur_const = const_state;
    for target in [&graded_a, &graded_b, &coarse_grid] {
        let (next, rep) =
            regrid_fluid_state_to_target(&cur_const, target, GoalRefinementControl::None, 0.05).unwrap();
        let phi = OctreeResponseMap::build_readout(&next.op.grid, spec)
            .unwrap()
            .contribute_fluid_state(&next)
            .unwrap()
            .total_phase_rad;
        const_rel = const_rel.max(rel_err_strict(phi, const_phi0));
        mass_rel = mass_rel.max(rep.mass_rel_err);
        cur_const = next;
    }
    assert!(const_rel <= 1e-12, "constant field regrid rel jump {const_rel:.3e} > 1e-12");
    assert!(mass_rel <= 1e-13, "constant field mass_rel {mass_rel:.3e} > 1e-13");

    // Affine field: dipole-augmented linear readout invariant to <= 1e-12 across cycles.
    let affine_theta = |p: Vec3| 0.02 + 1.0 * (p.x - 4.0) + 0.8 * (p.y - 4.0) - 0.02 * (p.z - 4.0);
    let mut aff_state = OctreeFluidState::new(coarse_grid.clone(), None, params).unwrap();
    for (i, &leaf) in aff_state.op.grid.leaves().iter().enumerate() {
        aff_state.theta[i] = affine_theta(leaf.centre(&dims));
    }
    let aff_phi0 = OctreeResponseMap::build_readout_with_dipole(&aff_state.op.grid, spec)
        .unwrap()
        .contribute_fluid_state_linear(&aff_state)
        .unwrap()
        .total_phase_rad;
    let mut affine_rel = 0.0_f64;
    let mut cur_aff = aff_state.clone();
    for target in [&graded_a, &graded_b, &coarse_grid] {
        let (next, rep) =
            regrid_fluid_state_to_target(&cur_aff, target, GoalRefinementControl::None, 0.05).unwrap();
        let phi = OctreeResponseMap::build_readout_with_dipole(&next.op.grid, spec)
            .unwrap()
            .contribute_fluid_state_linear(&next)
            .unwrap()
            .total_phase_rad;
        affine_rel = affine_rel.max(rel_err_strict(phi, aff_phi0));
        mass_rel = mass_rel.max(rep.mass_rel_err);
        cur_aff = next;
    }
    assert!(affine_rel <= 1e-12, "affine field dipole regrid rel jump {affine_rel:.3e} > 1e-12");
    assert!(mass_rel <= 1e-13, "affine field mass_rel {mass_rel:.3e} > 1e-13");

    // Solid-obstacle affine continuity check: fluid cells adjacent to an interior/corner solid block
    // skip solid neighbours in gradient reconstruction and retain <= 1e-12 continuity across split.
    let solid_coarse_mask = {
        let f = coarse_grid.build_faces();
        let s: Vec<u8> = coarse_grid
            .leaves()
            .iter()
            .map(|l| {
                let c = l.centre(&dims);
                u8::from(c.x > 6.0 && c.y > 6.0 && c.z > 6.0)
            })
            .collect();
        OctreeSolidMask::from_solid_cells(&coarse_grid, &f, &s).unwrap()
    };
    let mut solid_aff = OctreeFluidState::new(coarse_grid.clone(), Some(solid_coarse_mask), params).unwrap();
    for (i, &leaf) in solid_aff.op.grid.leaves().iter().enumerate() {
        if solid_aff.op.fluid[i] != 0 {
            solid_aff.theta[i] = affine_theta(leaf.centre(&dims));
        }
    }
    let solid_phi0 = OctreeResponseMap::build_readout_with_dipole(&solid_aff.op.grid, spec)
        .unwrap()
        .contribute_fluid_state_linear(&solid_aff)
        .unwrap()
        .total_phase_rad;
    let (solid_ref, solid_rep) =
        regrid_fluid_state_to_target(&solid_aff, &graded_a, GoalRefinementControl::None, 0.05).unwrap();
    let solid_phi1 = OctreeResponseMap::build_readout_with_dipole(&solid_ref.op.grid, spec)
        .unwrap()
        .contribute_fluid_state_linear(&solid_ref)
        .unwrap()
        .total_phase_rad;
    let solid_affine_rel = rel_err_strict(solid_phi1, solid_phi0);
    mass_rel = mass_rel.max(solid_rep.mass_rel_err);
    assert!(
        solid_affine_rel <= 1e-12,
        "solid-obstacle affine regrid rel jump {solid_affine_rel:.3e} > 1e-12"
    );

    // Paired failing control 1: MonopoleOnlyReadoutControl (> 1e-4 relative step on affine regrid).
    let (mono_ref, _) =
        regrid_fluid_state_to_target(&aff_state, &graded_a, GoalRefinementControl::None, 0.05).unwrap();
    let mono_phi0 = OctreeResponseMap::build_readout(&aff_state.op.grid, spec)
        .unwrap()
        .contribute_fluid_state(&aff_state)
        .unwrap()
        .total_phase_rad;
    let mono_phi1 = OctreeResponseMap::build_readout(&mono_ref.op.grid, spec)
        .unwrap()
        .contribute_fluid_state(&mono_ref)
        .unwrap()
        .total_phase_rad;
    let monopole_ctrl_rel = rel_err_strict(mono_phi1, mono_phi0);
    assert!(
        monopole_ctrl_rel > 1e-4,
        "MonopoleOnlyReadoutControl must fail > 1e-4, got {monopole_ctrl_rel:.3e}"
    );

    // Paired failing control 2: PiecewiseConstantProlongControl (> 1e-2 relative step on affine regrid).
    let (pwc_ref, _) = regrid_fluid_state_to_target(
        &aff_state,
        &graded_a,
        GoalRefinementControl::PiecewiseConstantProlongControl,
        0.05,
    )
    .unwrap();
    let pwc_phi1 = OctreeResponseMap::build_readout_with_dipole(&pwc_ref.op.grid, spec)
        .unwrap()
        .contribute_fluid_state_linear(&pwc_ref)
        .unwrap()
        .total_phase_rad;
    let pwc_ctrl_rel = rel_err_strict(pwc_phi1, aff_phi0);
    assert!(pwc_ctrl_rel > 1e-2, "PiecewiseConstantProlongControl must fail > 1e-2, got {pwc_ctrl_rel:.3e}");

    Rs1Result {
        const_rel,
        affine_rel,
        solid_affine_rel,
        dipole_split_rel,
        mass_rel,
        monopole_ctrl_rel,
        pwc_ctrl_rel,
    }
}

struct Rs2Result {
    max_u: f64,
    max_div: f64,
    max_phi_jump: f64,
    max_drift: f64,
    max_pert_mass_err: f64,
    raw_bad_u: f64,
    raw_bad_jump: f64,
}

fn run_rs2_for_material(rho0: f64, beta: f64, nu: f64) -> Rs2Result {
    let dims = OctreeDims::new(Vec3::ZERO, 8.0, 3).unwrap();
    let tower = Vec3::new(0.9, 4.0, 2.0);
    let spec = test_spec(tower);

    let graded_init = OctreeGrid::from_regions(
        dims,
        &[RefinementRegion::box_around(Vec3::new(2.5, 2.5, 2.5), 1.0, 0)],
        BalanceRule::Face,
        OctreeControl::None,
    )
    .unwrap();
    let graded_fine = OctreeGrid::from_regions(
        dims,
        &[
            RefinementRegion::box_around(Vec3::new(2.5, 2.5, 2.5), 1.0, 0),
            RefinementRegion::box_around(Vec3::new(5.5, 5.5, 5.5), 1.4, 0),
        ],
        BalanceRule::Face,
        OctreeControl::None,
    )
    .unwrap();
    let faces_f = graded_fine.build_faces();
    let tj_axes: BTreeSet<usize> = faces_f.t_junctions.iter().map(|tj| tj.axis.index()).collect();
    assert_eq!(tj_axes.len(), 3, "RS2 graded grid must have T-junctions on all 3 axes");

    type StratCase<'a> = (&'a str, HydrostaticReference, fn(f64) -> f64);
    let cases: [StratCase<'_>; 2] = [
        ("quadratic", HydrostaticReference::Quadratic { c0: 0.8, c1: -0.5, c2: 0.18, z0: 0.0 }, |z| {
            0.8 - 0.5 * z + 0.18 * z * z
        }),
        ("profile", HydrostaticReference::Profile(nonlinear_profile), nonlinear_profile),
    ];

    let mut max_u = 0.0_f64;
    let mut max_div = 0.0_f64;
    let mut max_phi_jump = 0.0_f64;
    let mut max_drift = 0.0_f64;
    let mut max_pert_mass_err = 0.0_f64;
    let mut raw_bad_u = 0.0_f64;
    let mut raw_bad_jump = 0.0_f64;

    let coarsen_cfg =
        GoalRefinementConfig::new(&dims, 10.0, 1.0, 0, 2, 200, 2, GoalRefinementControl::None).unwrap();
    let raw_coarsen_cfg = GoalRefinementConfig::new(
        &dims,
        10.0,
        1.0,
        0,
        2,
        200,
        2,
        GoalRefinementControl::RawThetaTransferControl,
    )
    .unwrap();

    for (label, href, profile) in cases {
        let params = OctreeFluidParams {
            nu,
            kappa: 0.0,
            gravity: 9.81,
            beta,
            rho0,
            hydrostatic_ref: href,
            ..OctreeFluidParams::default()
        };
        let mut state = OctreeFluidState::new(graded_init.clone(), None, params).unwrap();
        for (i, &leaf) in state.op.grid.leaves().iter().enumerate() {
            state.theta[i] = profile(leaf.centre(&dims).z);
        }
        let pert_mass0 = state.perturbation_scalar_mass();
        let init_map = OctreeResponseMap::build_readout_with_dipole(&state.op.grid, spec).unwrap();
        let phi0 = init_map.contribute_fluid_state_linear(&state).unwrap().total_phase_rad;

        // 1. Forced refine regrid + 20 steps.
        let (mut refined, ref_rep) =
            regrid_fluid_state_to_target(&state, &graded_fine, GoalRefinementControl::None, 0.05).unwrap();
        assert!(refined.op.grid.leaf_count() > state.op.grid.leaf_count());
        let refined_map = OctreeResponseMap::build_readout_with_dipole(&refined.op.grid, spec).unwrap();
        let phi_ref = refined_map.contribute_fluid_state_linear(&refined).unwrap().total_phase_rad;
        max_phi_jump = max_phi_jump.max((phi_ref - phi0).abs());
        max_u = max_u.max(refined.max_speed());
        max_div = max_div.max(ref_rep.max_div_after);
        max_pert_mass_err = max_pert_mass_err.max(rel_err(refined.perturbation_scalar_mass(), pert_mass0));

        for _ in 0..20 {
            let rep = refined.step(0.05).unwrap();
            max_u = max_u.max(refined.max_speed());
            max_div = max_div.max(rep.max_div_after);
            let phi_t = refined_map.contribute_fluid_state_linear(&refined).unwrap().total_phase_rad;
            max_drift = max_drift.max((phi_t - phi0).abs());
        }

        // 2. Live AMR coarsen regrid + 20 steps + ledger verification.
        let phi_pre_c = refined_map.contribute_fluid_state_linear(&refined).unwrap().total_phase_rad;
        let (mut coarsened, c_rep, c_event) = regrid_fluid_state_with_ledger(
            &refined,
            &[spec],
            ResponseCombineMode::MaxAbs,
            coarsen_cfg,
            0.05,
            20,
        )
        .unwrap();
        assert!(c_rep.coarsened_groups > 0, "{label}: live coarsen must merge sibling groups");
        let coarsened_map = OctreeResponseMap::build_readout_with_dipole(&coarsened.op.grid, spec).unwrap();
        let phi_post_c = coarsened_map.contribute_fluid_state_linear(&coarsened).unwrap().total_phase_rad;
        verify_ledger_matches(&c_event, 20, &refined, &coarsened, phi_pre_c, phi_post_c);

        max_phi_jump = max_phi_jump.max((phi_post_c - phi_pre_c).abs());
        max_u = max_u.max(coarsened.max_speed());
        max_div = max_div.max(c_rep.max_div_after);
        max_pert_mass_err = max_pert_mass_err.max(rel_err(coarsened.perturbation_scalar_mass(), pert_mass0));

        for _ in 0..20 {
            let rep = coarsened.step(0.05).unwrap();
            max_u = max_u.max(coarsened.max_speed());
            max_div = max_div.max(rep.max_div_after);
            let phi_t = coarsened_map.contribute_fluid_state_linear(&coarsened).unwrap().total_phase_rad;
            max_drift = max_drift.max((phi_t - phi0).abs());
        }

        // 3. Paired failing control: RawThetaTransferControl on the exact same coarsen regrid.
        let (mut bad_state, _, _) = regrid_fluid_state_with_ledger(
            &refined,
            &[spec],
            ResponseCombineMode::MaxAbs,
            raw_coarsen_cfg,
            0.05,
            20,
        )
        .unwrap();
        let bad_phi = OctreeResponseMap::build_readout_with_dipole(&bad_state.op.grid, spec)
            .unwrap()
            .contribute_fluid_state_linear(&bad_state)
            .unwrap()
            .total_phase_rad;
        let jump_bad = (bad_phi - phi_pre_c).abs();
        for _ in 0..20 {
            let _ = bad_state.step(0.05).unwrap();
        }
        let u_bad = bad_state.max_speed();
        assert!(
            u_bad > 1e-5 && jump_bad > 1e-9,
            "{label} RawThetaTransferControl must fail: ||u||_inf={u_bad:.3e}, jump={jump_bad:.3e}"
        );
        raw_bad_u = raw_bad_u.max(u_bad);
        raw_bad_jump = raw_bad_jump.max(jump_bad);
    }

    assert!(max_u <= 1e-12, "RS2 ||u||_inf={max_u:.3e} > 1e-12");
    assert!(max_div <= 1e-12, "RS2 max_div={max_div:.3e} > 1e-12");
    assert!(max_phi_jump <= 1e-12, "RS2 |phi+ - phi-|={max_phi_jump:.3e} > 1e-12");
    assert!(max_drift <= 1e-12, "RS2 drift={max_drift:.3e} > 1e-12");
    assert!(max_pert_mass_err <= 1e-13, "RS2 theta' mass err={max_pert_mass_err:.3e} > 1e-13");

    Rs2Result { max_u, max_div, max_phi_jump, max_drift, max_pert_mass_err, raw_bad_u, raw_bad_jump }
}

struct Rs3Result {
    regrid_count: usize,
    total_refined: usize,
    total_coarsened: usize,
    max_jump_ratio: f64,
    max_mass_err: f64,
    max_div_after: f64,
    traj_rel_err: f64,
    noncons_mass_err: f64,
    noncons_jump_ratio: f64,
    pwc_jump_ratio: f64,
}

fn run_plume_trajectory(
    rho0: f64,
    beta: f64,
    nu: f64,
    kappa: f64,
    delta_theta: f64,
    control: GoalRefinementControl,
    record_uniform_ref: bool,
) -> (Rs3Result, Vec<RegridEvent>) {
    let dims = OctreeDims::new(Vec3::ZERO, 8.0, 3).unwrap();
    let tower = Vec3::new(1.2, 4.0, 4.0);
    let spec = test_spec(tower);
    let plume_c0 = Vec3::new(4.0, 4.0, 2.2);
    let sigma = 1.6;

    let solver = OctreeSolverKind::Mgpcg {
        max_iters: 32,
        tol: 1e-12,
        pre_smooth: 2,
        post_smooth: 2,
        coarsest_smooth: 12,
    };
    let params = OctreeFluidParams {
        nu,
        kappa,
        gravity: 9.81,
        beta,
        rho0,
        advect_scheme: AdvectionScheme::TvdVanLeer,
        time_integrator: TimeIntegrator::ForwardEuler,
        solver,
        hydrostatic_ref: HydrostaticReference::None,
        ..OctreeFluidParams::default()
    };

    let seed_gaussian = |st: &mut OctreeFluidState| {
        let inv_s2 = 1.0 / (sigma * sigma);
        for (i, &leaf) in st.op.grid.leaves().iter().enumerate() {
            let d = leaf.centre(&dims) - plume_c0;
            st.theta[i] = delta_theta * (-d.dot(d) * inv_s2).exp();
        }
    };

    // Start from level-1 grid (4x4x4 = 64 leaves, >= 3 planes/axis), calibrate adaptive thresholds.
    let base_grid = OctreeGrid::new_uniform(dims, 1, BalanceRule::Face, OctreeControl::None).unwrap();
    let mut init_state = OctreeFluidState::new(base_grid, None, params).unwrap();
    seed_gaussian(&mut init_state);
    let init_dr: Vec<f64> = init_state.theta.iter().map(|&t| -rho0 * beta * t).collect();
    let init_resp =
        MultiTowerResponseMap::build(&init_state.op.grid, &[spec], ResponseCombineMode::MaxAbs).unwrap();
    let init_ind =
        compute_goal_indicators(&init_state.op.grid, &init_resp, &init_dr, GoalRefinementControl::None)
            .unwrap();
    let max_eta = init_ind.iter().map(|b| b.eta_rad).fold(0.0_f64, f64::max);
    let refine_th = 0.025 * max_eta;
    let coarsen_th = 0.005 * max_eta;
    let init_cfg = GoalRefinementConfig::new(&dims, refine_th, coarsen_th, 0, 1, 320, 2, control).unwrap();
    let cfg = GoalRefinementConfig::new(&dims, refine_th, coarsen_th, 0, 1, 320, 1, control).unwrap();

    let (mut state, _, _) =
        regrid_fluid_state_with_ledger(&init_state, &[spec], ResponseCombineMode::MaxAbs, init_cfg, 0.1, 0)
            .unwrap();

    let mut uni_state_opt = if record_uniform_ref {
        let u_grid = OctreeGrid::new_uniform(dims, 0, BalanceRule::Face, OctreeControl::None).unwrap();
        let mut us = OctreeFluidState::new(u_grid, None, params).unwrap();
        seed_gaussian(&mut us);
        Some(us)
    } else {
        None
    };
    let uni_map_opt = uni_state_opt
        .as_ref()
        .map(|us| OctreeResponseMap::build_readout_with_dipole(&us.op.grid, spec).unwrap());

    let mut cur_map = OctreeResponseMap::build_readout_with_dipole(&state.op.grid, spec).unwrap();
    let mut phi_cur = cur_map.contribute_fluid_state_linear(&state).unwrap().total_phase_rad;

    let dt = 0.1;
    let total_steps = 40usize;
    let regrid_every = 8usize;

    let mut max_nonregrid_dphi = 0.0_f64;
    let mut max_regrid_jump = 0.0_f64;
    let mut max_mass_err = 0.0_f64;
    let mut max_div_after = 0.0_f64;
    let mut total_refined = 0usize;
    let mut total_coarsened = 0usize;
    let mut events = Vec::new();
    let mut adaptive_traj = Vec::with_capacity(total_steps);
    let mut uniform_traj = Vec::with_capacity(total_steps);

    for step in 1..=total_steps {
        let _ = state.step(dt).unwrap();
        let phi_next = cur_map.contribute_fluid_state_linear(&state).unwrap().total_phase_rad;
        max_nonregrid_dphi = max_nonregrid_dphi.max((phi_next - phi_cur).abs());
        phi_cur = phi_next;

        if let (Some(us), Some(umap)) = (uni_state_opt.as_mut(), uni_map_opt.as_ref()) {
            let _ = us.step(dt).unwrap();
            uniform_traj.push(umap.contribute_fluid_state_linear(us).unwrap().total_phase_rad);
        }

        if step % regrid_every == 0 && step < total_steps {
            let pre_state = state.clone();
            let phi_before = phi_cur;
            let (next_state, rep, ev) =
                regrid_fluid_state_with_ledger(&state, &[spec], ResponseCombineMode::MaxAbs, cfg, dt, step)
                    .unwrap();
            let next_map = OctreeResponseMap::build_readout_with_dipole(&next_state.op.grid, spec).unwrap();
            let phi_after = next_map.contribute_fluid_state_linear(&next_state).unwrap().total_phase_rad;
            verify_ledger_matches(&ev, step, &pre_state, &next_state, phi_before, phi_after);

            max_regrid_jump = max_regrid_jump.max(ev.delta_phi_regrid.abs());
            max_mass_err = max_mass_err.max(rep.mass_rel_err);
            max_div_after = max_div_after.max(rep.max_div_after);
            total_refined += rep.refined_leaves;
            total_coarsened += rep.coarsened_groups;
            events.push(ev);

            state = next_state;
            cur_map = next_map;
            phi_cur = phi_after;
        }
        adaptive_traj.push(phi_cur);
    }

    let max_jump_ratio = max_regrid_jump / max_nonregrid_dphi.max(1e-30);
    let traj_rel_err = if uniform_traj.is_empty() {
        0.0
    } else {
        let num: f64 = adaptive_traj
            .iter()
            .zip(uniform_traj.iter())
            .map(|(&a, &u)| (a - u) * (a - u))
            .sum::<f64>()
            .sqrt();
        let den: f64 = uniform_traj.iter().map(|&u| u * u).sum::<f64>().sqrt().max(1e-30);
        num / den
    };

    (
        Rs3Result {
            regrid_count: events.len(),
            total_refined,
            total_coarsened,
            max_jump_ratio,
            max_mass_err,
            max_div_after,
            traj_rel_err,
            noncons_mass_err: 0.0,
            noncons_jump_ratio: 0.0,
            pwc_jump_ratio: 0.0,
        },
        events,
    )
}

fn run_rs3_for_material(
    rho0: f64,
    beta: f64,
    nu: f64,
    kappa: f64,
    delta_theta: f64,
    with_uniform_ref: bool,
) -> Rs3Result {
    let (mut prod, _events) = run_plume_trajectory(
        rho0,
        beta,
        nu,
        kappa,
        delta_theta,
        GoalRefinementControl::None,
        with_uniform_ref,
    );
    assert!(prod.regrid_count >= 4, "expected >= 4 live regrids, got {}", prod.regrid_count);
    assert!(
        prod.total_refined > 0 && prod.total_coarsened > 0,
        "plume must cross both coarse-to-fine (refined={}) and fine-to-coarse (coarsened={})",
        prod.total_refined,
        prod.total_coarsened
    );
    assert!(prod.max_jump_ratio <= 0.1, "RS3 step-jump ratio {:.3e} > 0.1", prod.max_jump_ratio);
    assert!(prod.max_mass_err <= 1e-13, "RS3 mass_rel_err {:.3e} > 1e-13", prod.max_mass_err);
    assert!(prod.max_div_after <= 1e-11, "RS3 max_div_after {:.3e} > 1e-11", prod.max_div_after);
    if with_uniform_ref {
        assert!(prod.traj_rel_err <= 5e-2, "RS3 trajectory rel err {:.3e} > 5e-2", prod.traj_rel_err);
    }

    // Paired failing control 1: NonConservativeRegridControl (mass_rel_err > 1e-3, jump ratio > 1.0).
    let (noncons, _) = run_plume_trajectory(
        rho0,
        beta,
        nu,
        kappa,
        delta_theta,
        GoalRefinementControl::NonConservativeRegridControl,
        false,
    );
    assert!(
        noncons.max_mass_err > 1e-3 && noncons.max_jump_ratio > 1.0,
        "NonConservativeRegridControl must fail mass ({:.3e} > 1e-3) and jump ratio ({:.3e} > 1.0)",
        noncons.max_mass_err,
        noncons.max_jump_ratio
    );

    // Paired failing control 2: PiecewiseConstantProlongControl (elevated jump ratio failing continuity).
    let (pwc, _) = run_plume_trajectory(
        rho0,
        beta,
        nu,
        kappa,
        delta_theta,
        GoalRefinementControl::PiecewiseConstantProlongControl,
        false,
    );
    assert!(
        pwc.max_jump_ratio > prod.max_jump_ratio
            && (pwc.max_jump_ratio > 0.1 || pwc.max_jump_ratio > 1.5 * prod.max_jump_ratio),
        "PiecewiseConstantProlongControl must elevate jump ratio ({:.3e} vs prod {:.3e})",
        pwc.max_jump_ratio,
        prod.max_jump_ratio
    );

    prod.noncons_mass_err = noncons.max_mass_err;
    prod.noncons_jump_ratio = noncons.max_jump_ratio;
    prod.pwc_jump_ratio = pwc.max_jump_ratio;
    prod
}

#[test]
fn rs1_constant_and_affine_regrid_continuity_and_controls() {
    let res = run_rs1_for_material(1.225, 3.4e-3);
    eprintln!(
        "RS1 (air): const_rel={:.3e}, affine_rel={:.3e}, solid_affine_rel={:.3e}, dipole_split_rel={:.3e}, mass_rel={:.3e}, monopole_ctrl={:.3e}, pwc_ctrl={:.3e}",
        res.const_rel,
        res.affine_rel,
        res.solid_affine_rel,
        res.dipole_split_rel,
        res.mass_rel,
        res.monopole_ctrl_rel,
        res.pwc_ctrl_rel
    );
}

#[test]
fn rs2_nonlinear_hydrostatic_regrid_silence_and_control() {
    let res = run_rs2_for_material(1.225, 3.4e-3, 1.5e-5);
    eprintln!(
        "RS2 (air): ||u||_inf={:.3e}, div={:.3e}, jump={:.3e}, drift={:.3e}, pert_mass={:.3e}, raw_bad_u={:.3e}, raw_bad_jump={:.3e}",
        res.max_u,
        res.max_div,
        res.max_phi_jump,
        res.max_drift,
        res.max_pert_mass_err,
        res.raw_bad_u,
        res.raw_bad_jump
    );
}

#[test]
fn rs3_dynamic_buoyant_plume_crossing_levels_and_controls() {
    let res = run_rs3_for_material(1.225, 3.4e-3, 5.0e-3, 5.0e-3, 8.0, true);
    eprintln!(
        "RS3 (air): regrids={}, refined={}, coarsened={}, jump_ratio={:.3e}, mass_err={:.3e}, div={:.3e}, traj_err={:.3e}, noncons=(mass={:.3e}, jump={:.3e}), pwc_jump={:.3e}",
        res.regrid_count,
        res.total_refined,
        res.total_coarsened,
        res.max_jump_ratio,
        res.max_mass_err,
        res.max_div_after,
        res.traj_rel_err,
        res.noncons_mass_err,
        res.noncons_jump_ratio,
        res.pwc_jump_ratio
    );
}

#[test]
fn rs4_multi_fluid_air_water_and_regrid_ledger_integrity() {
    struct MatCfg {
        name: &'static str,
        rho0: f64,
        beta: f64,
        nu_rest: f64,
        plume_dtheta: f64,
    }
    let mats = [
        MatCfg { name: "air", rho0: 1.225, beta: 3.4e-3, nu_rest: 1.5e-5, plume_dtheta: 8.0 },
        MatCfg { name: "water", rho0: 1000.0, beta: 2.1e-4, nu_rest: 1.0e-6, plume_dtheta: 90.0 },
    ];
    for m in mats {
        let r1 = run_rs1_for_material(m.rho0, m.beta);
        let r2 = run_rs2_for_material(m.rho0, m.beta, m.nu_rest);
        let r3 = run_rs3_for_material(m.rho0, m.beta, 5.0e-3, 5.0e-3, m.plume_dtheta, false);
        eprintln!(
            "RS4 ({}): rs1=(aff={:.3e}, mono_ctrl={:.3e}, pwc_ctrl={:.3e}), rs2=(u={:.3e}, jump={:.3e}, raw_u={:.3e}), rs3=(jump_ratio={:.3e}, traj={:.3e}, pwc_jump={:.3e})",
            m.name,
            r1.affine_rel,
            r1.monopole_ctrl_rel,
            r1.pwc_ctrl_rel,
            r2.max_u,
            r2.max_phi_jump,
            r2.raw_bad_u,
            r3.max_jump_ratio,
            r3.traj_rel_err,
            r3.pwc_jump_ratio
        );
    }
}

cav_validate::case! {
    test: validation_octree_no_step_on_regrid,
    name: "fluid.octree_no_step_on_regrid",
    subsystem: "fluid",
    slice: "S9",
    reference: ClosedForm,
    against: "Exact constant/affine regrid continuity (<= 1e-12), nonlinear HydrostaticReference regrid silence (<= 1e-12), live buoyant plume regrid jump ratio (<= 0.1), and RegridEvent ledger parity (<= 1e-14) for air and water",
    unit: Relative,
    tolerance: 1e-11,
    measure: {
        let mut worst = 0.0_f64;
        for (rho0, beta, nu, dtheta) in [(1.225_f64, 3.4e-3_f64, 1.5e-5_f64, 8.0_f64), (1000.0_f64, 2.1e-4_f64, 1.0e-6_f64, 90.0_f64)] {
            let r1 = run_rs1_for_material(rho0, beta);
            let r2 = run_rs2_for_material(rho0, beta, nu);
            let (r3, _) = run_plume_trajectory(rho0, beta, nu, 5.0e-3, dtheta, GoalRefinementControl::None, false);
            assert!(r3.regrid_count >= 4 && r3.total_refined > 0 && r3.total_coarsened > 0);
            assert!(r3.max_jump_ratio <= 0.1, "RS5 jump_ratio {:.3e} > 0.1", r3.max_jump_ratio);
            assert!(r3.max_mass_err <= 1e-13 && r3.max_div_after <= 1e-11);
            worst = worst
                .max(r1.const_rel)
                .max(r1.affine_rel)
                .max(r1.solid_affine_rel)
                .max(r1.dipole_split_rel)
                .max(r1.mass_rel)
                .max(r2.max_u)
                .max(r2.max_div)
                .max(r2.max_phi_jump)
                .max(r2.max_drift)
                .max(r2.max_pert_mass_err)
                .max(r3.max_mass_err)
                .max(r3.max_div_after);
        }
        cav_validate::Measured::Error(worst)
    },
}
