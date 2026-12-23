//! Verification suite for `TASK-S9-04`: multi-step uniform MAC parity, multi-level graded
//! hydrostatic rest with zero spurious gravity drift, and air/water multi-fluid readiness.

use std::collections::BTreeSet;

use super::octree::{BalanceRule, OctreeControl, OctreeDims, OctreeGrid, RefinementRegion};
use super::octree_projection::{
    HydrostaticReference, OctreeFluidParams, OctreeFluidState, OctreePoissonOperator,
    OctreeProjectionControl, OctreeSolidMask, OctreeSolverKind,
};
use super::octree_refine::OctreeResponseMap;
use super::response::{FluidResponseControl, FluidResponseMap, FluidResponseSpec};
use super::{
    AdvectionScheme, DomainThermalBoundaries, DomainWallSlip, FluidDims, FluidGridF64, FluidParams,
    PressureSolver, SolidMask, TimeIntegrator,
};
use crate::Vec3;
use crate::forward::{Channel, Instrument};

fn rel_err(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs().max(1.0)
}

fn rel_err_strict(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs().max(1e-30)
}

fn nonlinear_stratification(z: f64) -> f64 {
    2.0 + 1.5 * ((z - 4.0) / 1.2).tanh() + 0.12 * z * z
}

fn quadratic_stratification(z: f64) -> f64 {
    0.8 - 0.5 * z + 0.18 * z * z
}

fn build_multi_level_graded_grid(max_level: u8) -> OctreeGrid {
    let dims = OctreeDims::new(Vec3::ZERO, 8.0, max_level).unwrap();
    let regions = vec![
        // Off-centre fine core so T-junctions span all three axes (X, Y, Z) across multiple levels.
        RefinementRegion { min: Vec3::new(1.5, 1.5, 1.5), max: Vec3::new(3.8, 3.8, 3.8), target_level: 0 },
        RefinementRegion { min: Vec3::new(4.2, 4.2, 4.2), max: Vec3::new(6.8, 6.8, 6.8), target_level: 1 },
    ];
    OctreeGrid::from_regions(dims, &regions, BalanceRule::Face, OctreeControl::None).unwrap()
}

fn obstacle_and_cavity_mask(grid: &OctreeGrid) -> OctreeSolidMask {
    let faces = grid.build_faces();
    let dims = &grid.dims;
    let solid: Vec<u8> = grid
        .leaves()
        .iter()
        .map(|l| {
            let c = l.centre(dims);
            // Solid block crossing graded region + separate interior solid baffle.
            let block1 = c.x > 2.6 && c.x < 4.4 && c.y > 2.6 && c.y < 4.4 && c.z > 2.6 && c.z < 4.4;
            let block2 = c.x > 5.2 && c.x < 6.4 && c.y > 1.2 && c.y < 2.4 && c.z > 4.8 && c.z < 6.0;
            u8::from(block1 || block2)
        })
        .collect();
    OctreeSolidMask::from_solid_cells(grid, &faces, &solid).unwrap()
}

fn uniform_obstacle_mask(dims: FluidDims) -> SolidMask {
    let mut solid = vec![0u8; dims.cell_count()];
    for k in 3..5 {
        for j in 3..5 {
            for i in 3..5 {
                solid[dims.cell_idx(i, j, k)] = 1;
            }
        }
    }
    SolidMask::from_solid_cells(dims, &solid).unwrap()
}

struct ParityErrors {
    u_inf: f64,
    theta_inf: f64,
    p_inf: f64,
    div_diff: f64,
    oct_div: f64,
    mass_rel: f64,
    phi_rel: f64,
    phi_abs: f64,
}

#[allow(clippy::too_many_arguments)]
fn measure_uniform_parity_steps(
    mac: &mut FluidGridF64,
    oct: &mut OctreeFluidState,
    mac_resp: Option<&FluidResponseMap>,
    oct_resp: Option<&OctreeResponseMap>,
    dt: f64,
    steps: usize,
) -> ParityErrors {
    let dims = mac.dims;
    let mut worst = ParityErrors {
        u_inf: 0.0,
        theta_inf: 0.0,
        p_inf: 0.0,
        div_diff: 0.0,
        oct_div: 0.0,
        mass_rel: 0.0,
        phi_rel: 0.0,
        phi_abs: 0.0,
    };

    for _ in 0..steps {
        let mac_rep = mac.step(dt).unwrap();
        let oct_rep = oct.step(dt).unwrap();

        let (ou, ov, ow) = oct.to_uniform_mac_velocities().unwrap();
        let du = ou.iter().zip(mac.u.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        let dv = ov.iter().zip(mac.v.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        let dw = ow.iter().zip(mac.w.iter()).map(|(a, b)| (a - b).abs()).fold(0.0_f64, f64::max);
        worst.u_inf = worst.u_inf.max(du.max(dv).max(dw));

        let mut th_diff = 0.0_f64;
        let mut p_diff = 0.0_f64;
        for (idx, &leaf) in oct.op.grid.leaves().iter().enumerate() {
            let [i, j, k] = leaf.coords();
            let c = dims.cell_idx(i as usize, j as usize, k as usize);
            th_diff = th_diff.max((oct.theta[idx] - mac.theta[c]).abs());
            p_diff = p_diff.max((oct.p[idx] - mac.p[c]).abs());
        }
        worst.theta_inf = worst.theta_inf.max(th_diff);
        worst.p_inf = worst.p_inf.max(p_diff);
        worst.div_diff = worst.div_diff.max((oct_rep.max_div_after - mac_rep.max_div_after).abs());
        worst.oct_div = worst.oct_div.max(oct_rep.max_div_after);
        worst.mass_rel = worst.mass_rel.max(rel_err(oct.scalar_mass(), mac.scalar_mass()));

        if let (Some(mr), Some(or)) = (mac_resp, oct_resp) {
            let mc = mr.contribute_mac_grid(mac, None).unwrap();
            let oc = or.contribute_fluid_state(oct).unwrap();
            worst.phi_abs = worst.phi_abs.max((oc.total_phase_rad - mc.total_phase_rad).abs());
            worst.phi_rel = worst.phi_rel.max(rel_err_strict(oc.total_phase_rad, mc.total_phase_rad));
        }
    }
    worst
}

#[test]
fn pr1_multi_step_uniform_mac_parity_full_physics_and_controls() {
    let dims = FluidDims::new(8, 8, 8, 0.25, Vec3::new(-1.0, -1.0, 0.0)).unwrap();
    let solver_mac = PressureSolver::Mgpcg {
        max_iters: 64,
        tol: 1e-13,
        pre_smooth: 2,
        post_smooth: 2,
        coarsest_smooth: 24,
    };
    let solver_oct = OctreeSolverKind::Mgpcg {
        max_iters: 64,
        tol: 1e-13,
        pre_smooth: 2,
        post_smooth: 2,
        coarsest_smooth: 24,
    };

    // Case A: ForwardEuler + TvdVanLeer + active viscosity, diffusivity, buoyancy & empty box.
    let params_a = FluidParams {
        nu: 3.0e-3,
        kappa: 4.0e-3,
        gravity: 9.81,
        beta: 3.4e-3,
        rho0: 1.225,
        advect_scheme: AdvectionScheme::TvdVanLeer,
        pressure_solver: solver_mac,
        no_slip: true,
        time_integrator: TimeIntegrator::ForwardEuler,
        ..FluidParams::default()
    };
    let mut mac_a = FluidGridF64::new(dims, params_a, SolidMask::sealed_box(dims)).unwrap();
    mac_a.add_thermal_blob(Vec3::new(0.15, -0.1, 0.85), 0.75, 4.0);
    let mut oct_a = OctreeFluidState::from_uniform_mac(
        &mac_a,
        BalanceRule::Face,
        solver_oct,
        OctreeProjectionControl::None,
    )
    .unwrap();
    let err_a = measure_uniform_parity_steps(&mut mac_a, &mut oct_a, None, None, 0.05, 18);
    assert!(err_a.u_inf <= 1e-12, "Case A u_inf={:.3e}", err_a.u_inf);
    assert!(err_a.theta_inf <= 1e-12, "Case A theta_inf={:.3e}", err_a.theta_inf);
    assert!(err_a.p_inf <= 1e-12, "Case A p_inf={:.3e}", err_a.p_inf);
    assert!(err_a.div_diff <= 1e-12 && err_a.oct_div <= 1e-11, "Case A div={:.3e}", err_a.oct_div);
    assert!(err_a.mass_rel <= 1e-13, "Case A mass_rel={:.3e}", err_a.mass_rel);

    // Case B: SspRk2 + Central + interior solid obstacle + Dirichlet thermal walls + DomainWallSlip.
    let params_b = FluidParams {
        nu: 2.5e-3,
        kappa: 3.5e-3,
        gravity: 9.81,
        beta: 3.4e-3,
        rho0: 1.225,
        advect_scheme: AdvectionScheme::Central,
        pressure_solver: solver_mac,
        no_slip: true,
        thermal_bc: DomainThermalBoundaries::differentially_heated_x(2.0, -2.0),
        wall_slip: DomainWallSlip::slab_y_free_slip(),
        time_integrator: TimeIntegrator::SspRk2,
        ..FluidParams::default()
    };
    let mut mac_b = FluidGridF64::new(dims, params_b, uniform_obstacle_mask(dims)).unwrap();
    mac_b.add_thermal_blob(Vec3::new(-0.3, 0.1, 0.9), 0.65, 3.0);
    let mut oct_b = OctreeFluidState::from_uniform_mac(
        &mac_b,
        BalanceRule::Face,
        solver_oct,
        OctreeProjectionControl::None,
    )
    .unwrap();
    let err_b = measure_uniform_parity_steps(&mut mac_b, &mut oct_b, None, None, 0.04, 15);
    assert!(err_b.u_inf <= 1e-12, "Case B u_inf={:.3e}", err_b.u_inf);
    assert!(err_b.theta_inf <= 1e-12, "Case B theta_inf={:.3e}", err_b.theta_inf);
    assert!(err_b.p_inf <= 1e-12, "Case B p_inf={:.3e}", err_b.p_inf);
    assert!(err_b.div_diff <= 1e-12 && err_b.oct_div <= 1e-11);
    assert!(err_b.mass_rel <= 1e-13);

    // Case C: SspRk3 + UpwindFirstOrder + free-slip walls.
    let params_c = FluidParams {
        nu: 2.0e-3,
        kappa: 2.5e-3,
        advect_scheme: AdvectionScheme::UpwindFirstOrder,
        pressure_solver: solver_mac,
        no_slip: false,
        time_integrator: TimeIntegrator::SspRk3,
        ..FluidParams::default()
    };
    let mut mac_c = FluidGridF64::new(dims, params_c, SolidMask::sealed_box(dims)).unwrap();
    mac_c.add_thermal_blob(Vec3::new(0.2, 0.2, 0.8), 0.7, 5.0);
    let mut oct_c = OctreeFluidState::from_uniform_mac(
        &mac_c,
        BalanceRule::Face,
        solver_oct,
        OctreeProjectionControl::None,
    )
    .unwrap();
    let err_c = measure_uniform_parity_steps(&mut mac_c, &mut oct_c, None, None, 0.05, 15);
    assert!(err_c.u_inf <= 1e-12, "Case C u_inf={:.3e}", err_c.u_inf);
    assert!(err_c.theta_inf <= 1e-12, "Case C theta_inf={:.3e}", err_c.theta_inf);
    assert!(err_c.p_inf <= 1e-12, "Case C p_inf={:.3e}", err_c.p_inf);
    assert!(err_c.div_diff <= 1e-12 && err_c.oct_div <= 1e-11);
    assert!(err_c.mass_rel <= 1e-13);

    // Paired failing controls on Case A (active advection + viscosity):
    // 1. OmitMomentumTermsControl drops momentum advection + viscosity.
    let mut mac_ref = FluidGridF64::new(dims, params_a, SolidMask::sealed_box(dims)).unwrap();
    mac_ref.add_thermal_blob(Vec3::new(0.15, -0.1, 0.85), 0.75, 4.0);
    let mut oct_omit = OctreeFluidState::from_uniform_mac(
        &mac_ref,
        BalanceRule::Face,
        solver_oct,
        OctreeProjectionControl::OmitMomentumTermsControl,
    )
    .unwrap();
    let err_omit = measure_uniform_parity_steps(&mut mac_ref, &mut oct_omit, None, None, 0.05, 18);
    assert!(
        err_omit.u_inf > 1e-3 && err_omit.theta_inf > 1e-3,
        "OmitMomentumTermsControl must break multi-step parity > 1e-3 (u={:.3e}, th={:.3e})",
        err_omit.u_inf,
        err_omit.theta_inf
    );

    // 2. SkipProjectionControl omits pressure projection.
    let mut mac_ref2 = FluidGridF64::new(dims, params_a, SolidMask::sealed_box(dims)).unwrap();
    mac_ref2.add_thermal_blob(Vec3::new(0.15, -0.1, 0.85), 0.75, 4.0);
    let mut oct_skip = OctreeFluidState::from_uniform_mac(
        &mac_ref2,
        BalanceRule::Face,
        solver_oct,
        OctreeProjectionControl::SkipProjectionControl,
    )
    .unwrap();
    let err_skip = measure_uniform_parity_steps(&mut mac_ref2, &mut oct_skip, None, None, 0.05, 15);
    assert!(
        err_skip.u_inf > 1e-3 && err_skip.theta_inf > 1e-3 && err_skip.oct_div > 1e-3,
        "SkipProjectionControl must break parity and divergence > 1e-3 (u={:.3e}, th={:.3e}, div={:.3e})",
        err_skip.u_inf,
        err_skip.theta_inf,
        err_skip.oct_div
    );

    eprintln!(
        "PR1: caseA=(u={:.3e}, th={:.3e}, p={:.3e}), caseB=(u={:.3e}, th={:.3e}, p={:.3e}), caseC=(u={:.3e}, th={:.3e}, p={:.3e}), omit=(u={:.3e}, th={:.3e}), skip=(u={:.3e}, th={:.3e})",
        err_a.u_inf,
        err_a.theta_inf,
        err_a.p_inf,
        err_b.u_inf,
        err_b.theta_inf,
        err_b.p_inf,
        err_c.u_inf,
        err_c.theta_inf,
        err_c.p_inf,
        err_omit.u_inf,
        err_omit.theta_inf,
        err_skip.u_inf,
        err_skip.theta_inf
    );
}

#[test]
fn pr2_uniform_gravity_interferometer_readout_parity_and_controls() {
    let dims = FluidDims::new(8, 8, 8, 0.25, Vec3::new(-1.0, -1.0, 0.0)).unwrap();
    let spec =
        FluidResponseSpec::new(0, Vec3::new(-1.2, 0.0, 0.5), Instrument::aion10(), Channel::Gradiometer)
            .unwrap();
    let mac_resp = FluidResponseMap::build(dims, spec, FluidResponseControl::None).unwrap();

    let solver_mac = PressureSolver::Mgpcg {
        max_iters: 64,
        tol: 1e-13,
        pre_smooth: 2,
        post_smooth: 2,
        coarsest_smooth: 24,
    };
    let solver_oct = OctreeSolverKind::Mgpcg {
        max_iters: 64,
        tol: 1e-13,
        pre_smooth: 2,
        post_smooth: 2,
        coarsest_smooth: 24,
    };
    let params = FluidParams {
        nu: 2.0e-3,
        kappa: 2.5e-3,
        gravity: 9.81,
        beta: 3.4e-3,
        rho0: 1.225,
        pressure_solver: solver_mac,
        ..FluidParams::default()
    };

    let mut worst_phi_rel = 0.0_f64;
    let mut worst_phi_abs = 0.0_f64;
    let mut worst_cell_err = 0.0_f64;

    for (label, mask) in
        [("empty_box", SolidMask::sealed_box(dims)), ("solid_obstacle", uniform_obstacle_mask(dims))]
    {
        let mut mac = FluidGridF64::new(dims, params, mask).unwrap();
        mac.add_thermal_blob(Vec3::new(-0.2, 0.1, 0.9), 0.7, 4.0);
        let mut oct = OctreeFluidState::from_uniform_mac(
            &mac,
            BalanceRule::Face,
            solver_oct,
            OctreeProjectionControl::None,
        )
        .unwrap();
        let oct_resp = OctreeResponseMap::build_readout(&oct.op.grid, spec).unwrap();

        let err =
            measure_uniform_parity_steps(&mut mac, &mut oct, Some(&mac_resp), Some(&oct_resp), 0.05, 16);
        assert!(err.u_inf <= 1e-12, "{label} u_inf={:.3e}", err.u_inf);
        assert!(err.theta_inf <= 1e-12, "{label} theta_inf={:.3e}", err.theta_inf);
        assert!(err.phi_rel <= 1e-12, "{label} phi_rel={:.3e}", err.phi_rel);
        assert!(err.phi_abs <= 1e-12, "{label} phi_abs={:.3e}", err.phi_abs);

        // Verify per-cell contribution parity at final step.
        let mc = mac_resp.contribute_mac_grid(&mac, None).unwrap();
        let oc = oct_resp.contribute_fluid_state(&oct).unwrap();
        for (idx, &leaf) in oct.op.grid.leaves().iter().enumerate() {
            let [i, j, k] = leaf.coords();
            let c = dims.cell_idx(i as usize, j as usize, k as usize);
            let cell_err = rel_err_strict(oc.leaf_phase_rad[idx], mc.cell_phase_rad[c]);
            worst_cell_err = worst_cell_err.max(cell_err);
        }
        assert!(worst_cell_err <= 1e-12, "{label} cell contribution err {worst_cell_err:.3e}");

        worst_phi_rel = worst_phi_rel.max(err.phi_rel);
        worst_phi_abs = worst_phi_abs.max(err.phi_abs);
    }

    // Paired failing controls:
    // 1. OmitGeometryWeightControl breaks interferometer readout parity > 1e-2.
    let mut mac_ctrl = FluidGridF64::new(dims, params, SolidMask::sealed_box(dims)).unwrap();
    mac_ctrl.add_thermal_blob(Vec3::new(-0.2, 0.1, 0.9), 0.7, 4.0);
    let oct_ctrl = OctreeFluidState::from_uniform_mac(
        &mac_ctrl,
        BalanceRule::Face,
        solver_oct,
        OctreeProjectionControl::None,
    )
    .unwrap();
    let oct_resp_ctrl = OctreeResponseMap::build_readout(&oct_ctrl.op.grid, spec).unwrap();
    let bad_resp =
        FluidResponseMap::build(dims, spec, FluidResponseControl::OmitGeometryWeightControl).unwrap();
    let ref_phi = oct_resp_ctrl.contribute_fluid_state(&oct_ctrl).unwrap().total_phase_rad;
    let bad_phi = bad_resp.contribute_mac_grid(&mac_ctrl, None).unwrap().total_phase_rad;
    let omit_geom_rel = rel_err_strict(bad_phi, ref_phi);
    assert!(omit_geom_rel > 1e-2, "OmitGeometryWeightControl must fail parity, got {omit_geom_rel:.3e}");

    // 2. SkipProjectionControl over multi-step evolution breaks interferometer signal parity > 1e-2.
    let mut oct_skip = OctreeFluidState::from_uniform_mac(
        &mac_ctrl,
        BalanceRule::Face,
        solver_oct,
        OctreeProjectionControl::SkipProjectionControl,
    )
    .unwrap();
    let skip_err = measure_uniform_parity_steps(
        &mut mac_ctrl,
        &mut oct_skip,
        Some(&mac_resp),
        Some(&oct_resp_ctrl),
        0.06,
        25,
    );
    assert!(
        skip_err.phi_rel > 1e-2,
        "SkipProjectionControl must break multi-step interferometer parity > 1e-2, got {:.3e}",
        skip_err.phi_rel
    );

    eprintln!(
        "PR2: worst_phi_rel={worst_phi_rel:.3e}, worst_phi_abs={worst_phi_abs:.3e}, cell_err={worst_cell_err:.3e}, omit_geom_rel={omit_geom_rel:.3e}, skip_phi_rel={:.3e}",
        skip_err.phi_rel
    );
}

#[test]
fn pr3_graded_octree_hydrostatic_rest_obstacles_and_zero_gravity_drift() {
    let grid = build_multi_level_graded_grid(4);
    let faces = grid.build_faces();
    let levels_present: BTreeSet<u8> = grid.leaves().iter().map(|l| l.level).collect();
    assert!(levels_present.len() >= 3, "must have >= 3 refinement levels, got {levels_present:?}");
    let tj_axes: BTreeSet<usize> = faces.t_junctions.iter().map(|tj| tj.axis.index()).collect();
    assert_eq!(tj_axes.len(), 3, "must have T-junctions along all 3 axes X, Y, Z, got {tj_axes:?}");

    let mask = obstacle_and_cavity_mask(&grid);
    assert!(mask.solid.iter().any(|&s| s != 0), "obstacle mask must contain solid leaves");

    let spec =
        FluidResponseSpec::new(0, Vec3::new(-0.5, 4.0, 2.0), Instrument::aion10(), Channel::Gradiometer)
            .unwrap();
    let resp = OctreeResponseMap::build_readout(&grid, spec).unwrap();
    let dims = grid.dims;

    type StratCase<'a> = (&'a str, f64, HydrostaticReference, fn(f64) -> f64);
    let cases: [StratCase<'_>; 5] = [
        ("linear_none_ref", 0.0, HydrostaticReference::None, |z| 1.5 + 0.75 * z),
        (
            "linear_with_ref",
            0.0,
            HydrostaticReference::Linear { theta0: 1.5, dtheta_dz: 0.75, z0: 0.0 },
            |z| 1.5 + 0.75 * z,
        ),
        (
            "quadratic_with_ref",
            0.0,
            HydrostaticReference::Quadratic { c0: 0.8, c1: -0.5, c2: 0.18, z0: 0.0 },
            quadratic_stratification,
        ),
        (
            "nonlinear_profile",
            0.0,
            HydrostaticReference::Profile(nonlinear_stratification),
            nonlinear_stratification,
        ),
        ("constant_diffusive", 2.1e-5, HydrostaticReference::None, |_| 3.0),
    ];

    for (label, kappa, href, profile) in cases {
        let params = OctreeFluidParams {
            nu: 1.5e-5,
            kappa,
            gravity: 9.81,
            beta: 3.4e-3,
            rho0: 1.225,
            hydrostatic_ref: href,
            ..OctreeFluidParams::default()
        };
        let mut state = OctreeFluidState::new(grid.clone(), Some(mask.clone()), params).unwrap();
        for (i, &leaf) in state.op.grid.leaves().iter().enumerate() {
            if state.op.fluid[i] != 0 {
                state.theta[i] = profile(leaf.centre(&dims).z);
            }
        }
        let mass0 = state.scalar_mass();
        let phi0 = resp.contribute_fluid_state(&state).unwrap().total_phase_rad;

        let mut max_u = 0.0_f64;
        let mut max_div = 0.0_f64;
        let mut max_mass_err = 0.0_f64;
        let mut max_phi_drift = 0.0_f64;

        for _ in 0..40 {
            let rep = state.step(0.05).unwrap();
            max_u = max_u.max(state.max_speed());
            max_div = max_div.max(rep.max_div_after);
            max_mass_err = max_mass_err.max(rel_err(state.scalar_mass(), mass0));
            let phi_t = resp.contribute_fluid_state(&state).unwrap().total_phase_rad;
            max_phi_drift = max_phi_drift.max((phi_t - phi0).abs());
        }

        assert!(max_u <= 1e-12, "{label}: ||u||_inf = {max_u:.3e} > 1e-12");
        assert!(max_div <= 1e-12, "{label}: max |div u| = {max_div:.3e} > 1e-12");
        assert!(max_mass_err <= 1e-13, "{label}: mass err = {max_mass_err:.3e} > 1e-13");
        assert!(max_phi_drift <= 1e-12, "{label}: gravity drift = {max_phi_drift:.3e} > 1e-12");

        // Paired failing control: NonWellBalancedBuoyancyControl generates spurious currents and drift.
        if label != "constant_diffusive" {
            let mut bad_state = OctreeFluidState::new(
                grid.clone(),
                Some(mask.clone()),
                OctreeFluidParams {
                    control: OctreeProjectionControl::NonWellBalancedBuoyancyControl,
                    ..params
                },
            )
            .unwrap();
            for (i, &leaf) in bad_state.op.grid.leaves().iter().enumerate() {
                if bad_state.op.fluid[i] != 0 {
                    bad_state.theta[i] = profile(leaf.centre(&dims).z);
                }
            }
            let bad_phi0 = resp.contribute_fluid_state(&bad_state).unwrap().total_phase_rad;
            for _ in 0..20 {
                let _ = bad_state.step(0.05).unwrap();
            }
            let bad_u = bad_state.max_speed();
            let bad_phi_t = resp.contribute_fluid_state(&bad_state).unwrap().total_phase_rad;
            let bad_drift = (bad_phi_t - bad_phi0).abs();
            assert!(
                bad_u > 1e-4 && bad_drift > 1e-10,
                "{label} NonWellBalancedBuoyancyControl must generate spurious currents ({bad_u:.3e}) and gravity drift ({bad_drift:.3e})"
            );
            eprintln!(
                "PR3 ({label}): ||u||_inf={max_u:.3e}, div={max_div:.3e}, mass={max_mass_err:.3e}, drift={max_phi_drift:.3e}, bad_u={bad_u:.3e}, bad_drift={bad_drift:.3e}"
            );
        } else {
            eprintln!(
                "PR3 ({label}): ||u||_inf={max_u:.3e}, div={max_div:.3e}, mass={max_mass_err:.3e}, drift={max_phi_drift:.3e}"
            );
        }
    }

    // Additional paired failing controls on the same graded grid:
    // UnbalancedTJunctionFluxControl breaks operator symmetry and T-junction flux conservation.
    let bad_op = OctreePoissonOperator::build(
        grid.clone(),
        faces.clone(),
        mask.clone(),
        0.0,
        OctreeProjectionControl::UnbalancedTJunctionFluxControl,
    )
    .unwrap();
    let ones_probe: Vec<f64> = (0..bad_op.len()).map(|i| (i as f64 * 0.37).sin()).collect();
    let alt_probe: Vec<f64> = (0..bad_op.len()).map(|i| (i as f64 * 0.71).cos()).collect();
    let mut lx = vec![0.0; bad_op.len()];
    let mut ly = vec![0.0; bad_op.len()];
    bad_op.apply(&ones_probe, &mut lx);
    bad_op.apply(&alt_probe, &mut ly);
    let x_ly: f64 = ones_probe.iter().zip(ly.iter()).map(|(a, b)| a * b).sum();
    let y_lx: f64 = alt_probe.iter().zip(lx.iter()).map(|(a, b)| a * b).sum();
    let sym_break = (x_ly - y_lx).abs() / x_ly.abs().max(y_lx.abs()).max(1.0);
    assert!(sym_break > 1e-2, "UnbalancedTJunctionFluxControl sym_break={sym_break:.3e}");

    // SkipBalanceControl is rejected by OctreePoissonOperator::build.
    let unbal_regions = vec![RefinementRegion {
        min: Vec3::new(1.5, 1.5, 1.5),
        max: Vec3::new(3.8, 3.8, 3.8),
        target_level: 0,
    }];
    let unbal =
        OctreeGrid::from_regions(dims, &unbal_regions, BalanceRule::Face, OctreeControl::SkipBalanceControl)
            .unwrap();
    assert!(unbal.check_balanced().is_err());
    let unbal_faces = unbal.build_faces();
    let unbal_mask = OctreeSolidMask::sealed_box(&unbal, &unbal_faces);
    assert!(
        OctreePoissonOperator::build(unbal, unbal_faces, unbal_mask, 0.0, OctreeProjectionControl::None)
            .is_err()
    );
}

#[test]
fn pr4_multi_fluid_air_and_water_parity_and_graded_rest() {
    struct MaterialSpec {
        name: &'static str,
        rho0: f64,
        beta: f64,
        nu_phys: f64,
        kappa_phys: f64,
        nu_parity: f64,
        kappa_parity: f64,
    }
    let materials = [
        MaterialSpec {
            name: "air",
            rho0: 1.225,
            beta: 3.4e-3,
            nu_phys: 1.5e-5,
            kappa_phys: 2.1e-5,
            nu_parity: 2.0e-3,
            kappa_parity: 2.5e-3,
        },
        MaterialSpec {
            name: "water",
            rho0: 1000.0,
            beta: 2.1e-4,
            nu_phys: 1.0e-6,
            kappa_phys: 1.4e-7,
            nu_parity: 1.5e-3,
            kappa_parity: 1.8e-3,
        },
    ];

    let udims = FluidDims::new(8, 8, 8, 0.25, Vec3::ZERO).unwrap();
    let spec_u =
        FluidResponseSpec::new(0, Vec3::new(-0.3, 1.0, 0.8), Instrument::aion10(), Channel::Gradiometer)
            .unwrap();
    let mac_resp = FluidResponseMap::build(udims, spec_u, FluidResponseControl::None).unwrap();
    let solver_mac = PressureSolver::Mgpcg {
        max_iters: 64,
        tol: 1e-13,
        pre_smooth: 2,
        post_smooth: 2,
        coarsest_smooth: 24,
    };
    let solver_oct = OctreeSolverKind::Mgpcg {
        max_iters: 64,
        tol: 1e-13,
        pre_smooth: 2,
        post_smooth: 2,
        coarsest_smooth: 24,
    };

    let graded = build_multi_level_graded_grid(4);
    let graded_mask = obstacle_and_cavity_mask(&graded);
    let spec_g =
        FluidResponseSpec::new(0, Vec3::new(-0.5, 4.0, 2.0), Instrument::aion10(), Channel::Gradiometer)
            .unwrap();
    let graded_resp = OctreeResponseMap::build_readout(&graded, spec_g).unwrap();

    for mat in materials {
        // 1. Multi-step uniform MAC + interferometer parity (with active viscosity & diffusivity).
        let fparams = FluidParams {
            nu: mat.nu_parity,
            kappa: mat.kappa_parity,
            gravity: 9.81,
            beta: mat.beta,
            rho0: mat.rho0,
            pressure_solver: solver_mac,
            ..FluidParams::default()
        };
        let (dt_par, steps_par, delta_th_par) =
            if mat.name == "water" { (0.08, 25, 18.0) } else { (0.05, 15, 6.0) };
        let mut mac = FluidGridF64::new(udims, fparams, uniform_obstacle_mask(udims)).unwrap();
        mac.add_thermal_blob(Vec3::new(0.6, 1.0, 0.7), 0.55, delta_th_par);
        let mut oct = OctreeFluidState::from_uniform_mac(
            &mac,
            BalanceRule::Face,
            solver_oct,
            OctreeProjectionControl::None,
        )
        .unwrap();
        let oct_resp = OctreeResponseMap::build_readout(&oct.op.grid, spec_u).unwrap();
        let err = measure_uniform_parity_steps(
            &mut mac,
            &mut oct,
            Some(&mac_resp),
            Some(&oct_resp),
            dt_par,
            steps_par,
        );
        assert!(err.u_inf <= 1e-12, "{} parity u_inf={:.3e}", mat.name, err.u_inf);
        assert!(err.theta_inf <= 1e-12, "{} parity theta_inf={:.3e}", mat.name, err.theta_inf);
        assert!(err.p_inf <= 1e-12, "{} parity p_inf={:.3e}", mat.name, err.p_inf);
        assert!(
            err.div_diff <= 1e-12 && err.oct_div <= 1e-12,
            "{} parity div_diff={:.3e}, oct_div={:.3e}",
            mat.name,
            err.div_diff,
            err.oct_div
        );
        assert!(err.mass_rel <= 1e-13, "{} parity mass_rel={:.3e}", mat.name, err.mass_rel);
        assert!(
            err.phi_rel <= 1e-12 && err.phi_abs <= 1e-15,
            "{} parity phi_rel={:.3e}, phi_abs={:.3e}",
            mat.name,
            err.phi_rel,
            err.phi_abs
        );

        // Paired failing control: OmitMomentumTermsControl breaks uniform parity > 1e-3.
        let mut mac_bad = FluidGridF64::new(udims, fparams, uniform_obstacle_mask(udims)).unwrap();
        mac_bad.add_thermal_blob(Vec3::new(0.6, 1.0, 0.7), 0.55, delta_th_par);
        let mut oct_bad = OctreeFluidState::from_uniform_mac(
            &mac_bad,
            BalanceRule::Face,
            solver_oct,
            OctreeProjectionControl::OmitMomentumTermsControl,
        )
        .unwrap();
        let bad_par = measure_uniform_parity_steps(&mut mac_bad, &mut oct_bad, None, None, dt_par, steps_par);
        assert!(
            bad_par.u_inf > 1e-3,
            "{} OmitMomentumTermsControl must break parity > 1e-3, got {:.3e}",
            mat.name,
            bad_par.u_inf
        );

        // 2. 30-step graded 2:1 octree hydrostatic rest with physical nu and zero gravity drift
        // (both zero-anomaly Profile and non-zero-signal Linear/None reference).
        let oparams = OctreeFluidParams {
            nu: mat.nu_phys,
            kappa: 0.0,
            gravity: 9.81,
            beta: mat.beta,
            rho0: mat.rho0,
            hydrostatic_ref: HydrostaticReference::Profile(nonlinear_stratification),
            solver: solver_oct,
            ..OctreeFluidParams::default()
        };
        let mut rest = OctreeFluidState::new(graded.clone(), Some(graded_mask.clone()), oparams).unwrap();
        for (i, &leaf) in rest.op.grid.leaves().iter().enumerate() {
            if rest.op.fluid[i] != 0 {
                rest.theta[i] = nonlinear_stratification(leaf.centre(&graded.dims).z);
            }
        }
        let mass0 = rest.scalar_mass();
        let phi0 = graded_resp.contribute_fluid_state(&rest).unwrap().total_phase_rad;
        let mut max_u = 0.0_f64;
        let mut max_div = 0.0_f64;
        let mut max_drift = 0.0_f64;
        for _ in 0..30 {
            let rep = rest.step(0.05).unwrap();
            max_u = max_u.max(rest.max_speed());
            max_div = max_div.max(rep.max_div_after);
            let phi_t = graded_resp.contribute_fluid_state(&rest).unwrap().total_phase_rad;
            max_drift = max_drift.max((phi_t - phi0).abs());
        }
        let mass_err = rel_err(rest.scalar_mass(), mass0);
        assert!(max_u <= 1e-12, "{} graded rest ||u||_inf={max_u:.3e}", mat.name);
        assert!(max_div <= 1e-12, "{} graded rest div={max_div:.3e}", mat.name);
        assert!(mass_err <= 1e-13, "{} graded rest mass={mass_err:.3e}", mat.name);
        assert!(max_drift <= 1e-12, "{} graded rest drift={max_drift:.3e}", mat.name);

        // Non-zero-signal linear stratification (HydrostaticReference::None) over 30 steps.
        let lin_params = OctreeFluidParams { hydrostatic_ref: HydrostaticReference::None, ..oparams };
        let mut lin_rest =
            OctreeFluidState::new(graded.clone(), Some(graded_mask.clone()), lin_params).unwrap();
        for (i, &leaf) in lin_rest.op.grid.leaves().iter().enumerate() {
            if lin_rest.op.fluid[i] != 0 {
                lin_rest.theta[i] = 1.2 + 0.6 * leaf.centre(&graded.dims).z;
            }
        }
        let lin_mass0 = lin_rest.scalar_mass();
        let lin_phi0 = graded_resp.contribute_fluid_state(&lin_rest).unwrap().total_phase_rad;
        assert!(lin_phi0.abs() > 1e-9, "{} linear rest must have non-zero baseline signal", mat.name);
        let mut lin_max_u = 0.0_f64;
        let mut lin_max_div = 0.0_f64;
        let mut lin_max_drift = 0.0_f64;
        for _ in 0..30 {
            let rep = lin_rest.step(0.05).unwrap();
            lin_max_u = lin_max_u.max(lin_rest.max_speed());
            lin_max_div = lin_max_div.max(rep.max_div_after);
            let phi_t = graded_resp.contribute_fluid_state(&lin_rest).unwrap().total_phase_rad;
            lin_max_drift = lin_max_drift.max((phi_t - lin_phi0).abs());
        }
        let lin_mass_err = rel_err(lin_rest.scalar_mass(), lin_mass0);
        assert!(lin_max_u <= 1e-12, "{} lin rest ||u||_inf={lin_max_u:.3e}", mat.name);
        assert!(lin_max_div <= 1e-12, "{} lin rest div={lin_max_div:.3e}", mat.name);
        assert!(lin_mass_err <= 1e-13, "{} lin rest mass={lin_mass_err:.3e}", mat.name);
        assert!(lin_max_drift <= 1e-12, "{} lin rest drift={lin_max_drift:.3e}", mat.name);

        // Paired failing control: NonWellBalancedBuoyancyControl on the same graded grid & material.
        let mut bad_rest = OctreeFluidState::new(
            graded.clone(),
            Some(graded_mask.clone()),
            OctreeFluidParams { control: OctreeProjectionControl::NonWellBalancedBuoyancyControl, ..oparams },
        )
        .unwrap();
        for (i, &leaf) in bad_rest.op.grid.leaves().iter().enumerate() {
            if bad_rest.op.fluid[i] != 0 {
                bad_rest.theta[i] = nonlinear_stratification(leaf.centre(&graded.dims).z);
            }
        }
        let _ = bad_rest.step(0.05).unwrap();
        let bad_u = bad_rest.max_speed();
        assert!(bad_u > 1e-4, "{} NonWellBalancedBuoyancyControl bad_u={bad_u:.3e}", mat.name);

        // Verify physical kappa_phys also passes constant-theta rest on the graded grid.
        let mut diff_rest = OctreeFluidState::new(
            graded.clone(),
            Some(graded_mask.clone()),
            OctreeFluidParams {
                kappa: mat.kappa_phys,
                hydrostatic_ref: HydrostaticReference::None,
                ..oparams
            },
        )
        .unwrap();
        for (i, &fl) in diff_rest.op.fluid.iter().enumerate() {
            if fl != 0 {
                diff_rest.theta[i] = 2.5;
            }
        }
        for _ in 0..10 {
            let _ = diff_rest.step(0.05).unwrap();
        }
        assert!(diff_rest.max_speed() <= 1e-12);

        eprintln!(
            "PR4 ({}): parity=(u={:.3e}, th={:.3e}, p={:.3e}, phi={:.3e}, bad_u={:.3e}), rest_nl=(u={max_u:.3e}, div={max_div:.3e}, drift={max_drift:.3e}), rest_lin=(u={lin_max_u:.3e}, div={lin_max_div:.3e}, drift={lin_max_drift:.3e}), bad_u={bad_u:.3e}",
            mat.name, err.u_inf, err.theta_inf, err.p_inf, err.phi_rel, bad_par.u_inf,
        );
    }
}

cav_validate::case! {
    test: validation_octree_uniform_parity_and_graded_rest,
    name: "fluid.octree_uniform_parity_and_graded_rest",
    subsystem: "fluid",
    slice: "S9",
    reference: ClosedForm,
    against: "Multi-step uniform MAC + interferometer parity (<= 1e-12) and multi-level graded 2:1 hydrostatic rest with zero gravity drift (<= 1e-12) for air and water",
    unit: Relative,
    tolerance: 1e-12,
    measure: {
        let dims = FluidDims::new(8, 8, 8, 0.25, Vec3::ZERO).unwrap();
        let spec = FluidResponseSpec::new(0, Vec3::new(-0.3, 1.0, 0.8), Instrument::aion10(), Channel::Gradiometer).unwrap();
        let mac_resp = FluidResponseMap::build(dims, spec, FluidResponseControl::None).unwrap();
        let solver_mac = PressureSolver::Mgpcg {
            max_iters: 64,
            tol: 1e-13,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
        };
        let solver_oct = OctreeSolverKind::Mgpcg {
            max_iters: 64,
            tol: 1e-13,
            pre_smooth: 2,
            post_smooth: 2,
            coarsest_smooth: 24,
        };

        let mut worst = 0.0_f64;
        for (rho0, beta) in [(1.225_f64, 3.4e-3_f64), (1000.0_f64, 2.1e-4_f64)] {
            let fparams = FluidParams {
                nu: 2.0e-3,
                kappa: 2.5e-3,
                gravity: 9.81,
                beta,
                rho0,
                pressure_solver: solver_mac,
                ..FluidParams::default()
            };
            let mut mac = FluidGridF64::new(dims, fparams, uniform_obstacle_mask(dims)).unwrap();
            mac.add_thermal_blob(Vec3::new(0.6, 1.0, 0.7), 0.55, 5.0);
            let mut oct = OctreeFluidState::from_uniform_mac(
                &mac,
                BalanceRule::Face,
                solver_oct,
                OctreeProjectionControl::None,
            )
            .unwrap();
            let oct_resp = OctreeResponseMap::build_readout(&oct.op.grid, spec).unwrap();
            let err = measure_uniform_parity_steps(&mut mac, &mut oct, Some(&mac_resp), Some(&oct_resp), 0.05, 15);
            assert!(err.mass_rel <= 1e-13);
            worst = worst
                .max(err.u_inf)
                .max(err.theta_inf)
                .max(err.p_inf)
                .max(err.div_diff)
                .max(err.oct_div)
                .max(err.phi_rel)
                .max(err.phi_abs);
        }

        let graded = build_multi_level_graded_grid(4);
        let graded_mask = obstacle_and_cavity_mask(&graded);
        let g_spec = FluidResponseSpec::new(0, Vec3::new(-0.5, 4.0, 2.0), Instrument::aion10(), Channel::Gradiometer).unwrap();
        let g_resp = OctreeResponseMap::build_readout(&graded, g_spec).unwrap();
        for (rho0, beta, nu) in [(1.225_f64, 3.4e-3_f64, 1.5e-5_f64), (1000.0_f64, 2.1e-4_f64, 1.0e-6_f64)] {
            let oparams = OctreeFluidParams {
                nu,
                kappa: 0.0,
                gravity: 9.81,
                beta,
                rho0,
                hydrostatic_ref: HydrostaticReference::None,
                solver: solver_oct,
                ..OctreeFluidParams::default()
            };
            let mut rest = OctreeFluidState::new(graded.clone(), Some(graded_mask.clone()), oparams).unwrap();
            for (i, &leaf) in rest.op.grid.leaves().iter().enumerate() {
                if rest.op.fluid[i] != 0 {
                    rest.theta[i] = 1.2 + 0.6 * leaf.centre(&graded.dims).z;
                }
            }
            let mass0 = rest.scalar_mass();
            let phi0 = g_resp.contribute_fluid_state(&rest).unwrap().total_phase_rad;
            for _ in 0..20 {
                let rep = rest.step(0.05).unwrap();
                let phi_t = g_resp.contribute_fluid_state(&rest).unwrap().total_phase_rad;
                worst = worst
                    .max(rest.max_speed())
                    .max(rep.max_div_after)
                    .max((phi_t - phi0).abs());
            }
            let mass_err = rel_err(rest.scalar_mass(), mass0);
            assert!(mass_err <= 1e-13);

            let mut bad = OctreeFluidState::new(
                graded.clone(),
                Some(graded_mask.clone()),
                OctreeFluidParams {
                    control: OctreeProjectionControl::NonWellBalancedBuoyancyControl,
                    ..oparams
                },
            )
            .unwrap();
            for (i, &leaf) in bad.op.grid.leaves().iter().enumerate() {
                if bad.op.fluid[i] != 0 {
                    bad.theta[i] = 1.2 + 0.6 * leaf.centre(&graded.dims).z;
                }
            }
            let bad_phi0 = g_resp.contribute_fluid_state(&bad).unwrap().total_phase_rad;
            for _ in 0..20 {
                let _ = bad.step(0.05).unwrap();
            }
            let bad_phi_t = g_resp.contribute_fluid_state(&bad).unwrap().total_phase_rad;
            assert!(bad.max_speed() > 1e-4 && (bad_phi_t - bad_phi0).abs() > 1e-9);
        }

        cav_validate::Measured::Error(worst)
    },
}
