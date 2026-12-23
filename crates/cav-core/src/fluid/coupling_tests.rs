use std::time::Instant;

use super::coupling::{
    CoupledFreeSurfaceSolver, CoupledRigidBody, CouplingControl, CouplingParams, CouplingSlip, invert_6x6_spd,
};
use super::free_surface::{ClsvofGrid, FreeSurfaceParams};
use super::stamp::BodyShape;
use super::{FluidDims, SolidMask};
use crate::{Quat, Vec3};

fn make_tank_fluid(
    nx: usize,
    ny: usize,
    nz: usize,
    h: f64,
    z_surf: f64,
    gravity: f64,
    nu: f64,
) -> ClsvofGrid {
    let dims = FluidDims::new(nx, ny, nz, h, Vec3::ZERO).unwrap();
    let mask = SolidMask::sealed_box(dims);
    let params = FreeSurfaceParams {
        rho_water: 1000.0,
        nu,
        gravity,
        z_ref: z_surf,
        pressure_tol: 1e-13,
        pressure_max_iters: 200,
        ..Default::default()
    };
    let mut grid = ClsvofGrid::new(dims, mask, params).unwrap();
    grid.set_flat_surface(z_surf).unwrap();
    grid
}

fn measure_far_column_surface_z(grid: &ClsvofGrid, i: usize, j: usize) -> f64 {
    let mut h_liq = 0.0_f64;
    for k in 0..grid.dims.nz {
        let c = grid.dims.cell_idx(i, j, k);
        h_liq += grid.fill[c] * grid.dims.h;
    }
    grid.dims.origin.z + h_liq
}

fn run_tc1_spd_and_divergence() -> (f64, f64, usize, f64, f64) {
    let h = 0.1;
    let dims = FluidDims::new(10, 10, 10, h, Vec3::ZERO).unwrap();
    let fluid = make_tank_fluid(10, 10, 10, h, 8.37 * h, 9.81, 0.0);

    // Light body (rho_b = 0.1 * rho_w) tilted and off-grid to stress rank-6 conditioning.
    let mut body = CoupledRigidBody::new(
        BodyShape::Box { half_extents: Vec3::new(1.3 * h, 1.3 * h, 1.3 * h) },
        Vec3::new(4.83 * h, 5.17 * h, 4.41 * h),
        100.0,
    );
    body.orientation = Quat::from_axis_angle(Vec3::new(0.3, 0.8, 0.2), 0.21);
    body.velocity = Vec3::new(0.08, -0.05, 0.12);
    body.angular_velocity = Vec3::new(0.2, -0.15, 0.1);

    let mut solver =
        CoupledFreeSurfaceSolver::new(fluid, None, vec![body], CouplingParams::default()).unwrap();
    let dt = 0.005;
    let n_cells = dims.cell_count();
    let _active = solver.prepare_coupled_system(dt);

    // Deterministic pseudo-random vectors supported on active cells.
    let mut x = vec![0.0_f64; n_cells];
    let mut y = vec![0.0_f64; n_cells];
    let mut ax = vec![0.0_f64; n_cells];
    let mut ay = vec![0.0_f64; n_cells];
    for c in 0..n_cells {
        let a = ((c as f64) * 1.732_050_807_5).sin();
        let b = ((c as f64) * 2.236_067_977_5 + 0.5).cos();
        x[c] = a;
        y[c] = b;
    }
    solver.apply_coupled_operator(&x, &mut ax);
    solver.apply_coupled_operator(&y, &mut ay);

    let x_ay: f64 = x.iter().zip(ay.iter()).map(|(u, v)| u * v).sum();
    let y_ax: f64 = y.iter().zip(ax.iter()).map(|(u, v)| u * v).sum();
    let norm_x = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    let norm_y = y.iter().map(|v| v * v).sum::<f64>().sqrt();
    let norm_ax = ax.iter().map(|v| v * v).sum::<f64>().sqrt();
    let a_est = norm_ax / norm_x.max(1e-30);
    let sym_err = (x_ay - y_ax).abs() / (norm_x * norm_y * a_est).max(1e-30);
    assert!(sym_err <= 1e-13, "TC1 operator symmetry err={sym_err:.3e} > 1e-13");

    let x_ax: f64 = x.iter().zip(ax.iter()).map(|(u, v)| u * v).sum();
    assert!(x_ax > 0.0, "TC1 operator must be strictly positive definite, got x^T A x = {x_ax}");

    // Also verify thin-shell / zero-mass rejection by invert_6x6_spd.
    let zero_mat = [[0.0_f64; 6]; 6];
    assert!(invert_6x6_spd(&zero_mat).is_err(), "zero-mass shell must be rejected");

    let rep = solver.step(dt).unwrap();
    assert!(rep.max_coupled_div <= 1e-11, "TC1 max_coupled_div={:.3e} > 1e-11", rep.max_coupled_div);
    assert!(rep.pcg_iterations < 200, "TC1 pcg_iterations={} >= 200", rep.pcg_iterations);

    // Paired failing control 1: NonSymmetricJacobianControl.
    let fluid_ns = make_tank_fluid(10, 10, 10, h, 8.37 * h, 9.81, 0.0);
    let mut ns_solver = CoupledFreeSurfaceSolver::new(
        fluid_ns,
        None,
        vec![body],
        CouplingParams { control: CouplingControl::NonSymmetricJacobianControl, ..Default::default() },
    )
    .unwrap();
    ns_solver.prepare_coupled_system(dt);
    ns_solver.apply_coupled_operator(&x, &mut ax);
    ns_solver.apply_coupled_operator(&y, &mut ay);
    let ns_x_ay: f64 = x.iter().zip(ay.iter()).map(|(u, v)| u * v).sum();
    let ns_y_ax: f64 = y.iter().zip(ax.iter()).map(|(u, v)| u * v).sum();
    let ns_norm_ax = ax.iter().map(|v| v * v).sum::<f64>().sqrt();
    let ns_sym_err = (ns_x_ay - ns_y_ax).abs() / (norm_x * norm_y * (ns_norm_ax / norm_x)).max(1e-30);
    assert!(ns_sym_err > 1e-3, "NonSymmetricJacobianControl sym_err={ns_sym_err:.3e} <= 1e-3");

    // Paired failing control 2: SkipCouplingControl.
    let fluid_skip = make_tank_fluid(10, 10, 10, h, 8.37 * h, 9.81, 0.0);
    let mut skip_solver = CoupledFreeSurfaceSolver::new(
        fluid_skip,
        None,
        vec![body],
        CouplingParams { control: CouplingControl::SkipCouplingControl, ..Default::default() },
    )
    .unwrap();
    let rep_skip = skip_solver.step(dt).unwrap();
    assert!(
        rep_skip.max_coupled_div > 1e-2,
        "SkipCouplingControl div={:.3e} <= 1e-2",
        rep_skip.max_coupled_div
    );

    (sym_err, rep.max_coupled_div, rep.pcg_iterations, ns_sym_err, rep_skip.max_coupled_div)
}

#[test]
fn tc1_monolithic_spd_operator_and_coupled_divergence() {
    let (sym_err, div, iters, ns_err, skip_div) = run_tc1_spd_and_divergence();
    eprintln!(
        "TC1: sym_err={sym_err:.3e}, div={div:.3e}, pcg_iters={iters}, ns_sym_err={ns_err:.3e}, skip_div={skip_div:.3e}"
    );
}

fn run_tc2_neutrally_buoyant_rest() -> (f64, f64, f64, f64, f64, f64) {
    let h = 0.1;
    let z_surf = 8.37 * h;
    let dt = 0.005;

    // Off-grid sub-cell placement with non-integer-h extents so Batty §3.1 inconsistency is sharp.
    let body_box = CoupledRigidBody::new(
        BodyShape::Box { half_extents: Vec3::new(1.65 * h, 1.65 * h, 1.65 * h) },
        Vec3::new(4.87 * h, 5.13 * h, 4.37 * h),
        1000.0,
    );
    let mut body_tilted = body_box;
    body_tilted.orientation = Quat::from_axis_angle(Vec3::new(1.0, 0.4, -0.2), 0.18);

    let body_sphere = CoupledRigidBody::new(
        BodyShape::Sphere { radius: 1.65 * h },
        Vec3::new(4.87 * h, 5.13 * h, 4.37 * h),
        1000.0,
    );

    let mut worst_u = 0.0_f64;
    let mut worst_vb = 0.0_f64;
    let mut worst_wb = 0.0_f64;
    let mut worst_rem = 0.0_f64;

    for (idx, body) in [body_box, body_tilted, body_sphere].into_iter().enumerate() {
        let fluid = make_tank_fluid(10, 10, 10, h, z_surf, 9.81, 1e-6);
        let mut solver =
            CoupledFreeSurfaceSolver::new(fluid, None, vec![body], CouplingParams::default()).unwrap();
        let mut b_u = 0.0_f64;
        let mut b_vb = 0.0_f64;
        let mut b_wb = 0.0_f64;
        let mut b_rem = 0.0_f64;
        for _ in 0..30 {
            let _ = solver.step(dt).unwrap();
            b_u = b_u.max(solver.fluid.max_speed());
            b_vb = b_vb.max(solver.bodies[0].velocity.length());
            b_wb = b_wb.max(solver.bodies[0].angular_velocity.length());
            b_rem = b_rem.max(solver.fluid.ledger.relative_remainder());
        }
        assert!(b_u <= 1e-12, "TC2 body[{idx}] max |u_fluid|={b_u:.3e} > 1e-12");
        assert!(b_vb <= 1e-12, "TC2 body[{idx}] |v_b|={b_vb:.3e} > 1e-12");
        assert!(b_wb <= 1e-12, "TC2 body[{idx}] |omega_b|={b_wb:.3e} > 1e-12");
        assert!(b_rem <= 1e-13, "TC2 body[{idx}] ledger rel_rem={b_rem:.3e} > 1e-13");
        worst_u = worst_u.max(b_u);
        worst_vb = worst_vb.max(b_vb);
        worst_wb = worst_wb.max(b_wb);
        worst_rem = worst_rem.max(b_rem);
    }

    // Paired failing control: InconsistentMassMatrixControl.
    let fluid_bad = make_tank_fluid(10, 10, 10, h, z_surf, 9.81, 1e-6);
    let mut bad_solver = CoupledFreeSurfaceSolver::new(
        fluid_bad,
        None,
        vec![body_box],
        CouplingParams { control: CouplingControl::InconsistentMassMatrixControl, ..Default::default() },
    )
    .unwrap();
    for _ in 0..30 {
        let _ = bad_solver.step(dt).unwrap();
    }
    let bad_vb = bad_solver.bodies[0].velocity.length();
    let bad_u = bad_solver.fluid.max_speed();
    assert!(bad_vb > 1e-2, "InconsistentMassMatrixControl |v_b|={bad_vb:.3e} <= 1e-2");
    assert!(bad_u > 1e-2, "InconsistentMassMatrixControl max |u|={bad_u:.3e} <= 1e-2");

    (worst_u, worst_vb, worst_wb, worst_rem, bad_vb, bad_u)
}

#[test]
fn tc2_neutrally_buoyant_hydrostatic_rest_and_controls() {
    let (u, vb, wb, rem, bad_vb, bad_u) = run_tc2_neutrally_buoyant_rest();
    eprintln!(
        "TC2: max_u={u:.3e}, |v_b|={vb:.3e}, |w_b|={wb:.3e}, rel_rem={rem:.3e}, ctrl_vb={bad_vb:.3e}, ctrl_u={bad_u:.3e}"
    );
}

fn run_tc3_floating_box_draught() -> (f64, f64, f64, f64, f64, f64) {
    let h = 0.1;
    let z_surf0 = 6.37 * h;
    let rho_w = 1000.0;
    let dt = 0.005;

    // (a) Equilibrium draught drift <= 1e-11 across rho_b in {0.25, 0.5, 0.75} * rho_w.
    let mut max_eq_drift = 0.0_f64;
    for &(rho_ratio, box_h_cells) in &[(0.25, 4.0), (0.5, 5.0), (0.75, 6.0)] {
        let box_h = box_h_cells * h;
        let d_eq = rho_ratio * box_h;
        let z_centre = z_surf0 - d_eq + 0.5 * box_h;
        let body = CoupledRigidBody::new(
            BodyShape::Box { half_extents: Vec3::new(1.5 * h, 1.5 * h, 0.5 * box_h) },
            Vec3::new(5.0 * h, 5.0 * h, z_centre),
            rho_ratio * rho_w,
        );
        let fluid = make_tank_fluid(10, 10, 10, h, z_surf0, 9.81, 1e-6);
        let mut solver =
            CoupledFreeSurfaceSolver::new(fluid, None, vec![body], CouplingParams::default()).unwrap();
        for _ in 0..30 {
            let _ = solver.step(dt).unwrap();
            let d_now = z_surf0 - (solver.bodies[0].position.z - 0.5 * box_h);
            max_eq_drift = max_eq_drift.max((d_now - d_eq).abs() / box_h);
        }
    }
    assert!(max_eq_drift <= 1e-11, "TC3(a) max_eq_drift={max_eq_drift:.3e} > 1e-11");

    // (b) Displaced release (d_0 = d_eq + 0.4 h) settles to |d - d_eq| / H <= 0.01 (<= 1%)
    // with water mass conserved <= 1e-12 relative.
    let box_h = 4.0 * h;
    let d_eq = 0.5 * box_h;
    let d_0 = d_eq + 0.4 * h;
    let z_surf_disp = 6.37 * h;
    let z_centre0 = z_surf_disp - d_0 + 0.5 * box_h;
    let mut disp_body = CoupledRigidBody::new(
        BodyShape::Box { half_extents: Vec3::new(1.0 * h, 1.0 * h, 0.5 * box_h) },
        Vec3::new(5.0 * h, 5.0 * h, z_centre0),
        0.5 * rho_w,
    );
    disp_body.linear_damping = 4.5;
    disp_body.angular_damping = 4.5;

    let fluid_disp = make_tank_fluid(10, 10, 10, h, z_surf_disp, 9.81, 1e-5);
    let mut solver_disp =
        CoupledFreeSurfaceSolver::new(fluid_disp, None, vec![disp_body], CouplingParams::default()).unwrap();
    for _ in 0..180 {
        let _ = solver_disp.step(0.012).unwrap();
    }
    let z_surf_final = measure_far_column_surface_z(&solver_disp.fluid, 0, 0);
    let d_final = z_surf_final - (solver_disp.bodies[0].position.z - 0.5 * box_h);
    let settle_err = (d_final - d_eq).abs() / box_h;
    let mass_err = solver_disp.fluid.ledger.relative_mass_error();
    assert!(settle_err <= 0.01, "TC3(b) settle_err={settle_err:.4} > 0.01");
    assert!(mass_err <= 1e-12, "TC3(b) mass_err={mass_err:.3e} > 1e-12");

    // Paired failing controls on floating equilibrium:
    let run_control = |ctrl: CouplingControl| -> f64 {
        let mut b = disp_body;
        b.position.z = z_surf_disp - d_eq + 0.5 * box_h;
        let fl = make_tank_fluid(10, 10, 10, h, z_surf_disp, 9.81, 1e-5);
        let mut s = CoupledFreeSurfaceSolver::new(
            fl,
            None,
            vec![b],
            CouplingParams { control: ctrl, ..Default::default() },
        )
        .unwrap();
        for _ in 0..35 {
            if s.step(0.012).is_err() {
                break;
            }
        }
        let zs = measure_far_column_surface_z(&s.fluid, 0, 0);
        let df = zs - (s.bodies[0].position.z - 0.5 * box_h);
        (df - d_eq).abs() / box_h
    };
    let dens_err = run_control(CouplingControl::DensityPlus10PctControl);
    let incons_err = run_control(CouplingControl::InconsistentMassMatrixControl);
    let skip_err = run_control(CouplingControl::SkipCouplingControl);
    assert!(dens_err > 0.05, "DensityPlus10PctControl draught err={dens_err:.4} <= 0.05");
    assert!(incons_err > 0.05, "InconsistentMassMatrixControl draught err={incons_err:.4} <= 0.05");
    assert!(skip_err > 0.05, "SkipCouplingControl draught err={skip_err:.4} <= 0.05");

    (max_eq_drift, settle_err, mass_err, dens_err, incons_err, skip_err)
}

#[test]
fn tc3_floating_box_draught_equilibrium_and_displaced_release() {
    let (eq_drift, settle_err, mass_err, dens_err, incons_err, skip_err) = run_tc3_floating_box_draught();
    eprintln!(
        "TC3: eq_drift={eq_drift:.3e}, settle_err={settle_err:.4}, mass_err={mass_err:.3e}, ctrls=({dens_err:.3}, {incons_err:.3}, {skip_err:.3})"
    );
}

fn run_tc4_light_body_stability() -> (f64, f64, f64, f64) {
    let h = 0.1;
    let dt = 0.005;

    // (a) g = 0 impulse with light body rho_b = 0.1 * rho_w: KE^{n+1} <= KE^n across 30 steps.
    let mut light_body = CoupledRigidBody::new(
        BodyShape::Box { half_extents: Vec3::new(1.5 * h, 1.5 * h, 1.5 * h) },
        Vec3::new(5.0 * h, 5.0 * h, 4.5 * h),
        100.0,
    );
    light_body.velocity = Vec3::new(0.05, 0.0, 0.12);
    light_body.angular_velocity = Vec3::new(0.2, 0.0, 0.0);

    let fluid_g0 = make_tank_fluid(10, 10, 10, h, 8.5 * h, 0.0, 0.0);
    let mut solver_g0 =
        CoupledFreeSurfaceSolver::new(fluid_g0, None, vec![light_body], CouplingParams::default()).unwrap();
    let (_, _, mut prev_ke) = solver_g0.total_kinetic_energy();
    let mut max_ke_increase = 0.0_f64;
    for _ in 0..30 {
        let rep = solver_g0.step(dt).unwrap();
        let increase = rep.total_kinetic_energy_j - prev_ke;
        max_ke_increase = max_ke_increase.max(increase);
        assert!(
            rep.total_kinetic_energy_j <= prev_ke + 1e-12,
            "TC4(a) KE increased: {:.6e} > {:.6e}",
            rep.total_kinetic_energy_j,
            prev_ke
        );
        prev_ke = rep.total_kinetic_energy_j;
    }

    // (b) g = 9.81 m/s^2 with rho_b = 0.1 * rho_w: stays finite, rises (v_z > 0), div <= 1e-11.
    let light_rest = CoupledRigidBody::new(
        BodyShape::Box { half_extents: Vec3::new(1.5 * h, 1.5 * h, 1.5 * h) },
        Vec3::new(5.0 * h, 5.0 * h, 4.0 * h),
        100.0,
    );
    let fluid_g = make_tank_fluid(10, 10, 10, h, 8.5 * h, 9.81, 1e-6);
    let mut solver_g =
        CoupledFreeSurfaceSolver::new(fluid_g, None, vec![light_rest], CouplingParams::default()).unwrap();
    let mut max_div_g = 0.0_f64;
    for _ in 0..30 {
        let rep = solver_g.step(dt).unwrap();
        max_div_g = max_div_g.max(rep.max_coupled_div);
        assert!(rep.total_kinetic_energy_j.is_finite());
        assert!(solver_g.bodies[0].velocity.length().is_finite());
    }
    let vz_rise = solver_g.bodies[0].velocity.z;
    assert!(vz_rise > 0.0, "TC4(b) light body must rise under gravity, got v_z={vz_rise}");
    assert!(max_div_g <= 1e-11, "TC4(b) max_div={max_div_g:.3e} > 1e-11");

    // Paired failing control: OneWayExplicitControl blows up (> 2x KE_0 within 15 steps).
    let fluid_bad = make_tank_fluid(10, 10, 10, h, 8.5 * h, 0.0, 0.0);
    let mut bad_solver = CoupledFreeSurfaceSolver::new(
        fluid_bad,
        None,
        vec![light_body],
        CouplingParams { control: CouplingControl::OneWayExplicitControl, ..Default::default() },
    )
    .unwrap();
    let (_, _, ke0_bad) = bad_solver.total_kinetic_energy();
    let mut max_ratio_bad = 1.0_f64;
    for _ in 0..15 {
        match bad_solver.step(dt) {
            Ok(rep) => {
                max_ratio_bad = max_ratio_bad.max(rep.total_kinetic_energy_j / ke0_bad);
            }
            Err(_) => {
                let ke_now = bad_solver.total_kinetic_energy().2;
                max_ratio_bad = max_ratio_bad.max(ke_now / ke0_bad);
                break;
            }
        }
    }
    assert!(
        max_ratio_bad > 2.0,
        "OneWayExplicitControl failed to blow up on rho_b=0.1*rho_w: max KE ratio={max_ratio_bad:.3}"
    );

    (max_ke_increase, vz_rise, max_div_g, max_ratio_bad)
}

#[test]
fn tc4_light_body_unconditional_stability_and_explicit_control() {
    let (ke_inc, vz_rise, div_g, bad_ratio) = run_tc4_light_body_stability();
    eprintln!(
        "TC4: max_ke_inc={ke_inc:.3e}, vz_rise={vz_rise:.4}, div_g={div_g:.3e}, explicit_ke_ratio={bad_ratio:.3e}"
    );
}

fn run_tc5_momentum_and_righting_torque() -> (f64, f64, f64, f64, f64) {
    let h = 0.1;
    let dt = 0.004;

    // (a) g = 0 moving submerged body: linear momentum conservation |Delta P_f + Delta P_b - I_w - I_s| / |P_0| <= 1e-11.
    let mut moving_body = CoupledRigidBody::new(
        BodyShape::Box { half_extents: Vec3::new(1.5 * h, 1.5 * h, 1.5 * h) },
        Vec3::new(5.0 * h, 5.0 * h, 4.5 * h),
        1000.0,
    );
    moving_body.velocity = Vec3::new(0.15, -0.08, 0.10);

    let fluid_a = make_tank_fluid(10, 10, 10, h, 8.5 * h, 0.0, 0.0);
    let mut solver_a = CoupledFreeSurfaceSolver::new(
        fluid_a,
        None,
        vec![moving_body],
        CouplingParams { advect_fluid_momentum: false, ..Default::default() },
    )
    .unwrap();
    let p0 = solver_a.staggered_fluid_momentum() + solver_a.total_body_momentum();
    let p0_norm = p0.length();
    let mut prev_ke = solver_a.total_kinetic_energy().2;
    let mut worst_mom_err = 0.0_f64;

    for _ in 0..10 {
        let rep = solver_a.step(dt).unwrap();
        assert!(rep.total_kinetic_energy_j <= prev_ke + 1e-12);
        prev_ke = rep.total_kinetic_energy_j;
        let diff = rep.projection_fluid_delta_momentum + rep.projection_body_delta_momentum
            - rep.projection_wall_impulse
            - rep.projection_surface_impulse;
        let step_imp_err = diff.length() / p0_norm;
        worst_mom_err = worst_mom_err.max(step_imp_err);
    }
    assert!(worst_mom_err <= 1e-11, "TC5(a) mom_err={worst_mom_err:.3e} > 1e-11");

    // (b) Sinking (2.0 * rho_w) vs rising (0.5 * rho_w) opposite return flows & exact impulse balance <= 1e-11.
    let sink_body = CoupledRigidBody::new(
        BodyShape::Box { half_extents: Vec3::new(1.5 * h, 1.5 * h, 1.5 * h) },
        Vec3::new(5.0 * h, 5.0 * h, 4.5 * h),
        2000.0,
    );
    let rise_body = CoupledRigidBody::new(
        BodyShape::Box { half_extents: Vec3::new(1.5 * h, 1.5 * h, 1.5 * h) },
        Vec3::new(5.0 * h, 5.0 * h, 4.5 * h),
        500.0,
    );

    let mut s_sink = CoupledFreeSurfaceSolver::new(
        make_tank_fluid(10, 10, 10, h, 8.5 * h, 9.81, 0.0),
        None,
        vec![sink_body],
        CouplingParams::default(),
    )
    .unwrap();
    let mut s_rise = CoupledFreeSurfaceSolver::new(
        make_tank_fluid(10, 10, 10, h, 8.5 * h, 9.81, 0.0),
        None,
        vec![rise_body],
        CouplingParams::default(),
    )
    .unwrap();

    let f_net_sink =
        Vec3::new(0.0, 0.0, -9.81 * s_sink.mass_matrices[0].mass_kg + s_sink.jacobians[0].f_ref[2]);
    let f_net_rise =
        Vec3::new(0.0, 0.0, -9.81 * s_rise.mass_matrices[0].mass_kg + s_rise.jacobians[0].f_ref[2]);
    let m_sink_0 = s_sink.mass_matrices[0];
    let m_rise_0 = s_rise.mass_matrices[0];

    let rep_sink = s_sink.step(dt).unwrap();
    let rep_rise = s_rise.step(dt).unwrap();

    assert!(s_sink.bodies[0].velocity.z < 0.0, "sinking body must move down");
    assert!(s_rise.bodies[0].velocity.z > 0.0, "rising body must move up");

    // Check opposite vertical return flow in fluid column outside the box (i = 1, j = 5, k = 4..5).
    let w_sink_return = s_sink.fluid.w[s_sink.fluid.dims.w_idx(1, 5, 5)];
    let w_rise_return = s_rise.fluid.w[s_rise.fluid.dims.w_idx(1, 5, 5)];
    assert!(w_sink_return > 0.0, "sinking body must induce upward return flow, got {w_sink_return}");
    assert!(w_rise_return < 0.0, "rising body must induce downward return flow, got {w_rise_return}");

    // Exact impulse balance on step 1: Delta P_f + Delta P_b = dt * (m_b * g + F_ref) + I_wall + I_surf.
    let mv_sink = m_sink_0.mul(&s_sink.bodies[0].generalised_velocity());
    let p_body_sink = Vec3::new(mv_sink[0], mv_sink[1], mv_sink[2]);
    let rhs_sink = f_net_sink * dt + rep_sink.projection_wall_impulse + rep_sink.projection_surface_impulse;
    let lhs_sink = rep_sink.projection_fluid_delta_momentum + p_body_sink;
    let imp_err_sink = (lhs_sink - rhs_sink).length() / (f_net_sink.length() * dt);

    let mv_rise = m_rise_0.mul(&s_rise.bodies[0].generalised_velocity());
    let p_body_rise = Vec3::new(mv_rise[0], mv_rise[1], mv_rise[2]);
    let rhs_rise = f_net_rise * dt + rep_rise.projection_wall_impulse + rep_rise.projection_surface_impulse;
    let lhs_rise = rep_rise.projection_fluid_delta_momentum + p_body_rise;
    let imp_err_rise = (lhs_rise - rhs_rise).length() / (f_net_rise.length() * dt);
    let max_imp_err = imp_err_sink.max(imp_err_rise);
    assert!(max_imp_err <= 1e-11, "TC5(b) impulse balance err={max_imp_err:.3e} > 1e-11");

    // (c) Tilted floating barge (roll = 10 deg, wide beam W_y = 6h, H = 3h -> GM > 0) restores.
    let roll_rad = 10.0_f64.to_radians();
    let mut barge = CoupledRigidBody::new(
        BodyShape::Box { half_extents: Vec3::new(2.0 * h, 3.0 * h, 1.5 * h) },
        Vec3::new(6.0 * h, 6.0 * h, 6.0 * h),
        500.0,
    );
    barge.orientation = Quat::from_axis_angle(Vec3::X, roll_rad);
    let mut s_tilt = CoupledFreeSurfaceSolver::new(
        make_tank_fluid(12, 12, 10, h, 6.0 * h, 9.81, 1e-6),
        None,
        vec![barge],
        CouplingParams::default(),
    )
    .unwrap();
    let tau_roll_t0 = s_tilt.jacobians[0].f_ref[3];
    let gamma_w = 1000.0 * 9.81;
    let w_x = 4.0 * h;
    let b_half = 3.0 * h;
    let d_half = 1.5 * h;
    let tau_roll_exact = -gamma_w
        * w_x
        * roll_rad.sin()
        * (2.0 * b_half.powi(3) / 3.0 - b_half * d_half * d_half
            + b_half.powi(3) * roll_rad.tan().powi(2) / 3.0);
    let tau_rel_err = (tau_roll_t0 - tau_roll_exact).abs() / tau_roll_exact.abs();
    assert!(
        tau_rel_err <= 1e-4,
        "TC5(c) initial tau_roll mismatch: measured={tau_roll_t0:.6}, analytic={tau_roll_exact:.6} (rel={tau_rel_err:.3e})"
    );
    let _ = s_tilt.step(dt).unwrap();
    let tau_roll = s_tilt.jacobians[0].f_ref[3];
    let omega_x = s_tilt.bodies[0].angular_velocity.x;
    assert!(
        tau_roll * roll_rad < 0.0,
        "TC5(c) buoyancy torque must oppose roll: tau={tau_roll}, roll={roll_rad}"
    );
    assert!(omega_x * roll_rad < 0.0, "TC5(c) angular velocity must restore roll: omega_x={omega_x}");

    // (d) Isotropic CouplingSlip::NoSlip verification across X, Y, Z in a symmetric enclosed cube.
    let run_noslip_axis = |axis: usize, slip: CouplingSlip| -> (f64, f64, f64, f64) {
        let mut b = CoupledRigidBody::new(
            BodyShape::Box { half_extents: Vec3::new(1.5 * h, 1.5 * h, 1.5 * h) },
            Vec3::new(4.0 * h, 4.0 * h, 4.0 * h),
            1000.0,
        );
        let v0 = 0.2;
        match axis {
            0 => b.velocity.x = v0,
            1 => b.velocity.y = v0,
            _ => b.velocity.z = v0,
        }
        let fl = make_tank_fluid(8, 8, 8, h, 9.0 * h, 0.0, 5e-2);
        let mut s =
            CoupledFreeSurfaceSolver::new(fl, None, vec![b], CouplingParams { slip, ..Default::default() })
                .unwrap();
        let ke0 = s.total_kinetic_energy().2;
        let rep = s.step(dt).unwrap();
        let v_final = match axis {
            0 => s.bodies[0].velocity.x,
            1 => s.bodies[0].velocity.y,
            _ => s.bodies[0].velocity.z,
        };
        (
            v_final,
            rep.total_kinetic_energy_j - ke0,
            rep.max_coupled_div,
            s.bodies[0].angular_velocity.length(),
        )
    };
    let (vx_ns, ke_d_x, div_x, w_x_ns) = run_noslip_axis(0, CouplingSlip::NoSlip);
    let (vy_ns, ke_d_y, div_y, w_y_ns) = run_noslip_axis(1, CouplingSlip::NoSlip);
    let (vz_ns, ke_d_z, div_z, w_z_ns) = run_noslip_axis(2, CouplingSlip::NoSlip);
    let (vx_fs, _, _, _) = run_noslip_axis(0, CouplingSlip::FreeSlip);
    assert!(
        (vx_ns - vy_ns).abs() <= 1e-12 && (vx_ns - vz_ns).abs() <= 1e-12,
        "NoSlip must be isotropic across X/Y/Z: vx={vx_ns:.12}, vy={vy_ns:.12}, vz={vz_ns:.12}"
    );
    assert!(
        vx_ns < vx_fs,
        "NoSlip viscous drag must slow body vs FreeSlip: no_slip={vx_ns:.6} >= free_slip={vx_fs:.6}"
    );
    assert!(
        ke_d_x <= 1e-12 && ke_d_y <= 1e-12 && ke_d_z <= 1e-12,
        "NoSlip must remain energy-monotone: dKE=({ke_d_x:.3e}, {ke_d_y:.3e}, {ke_d_z:.3e})"
    );
    assert!(div_x <= 1e-11 && div_y <= 1e-11 && div_z <= 1e-11, "NoSlip coupled divergence exceeded 1e-11");
    assert!(
        w_x_ns <= 1e-12 && w_y_ns <= 1e-12 && w_z_ns <= 1e-12,
        "NoSlip symmetric translation induced spurious spin"
    );

    // Paired failing controls on TC5 momentum & divergence:
    let mut s_coupled_ref = CoupledFreeSurfaceSolver::new(
        make_tank_fluid(10, 10, 10, h, 8.5 * h, 0.0, 0.0),
        None,
        vec![moving_body],
        CouplingParams { advect_fluid_momentum: false, ..Default::default() },
    )
    .unwrap();
    let mut s_oneway = CoupledFreeSurfaceSolver::new(
        make_tank_fluid(10, 10, 10, h, 8.5 * h, 0.0, 0.0),
        None,
        vec![moving_body],
        CouplingParams {
            control: CouplingControl::OneWayExplicitControl,
            advect_fluid_momentum: false,
            ..Default::default()
        },
    )
    .unwrap();

    let mut s_skip = CoupledFreeSurfaceSolver::new(
        make_tank_fluid(10, 10, 10, h, 8.5 * h, 0.0, 0.0),
        None,
        vec![moving_body],
        CouplingParams {
            control: CouplingControl::SkipCouplingControl,
            advect_fluid_momentum: false,
            ..Default::default()
        },
    )
    .unwrap();
    let mut s_skip_sink = CoupledFreeSurfaceSolver::new(
        make_tank_fluid(10, 10, 10, h, 8.5 * h, 9.81, 0.0),
        None,
        vec![sink_body],
        CouplingParams { control: CouplingControl::SkipCouplingControl, ..Default::default() },
    )
    .unwrap();
    let rep_skip_sink = s_skip_sink.step(dt).unwrap();
    let p_body_skip_sink = {
        let mv = m_sink_0.mul(&s_skip_sink.bodies[0].generalised_velocity());
        Vec3::new(mv[0], mv[1], mv[2])
    };
    let lhs_skip_sink = rep_skip_sink.projection_fluid_delta_momentum + p_body_skip_sink;
    let rhs_skip_sink =
        f_net_sink * dt + rep_skip_sink.projection_wall_impulse + rep_skip_sink.projection_surface_impulse;
    let skip_sink_imp_err = (lhs_skip_sink - rhs_skip_sink).length() / (f_net_sink.length() * dt);

    let rep_ref_1 = s_coupled_ref.step(dt).unwrap();
    let rep_skip = s_skip.step(dt).unwrap();
    let skip_bal_err =
        ((rep_skip.projection_fluid_delta_momentum - rep_ref_1.projection_fluid_delta_momentum).length()
            / p0_norm)
            .max(skip_sink_imp_err);
    assert!(
        skip_bal_err > 1e-2 && skip_sink_imp_err > 1e-2 && rep_skip.max_coupled_div > 1e-2,
        "SkipCouplingControl failed to fail TC5 impulse/div: err={skip_bal_err:.3e}, sink_err={skip_sink_imp_err:.3e}, div={:.3e}",
        rep_skip.max_coupled_div
    );

    let rep_ow_1 = s_oneway.step(dt).unwrap();
    let mut ow_max_div = rep_ow_1.max_coupled_div;
    for _ in 1..10 {
        let _ = s_coupled_ref.step(dt).unwrap();
        let rep_ow = s_oneway.step(dt).unwrap();
        ow_max_div = ow_max_div.max(rep_ow.max_coupled_div);
    }
    let ow_body_mom_err =
        (s_oneway.total_body_momentum() - s_coupled_ref.total_body_momentum()).length() / p0_norm;
    let ow_fluid_mom_err =
        (s_oneway.staggered_fluid_momentum() - s_coupled_ref.staggered_fluid_momentum()).length() / p0_norm;
    let ow_mom_err = ow_body_mom_err.max(ow_fluid_mom_err);
    assert!(
        ow_mom_err > 1e-2 && ow_max_div > 1e-2,
        "OneWayExplicitControl failed to fail TC5: body_mom_err={ow_body_mom_err:.3e}, fluid_mom_err={ow_fluid_mom_err:.3e}, max_div={ow_max_div:.3e}"
    );

    (worst_mom_err, max_imp_err, tau_roll_t0, skip_bal_err, ow_mom_err)
}

#[test]
fn tc5_momentum_conservation_return_flows_and_righting_torque() {
    let (mom_err, imp_err, tau_roll_t0, skip_err, ow_err) = run_tc5_momentum_and_righting_torque();
    eprintln!(
        "TC5: mom_err={mom_err:.3e}, imp_err={imp_err:.3e}, tau_roll_t0={tau_roll_t0:.4}, skip_err={skip_err:.3e}, oneway_mom_err={ow_err:.3e}"
    );
}

cav_validate::case! {
    test: validation_two_way_rigid_coupling,
    name: "fluid.two_way_rigid_coupling",
    subsystem: "fluid",
    slice: "S10",
    reference: ClosedForm,
    against: "Batty, Bertails & Bridson (2007) monolithic two-way rigid-body coupling: rank-6 SPD operator (<= 1e-13), neutrally buoyant rest (<= 1e-12), Archimedes floating draught (<= 1e-11 eq / <= 1% displaced), light-body stability (rho_b = 0.1*rho_w), momentum conservation (<= 1e-11), restoring righting torque, and all 5 paired failing controls",
    unit: Relative,
    tolerance: 1e-11,
    measure: {
        let t0 = Instant::now();
        let (tc1_sym, tc1_div, _, _, _) = run_tc1_spd_and_divergence();
        let (tc2_u, tc2_vb, tc2_wb, tc2_rem, _, _) = run_tc2_neutrally_buoyant_rest();
        let (tc3_eq, _, tc3_mass, _, _, _) = run_tc3_floating_box_draught();
        let (_, _, tc4_div, _) = run_tc4_light_body_stability();
        let (tc5_mom, tc5_imp, _, _, _) = run_tc5_momentum_and_righting_torque();
        let elapsed_s = t0.elapsed().as_secs_f64();
        assert!(elapsed_s < 10.0, "coupling validation exceeded 10 s debug budget: {elapsed_s:.3} s");
        let worst = tc1_sym
            .max(tc1_div)
            .max(tc2_u)
            .max(tc2_vb)
            .max(tc2_wb)
            .max(tc2_rem)
            .max(tc3_eq)
            .max(tc3_mass)
            .max(tc4_div)
            .max(tc5_mom)
            .max(tc5_imp);
        cav_validate::Measured::Error(worst)
    },
}
